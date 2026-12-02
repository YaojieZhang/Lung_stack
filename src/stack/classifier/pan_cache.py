"""Cache exact, contextual STACK set embeddings. All indices are specimen-local."""
import fcntl
import hashlib
import json
import pickle
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
import torch

from .model import StackCellSetClassifier
from .pan_registry import atomic, digest, save_json, values


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def file_hash(path, cache):
    path = Path(path).resolve()
    stat = path.stat()
    stamp = digest(str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    saved = Path(cache) / "file_hashes" / (stamp + ".json")
    with lock(saved.with_suffix(".lock")):
        if not saved.exists():
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    checksum.update(block)
            save_json(saved, checksum.hexdigest())
        return json.loads(saved.read_text())


def schedules(rows, cfg, train):
    epochs, slots, size = (cfg[k] for k in ("epochs", "sets_per_patient", "cells_per_set"))
    plans = []
    for i, r in enumerate(rows):
        rng = np.random.default_rng(int(digest(cfg["sampling_seed"], r["source"], r["sample"],
                                                r["index_hash"], "eval")[:16], 16))
        n = r["n"]
        order = rng.permutation(n)
        pad = (-n) % size
        if pad:
            order = np.r_[order, rng.choice(n, pad, replace=n < pad)]
        test = order.reshape(-1, size)
        draws, epoch_ids = [], []
        if train:
            for e in range(epochs):
                rng = np.random.default_rng(int(digest(cfg["sampling_seed"], r["source"], r["sample"],
                                                       r["index_hash"], "train", e)[:16], 16))
                count = sum((slot + e) % len(rows) == i for slot in range(slots))
                for _ in range(count):
                    draws.append(rng.choice(n, size, replace=n < size))
                    epoch_ids.append(e)
        indices = np.concatenate([np.asarray(draws, dtype=np.int64).reshape(-1, size), test])
        plans.append((indices, np.array(epoch_ids + [-1] * len(test), dtype=np.int32)))
    return plans


def aligned_counts(r, ids, target, cache, source_hash):
    """Read bounded CSR row windows, converting CSC to reusable row-major storage once."""
    with h5py.File(r["path"], "r") as f:
        g = f[r["slot"]]
        var = f["raw/var" if r["slot"] == "raw/X" else "var"]
        genes = values(var, r["gene_key"])
        human = values(var, "species") == "Homo sapiens" if "species" in var else np.ones(len(genes), bool)
        out_cols = {str(gene).upper(): j for j, gene in enumerate(target)}
        src = [i for i, name in enumerate(genes) if human[i] and str(name).upper() in out_cols]
        if not src:
            raise ValueError(f"No matching genes in {r['source']}")
        proj = sparse.csr_matrix((np.ones(len(src), np.float32),
                                 (src, [out_cols[str(genes[i]).upper()] for i in src])),
                                 shape=(len(genes), len(target)))
        shape = tuple(map(int, g.attrs["shape"]))
        ptr, data, col = g["indptr"][:], g["data"], g["indices"]
        if g.attrs["encoding-type"] == "csc_matrix":
            folder = Path(cache) / "row_major" / digest(source_hash, r["slot"])
            with lock(folder / "convert.lock"):
                if not (folder / "complete.json").exists():
                    csr = sparse.csc_matrix((data[:], col[:], ptr), shape=shape).tocsr()
                    for name in ("data", "indices", "indptr"):
                        atomic(folder / (name + ".npy"), lambda h: np.save(h, getattr(csr, name)))
                    save_json(folder / "complete.json", list(shape))
            data, col, ptr = (np.load(folder / (name + ".npy"), mmap_mode="r")
                              for name in ("data", "indices", "indptr"))
        blocks = []
        for group in np.split(ids, np.nonzero(np.diff(ids) > 64)[0] + 1):
            offset = 0
            while offset < len(group):
                end = int(np.searchsorted(group, group[offset] + 1024))
                selection = group[offset:end]
                a, b = selection[0], selection[-1] + 1
                first, last = ptr[a], ptr[b]
                mat = sparse.csr_matrix((data[first:last], col[first:last], ptr[a:b+1] - first),
                                        shape=(b-a, shape[1]))[selection-a]
                v = mat.data
                if not (np.isfinite(v).all() and (v >= 0).all() and np.equal(v, np.rint(v)).all()):
                    raise ValueError(f"{r['source']}: selected slot is not raw counts")
                blocks.append((mat.astype(np.float32) @ proj).tocsr())
                offset = end
        result = sparse.vstack(blocks, format="csr")
        if not result.nnz:
            raise ValueError(f"All aligned counts zero: {r['sample']}")
        return result


class SetCache:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.root = Path(cfg["cache"])
        self.encoder = None
        with open(cfg["genelist"], "rb") as f:
            self.genes = pickle.load(f)
        self.encoder_hash = file_hash(cfg["checkpoint"], self.root)
        src = Path(__file__).resolve().parent
        self.version = digest(*[file_hash(p, self.root) for p in (
            src / "pan_cache.py", src / "model.py", src.parent / "models/core/base.py",
            src.parent / "modules/attention.py", Path(cfg["genelist"]))], self.encoder_hash,
                              cfg.get("encoder_precision", "fp32"), cfg.get("implementation_sha"))
        self.sources = {}

    def patient(self, rows, train):
        result = []
        rows = sorted(rows, key=lambda r: (r["source"], r["sample"]))
        for r, (plan, epochs) in zip(rows, schedules(rows, self.cfg, train)):
            p = Path(r["path"])
            if (p.stat().st_size, p.stat().st_mtime_ns) != (r["size"], r["mtime"]):
                raise ValueError(f"Source changed; rerun prepare: {p}")
            if p not in self.sources:
                self.sources[p] = file_hash(p, self.root)
            source_hash = self.sources[p]
            ids = np.load(r["indices"])
            if hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() != r["index_hash"]:
                raise ValueError("Specimen index checksum mismatch")
            if r.get("source_sha256", source_hash) != source_hash:
                raise ValueError(f"Prepared source content changed: {p}")
            key = digest(self.version, r.get("store"), r.get("view"), source_hash, r["slot"], r["gene_key"], r["index_hash"],
                         hashlib.sha256(plan.tobytes()).hexdigest(), epochs.tolist())
            shard = self.root / "set_features" / (key + ".npy")
            with lock(shard.with_suffix(".lock")):
                if not shard.exists() or not shard.with_suffix(".npz").exists():
                    if self.encoder is None:
                        from ..model_loading import load_model_from_checkpoint
                        base = load_model_from_checkpoint(self.cfg["checkpoint"], device=self.device)
                        self.encoder = StackCellSetClassifier(base, n_classes=2).to(self.device).eval()
                    if r.get("store"):
                        from .pan_ssl_dataset import expression_store
                        counts = expression_store(r["store"]).take(ids)
                    else:
                        counts = aligned_counts(r, ids, self.genes, self.root, source_hash)
                    vectors = []
                    batch = self.cfg["encode_batch"]
                    with torch.inference_mode():
                        for start in range(0, len(plan), batch):
                            ix = plan[start:start+batch]
                            expr = counts[ix.ravel()].toarray().reshape(*ix.shape, len(self.genes))
                            x = torch.from_numpy(expr).to(self.device)
                            z = self.encoder._encode_cells(x).mean(dim=1)
                            vectors.append(z.float().cpu().numpy())
                    features = np.concatenate(vectors)
                    if not np.isfinite(features).all():
                        raise ValueError("Nonfinite STACK embeddings")
                    atomic(shard.with_suffix(".npz"), lambda f: np.savez_compressed(
                        f, local_indices=plan, epoch=epochs, source_index_hash=r["index_hash"]))
                    atomic(shard, lambda f: np.save(f, features))
                    if self.cfg.get("version")=="20261126":
                        print("Encoded",r["source"],r["sample"],len(features),"sets",flush=True)
            result.append((np.load(shard, mmap_mode="r"), epochs))
        return result
