#!/usr/bin/env python3
"""Write patient-filtered H5AD copies using bounded-memory, lossless HDF5 slicing."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import h5py
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs/deduplication/inhouse_1126"
JOBS = [
    (Path("/fs/home/zhangyaojie/NG/scRNAseq/NG_yyl_verified_1118.h5ad"),
     {"NG_yyl_P02", "NG_yyl_P03", "NG_yyl_P04"}),
    (Path("/fs/home/zhangyaojie/GM/GSE207422_verified_1115.h5ad"), {"GSE207422_P08"}),
    (Path("/fs/home/zhangyaojie/HJJ_NSCLC/HJJ_NSCLC_verified_1118.h5ad"),
     {f"HJJ_NSCLC_P{p}" for p in (2, 5, 7, 8, 10, 11, 109, 117, 133, 153, 156, 157, 159, 170, 171)}),
]
BLOCK_ROWS = 4096
BLOCK_ENTRIES = 4_000_000


def log(message):
    print(datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), message, flush=True)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def fingerprint(path):
    stat = path.stat()
    return dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def output_path(source):
    return source.with_name(source.name.rsplit("_verified_", 1)[0] + "_verified_1126.h5ad")


def strings(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:]
    require(node.attrs.get("encoding-type") == "categorical", f"Unsupported string field {node.name}")
    return np.append(node["categories"].asstr()[:], "NA")[node["codes"][:]]


def plan(source, excluded):
    patients, samples = strings(source["obs/patient_ids"]), strings(source["obs/sample_ids"])
    require(excluded <= set(patients), f"Excluded patients absent in {source.filename}: {excluded - set(patients)}")
    keep = ~np.isin(patients, sorted(excluded))
    require(keep.any(), "No cells would remain")
    removed = []
    for p in sorted(excluded):
        ids = patients == p
        removed.append(dict(patient=p, cells=int(ids.sum()), samples=sorted(set(samples[ids]))))
    return keep, dict(cells_before=len(patients), cells_after=int(keep.sum()),
                     patients_before=len(set(patients)), patients_after=len(set(patients[keep])),
                     specimens_before=len(set(samples)), specimens_after=len(set(samples[keep])), removed=removed)


def update_checksum(checksum, values):
    if values.dtype.kind == "O":
        for value in values.ravel():
            raw = value if isinstance(value, bytes) else str(value).encode()
            checksum.update(len(raw).to_bytes(8, "little"))
            checksum.update(raw)
    else:
        checksum.update(np.ascontiguousarray(values).tobytes())


def dataset_checksum(dataset):
    checksum = hashlib.sha256()
    if dataset.ndim == 0:
        update_checksum(checksum, np.asarray(dataset[()]))
    else:
        step = BLOCK_ROWS if dataset.ndim > 1 else 1_048_576
        for start in range(0, len(dataset), step):
            update_checksum(checksum, dataset[start:start + step])
    return checksum.hexdigest()


def dense_subset(node, parent, name, keep, checks):
    require(node.shape[0] == len(keep), f"Row axis mismatch {node.name}")
    shape = (int(keep.sum()), *node.shape[1:])
    options = {}
    if node.chunks:
        options["chunks"] = tuple(min(a, b) for a, b in zip(node.chunks, shape))
    if node.compression:
        options.update(compression=node.compression, compression_opts=node.compression_opts)
    if node.shuffle:
        options["shuffle"] = True
    if node.fletcher32:
        options["fletcher32"] = True
    dest = parent.create_dataset(name, shape=shape, dtype=node.dtype, **options)
    dest.attrs.update(dict(node.attrs))
    checksum = hashlib.sha256()
    offset = 0
    for start in range(0, len(keep), BLOCK_ROWS):
        mask = keep[start:start + BLOCK_ROWS]
        if not mask.any():
            continue
        block = node[start:start + BLOCK_ROWS][mask]
        dest[offset:offset + len(block)] = block
        update_checksum(checksum, block)
        offset += len(block)
    require(offset == len(dest), f"Row write mismatch {node.name}")
    checks[dest.name] = checksum.hexdigest()


def csr_subset(node, parent, name, keep, checks, square=False):
    require(node.attrs.get("encoding-type") == "csr_matrix", f"Expected CSR {node.name}")
    require(set(node) == {"data", "indices", "indptr"}, f"Unexpected sparse structure {node.name}")
    original_shape = tuple(node.attrs["shape"])
    require(original_shape[0] == len(keep), f"Row axis mismatch {node.name}")
    if square:
        require(original_shape[1] == len(keep), f"Column axis mismatch {node.name}")
    dest = parent.create_group(name)
    dest.attrs.update(dict(node.attrs))
    new_rows = int(keep.sum())
    dest.attrs["shape"] = np.array([new_rows, new_rows if square else original_shape[1]], dtype=np.int64)
    ptr = node["indptr"][:]
    require(len(ptr) == len(keep) + 1 and ptr[0] == 0 and np.all(np.diff(ptr) >= 0), "Invalid source indptr")
    require(ptr[-1] == len(node["data"]) == len(node["indices"]), "Source CSR lengths differ")
    datasets = {}
    hashes = {}
    for key in ("data", "indices"):
        datasets[key] = dest.create_dataset(key, shape=(0,), maxshape=(None,), dtype=node[key].dtype,
                                            chunks=(min(BLOCK_ENTRIES, 1_048_576),))
        datasets[key].attrs.update(dict(node[key].attrs))
        hashes[key] = hashlib.sha256()
    new_ptr = np.zeros(new_rows + 1, dtype=node["indptr"].dtype)
    mapping = np.full(len(keep), -1, dtype=node["indices"].dtype) if square else None
    if square:
        mapping[keep] = np.arange(new_rows, dtype=mapping.dtype)
    start, out_row, nnz = 0, 0, 0
    next_progress = .10
    while start < len(keep):
        cap = int(np.searchsorted(ptr, int(ptr[start]) + BLOCK_ENTRIES, side="right") - 1)
        stop = min(len(keep), start + BLOCK_ROWS, max(start + 1, cap))
        mask = keep[start:stop]
        if mask.any():
            lo, hi = int(ptr[start]), int(ptr[stop])
            block = sparse.csr_matrix((node["data"][lo:hi], node["indices"][lo:hi], ptr[start:stop + 1] - lo),
                                      shape=(stop - start, original_shape[1]))[mask]
            if square:
                mapped = mapping[block.indices]
                valid = mapped >= 0
                cumulative = np.r_[0, np.cumsum(valid, dtype=np.int64)]
                block_ptr = cumulative[block.indptr]
                data, indices = block.data[valid], mapped[valid]
            else:
                data, indices, block_ptr = block.data, block.indices, block.indptr
            n = len(data)
            for key, arr in (("data", data), ("indices", indices)):
                datasets[key].resize((nnz + n,))
                datasets[key][nnz:nnz + n] = arr
                update_checksum(hashes[key], np.asarray(arr, dtype=datasets[key].dtype))
            count = int(mask.sum())
            require(nnz + n <= np.iinfo(new_ptr.dtype).max, "Output pointer dtype overflow")
            new_ptr[out_row + 1:out_row + count + 1] = block_ptr[1:].astype(np.int64) + nnz
            out_row += count
            nnz += n
        start = stop
        if start / len(keep) >= next_progress:
            log(f"{node.name} {start / len(keep):.0%}, retained entries {nnz:,}")
            next_progress += .10
    require(out_row == new_rows and new_ptr[-1] == nnz, f"Output CSR lengths differ {node.name}")
    dest.create_dataset("indptr", data=new_ptr).attrs.update(dict(node["indptr"].attrs))
    for key in ("data", "indices"):
        checks[dest[key].name] = hashes[key].hexdigest()
    checksum = hashlib.sha256()
    update_checksum(checksum, new_ptr)
    checks[dest["indptr"].name] = checksum.hexdigest()


def row_node(node, parent, name, keep, checks):
    if isinstance(node, h5py.Dataset):
        return dense_subset(node, parent, name, keep, checks)
    encoding = node.attrs.get("encoding-type")
    if encoding == "csr_matrix":
        return csr_subset(node, parent, name, keep, checks)
    require(encoding in {"categorical", "dataframe", "nullable-integer", "nullable-boolean", "nullable-string-array"},
            f"Unsupported observation storage {node.name}: {encoding}")
    dest = parent.create_group(name)
    dest.attrs.update(dict(node.attrs))
    for key in node:
        if encoding == "categorical" and key == "categories":
            node.copy(key, dest)
        else:
            row_node(node[key], dest, key, keep, checks)


def validate_metadata(source, output, keep):
    require(dict(source.attrs) == dict(output.attrs), "Root attributes differ")
    require(set(source) == set(output), "Root keys differ")
    for field in source["obs"]:
        left, right = source["obs"][field], output["obs"][field]
        if isinstance(left, h5py.Group) and left.attrs.get("encoding-type") == "categorical":
            require(np.array_equal(left["categories"][:], right["categories"][:]), f"Categories differ {field}")
    require(np.array_equal(strings(output["obs/patient_ids"]), strings(source["obs/patient_ids"])[keep]), "Patients differ")
    require(np.array_equal(strings(output["obs/sample_ids"]), strings(source["obs/sample_ids"])[keep]), "Samples differ")
    # Unfiltered feature annotations and analysis metadata retain their original content.
    for name in ("var", "varm", "varp", "uns", "raw/var", "raw/varm"):
        if name not in source:
            continue
        def compare(path, node):
            dest = output[name][path]
            require(type(node) is type(dest), f"Node type differs {name}/{path}")
            require(set(node.attrs) == set(dest.attrs), f"Attributes differ {name}/{path}")
            for key in node.attrs:
                require(np.array_equal(node.attrs[key], dest.attrs[key]), f"Attribute value differs {name}/{path}/{key}")
            if isinstance(node, h5py.Dataset):
                require(node.shape == dest.shape and node.dtype == dest.dtype, f"Dataset schema differs {node.name}")
                require(dataset_checksum(node) == dataset_checksum(dest), f"Copied content differs {node.name}")
        require(set(source[name]) == set(output[name]), f"Copied keys differ {name}")
        source[name].visititems(compare)


def build_file(source_path, target, excluded):
    require(not target.exists(), f"Target already exists: {target}")
    initial = fingerprint(source_path)
    start_time = time.monotonic()
    staging = target.with_name(target.name + f".partial.{os.getpid()}")
    require(not staging.exists(), f"Staging already exists: {staging}")
    checks = {}
    try:
        with h5py.File(source_path, "r") as source:
            keep, report = plan(source, excluded)
            log(f"Building {target.name}, {report['cells_before']:,} → {report['cells_after']:,} cells")
            with h5py.File(staging, "x") as output:
                output.attrs.update(dict(source.attrs))
                require(set(source) <= {"X", "obs", "var", "layers", "obsm", "varm", "obsp", "varp", "uns", "raw"},
                        "Unexpected root structure")
                for name in source:
                    log(f"Writing {target.name} /{name}")
                    node = source[name]
                    if name in {"X", "obs"}:
                        row_node(node, output, name, keep, checks)
                    elif name in {"layers", "obsm", "obsp"}:
                        dest = output.create_group(name)
                        dest.attrs.update(dict(node.attrs))
                        for key in node:
                            if name == "obsp":
                                csr_subset(node[key], dest, key, keep, checks, square=True)
                            else:
                                row_node(node[key], dest, key, keep, checks)
                    elif name == "raw":
                        dest = output.create_group(name)
                        dest.attrs.update(dict(node.attrs))
                        for key in node:
                            if key == "X":
                                row_node(node[key], dest, key, keep, checks)
                            else:
                                node.copy(key, dest)
                    else:
                        source.copy(name, output)
                output.flush()
            log(f"Verifying every retained data block in {target.name}")
            with h5py.File(staging, "r") as output:
                for name, checksum in checks.items():
                    require(dataset_checksum(output[name]) == checksum, f"Persisted checksum differs {name}")
                validate_metadata(source, output, keep)
            require(fingerprint(source_path) == initial, "Source file changed during operation")
        with staging.open("rb") as stream:
            os.fsync(stream.fileno())
        os.chmod(staging, source_path.stat().st_mode & 0o777)
        # Linking the finished independent inode commits without overwriting an existing target.
        os.link(staging, target)
        staging.unlink()
        fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        report.update(source=str(source_path), target=str(target), source_fingerprint=initial,
                      source_fingerprint_after=fingerprint(source_path), target_size=target.stat().st_size,
                      sha256_by_filtered_dataset=checks, elapsed_seconds=round(time.monotonic() - start_time, 2),
                      completed_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), status="complete")
        return report
    except BaseException:
        if staging.exists():
            staging.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    for source, excluded in JOBS:
        target = output_path(source)
        require(not target.exists(), f"Target already exists: {target}")
        with h5py.File(source, "r") as stream:
            _, report = plan(stream, excluded)
        log(json.dumps(dict(source=str(source), target=str(target), **report)))
    if not args.apply:
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    for source, excluded in JOBS:
        report = build_file(source, output_path(source), excluded)
        path = REPORT / (source.name.rsplit("_verified_", 1)[0] + ".json")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        log(f"Complete {report['target']}, {report['patients_after']} patients, {report['specimens_after']} specimens")


if __name__ == "__main__":
    main()
