"""Five independently runnable patient-level LOCO experiments with shared frozen features."""
import argparse
import csv
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .model import build_classifier_head
from .pan_cache import SetCache, lock, schedules
from .pan_registry import atomic, digest, prepare, read_config, registry_version, save_json


def fit(cfg, patients, data, labels, head, lr, device, curve=None):
    y = np.asarray([labels[p] for p in patients])
    counts = np.bincount(y, minlength=2)
    if min(counts) == 0:
        raise ValueError("Training cohort has only one class")
    torch.manual_seed(cfg["model_seed"])
    dim = data[patients[0]][0][0].shape[1]
    model = build_classifier_head(head, dim, 2, dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    weights = torch.tensor(len(y)/(2*counts), dtype=torch.float32, device=device)
    rng = np.random.default_rng(cfg["model_seed"])
    for epoch in range(cfg["epochs"]):
        pieces, targets = [], []
        for p in patients:
            chunk = np.concatenate([z[e == epoch] for z, e in data[p]])
            if len(chunk) != cfg["sets_per_patient"]:
                raise ValueError(f"Unexpected set count for {p}")
            pieces.append(chunk)
            targets.extend([labels[p]] * len(chunk))
        x, target = np.concatenate(pieces), np.asarray(targets)
        indices = rng.permutation(len(x))
        total_loss, total_weight = 0., 0.
        for start in range(0, len(x), cfg["head_batch"]):
            ix = indices[start:start+cfg["head_batch"]]
            logits = model(torch.from_numpy(x[ix]).to(device))
            loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(target[ix]).to(device), weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if curve is not None:
                denom = weights[torch.from_numpy(target[ix]).to(device)].sum().item()
                total_loss += loss.item()*denom
                total_weight += denom
        if curve is not None:
            curve.append(dict(epoch=epoch+1, loss=total_loss/total_weight))
    return model.eval()


@torch.inference_mode()
def predict(model, patients, data, labels, families, device):
    rows = []
    for p in patients:
        specimen_prob = []
        for vectors, epochs in data[p]:
            x = torch.from_numpy(vectors[epochs == -1]).to(device)
            specimen_prob.append(model(x).softmax(1)[:, 1].mean().item())
        rows.append(dict(patient=p, family=families[p], y=labels[p], p_R=float(np.mean(specimen_prob))))
    return rows


def score(rows):
    y = np.asarray([r["y"] for r in rows], int)
    p = np.asarray([r["p_R"] for r in rows], float)
    calls = p > 0.5
    recalls = [float((calls[y == k] == k).mean()) if np.any(y == k) else None for k in [0, 1]]
    both = all(v is not None for v in recalls)
    return dict(n=len(y), nr=int(sum(y == 0)), r=int(sum(y == 1)),
                confusion_NR_R=[[int(np.sum((y == a) & (calls == b))) for b in [0, 1]] for a in [0, 1]],
                specificity=recalls[0], sensitivity=recalls[1],
                balanced_accuracy=float(np.mean(recalls)) if both else None,
                auroc=float(roc_auc_score(y, p)) if both else None,
                AP_R=float(average_precision_score(y, p)) if both else None,
                AP_NR=float(average_precision_score(1-y, 1-p)) if both else None,
                hits=int((calls==y).sum()), p_R_quantiles=np.quantile(p,[0,.25,.5,.75,1]).tolist(),
                brier=float(np.mean((p-y)**2)), nll=float(-np.log(np.clip(np.where(y, p, 1-p), 1e-12, 1)).mean()))


def selection(results, primary):
    rank = []
    for trial, folds in results.items():
        dual = [v for v in folds.values() if v.get("balanced_accuracy") is not None]
        if len(dual) < 2:
            return primary
        head, lr = trial
        rank.append((round(-np.mean([v["balanced_accuracy"] for v in dual]), 6),
                     np.mean([v["nll"] for v in dual]), lr, head != "layernorm_linear", trial))
    return min(rank)[-1]


def run(cfg, reg, cache, output, device, *, cache_for_fold=None, expected_splits=None):
    groups = defaultdict(list)
    families, labels, roles = {}, {}, {}
    for r in reg:
        p = r["patient"]
        if p in roles and (families[p], roles[p], labels[p]) != (r["family"], r["role"], r["y"]):
            raise ValueError("Patient crossed family, role or label")
        groups[p].append(r)
        families[p], labels[p], roles[p] = r["family"], r["y"], r["role"]
    dev = sorted(p for p in groups if roles[p] == "dev")
    family_ids = sorted({families[p] for p in dev})
    if len(family_ids) < 2:
        raise ValueError("LOCO needs at least two development cohorts")
    legacy_data = None
    if cache_for_fold is None:
        legacy_data = {p:cache.patient(groups[p], True) for p in dev}

    def fold_data(name, train, test):
        if legacy_data is not None:
            return cache, legacy_data
        print(cfg["task"],cfg.get("branch","frozen_base"),name,
              f"train {len(train)} / test {len(test)} patients",flush=True)
        current = cache_for_fold(name) if cache_for_fold else cache
        d = {p: current.patient(groups[p], True) for p in train}
        d.update({p: current.patient(groups[p], False) for p in test})
        return current, d
    trials = list(itertools.product(cfg["heads"], cfg["lrs"]))
    primary = ("layernorm_linear", 5e-5)
    results, predictions = {t: {} for t in trials}, []
    splits, prior_baseline = {}, {}
    for family in family_ids:
        test = [p for p in dev if families[p] == family]
        train = [p for p in dev if families[p] != family]
        splits[family] = dict(train=train, test=test)
        if expected_splits and any(splits[family][k]!=expected_splits[family][k] for k in ("train","test")):
            raise ValueError("Prepared and runtime patient split differ")
        current, data = fold_data(family,train,test)
        if len({labels[p] for p in train}) < 2:
            for t in trials:
                results[t][family] = dict(reason="single_class_training")
            continue
        prior = float(np.mean([labels[p] for p in train]))
        prior_baseline[family] = score([dict(y=labels[p], p_R=prior) for p in test])
        for head, lr in trials:
            curve = [] if cache_for_fold else None
            model = fit(cfg, train, data, labels, head, lr, device, curve)
            if curve is not None:
                save_json(output/"folds"/family/f"{head}_{lr:g}_curve.json",curve)
            rows = predict(model, test, data, labels, families, device)
            results[(head, lr)][family] = score(rows)
            for r in rows:
                row = dict(**r,head=head,lr=lr)
                if cache_for_fold:
                    specimens = sorted(groups[r['patient']],key=lambda s:(s['source'],s['sample']))
                    row.update(task=cfg['task'],branch=cfg['branch'],encoder_sha256=current.encoder_hash,
                               view=",".join(sorted({s['view'] for s in specimens})),
                               eval_plan=digest([(s['source'],s['sample'],s['index_hash'],
                                   hashlib.sha256(plan.astype('<i8',copy=False).tobytes()).hexdigest())
                                   for s,(plan,_) in zip(specimens,schedules(specimens,cfg,False))]))
                predictions.append(row)
            path = output / "folds" / family / f"{head}_{lr:g}.pt"
            atomic(path, lambda f: torch.save(model.cpu().state_dict(), f))
        if cache_for_fold:
            save_json(output/"folds"/family/"encoder.json",dict(checkpoint=current.cfg["checkpoint"],
                      sha256=current.encoder_hash,ssl_manifest_sha=expected_splits[family]["ssl_manifest_sha"]))
        del current, data
        print(cfg["task"], "completed held-out cohort", family, flush=True)
    save_json(output / "splits.json", splits)
    save_json(output / "cohort_metrics.json", [
        dict(head=h, lr=lr, primary=(h, lr) == primary, cohorts=folds) for (h, lr), folds in results.items()])
    with (output / "oof_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]) if predictions else ["patient","family","y","p_R","head","lr"])
        writer.writeheader()
        writer.writerows(predictions)
    save_json(output / "prior_baseline.json", prior_baseline)
    best = selection(results, primary)
    ranking = []
    for (h, lr), folds in results.items():
        dual = [m for m in folds.values() if m.get("balanced_accuracy") is not None]
        ranking.append(dict(head=h, lr=lr, selected=(h, lr) == best, n_dual=len(dual),
                            mean_BA=float(np.mean([m["balanced_accuracy"] for m in dual])) if dual else None,
                            mean_NLL=float(np.mean([m["nll"] for m in dual])) if dual else None))
    save_json(output / "selection_table.json", ranking)
    if expected_splits and dev!=expected_splits["final"]["train"]:
        raise ValueError("Final development patients changed")
    current,data = fold_data("final",dev,[])
    curve = [] if cache_for_fold else None
    final = fit(cfg, dev, data, labels, *best, device, curve)
    if curve is not None:
        save_json(output/"final_curve.json",curve)
    atomic(output / "final_head.pt", lambda f: torch.save(final.state_dict(), f))
    save_json(output / "locked.json", dict(head=best[0], lr=best[1], threshold=0.5,
              label_order=["NR","R"], encoder_sha256=current.encoder_hash, encoder_checkpoint=current.cfg["checkpoint"], development_patients=dev))
    challenges = defaultdict(list)
    for p in sorted(set(groups)-set(dev)):
        data[p] = current.patient(groups[p], False)
        challenges[families[p]].extend(predict(final, [p], data, labels, families, device))
    save_json(output / "challenges.json", {k: dict(metrics=score(rows), patients=rows)
                                            for k, rows in challenges.items()})
    if cache_for_fold and "GSE185204" in challenges:
        reduced = []
        for patient in sorted(groups):
            if families[patient]!="GSE185204" or roles[patient]!="challenge":
                continue
            specimens = [r for r in groups[patient] if r["sample"]!="GSE185204_MSK1344_R1"]
            if specimens:
                reduced.extend(predict(final,[patient],{patient:current.patient(specimens,False)},
                                       labels,families,device))
        save_json(output/"challenge_region_sensitivity.json",dict(patients=reduced,metrics=score(reduced)))
    if cache_for_fold:
        for head,lr in trials:
            observed = [r["patient"] for r in predictions if (r["head"],r["lr"])==(head,lr)]
            if sorted(observed)!=dev:
                raise ValueError("OOF rows do not cover each patient exactly once")
        if len(list((output/"folds").glob("*/*.pt")))!=len(family_ids)*len(trials):
            raise ValueError("Missing fold head checkpoints")
        final.load_state_dict(torch.load(output/"final_head.pt",map_location=device,weights_only=True),strict=True)
    save_json(output / "completed.json", {"task":cfg["task"], "folds":len(family_ids)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--exclude-source", action="append", default=[])
    args = parser.parse_args()
    cfg = read_config(args.config)
    folder = Path(cfg["cache"]) / "registries" / cfg["task"]
    if args.command == "prepare":
        return prepare(cfg, folder)
    reg = json.loads((folder / "registry.json").read_text())
    if digest(cfg) != reg["config_hash"] or reg.get("registry_version") != registry_version():
        raise ValueError("Configuration changed; rerun prepare")
    excluded = set(args.exclude_source)
    if excluded-set(cfg["sources"]):
        raise ValueError("Unknown development source in --exclude-source")
    rows = [r for r in reg["records"] if r["source"] not in excluded]
    for r in rows:
        stat = Path(r["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (r["size"], r["mtime"]):
            raise ValueError(f"Source changed; rerun prepare: {r['path']}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process")
    cache = SetCache(cfg, device)
    code_hash = hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("pan_registry.py").read_bytes()).hexdigest()
    run_id = digest(cfg, rows, cache.version, code_hash)[:16]
    output = Path(cfg["output"]) / cfg["task"] / run_id
    with lock(output / "run.lock"):
        if (output / "completed.json").exists():
            print("Already completed", output)
            return
        save_json(output / "run_config.json", dict(config=cfg, excluded=sorted(excluded), run_id=run_id,
                  device=str(device), torch_version=str(torch.__version__), records=rows))
        run(cfg, rows, cache, output, device)


if __name__ == "__main__":
    main()
