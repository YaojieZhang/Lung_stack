"""End-to-end repeated nested-CV runner for Stack response classification."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import CellSetClassificationDataset, read_sample_label_map
from .labels import LabelMapping, get_label_mapping, transform_sample_labels
from .metrics import aggregate_cellset_predictions, compute_patient_metrics
from .model import StackCellSetClassifier
from .nested import (
    compute_class_weights,
    ensemble_patient_predictions,
    select_final_epoch,
    select_trial,
)
from .sampling_manifest import (
    SamplingManifest,
    compute_dataset_fingerprint,
    create_sampling_manifest,
    manifest_to_cell_sets,
    resolve_sampling_manifest,
    stable_string_seed,
    validate_sampling_manifest,
)
from .splits import (
    OuterFold,
    load_repeated_nested_folds,
    make_repeated_nested_stratified_folds,
)

log = logging.getLogger("stack.classifier.nested")


def _write_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, allow_nan=True)


def _write_rows(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    preferred = [
        "repeat",
        "outer_fold",
        "sample_id",
        "original_response",
        "target_label",
        "target_index",
        "pred_label",
        "selected_trial_id",
        "selected_head",
        "selected_lr",
        "selected_weight_decay",
        "model_seed_count",
        "repeat_count",
        "n_cell_sets",
        "outer_test_sampling_plan_hash",
        "outer_test_manifest_path",
    ]
    all_fields = {key for row in rows for key in row}
    fieldnames = [field for field in preferred if field in all_fields]
    fieldnames.extend(sorted(all_fields - set(fieldnames)))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _git_commit_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_identity(
    path: str,
    *,
    groupby_col: str,
    filter_organism: bool,
    genelist_path: str,
) -> dict[str, object]:
    try:
        import anndata as ad
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("nested classifier training requires anndata") from exc

    adata = ad.read_h5ad(path, backed="r")
    try:
        if groupby_col not in adata.obs:
            raise KeyError(f"Column '{groupby_col}' not found in adata.obs")
        obs_names = adata.obs_names.astype(str).to_numpy()
        all_groups = adata.obs[groupby_col].astype(str).to_numpy()
        if filter_organism and "organism" in adata.obs:
            human_mask = adata.obs["organism"].astype(str).to_numpy() == "Homo sapiens"
        else:
            human_mask = np.ones(adata.n_obs, dtype=bool)
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
    fingerprint = compute_dataset_fingerprint(
        dataset_path=path,
        obs_names=obs_names,
        sample_ids=all_groups,
        n_obs=len(obs_names),
        genelist_fingerprint=_file_sha256(genelist_path),
        groupby_col=groupby_col,
    )
    return {
        "obs_names": obs_names,
        "all_group_values": all_groups,
        "human_mask": human_mask,
        "human_obs_indices": np.flatnonzero(human_mask),
        "filtered_group_values": all_groups[human_mask],
        "fingerprint": fingerprint,
    }


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_loader(
    args,
    *,
    sample_ids: Sequence[str],
    split: str,
    mapping: LabelMapping,
    sample_size: int,
    sampling_mode: str,
    cell_sets_per_patient: Optional[int],
    sampling_seed: int,
    loader_seed: int,
    split_identifier: str,
    shuffle: bool,
    precomputed_cell_sets: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
    manifest_path: Optional[str] = None,
) -> DataLoader:
    dataset = CellSetClassificationDataset(
        args.adata,
        args.genelist,
        split=split,
        sample_ids=sample_ids,
        label_col=args.label_col,
        groupby_col=args.groupby_col,
        label_mapping=mapping,
        sample_size=sample_size,
        max_samples=None,
        gene_name_col=args.gene_name_col,
        filter_organism=not args.no_filter_organism,
        random_state=sampling_seed,
        sampling_mode=sampling_mode,
        cell_sets_per_patient=cell_sets_per_patient,
        sampling_seed=sampling_seed,
        split_identifier=split_identifier,
        precomputed_cell_sets=precomputed_cell_sets,
        manifest_path=manifest_path,
    )
    generator = torch.Generator()
    generator.manual_seed(loader_seed)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        generator=generator,
    )


@torch.no_grad()
def _evaluate_nested(
    model: StackCellSetClassifier,
    loader: DataLoader,
    *,
    criterion: torch.nn.Module,
    device: torch.device,
    labels: Sequence[str],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    model.eval()
    loss_sum = 0.0
    total = 0
    cellset_rows: list[dict[str, object]] = []
    for features, target, metadata in loader:
        features = features.to(device)
        target = target.to(device)
        logits = model(features)["logits"]
        probabilities = logits.softmax(dim=1)
        loss = criterion(logits, target)
        batch_size = target.numel()
        loss_sum += float(loss.item()) * batch_size
        total += batch_size
        for index in range(batch_size):
            target_index = int(target[index].item())
            sample_id = str(metadata["sample_id"][index])
            original_response = str(metadata["original_response"][index])
            target_label = str(metadata["target_label"][index])
            row: dict[str, object] = {
                "sample_id": sample_id,
                "original_response": original_response,
                "target_label": target_label,
                "target_index": target_index,
            }
            for label_index, label in enumerate(labels):
                row[f"prob_{label}"] = float(probabilities[index, label_index].item())
            cellset_rows.append(row)
    patient_rows = aggregate_cellset_predictions(cellset_rows, labels)
    patient_metrics = compute_patient_metrics(patient_rows, labels)
    return (
        {
            "cellset": {"loss": loss_sum / max(total, 1), "n_cell_sets": total},
            "patient": patient_metrics,
        },
        cellset_rows,
        patient_rows,
    )


def _criterion(
    target_labels: Mapping[str, str],
    train_ids: Sequence[str],
    labels: Sequence[str],
    args,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, object]]:
    weights, counts = compute_class_weights(
        target_labels,
        train_ids,
        labels,
        mode=args.class_weighting,
    )
    tensor = None
    if args.class_weighting == "balanced":
        tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return torch.nn.CrossEntropyLoss(weight=tensor), {
        "mode": args.class_weighting,
        "weights": dict(zip(labels, weights)),
        "train_patient_counts": counts,
    }


def _make_model(stack_model, config, labels, device, model_seed: int):
    _seed_everything(model_seed)
    model = StackCellSetClassifier(
        stack_model,
        n_classes=len(labels),
        head_type=config.head_type,
        middle_dim=config.middle_dim,
        dropout=config.dropout,
        freeze_stack=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return model, optimizer, trainable


def _log_sampling(writer, diagnostics: Mapping[str, object], epoch: int) -> None:
    if writer is None:
        return
    coverage = list(diagnostics["coverage_ratio_per_patient"].values())
    reuse = list(diagnostics["across_set_reuse_rate"].values())
    writer.add_scalar("sampling/mean_patient_coverage", float(np.mean(coverage)), epoch)
    writer.add_scalar("sampling/mean_across_set_reuse", float(np.mean(reuse)), epoch)
    writer.add_scalar(
        "sampling/within_set_duplicate_rate",
        float(diagnostics["within_set_duplicate_rate"]),
        epoch,
    )


def _train_inner_seed(
    *,
    stack_model,
    config,
    outer: OuterFold,
    inner,
    model_seed: int,
    args,
    mapping: LabelMapping,
    target_labels: Mapping[str, str],
    device: torch.device,
    output_dir: Path,
) -> dict[str, object]:
    from .train import create_summary_writer, train_one_epoch

    sampling_seed = (
        args.sampling_seed
        + outer.repeat * 100_000
        + outer.outer_fold * 10_000
        + inner.inner_fold * 1_000
    )
    loader_seed = sampling_seed + stable_string_seed("batch-order")
    context = (
        f"repeat={outer.repeat}/outer_fold={outer.outer_fold}/"
        f"inner_fold={inner.inner_fold}"
    )
    train_loader = _build_loader(
        args,
        sample_ids=inner.train_sample_ids,
        split="train",
        mapping=mapping,
        sample_size=config.sample_size,
        sampling_mode=args.train_sampling_mode,
        cell_sets_per_patient=args.train_cell_sets_per_patient,
        sampling_seed=sampling_seed,
        loader_seed=loader_seed,
        split_identifier=f"{context}/train",
        shuffle=True,
    )
    val_loader = _build_loader(
        args,
        sample_ids=inner.val_sample_ids,
        split="val",
        mapping=mapping,
        sample_size=config.sample_size,
        sampling_mode=args.eval_sampling_mode,
        cell_sets_per_patient=None,
        sampling_seed=sampling_seed,
        loader_seed=loader_seed + 1,
        split_identifier=f"{context}/validation",
        shuffle=False,
    )
    model, optimizer, trainable_count = _make_model(
        stack_model, config, mapping.output_labels, device, model_seed
    )
    criterion, weighting = _criterion(
        target_labels, inner.train_sample_ids, mapping.output_labels, args, device
    )
    run_dir = (
        output_dir
        / "inner_cv"
        / f"trial_{config.trial_id:03d}"
        / f"seed_{model_seed}"
        / f"inner_fold_{inner.inner_fold}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = create_summary_writer(run_dir / "tensorboard", enabled=not args.no_tensorboard)
    best_nll = math.inf
    best_epoch = 0
    best_state = copy.deepcopy(model.classifier.state_dict())
    without_improvement = 0
    history: list[dict[str, object]] = []
    sampling_history: list[dict[str, object]] = []
    for epoch in range(1, args.epochs + 1):
        train_loader.dataset.set_epoch(epoch - 1)
        diagnostics = train_loader.dataset.get_sampling_diagnostics()
        sampling_history.append(diagnostics)
        _log_sampling(writer, diagnostics, epoch)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )
        val_metrics, _, _ = _evaluate_nested(
            model,
            val_loader,
            criterion=criterion,
            device=device,
            labels=mapping.output_labels,
        )
        patient_nll = float(val_metrics["patient"]["patient_nll"])
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if writer is not None:
            writer.add_scalar("train/loss", train_metrics["loss"], epoch)
            writer.add_scalar("val/patient_nll", patient_nll, epoch)
        if patient_nll < best_nll - args.min_delta:
            best_nll = patient_nll
            best_epoch = epoch
            best_state = copy.deepcopy(model.classifier.state_dict())
            without_improvement = 0
        else:
            without_improvement += 1
        if without_improvement >= args.patience:
            break
    model.classifier.load_state_dict(best_state)
    metrics, cellset_rows, patient_rows = _evaluate_nested(
        model,
        val_loader,
        criterion=criterion,
        device=device,
        labels=mapping.output_labels,
    )
    if writer is not None:
        writer.close()
    checkpoint = {
        "classifier_state_dict": model.classifier.state_dict(),
        "label_mapping": mapping.to_dict(),
        "config": asdict(config),
        "repeat": outer.repeat,
        "outer_fold": outer.outer_fold,
        "inner_fold": inner.inner_fold,
        "model_seed": model_seed,
        "best_epoch": best_epoch,
        "class_weighting": weighting,
        "stack_checkpoint": args.checkpoint,
    }
    torch.save(checkpoint, run_dir / "stack_cellset_classifier_head.pt")
    _write_rows(cellset_rows, run_dir / "inner_val_cellset_predictions.csv")
    _write_rows(patient_rows, run_dir / "inner_val_patient_predictions.csv")
    _write_json(history, run_dir / "history.json")
    _write_json(sampling_history, run_dir / "sampling_history.json")
    _write_json({"metrics": metrics, "class_weighting": weighting}, run_dir / "metrics.json")
    return {
        "model_seed": model_seed,
        "inner_fold": inner.inner_fold,
        "best_epoch": best_epoch,
        "patient_rows": patient_rows,
        "metrics": metrics,
        "trainable_parameter_count": trainable_count,
        "train_sampling_plan_hashes": [row["sampling_plan_hash"] for row in sampling_history],
        "validation_sampling_plan_hash": val_loader.dataset.sampling_plan_hash,
        "class_weighting": weighting,
    }


def _search_outer_fold(
    *,
    stack_model,
    configs,
    outer: OuterFold,
    model_seeds: Sequence[int],
    args,
    mapping: LabelMapping,
    target_labels: Mapping[str, str],
    device: torch.device,
    fold_dir: Path,
) -> tuple[Mapping[str, object], list[dict[str, object]]]:
    trial_records: list[dict[str, object]] = []
    for config in configs:
        seed_fold_results: list[dict[str, object]] = []
        for model_seed in model_seeds:
            for inner in outer.inner_folds:
                try:
                    result = _train_inner_seed(
                        stack_model=stack_model,
                        config=config,
                        outer=outer,
                        inner=inner,
                        model_seed=model_seed,
                        args=args,
                        mapping=mapping,
                        target_labels=target_labels,
                        device=device,
                        output_dir=fold_dir,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"repeat={outer.repeat} outer_fold={outer.outer_fold} "
                        f"trial={config.trial_id} model_seed={model_seed} "
                        f"inner_fold={inner.inner_fold} failed: {exc}"
                    ) from exc
                seed_fold_results.append(result)
        all_rows = [row for result in seed_fold_results for row in result["patient_rows"]]
        oof_rows = ensemble_patient_predictions(all_rows, mapping.output_labels)
        metrics = compute_patient_metrics(oof_rows, mapping.output_labels)
        best_epoch_records = [
            {
                "model_seed": int(result["model_seed"]),
                "inner_fold": int(result["inner_fold"]),
                "best_epoch": int(result["best_epoch"]),
            }
            for result in seed_fold_results
        ]
        best_epochs = [record["best_epoch"] for record in best_epoch_records]
        trial_dir = fold_dir / "inner_cv" / f"trial_{config.trial_id:03d}"
        _write_rows(oof_rows, trial_dir / "inner_oof_predictions.csv")
        _write_json(metrics, trial_dir / "inner_cv_metrics.json")
        _write_json(best_epoch_records, trial_dir / "inner_best_epochs.json")
        _write_json(
            {
                "runs": [
                    {
                        "model_seed": result["model_seed"],
                        "inner_fold": result["inner_fold"],
                        "train": result["train_sampling_plan_hashes"],
                        "validation": result["validation_sampling_plan_hash"],
                    }
                    for result in seed_fold_results
                ],
            },
            trial_dir / "sampling_plan_hashes.json",
        )
        trial_records.append(
            {
                "trial_id": config.trial_id,
                "config": asdict(config),
                "metrics": metrics,
                "trainable_parameter_count": int(seed_fold_results[0]["trainable_parameter_count"]),
                "best_epochs": best_epochs,
                "best_epoch_records": best_epoch_records,
                "class_weighting": [result["class_weighting"] for result in seed_fold_results],
            }
        )
    selected = select_trial(trial_records)
    _write_json(selected, fold_dir / "selected_config.json")
    return selected, trial_records


def _refit_seed(
    *,
    stack_model,
    config,
    outer: OuterFold,
    final_epoch: int,
    model_seed: int,
    args,
    mapping: LabelMapping,
    target_labels: Mapping[str, str],
    device: torch.device,
    fold_dir: Path,
) -> tuple[StackCellSetClassifier, torch.nn.Module, dict[str, object]]:
    from .train import train_one_epoch

    sampling_seed = args.sampling_seed + outer.repeat * 100_000 + outer.outer_fold * 10_000
    loader_seed = sampling_seed + stable_string_seed("batch-order")
    train_loader = _build_loader(
        args,
        sample_ids=outer.train_sample_ids,
        split="train",
        mapping=mapping,
        sample_size=config.sample_size,
        sampling_mode=args.train_sampling_mode,
        cell_sets_per_patient=args.train_cell_sets_per_patient,
        sampling_seed=sampling_seed,
        loader_seed=loader_seed,
        split_identifier=(f"repeat={outer.repeat}/outer_fold={outer.outer_fold}/outer_refit"),
        shuffle=True,
    )
    model, optimizer, _ = _make_model(
        stack_model, config, mapping.output_labels, device, model_seed
    )
    criterion, weighting = _criterion(
        target_labels, outer.train_sample_ids, mapping.output_labels, args, device
    )
    history: list[dict[str, object]] = []
    sampling_history: list[dict[str, object]] = []
    for epoch in range(1, final_epoch + 1):
        train_loader.dataset.set_epoch(epoch - 1)
        sampling_history.append(train_loader.dataset.get_sampling_diagnostics())
        history.append(
            {
                "epoch": epoch,
                "train": train_one_epoch(
                    model,
                    train_loader,
                    optimizer=optimizer,
                    criterion=criterion,
                    device=device,
                ),
            }
        )
    seed_dir = fold_dir / "final_models" / f"seed_{model_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "classifier_state_dict": model.classifier.state_dict(),
            "label_mapping": mapping.to_dict(),
            "config": asdict(config),
            "repeat": outer.repeat,
            "outer_fold": outer.outer_fold,
            "model_seed": model_seed,
            "final_epoch": final_epoch,
            "class_weighting": weighting,
            "stack_checkpoint": args.checkpoint,
        },
        seed_dir / "stack_cellset_classifier_head.pt",
    )
    _write_json(history, seed_dir / "history.json")
    _write_json(sampling_history, seed_dir / "sampling_history.json")
    return model, criterion, weighting


def _manifest_for_outer_fold(
    *,
    outer: OuterFold,
    config,
    args,
    mapping: LabelMapping,
    identity: Mapping[str, object],
    fold_dir: Path,
    git_sha: str,
) -> tuple[SamplingManifest, Path]:
    base_dir = Path(args.outer_test_sampling_manifest_dir or (Path(args.output_dir) / "outer_test_sampling_manifests"))
    path = base_dir / f"repeat_{outer.repeat}_outer_fold_{outer.outer_fold}.npz"
    sampling_seed = args.sampling_seed + outer.repeat * 100_000 + outer.outer_fold * 10_000

    def generate() -> SamplingManifest:
        loader = _build_loader(
            args,
            sample_ids=outer.test_sample_ids,
            split="test",
            mapping=mapping,
            sample_size=config.sample_size,
            sampling_mode="fixed_random",
            cell_sets_per_patient=None,
            sampling_seed=sampling_seed,
            loader_seed=sampling_seed + stable_string_seed("outer-test-order"),
            split_identifier=f"repeat={outer.repeat}/outer_fold={outer.outer_fold}/outer_test",
            shuffle=False,
        )
        dataset = loader.dataset
        cell_sets: dict[str, list[np.ndarray]] = {}
        for index, sample in enumerate(dataset.samples):
            cell_sets.setdefault(sample.group_value, []).append(dataset.get_cell_set_indices(index))
        return create_sampling_manifest(
            cell_sets=cell_sets,
            group_values=dataset.group_values,
            human_obs_indices=np.flatnonzero(dataset.human_mask),
            obs_names=identity["obs_names"],
            repeat=outer.repeat,
            outer_fold=outer.outer_fold,
            sample_size=config.sample_size,
            sampling_seed=sampling_seed,
            dataset_path=args.adata,
            dataset_fingerprint=str(identity["fingerprint"]),
            groupby_col=args.groupby_col,
            git_commit_sha=git_sha,
        )

    def validate(manifest: SamplingManifest) -> None:
        validate_sampling_manifest(
            manifest,
            expected_sample_ids=outer.test_sample_ids,
            sample_size=config.sample_size,
            dataset_fingerprint=str(identity["fingerprint"]),
            obs_names=identity["obs_names"],
            obs_sample_ids=identity["all_group_values"],
            expected_repeat=outer.repeat,
            expected_outer_fold=outer.outer_fold,
        )

    manifest = resolve_sampling_manifest(
        path,
        policy=args.outer_test_sampling_policy,
        overwrite=args.overwrite_outer_test_sampling_manifest,
        generate=generate,
        validate=validate,
        load_kwargs={
            "expected_dataset_fingerprint": str(identity["fingerprint"]),
            "expected_sample_ids": outer.test_sample_ids,
            "expected_sample_size": config.sample_size,
            "expected_repeat": outer.repeat,
            "expected_outer_fold": outer.outer_fold,
            "group_values": identity["filtered_group_values"],
            "human_obs_indices": identity["human_obs_indices"],
            "obs_names": identity["obs_names"],
        },
    )
    return manifest, path


def _update_manifest_index(
    *,
    path: Path,
    manifest_path: Path,
    manifest: SamplingManifest,
    outer: OuterFold,
) -> None:
    if path.is_file():
        with path.open() as handle:
            index = json.load(handle)
    else:
        index = {
            "schema_version": 1,
            "dataset_fingerprint": manifest.metadata["dataset_fingerprint"],
            "cv_strategy": "repeated_nested_stratified_3fold",
            "folds": {},
        }
    if str(index.get("dataset_fingerprint")) != str(
        manifest.metadata["dataset_fingerprint"]
    ):
        raise ValueError(
            f"Manifest index {path} belongs to a different dataset fingerprint"
        )
    key = f"repeat_{outer.repeat}/outer_fold_{outer.outer_fold}"
    index["folds"][key] = {
        "path": manifest_path.name,
        "sample_size": manifest.metadata["sample_size"],
        "sampling_plan_hash": manifest.sampling_plan_hash,
        "test_sample_ids": list(outer.test_sample_ids),
    }
    sample_sizes = {
        int(record["sample_size"]) for record in index["folds"].values()
    }
    index["sample_size"] = next(iter(sample_sizes)) if len(sample_sizes) == 1 else None
    _write_json(index, path)


def _run_outer_fold(
    *,
    stack_model,
    configs,
    outer: OuterFold,
    model_seeds: Sequence[int],
    args,
    mapping: LabelMapping,
    target_labels: Mapping[str, str],
    identity: Mapping[str, object],
    device: torch.device,
    git_sha: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from .train import TrialConfig

    fold_dir = Path(args.output_dir) / f"repeat_{outer.repeat}" / f"outer_fold_{outer.outer_fold}"
    selected, trials = _search_outer_fold(
        stack_model=stack_model,
        configs=configs,
        outer=outer,
        model_seeds=model_seeds,
        args=args,
        mapping=mapping,
        target_labels=target_labels,
        device=device,
        fold_dir=fold_dir,
    )
    config = TrialConfig(**selected["config"])
    final_epoch = select_final_epoch(selected["best_epochs"])
    fitted = [
        _refit_seed(
            stack_model=stack_model,
            config=config,
            outer=outer,
            final_epoch=final_epoch,
            model_seed=model_seed,
            args=args,
            mapping=mapping,
            target_labels=target_labels,
            device=device,
            fold_dir=fold_dir,
        )
        for model_seed in model_seeds
    ]

    # This is deliberately after both selection and every final refit.
    manifest, manifest_path = _manifest_for_outer_fold(
        outer=outer,
        config=config,
        args=args,
        mapping=mapping,
        identity=identity,
        fold_dir=fold_dir,
        git_sha=git_sha,
    )
    manifest_dir = manifest_path.parent
    _update_manifest_index(
        path=manifest_dir / "manifest_index.json",
        manifest_path=manifest_path,
        manifest=manifest,
        outer=outer,
    )
    outer_loader = _build_loader(
        args,
        sample_ids=outer.test_sample_ids,
        split="test",
        mapping=mapping,
        sample_size=config.sample_size,
        sampling_mode="precomputed_manifest",
        cell_sets_per_patient=None,
        sampling_seed=int(manifest.metadata["sampling_seed"]),
        loader_seed=int(manifest.metadata["sampling_seed"]) + stable_string_seed("outer-test-order"),
        split_identifier=f"repeat={outer.repeat}/outer_fold={outer.outer_fold}/outer_test",
        shuffle=False,
        precomputed_cell_sets=manifest_to_cell_sets(manifest),
        manifest_path=str(manifest_path),
    )
    seed_rows: list[dict[str, object]] = []
    seed_metrics: dict[str, object] = {}
    for model_seed, (model, criterion, _weighting) in zip(model_seeds, fitted):
        metrics, cellset_rows, patient_rows = _evaluate_nested(
            model,
            outer_loader,
            criterion=criterion,
            device=device,
            labels=mapping.output_labels,
        )
        seed_dir = fold_dir / "final_models" / f"seed_{model_seed}"
        _write_rows(cellset_rows, seed_dir / "outer_test_cellset_predictions.csv")
        _write_rows(patient_rows, seed_dir / "outer_test_patient_predictions.csv")
        _write_json(metrics, seed_dir / "outer_test_metrics.json")
        seed_metrics[str(model_seed)] = metrics
        seed_rows.extend(patient_rows)
    ensemble = ensemble_patient_predictions(seed_rows, mapping.output_labels)
    cell_set_counts = Counter(manifest.sample_ids.astype(str).tolist())
    for row in ensemble:
        row.update(
            {
                "repeat": outer.repeat,
                "outer_fold": outer.outer_fold,
                "selected_trial_id": config.trial_id,
                "selected_head": config.head_type,
                "selected_lr": config.lr,
                "selected_weight_decay": config.weight_decay,
                "n_cell_sets": cell_set_counts[str(row["sample_id"])],
                "outer_test_sampling_plan_hash": manifest.sampling_plan_hash,
                "outer_test_manifest_path": str(manifest_path),
            }
        )
    metrics = compute_patient_metrics(ensemble, mapping.output_labels)
    _write_rows(ensemble, fold_dir / "outer_test_predictions.csv")
    _write_json(
        {"ensemble": metrics, "per_seed": seed_metrics},
        fold_dir / "outer_test_metrics.json",
    )
    selected_with_epoch = {**selected, "final_epoch": final_epoch}
    _write_json(selected_with_epoch, fold_dir / "selected_config.json")
    return ensemble, {"selected": selected_with_epoch, "trials": trials, "metrics": metrics}


def _split_artifact(
    folds: Sequence[OuterFold],
    original_labels: Mapping[str, str],
    target_labels: Mapping[str, str],
    split_seed: int,
) -> dict[str, object]:
    records = []
    for fold in folds:
        record = asdict(fold)
        record["split_seed"] = split_seed + fold.repeat
        inner_seed = split_seed + fold.repeat * 100_000 + fold.outer_fold * 10_000
        for name, ids in (("outer_train", fold.train_sample_ids), ("outer_test", fold.test_sample_ids)):
            record[f"{name}_target_label_counts"] = dict(Counter(target_labels[i] for i in ids))
            record[f"{name}_original_label_counts"] = dict(Counter(original_labels[i] for i in ids))
        for inner_record, inner in zip(record["inner_folds"], fold.inner_folds):
            inner_record["split_seed"] = inner_seed
            inner_record["train_target_label_counts"] = dict(Counter(target_labels[i] for i in inner.train_sample_ids))
            inner_record["val_target_label_counts"] = dict(Counter(target_labels[i] for i in inner.val_sample_ids))
            inner_record["train_original_label_counts"] = dict(Counter(original_labels[i] for i in inner.train_sample_ids))
            inner_record["val_original_label_counts"] = dict(Counter(original_labels[i] for i in inner.val_sample_ids))
        records.append(record)
    return {"split_seed": split_seed, "folds": records}


def _mean_std_repeat_metrics(repeat_metrics: Sequence[Mapping[str, object]]) -> dict[str, object]:
    names = (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auroc",
        "auprc",
        "patient_nll",
        "brier_score",
        "specificity",
        "sensitivity",
    )
    summary: dict[str, object] = {}
    for name in names:
        values = np.asarray([float(metrics.get(name, math.nan)) for metrics in repeat_metrics])
        finite = values[np.isfinite(values)]
        summary[name] = {
            "mean": float(np.mean(finite)) if len(finite) else math.nan,
            "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0 if len(finite) else math.nan,
        }
    return summary


def run_repeated_nested_training(args) -> None:
    """Execute the complete opt-in repeated nested CV workflow."""

    from ..model_loading import load_model_from_checkpoint
    from .train import (
        iter_trial_configs,
        parse_csv_values,
        parse_float_values,
        parse_optional_int_values,
        parse_sample_sizes,
        resolve_device,
    )

    if args.max_samples is not None or parse_csv_values(args.max_samples_list):
        raise ValueError("Nested CV does not accept max_samples; use --train-cell-sets-per-patient")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = get_label_mapping(args.label_mode)
    original_labels = read_sample_label_map(
        args.adata, label_col=args.label_col, groupby_col=args.groupby_col
    )
    target_labels = transform_sample_labels(original_labels, mapping)
    original_counts = dict(Counter(original_labels.values()))
    target_counts = dict(Counter(target_labels.values()))
    log.info("Original label counts: %s", original_counts)
    log.info("Target label counts: %s", target_counts)
    if args.cv_splits_path:
        folds = load_repeated_nested_folds(
            args.cv_splits_path,
            sample_labels=target_labels,
            outer_repeats=args.outer_repeats,
            outer_folds=args.outer_folds,
            inner_folds=args.inner_folds,
        )
    else:
        folds = make_repeated_nested_stratified_folds(
            target_labels,
            outer_repeats=args.outer_repeats,
            outer_folds=args.outer_folds,
            inner_folds=args.inner_folds,
            split_seed=args.split_seed,
        )
    _write_json(
        _split_artifact(folds, original_labels, target_labels, args.split_seed),
        output_dir / "cv_splits.json",
    )
    _write_json(mapping.to_dict(), output_dir / "label_mapping.json")
    device = resolve_device(args.device)
    stack_model = load_model_from_checkpoint(args.checkpoint, device=device)
    default_sample_size = args.sample_size or int(stack_model.n_cells)
    configs = iter_trial_configs(
        head_types=parse_csv_values(args.head_types) or (args.head_type,),
        lrs=parse_float_values(args.lrs, (args.lr,)),
        weight_decays=parse_float_values(args.weight_decays, (args.weight_decay,)),
        sample_sizes=parse_sample_sizes(args.sample_sizes, default_sample_size),
        max_samples_values=(None,),
        middle_dims=parse_optional_int_values(args.middle_dims, (None,)),
        dropouts=parse_float_values(args.dropouts, (0.2,)),
    )
    model_seeds = tuple(int(value) for value in parse_csv_values(args.model_seeds))
    if not model_seeds:
        raise ValueError("--model-seeds must contain at least one integer")
    identity = _dataset_identity(
        args.adata,
        groupby_col=args.groupby_col,
        filter_organism=not args.no_filter_organism,
        genelist_path=args.genelist,
    )
    git_sha = _git_commit_sha()
    run_config = {
        "cli": vars(args),
        "git_commit_sha": git_sha,
        "label_mapping": mapping.to_dict(),
        "original_label_counts": original_counts,
        "target_label_counts": target_counts,
        "cv_strategy": args.cv_strategy,
        "cv_splits_source": args.cv_splits_path or "generated",
        "split_seed": args.split_seed,
        "sampling_seed": args.sampling_seed,
        "model_seeds": model_seeds,
        "hyperparameter_grid": [asdict(config) for config in configs],
        "primary_selection_metric": "pooled_inner_oof_balanced_accuracy",
        "dataset_fingerprint": identity["fingerprint"],
        "outer_test_sampling_manifest_dir": str(
            Path(
                args.outer_test_sampling_manifest_dir
                or (output_dir / "outer_test_sampling_manifests")
            )
        ),
        "software_versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "scikit_learn": _package_version("scikit-learn"),
            "anndata": _package_version("anndata"),
        },
    }
    _write_json(run_config, output_dir / "run_config.json")

    repeat_rows: dict[int, list[dict[str, object]]] = {
        repeat: [] for repeat in range(args.outer_repeats)
    }
    fold_records: list[dict[str, object]] = []
    for outer in folds:
        rows, record = _run_outer_fold(
            stack_model=stack_model,
            configs=configs,
            outer=outer,
            model_seeds=model_seeds,
            args=args,
            mapping=mapping,
            target_labels=target_labels,
            identity=identity,
            device=device,
            git_sha=git_sha,
        )
        repeat_rows[outer.repeat].extend(rows)
        fold_records.append({"repeat": outer.repeat, "outer_fold": outer.outer_fold, **record})

    repeat_metrics: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    expected_ids = set(target_labels)
    for repeat, rows in repeat_rows.items():
        observed = [str(row["sample_id"]) for row in rows]
        if set(observed) != expected_ids or len(observed) != len(expected_ids):
            raise RuntimeError(
                f"repeat={repeat} outer OOF patients do not exactly cover the cohort"
            )
        metrics = compute_patient_metrics(rows, mapping.output_labels)
        repeat_metrics.append(metrics)
        _write_rows(rows, output_dir / f"repeat_{repeat}_oof_predictions.csv")
        _write_json(metrics, output_dir / f"repeat_{repeat}_metrics.json")
        all_rows.extend(rows)
    _write_rows(all_rows, output_dir / "all_repeat_predictions.csv")
    consensus = ensemble_patient_predictions(all_rows, mapping.output_labels)
    for row in consensus:
        row["repeat_count"] = row.pop("model_seed_count")
    consensus_metrics = compute_patient_metrics(consensus, mapping.output_labels)
    _write_rows(consensus, output_dir / "patient_consensus_predictions.csv")
    _write_json(consensus_metrics, output_dir / "consensus_metrics.json")
    _write_json(
        consensus_metrics["confusion_matrix"],
        output_dir / "consensus_confusion_matrix.json",
    )
    _write_json(
        {
            "repeat_metrics": repeat_metrics,
            "mean_std_across_repeats": _mean_std_repeat_metrics(repeat_metrics),
            "consensus_metrics": consensus_metrics,
            "outer_folds": fold_records,
            "note": "Repeated predictions are correlated measurements of the same patients, not independent patients.",
        },
        output_dir / "repeated_cv_summary.json",
    )
