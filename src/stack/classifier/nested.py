"""Leakage-resistant helpers for nested patient-level classifier training."""
from __future__ import annotations

import math
import statistics
from typing import Callable, Mapping, Sequence

import numpy as np


def compute_class_weights(
    sample_labels: Mapping[str, str],
    train_sample_ids: Sequence[str],
    labels: Sequence[str],
    *,
    mode: str,
) -> tuple[tuple[float, ...], dict[str, int]]:
    """Compute class weights from the supplied training patients only."""

    if mode not in {"none", "balanced"}:
        raise ValueError("class weighting mode must be 'none' or 'balanced'")
    counts = {
        label: sum(1 for sample_id in train_sample_ids if sample_labels[sample_id] == label)
        for label in labels
    }
    missing = [label for label, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Training patients are missing classes: {missing}")
    if mode == "none":
        return tuple(1.0 for _ in labels), counts
    n_patients = len(train_sample_ids)
    n_classes = len(labels)
    return (
        tuple(n_patients / (n_classes * counts[label]) for label in labels),
        counts,
    )


def _descending_metric(value: object) -> float:
    number = float(value)
    return -number if math.isfinite(number) else math.inf


def _ascending_metric(value: object) -> float:
    number = float(value)
    return number if math.isfinite(number) else math.inf


def trial_rank_key(record: Mapping[str, object]) -> tuple[float, float, float, int, int]:
    """Return the deterministic lexicographic key required for inner selection."""

    metrics = record["metrics"]
    assert isinstance(metrics, Mapping)
    return (
        _descending_metric(metrics["balanced_accuracy"]),
        _descending_metric(metrics["macro_f1"]),
        _ascending_metric(metrics["patient_nll"]),
        int(record["trainable_parameter_count"]),
        int(record["trial_id"]),
    )


def select_trial(records: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    """Select one trial without consulting outer-test predictions or metrics."""

    if not records:
        raise ValueError("At least one inner-CV trial record is required")
    return min(records, key=trial_rank_key)


def select_final_epoch(best_epochs: Sequence[int]) -> int:
    """Use the rounded median inner best epoch, bounded below by one."""

    if not best_epochs:
        raise ValueError("At least one inner best epoch is required")
    return max(1, round(statistics.median(int(epoch) for epoch in best_epochs)))


def ensemble_patient_predictions(
    rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
) -> list[dict[str, object]]:
    """Average repeated model-seed probabilities for each patient."""

    label_order = tuple(labels)
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["sample_id"]), []).append(row)
    output: list[dict[str, object]] = []
    for sample_id, patient_rows in grouped.items():
        first = patient_rows[0]
        probabilities = np.asarray(
            [
                [float(row[f"prob_{label}"]) for label in label_order]
                for row in patient_rows
            ]
        ).mean(axis=0)
        pred_index = int(probabilities.argmax())
        output.append(
            {
                "sample_id": sample_id,
                "original_response": str(first["original_response"]),
                "target_label": str(first["target_label"]),
                "target_index": int(first["target_index"]),
                "pred_label": label_order[pred_index],
                "model_seed_count": len(patient_rows),
                **{
                    f"prob_{label}": float(probabilities[index])
                    for index, label in enumerate(label_order)
                },
            }
        )
    return output


def run_outer_fold_protocol(
    *,
    configs: Sequence[Mapping[str, object]],
    run_inner: Callable[[Mapping[str, object]], Mapping[str, object]],
    refit: Callable[[Mapping[str, object], int], object],
    build_outer_loader: Callable[[], object],
    evaluate_outer: Callable[[object, object], object],
) -> dict[str, object]:
    """Enforce selection/refit before constructing the outer-test loader."""

    inner_records = [run_inner(config) for config in configs]
    selected = select_trial(inner_records)
    epochs = selected.get("best_epochs")
    if not isinstance(epochs, Sequence):
        raise ValueError("Selected inner-CV record is missing best_epochs")
    final_epoch = select_final_epoch(epochs)
    fitted = refit(selected, final_epoch)
    outer_loader = build_outer_loader()
    outer_result = evaluate_outer(fitted, outer_loader)
    return {
        "inner_trials": inner_records,
        "selected_trial": selected,
        "final_epoch": final_epoch,
        "outer_result": outer_result,
    }
