"""Patient-level aggregation and classification metrics."""
from __future__ import annotations

import math
import warnings
from typing import Iterable, Mapping, Sequence

import numpy as np


def aggregate_cellset_predictions(
    cellset_rows: Iterable[Mapping[str, object]],
    labels: Sequence[str],
) -> list[dict[str, object]]:
    """Average cell-set probabilities within each patient."""

    grouped: dict[str, dict[str, object]] = {}
    label_order = tuple(labels)
    for row in cellset_rows:
        sample_id = str(row["sample_id"])
        target_label = str(row.get("target_label", row.get("true_label")))
        original_response = str(row.get("original_response", target_label))
        target_index = int(row.get("target_index", label_order.index(target_label)))
        entry = grouped.setdefault(
            sample_id,
            {
                "original_response": original_response,
                "target_label": target_label,
                "target_index": target_index,
                "probabilities": [],
            },
        )
        if entry["target_label"] != target_label:
            raise ValueError(f"Conflicting target labels for sample_id {sample_id}")
        entry["probabilities"].append(
            np.asarray([float(row[f"prob_{label}"]) for label in label_order])
        )

    patient_rows: list[dict[str, object]] = []
    for sample_id, entry in grouped.items():
        probabilities = np.stack(entry.pop("probabilities"), axis=0)
        mean_probabilities = probabilities.mean(axis=0)
        pred_index = int(mean_probabilities.argmax())
        patient_row = {
            "sample_id": sample_id,
            **entry,
            "pred_label": label_order[pred_index],
            "n_cell_sets": int(probabilities.shape[0]),
        }
        patient_row.update(
            {
                f"prob_{label}": float(mean_probabilities[index])
                for index, label in enumerate(label_order)
            }
        )
        patient_rows.append(patient_row)
    return patient_rows


def compute_patient_nll(
    patient_rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
    eps: float = 1e-8,
) -> float:
    """Compute mean patient negative log likelihood."""

    if not patient_rows:
        return math.nan
    values = []
    for row in patient_rows:
        label = str(row.get("target_label", row.get("true_label")))
        if label not in labels:
            raise ValueError(f"Unknown target label {label!r}")
        values.append(-math.log(max(float(row[f"prob_{label}"]), eps)))
    return float(np.mean(values))


def compute_patient_brier_score(
    patient_rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
) -> float:
    """Compute binary Brier score for the Responder positive class."""

    if not patient_rows:
        return math.nan
    if tuple(labels) != ("Non-Responder", "Responder"):
        targets = np.asarray(
            [[float(str(row.get("target_label", row.get("true_label"))) == label) for label in labels]
             for row in patient_rows]
        )
        probabilities = np.asarray(
            [[float(row[f"prob_{label}"]) for label in labels] for row in patient_rows]
        )
        return float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))
    targets = np.asarray(
        [float(str(row.get("target_label", row.get("true_label"))) == "Responder") for row in patient_rows]
    )
    probabilities = np.asarray([float(row["prob_Responder"]) for row in patient_rows])
    return float(np.mean((probabilities - targets) ** 2))


def compute_patient_metrics(
    rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
) -> dict[str, object]:
    """Compute patient-level metrics, using Responder as binary positive class."""

    from sklearn.metrics import average_precision_score, roc_auc_score

    label_order = tuple(labels)
    label_to_index = {label: index for index, label in enumerate(label_order)}
    confusion = [[0 for _ in label_order] for _ in label_order]
    true_labels: list[str] = []
    for row in rows:
        true_label = str(row.get("target_label", row.get("true_label")))
        pred_label = str(row["pred_label"])
        confusion[label_to_index[true_label]][label_to_index[pred_label]] += 1
        true_labels.append(true_label)

    total = len(rows)
    recalls: dict[str, float] = {}
    f1s: dict[str, float] = {}
    for index, label in enumerate(label_order):
        tp = confusion[index][index]
        fn = sum(confusion[index]) - tp
        fp = sum(row[index] for row in confusion) - tp
        recalls[label] = tp / (tp + fn) if tp + fn else math.nan
        f1s[label] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else math.nan

    result: dict[str, object] = {
        "accuracy": sum(confusion[i][i] for i in range(len(label_order))) / total if total else math.nan,
        "balanced_accuracy": float(np.nanmean(list(recalls.values()))) if total else math.nan,
        "macro_f1": float(np.nanmean(list(f1s.values()))) if total else math.nan,
        "patient_nll": compute_patient_nll(rows, label_order),
        "brier_score": compute_patient_brier_score(rows, label_order),
        "per_class_recall": recalls,
        "per_class_f1": f1s,
        "confusion_matrix": confusion,
        "n_patients": total,
    }
    if label_order == ("Non-Responder", "Responder"):
        result["specificity"] = recalls["Non-Responder"]
        result["sensitivity"] = recalls["Responder"]
        binary_targets = np.asarray([int(label == "Responder") for label in true_labels])
        positive_probs = np.asarray([float(row["prob_Responder"]) for row in rows])
        if len(np.unique(binary_targets)) < 2:
            warnings.warn(
                "AUROC and AUPRC are undefined because this fold contains one class",
                RuntimeWarning,
                stacklevel=2,
            )
            result["auroc"] = math.nan
            result["auprc"] = math.nan
        else:
            result["auroc"] = float(roc_auc_score(binary_targets, positive_probs))
            result["auprc"] = float(average_precision_score(binary_targets, positive_probs))
    return result
