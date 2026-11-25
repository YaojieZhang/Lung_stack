"""Cell-set response classifier utilities for Stack embeddings."""

from .dataset import (
    CellSetClassificationDataset,
    ClassifierFold,
    make_stratified_holdout_folds,
    read_sample_label_map,
)
from .model import HEAD_TYPES, AttentionPoolingHead, StackCellSetClassifier
from .labels import (
    NONRESPONDER_VS_RESPONDER_MAPPING,
    THREE_CLASS_MAPPING,
    LabelMapping,
    get_label_mapping,
    transform_sample_labels,
)
from .metrics import (
    aggregate_cellset_predictions,
    compute_patient_brier_score,
    compute_patient_metrics,
    compute_patient_nll,
)
from .splits import (
    InnerFold,
    OuterFold,
    PatientSplit,
    load_repeated_nested_folds,
    make_repeated_nested_stratified_folds,
)

__all__ = [
    "AttentionPoolingHead",
    "InnerFold",
    "CellSetClassificationDataset",
    "ClassifierFold",
    "HEAD_TYPES",
    "LabelMapping",
    "NONRESPONDER_VS_RESPONDER_MAPPING",
    "OuterFold",
    "PatientSplit",
    "StackCellSetClassifier",
    "THREE_CLASS_MAPPING",
    "aggregate_cellset_predictions",
    "compute_patient_brier_score",
    "compute_patient_metrics",
    "compute_patient_nll",
    "get_label_mapping",
    "load_repeated_nested_folds",
    "make_stratified_holdout_folds",
    "make_repeated_nested_stratified_folds",
    "read_sample_label_map",
    "transform_sample_labels",
]
