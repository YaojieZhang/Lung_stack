"""Patient-level repeated nested stratified cross-validation splits."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PatientSplit:
    """A patient-level train/evaluation split."""

    train_sample_ids: tuple[str, ...]
    eval_sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class InnerFold:
    """One inner training and validation fold."""

    inner_fold: int
    train_sample_ids: tuple[str, ...]
    val_sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class OuterFold:
    """One outer test fold and all nested inner folds."""

    repeat: int
    outer_fold: int
    train_sample_ids: tuple[str, ...]
    test_sample_ids: tuple[str, ...]
    inner_folds: tuple[InnerFold, ...]


def _require_both_classes(
    sample_ids: Sequence[str],
    sample_labels: Mapping[str, str],
    *,
    context: str,
) -> None:
    observed = {sample_labels[sample_id] for sample_id in sample_ids}
    expected = set(sample_labels.values())
    if observed != expected:
        raise ValueError(
            f"{context} must contain every class; observed {sorted(observed)}, "
            f"expected {sorted(expected)}"
        )


def make_repeated_nested_stratified_folds(
    sample_labels: Mapping[str, str],
    *,
    outer_repeats: int,
    outer_folds: int,
    inner_folds: int,
    split_seed: int,
) -> tuple[OuterFold, ...]:
    """Create deterministic nested folds using patients as the atomic units."""

    try:
        from sklearn.model_selection import StratifiedKFold
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError(
            "repeated nested CV requires scikit-learn"
        ) from exc

    if outer_repeats < 1:
        raise ValueError("outer_repeats must be at least 1")
    if outer_folds < 2 or inner_folds < 2:
        raise ValueError("outer_folds and inner_folds must be at least 2")
    if not sample_labels:
        raise ValueError("sample_labels must not be empty")

    sample_ids = np.asarray([str(value) for value in sample_labels], dtype=object)
    labels = np.asarray([str(sample_labels[str(value)]) for value in sample_ids], dtype=object)
    class_counts = {label: int(np.sum(labels == label)) for label in np.unique(labels)}
    if len(class_counts) < 2:
        raise ValueError("sample_labels must contain at least two classes")
    too_small = {label: count for label, count in class_counts.items() if count < outer_folds}
    if too_small:
        raise ValueError(
            f"Each class needs at least {outer_folds} patients for outer CV; got {too_small}"
        )

    result: list[OuterFold] = []
    for repeat in range(outer_repeats):
        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=split_seed + repeat,
        )
        for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
            outer_cv.split(sample_ids, labels)
        ):
            outer_train_ids = tuple(str(value) for value in sample_ids[outer_train_idx])
            outer_test_ids = tuple(str(value) for value in sample_ids[outer_test_idx])
            _require_both_classes(
                outer_train_ids, sample_labels, context=f"repeat={repeat} outer_fold={outer_fold} train"
            )
            _require_both_classes(
                outer_test_ids, sample_labels, context=f"repeat={repeat} outer_fold={outer_fold} test"
            )

            inner_ids = np.asarray(outer_train_ids, dtype=object)
            inner_labels = np.asarray(
                [sample_labels[str(sample_id)] for sample_id in inner_ids], dtype=object
            )
            inner_seed = split_seed + repeat * 100_000 + outer_fold * 10_000
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=inner_seed,
            )
            inner_records: list[InnerFold] = []
            try:
                inner_splits = tuple(inner_cv.split(inner_ids, inner_labels))
            except ValueError as exc:
                raise ValueError(
                    f"repeat={repeat} outer_fold={outer_fold} cannot create {inner_folds} "
                    f"stratified inner folds: {exc}"
                ) from exc
            for inner_fold, (train_idx, val_idx) in enumerate(inner_splits):
                train_ids = tuple(str(value) for value in inner_ids[train_idx])
                val_ids = tuple(str(value) for value in inner_ids[val_idx])
                _require_both_classes(
                    train_ids,
                    sample_labels,
                    context=(
                        f"repeat={repeat} outer_fold={outer_fold} "
                        f"inner_fold={inner_fold} train"
                    ),
                )
                _require_both_classes(
                    val_ids,
                    sample_labels,
                    context=(
                        f"repeat={repeat} outer_fold={outer_fold} "
                        f"inner_fold={inner_fold} validation"
                    ),
                )
                inner_records.append(InnerFold(inner_fold, train_ids, val_ids))

            result.append(
                OuterFold(
                    repeat=repeat,
                    outer_fold=outer_fold,
                    train_sample_ids=outer_train_ids,
                    test_sample_ids=outer_test_ids,
                    inner_folds=tuple(inner_records),
                )
            )
    return tuple(result)


def folds_to_dict(folds: Sequence[OuterFold]) -> list[dict[str, object]]:
    """Return nested folds as JSON-serializable dictionaries."""

    return [asdict(fold) for fold in folds]


def load_repeated_nested_folds(
    path: str | Path,
    *,
    sample_labels: Mapping[str, str],
    outer_repeats: int,
    outer_folds: int,
    inner_folds: int,
) -> tuple[OuterFold, ...]:
    """Load and strictly validate reusable patient-level nested CV splits."""

    split_path = Path(path)
    if not split_path.is_file():
        raise FileNotFoundError(f"CV split file does not exist: {split_path}")
    with split_path.open() as handle:
        payload = json.load(handle)
    raw_folds = payload.get("folds")
    if not isinstance(raw_folds, list):
        raise ValueError(f"CV split file {split_path} must contain a 'folds' list")
    parsed: list[OuterFold] = []
    for raw in raw_folds:
        raw_inner = raw.get("inner_folds", [])
        parsed.append(
            OuterFold(
                repeat=int(raw["repeat"]),
                outer_fold=int(raw["outer_fold"]),
                train_sample_ids=tuple(str(value) for value in raw["train_sample_ids"]),
                test_sample_ids=tuple(str(value) for value in raw["test_sample_ids"]),
                inner_folds=tuple(
                    InnerFold(
                        inner_fold=int(inner["inner_fold"]),
                        train_sample_ids=tuple(str(value) for value in inner["train_sample_ids"]),
                        val_sample_ids=tuple(str(value) for value in inner["val_sample_ids"]),
                    )
                    for inner in raw_inner
                ),
            )
        )

    expected_ids = set(sample_labels)
    if len(parsed) != outer_repeats * outer_folds:
        raise ValueError(
            f"CV split file has {len(parsed)} outer folds; expected "
            f"{outer_repeats * outer_folds}"
        )
    for repeat in range(outer_repeats):
        repeat_records = [fold for fold in parsed if fold.repeat == repeat]
        if {fold.outer_fold for fold in repeat_records} != set(range(outer_folds)):
            raise ValueError(f"repeat={repeat} does not contain outer folds 0..{outer_folds - 1}")
        test_ids = [sample_id for fold in repeat_records for sample_id in fold.test_sample_ids]
        if len(test_ids) != len(expected_ids) or set(test_ids) != expected_ids:
            raise ValueError(
                f"repeat={repeat} outer test folds do not cover every patient exactly once"
            )
        for fold in repeat_records:
            train = set(fold.train_sample_ids)
            test = set(fold.test_sample_ids)
            context = f"repeat={repeat} outer_fold={fold.outer_fold}"
            if len(train) != len(fold.train_sample_ids) or len(test) != len(
                fold.test_sample_ids
            ):
                raise ValueError(f"{context} contains duplicate patient IDs")
            if train & test or train | test != expected_ids:
                raise ValueError(f"{context} outer train/test patients are not a partition")
            _require_both_classes(fold.train_sample_ids, sample_labels, context=f"{context} train")
            _require_both_classes(fold.test_sample_ids, sample_labels, context=f"{context} test")
            if len(fold.inner_folds) != inner_folds:
                raise ValueError(
                    f"{context} has {len(fold.inner_folds)} inner folds; expected {inner_folds}"
                )
            if {inner.inner_fold for inner in fold.inner_folds} != set(range(inner_folds)):
                raise ValueError(f"{context} inner fold indices are incomplete")
            validation_ids: list[str] = []
            for inner in fold.inner_folds:
                inner_train = set(inner.train_sample_ids)
                inner_val = set(inner.val_sample_ids)
                inner_context = f"{context} inner_fold={inner.inner_fold}"
                if len(inner_train) != len(inner.train_sample_ids) or len(inner_val) != len(
                    inner.val_sample_ids
                ):
                    raise ValueError(f"{inner_context} contains duplicate patient IDs")
                if inner_train & inner_val or inner_train | inner_val != train:
                    raise ValueError(f"{inner_context} train/validation patients are not a partition")
                _require_both_classes(
                    inner.train_sample_ids, sample_labels, context=f"{inner_context} train"
                )
                _require_both_classes(
                    inner.val_sample_ids, sample_labels, context=f"{inner_context} validation"
                )
                validation_ids.extend(inner.val_sample_ids)
            validation_counts = {
                sample_id: validation_ids.count(sample_id) for sample_id in train
            }
            if any(count != 1 for count in validation_counts.values()) or len(
                validation_ids
            ) != len(train):
                raise ValueError(
                    f"{context} inner validation folds must cover every outer-train "
                    f"patient exactly once; counts={validation_counts}"
                )
    return tuple(sorted(parsed, key=lambda fold: (fold.repeat, fold.outer_fold)))
