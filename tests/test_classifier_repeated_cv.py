from __future__ import annotations

import unittest
from collections import Counter
import json
import copy
import tempfile
from pathlib import Path


def _binary_labels() -> dict[str, str]:
    labels: dict[str, str] = {}
    for index in range(8):
        labels[f"N{index:02d}"] = "Non-Responder"
    for index in range(19):
        labels[f"R{index:02d}"] = "Responder"
    return labels


class RepeatedNestedCVTest(unittest.TestCase):
    def test_repeated_nested_folds_are_patient_disjoint_and_reproducible(self) -> None:
        from stack.classifier.splits import make_repeated_nested_stratified_folds

        labels = _binary_labels()
        kwargs = dict(
            outer_repeats=2,
            outer_folds=3,
            inner_folds=3,
            split_seed=42,
        )
        folds = make_repeated_nested_stratified_folds(labels, **kwargs)

        self.assertEqual(len(folds), 6)
        self.assertEqual(folds, make_repeated_nested_stratified_folds(labels, **kwargs))
        for repeat in range(2):
            repeat_folds = [fold for fold in folds if fold.repeat == repeat]
            self.assertEqual(len(repeat_folds), 3)
            test_counts = Counter(
                sample_id
                for fold in repeat_folds
                for sample_id in fold.test_sample_ids
            )
            self.assertEqual(test_counts, Counter({sample_id: 1 for sample_id in labels}))
            for fold in repeat_folds:
                outer_train = set(fold.train_sample_ids)
                outer_test = set(fold.test_sample_ids)
                self.assertFalse(outer_train & outer_test)
                self.assertEqual(len(fold.inner_folds), 3)
                for inner in fold.inner_folds:
                    inner_train = set(inner.train_sample_ids)
                    inner_val = set(inner.val_sample_ids)
                    self.assertFalse(inner_train & inner_val)
                    self.assertEqual(inner_train | inner_val, outer_train)
                    self.assertFalse((inner_train | inner_val) & outer_test)
                    self.assertEqual(
                        {labels[sample_id] for sample_id in inner.train_sample_ids},
                        {"Non-Responder", "Responder"},
                    )
                    self.assertEqual(
                        {labels[sample_id] for sample_id in inner.val_sample_ids},
                        {"Non-Responder", "Responder"},
                    )

    def test_repeats_use_distinct_outer_partitions(self) -> None:
        from stack.classifier.splits import make_repeated_nested_stratified_folds

        folds = make_repeated_nested_stratified_folds(
            _binary_labels(),
            outer_repeats=2,
            outer_folds=3,
            inner_folds=3,
            split_seed=42,
        )
        first = tuple(fold.test_sample_ids for fold in folds if fold.repeat == 0)
        second = tuple(fold.test_sample_ids for fold in folds if fold.repeat == 1)
        self.assertNotEqual(first, second)

    def test_too_few_patients_for_a_class_is_rejected(self) -> None:
        from stack.classifier.splits import make_repeated_nested_stratified_folds

        with self.assertRaisesRegex(ValueError, "at least"):
            make_repeated_nested_stratified_folds(
                {"N0": "Non-Responder", "N1": "Non-Responder", "R0": "Responder"},
                outer_repeats=1,
                outer_folds=3,
                inner_folds=3,
                split_seed=0,
            )

    def test_saved_splits_can_be_reused_exactly(self) -> None:
        from stack.classifier.splits import (
            folds_to_dict,
            load_repeated_nested_folds,
            make_repeated_nested_stratified_folds,
        )

        labels = _binary_labels()
        folds = make_repeated_nested_stratified_folds(
            labels,
            outer_repeats=2,
            outer_folds=3,
            inner_folds=3,
            split_seed=42,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cv_splits.json"
            path.write_text(json.dumps({"split_seed": 42, "folds": folds_to_dict(folds)}))
            reused = load_repeated_nested_folds(
                path,
                sample_labels=labels,
                outer_repeats=2,
                outer_folds=3,
                inner_folds=3,
            )
        self.assertEqual(reused, folds)

    def test_reused_splits_reject_duplicate_or_missing_inner_oof_patients(self) -> None:
        from stack.classifier.splits import folds_to_dict, load_repeated_nested_folds, make_repeated_nested_stratified_folds

        labels = _binary_labels()
        folds = make_repeated_nested_stratified_folds(
            labels, outer_repeats=1, outer_folds=3, inner_folds=3, split_seed=42
        )
        payload = {"folds": folds_to_dict(folds)}
        payload["folds"][0]["inner_folds"] = list(payload["folds"][0]["inner_folds"])
        duplicated = copy.deepcopy(payload["folds"][0]["inner_folds"][0])
        duplicated["inner_fold"] = 1
        payload["folds"][0]["inner_folds"][1] = duplicated
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                load_repeated_nested_folds(
                    path,
                    sample_labels=labels,
                    outer_repeats=1,
                    outer_folds=3,
                    inner_folds=3,
                )


if __name__ == "__main__":
    unittest.main()
