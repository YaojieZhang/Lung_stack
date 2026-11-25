from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

try:
    import anndata as ad
except ModuleNotFoundError:  # pragma: no cover
    ad = None


class DynamicSamplingTest(unittest.TestCase):
    def setUp(self) -> None:
        if ad is None:
            self.skipTest("anndata is not installed")
        self.tempdir = tempfile.TemporaryDirectory()
        self.genelist = Path(self.tempdir.name) / "genes.pkl"
        with self.genelist.open("wb") as handle:
            pickle.dump(["G1", "G2"], handle)
        sample_ids = ["P0"] * 10 + ["P1"] * 3
        responses = ["NMPR"] * 10 + ["MPR"] * 3
        self.adata = ad.AnnData(
            X=np.arange(26, dtype=np.float32).reshape(13, 2),
            obs=pd.DataFrame(
                {"sample_id": sample_ids, "response": responses},
                index=[f"cell_{idx}" for idx in range(13)],
            ),
            var=pd.DataFrame(index=["G1", "G2"]),
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _dataset(self, **kwargs):
        from stack.classifier.dataset import CellSetClassificationDataset
        from stack.classifier.labels import get_label_mapping

        defaults = dict(
            adata_or_path=self.adata,
            genelist_path=str(self.genelist),
            split="train",
            sample_ids=("P0", "P1"),
            sample_size=4,
            filter_organism=False,
            label_mapping=get_label_mapping("nonresponder_vs_responder"),
            sampling_mode="epoch_random",
            cell_sets_per_patient=3,
            sampling_seed=123,
            split_identifier="repeat=0/outer=0/inner=0/train",
        )
        defaults.update(kwargs)
        return CellSetClassificationDataset(**defaults)

    def test_epoch_random_is_balanced_reproducible_and_changes_by_epoch(self) -> None:
        first = self._dataset()
        second = self._dataset()
        epoch0 = [first.get_cell_set_indices(i).tolist() for i in range(len(first))]
        epoch0_hash = first.sampling_plan_hash

        self.assertEqual(len(first), 6)
        self.assertEqual(epoch0, [second.get_cell_set_indices(i).tolist() for i in range(len(second))])
        self.assertEqual([sample.group_value for sample in first.samples].count("P0"), 3)
        self.assertEqual([sample.group_value for sample in first.samples].count("P1"), 3)
        for sample in first.samples[:3]:
            self.assertEqual(len(set(first._expanded_indices(sample).tolist())), 4)

        first.set_epoch(1)
        epoch1 = [first.get_cell_set_indices(i).tolist() for i in range(len(first))]
        self.assertEqual(len(first), 6)
        self.assertNotEqual(epoch0, epoch1)
        second.set_epoch(0)
        self.assertEqual(epoch0_hash, second.sampling_plan_hash)
        diagnostics = second.get_sampling_diagnostics()
        self.assertEqual(diagnostics["n_patients"], 2)
        self.assertEqual(diagnostics["cell_sets_per_patient"], 3)
        self.assertEqual(diagnostics["total_cell_sets"], 6)
        self.assertEqual(diagnostics["sampling_plan_hash"], second.sampling_plan_hash)

    def test_small_patient_uses_replacement_and_metadata_preserves_labels(self) -> None:
        dataset = self._dataset()
        p1_index = next(i for i, sample in enumerate(dataset.samples) if sample.group_value == "P1")
        indices = dataset.get_cell_set_indices(p1_index)
        _, target, metadata = dataset[p1_index]

        self.assertLess(len(set(indices.tolist())), len(indices))
        self.assertEqual(int(target), 1)
        self.assertEqual(metadata["original_response"], "MPR")
        self.assertEqual(metadata["target_label"], "Responder")
        self.assertEqual(metadata["target_index"], 1)
        self.assertEqual(metadata["sampling_mode"], "epoch_random")

    def test_fixed_random_does_not_change_and_uses_cells_beyond_prefix(self) -> None:
        dataset = self._dataset(
            split="val",
            sample_ids=("P0",),
            sampling_mode="fixed_random",
            cell_sets_per_patient=None,
        )
        before = [dataset.get_cell_set_indices(i).tolist() for i in range(len(dataset))]
        before_hash = dataset.sampling_plan_hash
        dataset.set_epoch(9)
        after = [dataset.get_cell_set_indices(i).tolist() for i in range(len(dataset))]

        self.assertEqual(before, after)
        self.assertEqual(before_hash, dataset.sampling_plan_hash)
        self.assertTrue(any(index >= 4 for cell_set in before for index in cell_set))

    def test_loader_worker_count_does_not_change_samples(self) -> None:
        dataset = self._dataset()
        observed = []
        for workers in (0, 2):
            loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=workers)
            observed.append(
                [tuple(batch[2]["sampling_plan_hash"]) for batch in loader]
            )
        self.assertEqual(observed[0], observed[1])

    def test_precomputed_manifest_preserves_patient_set_and_cell_order(self) -> None:
        dataset = self._dataset(
            split="test",
            sample_ids=("P1", "P0"),
            sampling_mode="precomputed_manifest",
            cell_sets_per_patient=None,
            precomputed_cell_sets={
                "P1": (np.asarray([12, 10, 11, 12]),),
                "P0": (
                    np.asarray([3, 1, 2, 0]),
                    np.asarray([9, 8, 7, 6]),
                ),
            },
        )
        self.assertEqual([sample.group_value for sample in dataset.samples], ["P1", "P0", "P0"])
        self.assertEqual(dataset.get_cell_set_indices(0).tolist(), [12, 10, 11, 12])
        self.assertEqual(dataset.get_cell_set_indices(1).tolist(), [3, 1, 2, 0])
        self.assertEqual(dataset.get_cell_set_indices(2).tolist(), [9, 8, 7, 6])

    def test_epoch_random_rejects_eval_and_ambiguous_max_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "only valid for split='train'"):
            self._dataset(split="val")
        with self.assertRaisesRegex(ValueError, "max_samples"):
            self._dataset(max_samples=2)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            self._dataset(cell_sets_per_patient=0)


if __name__ == "__main__":
    unittest.main()
