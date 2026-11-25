from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np


class SamplingManifestTest(unittest.TestCase):
    def _manifest(self):
        from stack.classifier.sampling_manifest import create_sampling_manifest

        group_values = np.asarray(["P0", "P0", "P0", "P1", "P1", "P1"])
        obs_names = np.asarray([f"cell_{index}" for index in range(6)])
        cell_sets = {
            "P0": (np.asarray([2, 0]), np.asarray([1, 2])),
            "P1": (np.asarray([5, 3]), np.asarray([4, 5])),
        }
        return create_sampling_manifest(
            cell_sets=cell_sets,
            group_values=group_values,
            human_obs_indices=np.arange(6),
            obs_names=obs_names,
            repeat=0,
            outer_fold=1,
            sample_size=2,
            sampling_seed=123,
            dataset_path="/tmp/data.h5ad",
            dataset_fingerprint="fingerprint",
            groupby_col="sample_id",
            git_commit_sha="abc123",
        )

    def test_npz_round_trip_preserves_exact_order_dtype_and_hash(self) -> None:
        from stack.classifier.sampling_manifest import (
            load_sampling_manifest,
            manifest_to_cell_sets,
            save_sampling_manifest,
        )

        manifest = self._manifest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            save_sampling_manifest(manifest, path)
            loaded = load_sampling_manifest(
                path,
                expected_dataset_fingerprint="fingerprint",
                expected_sample_ids=("P0", "P1"),
                expected_sample_size=2,
                group_values=np.asarray(["P0", "P0", "P0", "P1", "P1", "P1"]),
                human_obs_indices=np.arange(6),
                obs_names=np.asarray([f"cell_{index}" for index in range(6)]),
            )

        self.assertEqual(loaded.sampling_plan_hash, manifest.sampling_plan_hash)
        self.assertEqual(loaded.local_cell_indices.dtype, np.dtype("int64"))
        self.assertEqual(loaded.local_cell_indices.tolist(), [[2, 0], [1, 2], [5, 3], [4, 5]])
        restored = manifest_to_cell_sets(loaded)
        self.assertEqual([row.tolist() for row in restored["P0"]], [[2, 0], [1, 2]])
        self.assertEqual([row.tolist() for row in restored["P1"]], [[5, 3], [4, 5]])

    def test_fingerprint_changes_with_obs_sample_or_genelist(self) -> None:
        from stack.classifier.sampling_manifest import compute_dataset_fingerprint

        kwargs = dict(
            dataset_path="/tmp/data.h5ad",
            obs_names=("c0", "c1"),
            sample_ids=("P0", "P1"),
            n_obs=2,
            genelist_fingerprint="genes-a",
            groupby_col="sample_id",
        )
        baseline = compute_dataset_fingerprint(**kwargs)
        self.assertNotEqual(baseline, compute_dataset_fingerprint(**{**kwargs, "obs_names": ("c1", "c0")}))
        self.assertNotEqual(baseline, compute_dataset_fingerprint(**{**kwargs, "sample_ids": ("P1", "P0")}))
        self.assertNotEqual(baseline, compute_dataset_fingerprint(**{**kwargs, "genelist_fingerprint": "genes-b"}))

    def test_reuse_never_calls_generator_and_missing_reuse_fails(self) -> None:
        from stack.classifier.sampling_manifest import resolve_sampling_manifest

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            generated = []

            def generator():
                generated.append(True)
                return self._manifest()

            first = resolve_sampling_manifest(path, policy="generate", generator=generator)
            self.assertEqual(len(generated), 1)
            second = resolve_sampling_manifest(
                path,
                policy="reuse",
                generator=lambda: self.fail("reuse must not call generator"),
                load_kwargs={
                    "expected_dataset_fingerprint": "fingerprint",
                    "expected_sample_ids": ("P0", "P1"),
                    "expected_sample_size": 2,
                    "group_values": np.asarray(["P0", "P0", "P0", "P1", "P1", "P1"]),
                    "human_obs_indices": np.arange(6),
                    "obs_names": np.asarray([f"cell_{index}" for index in range(6)]),
                },
            )
            self.assertEqual(first.sampling_plan_hash, second.sampling_plan_hash)
            third = resolve_sampling_manifest(
                path,
                policy="generate_or_reuse",
                generator=lambda: self.fail("generate_or_reuse must reuse a valid manifest"),
                load_kwargs={
                    "expected_dataset_fingerprint": "fingerprint",
                    "expected_sample_ids": ("P0", "P1"),
                    "expected_sample_size": 2,
                },
            )
            self.assertEqual(first.sampling_plan_hash, third.sampling_plan_hash)
            with self.assertRaises(FileNotFoundError):
                resolve_sampling_manifest(
                    Path(tmp) / "missing.npz",
                    policy="reuse",
                    generator=generator,
                )

    def test_validation_rejects_mismatches_and_generate_does_not_overwrite(self) -> None:
        from stack.classifier.sampling_manifest import (
            load_sampling_manifest,
            resolve_sampling_manifest,
            save_sampling_manifest,
        )

        manifest = self._manifest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            save_sampling_manifest(manifest, path)
            with self.assertRaisesRegex(ValueError, "dataset fingerprint"):
                load_sampling_manifest(path, expected_dataset_fingerprint="wrong")
            with self.assertRaisesRegex(ValueError, "sample_size"):
                load_sampling_manifest(path, expected_sample_size=3)
            with self.assertRaisesRegex(ValueError, "patient IDs"):
                load_sampling_manifest(path, expected_sample_ids=("P0",))
            with self.assertRaises(FileExistsError):
                resolve_sampling_manifest(
                    path,
                    policy="generate",
                    generator=self._manifest,
                )

    def test_validation_rejects_cell_identity_and_patient_ownership_changes(self) -> None:
        from stack.classifier.sampling_manifest import load_sampling_manifest, save_sampling_manifest

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            save_sampling_manifest(self._manifest(), path)
            with self.assertRaisesRegex(ValueError, "cell identity"):
                load_sampling_manifest(
                    path,
                    group_values=np.asarray(["P0", "P0", "P0", "P1", "P1", "P1"]),
                    human_obs_indices=np.arange(6),
                    obs_names=np.asarray(["changed", "cell_1", "cell_2", "cell_3", "cell_4", "cell_5"]),
                )
            with self.assertRaisesRegex(ValueError, "patient ownership"):
                load_sampling_manifest(
                    path,
                    group_values=np.asarray(["P0", "P0", "P0", "P1", "P1", "P0"]),
                    human_obs_indices=np.arange(6),
                    obs_names=np.asarray([f"cell_{index}" for index in range(6)]),
                )

    def test_loading_recomputes_hash_and_validates_fold_and_set_indices(self) -> None:
        from stack.classifier.sampling_manifest import (
            compute_sampling_plan_hash,
            load_sampling_manifest,
            save_sampling_manifest,
        )
        from stack.sample_id_sampling import GroupedSample

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            save_sampling_manifest(self._manifest(), path)
            with self.assertRaisesRegex(ValueError, "repeat"):
                load_sampling_manifest(path, expected_repeat=1)
            with self.assertRaisesRegex(ValueError, "outer_fold"):
                load_sampling_manifest(path, expected_outer_fold=2)

            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            arrays["local_cell_indices"][0, 0] = 1
            arrays["absolute_obs_indices"][0, 0] = 1
            arrays["cell_ids"][0, 0] = "cell_1"
            tampered = Path(tmp) / "tampered.npz"
            np.savez_compressed(tampered, **arrays)
            with self.assertRaisesRegex(ValueError, "sampling_plan_hash"):
                load_sampling_manifest(tampered)

            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            arrays["cell_set_indices"][0] = 9
            bad_sets = Path(tmp) / "bad_sets.npz"
            np.savez_compressed(bad_sets, **arrays)
            with self.assertRaisesRegex(ValueError, "cell_set_indices"):
                load_sampling_manifest(bad_sets)

            corrupt_manifest = self._manifest()
            corrupt_manifest.local_cell_indices[0, 0] = 999
            hash_samples = []
            for sample_id, indices in zip(
                corrupt_manifest.sample_ids.astype(str),
                corrupt_manifest.local_cell_indices,
            ):
                unique, inverse = np.unique(indices, return_inverse=True)
                hash_samples.append(GroupedSample(sample_id, unique, inverse))
            corrupt_manifest.metadata["sampling_plan_hash"] = compute_sampling_plan_hash(
                hash_samples
            )
            corrupt = Path(tmp) / "out_of_bounds.npz"
            save_sampling_manifest(corrupt_manifest, corrupt)
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                load_sampling_manifest(
                    corrupt,
                    group_values=np.asarray(["P0", "P0", "P0", "P1", "P1", "P1"]),
                    human_obs_indices=np.arange(6),
                    obs_names=np.asarray([f"cell_{index}" for index in range(6)]),
                )


if __name__ == "__main__":
    unittest.main()
