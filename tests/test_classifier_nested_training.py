from __future__ import annotations

import math
import json
import os
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

try:
    import anndata as ad
    import torch
except ModuleNotFoundError:  # pragma: no cover
    ad = None
    torch = None


class NestedTrainingHelpersTest(unittest.TestCase):
    def test_trial_ranking_uses_required_lexicographic_order(self) -> None:
        from stack.classifier.nested import select_trial

        records = [
            {"trial_id": 3, "metrics": {"balanced_accuracy": 0.7, "macro_f1": 0.6, "patient_nll": 0.4}, "trainable_parameter_count": 10},
            {"trial_id": 2, "metrics": {"balanced_accuracy": 0.7, "macro_f1": 0.6, "patient_nll": 0.3}, "trainable_parameter_count": 20},
            {"trial_id": 1, "metrics": {"balanced_accuracy": 0.7, "macro_f1": 0.6, "patient_nll": 0.3}, "trainable_parameter_count": 5},
            {"trial_id": 0, "metrics": {"balanced_accuracy": 0.6, "macro_f1": 1.0, "patient_nll": 0.1}, "trainable_parameter_count": 1},
        ]
        self.assertEqual(select_trial(records)["trial_id"], 1)

    def test_final_epoch_is_rounded_median_with_minimum_one(self) -> None:
        from stack.classifier.nested import select_final_epoch

        self.assertEqual(select_final_epoch([1, 3, 8]), 3)
        self.assertEqual(select_final_epoch([0, 0]), 1)

    def test_balanced_class_weights_use_only_requested_train_patients(self) -> None:
        from stack.classifier.nested import compute_class_weights

        labels = {"N0": "Non-Responder", "R0": "Responder", "R1": "Responder", "TEST": "Responder"}
        weights, counts = compute_class_weights(
            labels,
            ("N0", "R0", "R1"),
            ("Non-Responder", "Responder"),
            mode="balanced",
        )
        self.assertEqual(counts, {"Non-Responder": 1, "Responder": 2})
        self.assertEqual(weights, (1.5, 0.75))

    def test_seed_ensemble_averages_each_patient_before_metrics(self) -> None:
        from stack.classifier.nested import ensemble_patient_predictions

        rows = [
            {"sample_id": "P0", "original_response": "MPR", "target_label": "Responder", "target_index": 1, "prob_Non-Responder": 0.8, "prob_Responder": 0.2},
            {"sample_id": "P0", "original_response": "MPR", "target_label": "Responder", "target_index": 1, "prob_Non-Responder": 0.2, "prob_Responder": 0.8},
        ]
        ensemble = ensemble_patient_predictions(rows, ("Non-Responder", "Responder"))
        self.assertEqual(len(ensemble), 1)
        self.assertAlmostEqual(ensemble[0]["prob_Responder"], 0.5)
        self.assertEqual(ensemble[0]["pred_label"], "Non-Responder")
        self.assertEqual(ensemble[0]["model_seed_count"], 2)

    def test_outer_loader_is_created_only_after_inner_selection(self) -> None:
        from stack.classifier.nested import run_outer_fold_protocol

        events: list[str] = []

        def run_inner(config):
            events.append(f"inner-{config['trial_id']}")
            return {
                "trial_id": config["trial_id"],
                "metrics": {
                    "balanced_accuracy": config["score"],
                    "macro_f1": 0.5,
                    "patient_nll": 0.5,
                },
                "trainable_parameter_count": 10,
                "best_epochs": [2, 3, 4],
            }

        def refit(selected, final_epoch):
            events.append(f"refit-{selected['trial_id']}-{final_epoch}")
            return "model"

        def build_outer_loader():
            events.append("outer-loader")
            return "loader"

        def evaluate_outer(model, loader):
            events.append("outer-eval")
            return {"balanced_accuracy": 0.0}

        result = run_outer_fold_protocol(
            configs=({"trial_id": 0, "score": 0.6}, {"trial_id": 1, "score": 0.8}),
            run_inner=run_inner,
            refit=refit,
            build_outer_loader=build_outer_loader,
            evaluate_outer=evaluate_outer,
        )

        self.assertEqual(result["selected_trial"]["trial_id"], 1)
        self.assertEqual(
            events,
            ["inner-0", "inner-1", "refit-1-3", "outer-loader", "outer-eval"],
        )

    def test_parser_keeps_legacy_defaults_and_accepts_new_mode(self) -> None:
        from stack.classifier.train import build_parser

        parser = build_parser()
        required = ["--checkpoint", "c", "--adata", "a", "--genelist", "g"]
        legacy = parser.parse_args(required)
        self.assertEqual(legacy.cv_strategy, "legacy_holdout7")
        self.assertEqual(legacy.label_mode, "three_class")
        self.assertEqual(legacy.train_sampling_mode, "legacy_contiguous")
        self.assertIsNone(legacy.cv_splits_path)
        nested = parser.parse_args(
            required
            + [
                "--cv-strategy", "repeated_nested_stratified_3fold",
                "--label-mode", "nonresponder_vs_responder",
                "--model-seeds", "0,1",
                "--train-sampling-mode", "epoch_random",
                "--train-cell-sets-per-patient", "32",
                "--eval-sampling-mode", "fixed_random",
            ]
        )
        self.assertEqual(nested.model_seeds, "0,1")
        self.assertEqual(nested.train_cell_sets_per_patient, 32)

    def test_main_dispatches_nested_mode_without_entering_legacy_path(self) -> None:
        from stack.classifier import train

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            train, "run_repeated_nested_training"
        ) as nested, mock.patch.object(train, "run_legacy_training") as legacy:
            train.main(
                [
                    "--checkpoint", "checkpoint.ckpt",
                    "--adata", "data.h5ad",
                    "--genelist", "genes.pkl",
                    "--output-dir", str(Path(tmp) / "output"),
                    "--cv-strategy", "repeated_nested_stratified_3fold",
                    "--label-mode", "nonresponder_vs_responder",
                    "--train-sampling-mode", "epoch_random",
                    "--train-cell-sets-per-patient", "2",
                    "--eval-sampling-mode", "fixed_random",
                ]
            )
        nested.assert_called_once()
        legacy.assert_not_called()

    def test_production_outer_fold_refits_all_seeds_before_building_outer_loader(self) -> None:
        from stack.classifier.labels import get_label_mapping
        from stack.classifier.nested_runner import _run_outer_fold
        from stack.classifier.sampling_manifest import SamplingManifest
        from stack.classifier.splits import OuterFold
        from stack.classifier.train import TrialConfig

        events: list[str] = []
        config = TrialConfig(0, "linear", 1e-3, 0.0, 2, None, None, 0.0)
        selected = {
            "trial_id": 0,
            "config": config.__dict__,
            "metrics": {"balanced_accuracy": 0.5, "macro_f1": 0.5, "patient_nll": 0.5},
            "trainable_parameter_count": 2,
            "best_epochs": [2, 4],
        }
        outer = OuterFold(0, 0, ("N0", "R0"), ("R1",), ())
        manifest = SamplingManifest(
            metadata={
                "sampling_plan_hash": "hash",
                "dataset_fingerprint": "fingerprint",
                "sample_size": 2,
                "sampling_seed": 3,
            },
            sample_ids=np.asarray(["R1"]),
            cell_set_indices=np.asarray([0]),
            local_cell_indices=np.asarray([[0, 1]]),
            absolute_obs_indices=np.asarray([[0, 1]]),
            cell_ids=np.asarray([["c0", "c1"]]),
            patient_total_cell_counts=np.asarray([2]),
        )
        patient_row = {
            "sample_id": "R1",
            "original_response": "MPR",
            "target_label": "Responder",
            "target_index": 1,
            "pred_label": "Responder",
            "prob_Non-Responder": 0.2,
            "prob_Responder": 0.8,
            "n_cell_sets": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output_dir=str(root), outer_test_sampling_manifest_dir=None)

            def search(**kwargs):
                events.append("selection")
                return selected, []

            def refit(**kwargs):
                self.assertEqual(kwargs["outer"].train_sample_ids, ("N0", "R0"))
                events.append(f"refit-{kwargs['model_seed']}")
                return f"model-{kwargs['model_seed']}", object(), {}

            def resolve_manifest(**kwargs):
                events.append("manifest")
                path = root / "manifests" / "fold.npz"
                return manifest, path

            def build_loader(*_args, **_kwargs):
                events.append("outer-loader")
                return "outer-loader"

            def evaluate(model, loader, **_kwargs):
                events.append(f"evaluate-{model}")
                return {}, [], [dict(patient_row)]

            with mock.patch("stack.classifier.nested_runner._search_outer_fold", side_effect=search), mock.patch(
                "stack.classifier.nested_runner._refit_seed", side_effect=refit
            ), mock.patch(
                "stack.classifier.nested_runner._manifest_for_outer_fold", side_effect=resolve_manifest
            ), mock.patch(
                "stack.classifier.nested_runner._build_loader", side_effect=build_loader
            ), mock.patch(
                "stack.classifier.nested_runner._evaluate_nested", side_effect=evaluate
            ):
                _run_outer_fold(
                    stack_model=object(),
                    configs=(config,),
                    outer=outer,
                    model_seeds=(0, 1),
                    args=args,
                    mapping=get_label_mapping("nonresponder_vs_responder"),
                    target_labels={"N0": "Non-Responder", "R0": "Responder", "R1": "Responder"},
                    identity={},
                    device=torch.device("cpu"),
                    git_sha="abc",
                )
        self.assertEqual(
            events,
            [
                "selection",
                "refit-0",
                "refit-1",
                "manifest",
                "outer-loader",
                "evaluate-model-0",
                "evaluate-model-1",
            ],
        )

    def test_production_inner_training_early_stops_on_patient_nll_not_cellset_loss(self) -> None:
        from stack.classifier.labels import get_label_mapping
        from stack.classifier.nested_runner import _train_inner_seed
        from stack.classifier.splits import InnerFold, OuterFold
        from stack.classifier.train import TrialConfig

        class FakeDataset:
            sampling_plan_hash = "fixed"

            def set_epoch(self, epoch):
                self.epoch = epoch

            def get_sampling_diagnostics(self):
                return {
                    "epoch": self.epoch,
                    "n_patients": 2,
                    "cell_sets_per_patient": 1,
                    "total_cell_sets": 2,
                    "unique_cells_sampled_per_patient": {"N0": 2, "R0": 2},
                    "coverage_ratio_per_patient": {"N0": 1.0, "R0": 1.0},
                    "within_set_duplicate_rate": 0.0,
                    "across_set_reuse_rate": {"N0": 0.0, "R0": 0.0},
                    "sampling_plan_hash": f"epoch-{self.epoch}",
                }

        class FakeLoader:
            def __init__(self):
                self.dataset = FakeDataset()

        model = SimpleNamespace(classifier=torch.nn.Linear(2, 2))
        evaluations = iter(
            [
                ({"cellset": {"loss": 0.9}, "patient": {"patient_nll": 0.4}}, [], []),
                ({"cellset": {"loss": 0.1}, "patient": {"patient_nll": 0.6}}, [], []),
                ({"cellset": {"loss": 0.1}, "patient": {"patient_nll": 0.6}}, [], []),
            ]
        )
        config = TrialConfig(0, "linear", 1e-3, 0.0, 2, None, None, 0.0)
        outer = OuterFold(0, 0, ("N0", "R0", "R1"), ("N1", "R2"), ())
        inner = InnerFold(0, ("N0", "R0"), ("R1",))
        args = SimpleNamespace(
            sampling_seed=1,
            train_sampling_mode="epoch_random",
            train_cell_sets_per_patient=1,
            eval_sampling_mode="fixed_random",
            class_weighting="balanced",
            no_tensorboard=True,
            epochs=2,
            min_delta=0.0,
            patience=1,
            checkpoint="fake.ckpt",
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "stack.classifier.nested_runner._build_loader", side_effect=[FakeLoader(), FakeLoader()]
        ), mock.patch(
            "stack.classifier.nested_runner._make_model", return_value=(model, object(), 6)
        ), mock.patch(
            "stack.classifier.nested_runner._evaluate_nested", side_effect=lambda *_a, **_k: next(evaluations)
        ), mock.patch(
            "stack.classifier.train.train_one_epoch", return_value={"loss": 1.0, "accuracy": 0.5, "n_cell_sets": 2}
        ), mock.patch(
            "stack.classifier.train.create_summary_writer", return_value=None
        ):
            result = _train_inner_seed(
                stack_model=object(),
                config=config,
                outer=outer,
                inner=inner,
                model_seed=0,
                args=args,
                mapping=get_label_mapping("nonresponder_vs_responder"),
                target_labels={"N0": "Non-Responder", "R0": "Responder", "R1": "Responder"},
                device=torch.device("cpu"),
                output_dir=Path(tmp),
            )
        self.assertEqual(result["best_epoch"], 1)

    def test_synthetic_generate_then_reuse_produces_identical_outer_manifests(self) -> None:
        if ad is None or torch is None:
            self.skipTest("anndata and torch are required")
        from stack.classifier.train import build_parser
        from stack.classifier.nested_runner import run_repeated_nested_training

        class FakeStack(torch.nn.Module):
            n_cells = 2
            n_hidden = 1
            token_dim = 2

            def _reduce_and_tokenize(self, features):
                return features.unsqueeze(2)

            def _run_attention_layers(self, tokens):
                return tokens

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adata_path = root / "synthetic.h5ad"
            genes_path = root / "genes.pkl"
            manifest_dir = root / "manifests"
            patient_ids = [f"N{index:02d}" for index in range(8)] + [f"R{index:02d}" for index in range(19)]
            original_labels = ["NMPR"] * 8 + ["MPR"] * 10 + ["pCR"] * 9
            obs_patients = [patient for patient in patient_ids for _ in range(3)]
            obs_labels = [label for label in original_labels for _ in range(3)]
            synthetic = ad.AnnData(
                X=np.arange(len(obs_patients) * 2, dtype=np.float32).reshape(-1, 2) / 100,
                obs=pd.DataFrame(
                    {"sample_id": obs_patients, "response": obs_labels},
                    index=[f"cell_{index}" for index in range(len(obs_patients))],
                ),
                var=pd.DataFrame(index=["G1", "G2"]),
            )
            synthetic.write_h5ad(adata_path)
            with genes_path.open("wb") as handle:
                pickle.dump(["G1", "G2"], handle)

            common = [
                "--checkpoint", str(root / "fake.ckpt"),
                "--adata", str(adata_path),
                "--genelist", str(genes_path),
                "--cv-strategy", "repeated_nested_stratified_3fold",
                "--label-mode", "nonresponder_vs_responder",
                "--outer-repeats", "2" if os.environ.get("CLASSIFIER_FULL_SMOKE") else "1",
                "--outer-folds", "3",
                "--inner-folds", "3",
                "--epochs", "2" if os.environ.get("CLASSIFIER_FULL_SMOKE") else "1",
                "--patience", "1",
                "--batch-size", "16",
                "--sample-sizes", "2",
                "--head-types", "linear,dropout_linear" if os.environ.get("CLASSIFIER_FULL_SMOKE") else "linear",
                "--lrs", "0.001",
                "--dropouts", "0",
                "--train-sampling-mode", "epoch_random",
                "--train-cell-sets-per-patient", "1",
                "--eval-sampling-mode", "fixed_random",
                "--class-weighting", "balanced",
                "--outer-test-sampling-manifest-dir", str(manifest_dir),
                "--no-filter-organism",
                "--no-tensorboard",
                "--device", "cpu",
            ]
            parser = build_parser()
            hashes = []
            fake_model_loading = types.ModuleType("stack.model_loading")
            fake_model_loading.load_model_from_checkpoint = mock.Mock(
                side_effect=lambda *_args, **_kwargs: FakeStack()
            )
            with mock.patch.dict(sys.modules, {"stack.model_loading": fake_model_loading}):
                for run_name, policy in (("generate", "generate"), ("reuse", "reuse")):
                    split_args = (
                        ["--cv-splits-path", str(root / "generate" / "cv_splits.json")]
                        if run_name == "reuse"
                        else []
                    )
                    args = parser.parse_args(
                        common
                        + split_args
                        + [
                            "--output-dir", str(root / run_name),
                            "--outer-test-sampling-policy", policy,
                        ]
                    )
                    run_repeated_nested_training(args)
                    with (manifest_dir / "manifest_index.json").open() as handle:
                        index = json.load(handle)
                    hashes.append(
                        {
                            key: value["sampling_plan_hash"]
                            for key, value in index["folds"].items()
                        }
                    )
                    with (root / run_name / "repeat_0_oof_predictions.csv").open() as handle:
                        self.assertEqual(sum(1 for _ in handle) - 1, 27)
            self.assertEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
