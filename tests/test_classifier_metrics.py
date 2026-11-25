from __future__ import annotations

import math
import unittest
import warnings


class PatientMetricsTest(unittest.TestCase):
    def test_patient_metrics_include_binary_probability_metrics(self) -> None:
        from stack.classifier.metrics import compute_patient_metrics

        rows = [
            {"sample_id": "N0", "target_label": "Non-Responder", "pred_label": "Non-Responder", "prob_Non-Responder": 0.8, "prob_Responder": 0.2},
            {"sample_id": "N1", "target_label": "Non-Responder", "pred_label": "Responder", "prob_Non-Responder": 0.4, "prob_Responder": 0.6},
            {"sample_id": "R0", "target_label": "Responder", "pred_label": "Responder", "prob_Non-Responder": 0.1, "prob_Responder": 0.9},
            {"sample_id": "R1", "target_label": "Responder", "pred_label": "Responder", "prob_Non-Responder": 0.3, "prob_Responder": 0.7},
        ]

        metrics = compute_patient_metrics(rows, ("Non-Responder", "Responder"))

        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertAlmostEqual(metrics["specificity"], 0.5)
        self.assertAlmostEqual(metrics["sensitivity"], 1.0)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["auprc"], 1.0)
        expected_nll = -sum(math.log(value) for value in (0.8, 0.4, 0.9, 0.7)) / 4
        self.assertAlmostEqual(metrics["patient_nll"], expected_nll)
        self.assertAlmostEqual(metrics["brier_score"], (0.04 + 0.36 + 0.01 + 0.09) / 4)

    def test_undefined_auc_returns_nan_and_warns(self) -> None:
        from stack.classifier.metrics import compute_patient_metrics

        rows = [
            {"sample_id": "R0", "target_label": "Responder", "pred_label": "Responder", "prob_Non-Responder": 0.1, "prob_Responder": 0.9},
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metrics = compute_patient_metrics(rows, ("Non-Responder", "Responder"))
        self.assertTrue(math.isnan(metrics["auroc"]))
        self.assertTrue(math.isnan(metrics["auprc"]))
        self.assertTrue(caught)

    def test_patient_nll_uses_mean_cellset_probability(self) -> None:
        from stack.classifier.metrics import aggregate_cellset_predictions

        rows = [
            {"sample_id": "P0", "original_response": "MPR", "target_label": "Responder", "target_index": 1, "prob_Non-Responder": 0.8, "prob_Responder": 0.2},
            {"sample_id": "P0", "original_response": "MPR", "target_label": "Responder", "target_index": 1, "prob_Non-Responder": 0.2, "prob_Responder": 0.8},
        ]
        patients = aggregate_cellset_predictions(rows, ("Non-Responder", "Responder"))
        self.assertEqual(len(patients), 1)
        self.assertAlmostEqual(patients[0]["prob_Responder"], 0.5)
        self.assertEqual(patients[0]["original_response"], "MPR")
        self.assertEqual(patients[0]["target_index"], 1)


if __name__ == "__main__":
    unittest.main()
