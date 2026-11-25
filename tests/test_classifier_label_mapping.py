from __future__ import annotations

import unittest


class LabelMappingTest(unittest.TestCase):
    def test_binary_mapping_merges_mpr_and_pcr(self) -> None:
        from stack.classifier.labels import (
            NONRESPONDER_VS_RESPONDER_MAPPING,
            transform_sample_labels,
        )

        original = {"P0": "NMPR", "P1": "MPR", "P2": "pCR"}
        transformed = transform_sample_labels(
            original,
            NONRESPONDER_VS_RESPONDER_MAPPING,
        )

        self.assertEqual(
            NONRESPONDER_VS_RESPONDER_MAPPING.output_labels,
            ("Non-Responder", "Responder"),
        )
        self.assertEqual(
            transformed,
            {"P0": "Non-Responder", "P1": "Responder", "P2": "Responder"},
        )
        self.assertEqual(original["P1"], "MPR")

    def test_three_class_mapping_is_unchanged(self) -> None:
        from stack.classifier.labels import get_label_mapping, transform_sample_labels

        original = {"P0": "NMPR", "P1": "MPR", "P2": "pCR"}
        mapping = get_label_mapping("three_class")

        self.assertEqual(transform_sample_labels(original, mapping), original)
        self.assertEqual(mapping.output_labels, ("NMPR", "MPR", "pCR"))

    def test_unknown_mode_and_label_raise(self) -> None:
        from stack.classifier.labels import get_label_mapping, transform_sample_labels

        with self.assertRaisesRegex(ValueError, "Unknown label mode"):
            get_label_mapping("binary")
        with self.assertRaisesRegex(ValueError, "Unsupported original label.*BAD"):
            transform_sample_labels({"P0": "BAD"}, get_label_mapping("three_class"))

    def test_prediction_fields_preserve_original_and_target_labels(self) -> None:
        from stack.classifier.labels import build_target_record, get_label_mapping

        record = build_target_record(
            sample_id="P1",
            original_response="MPR",
            mapping=get_label_mapping("nonresponder_vs_responder"),
        )

        self.assertEqual(
            record,
            {
                "sample_id": "P1",
                "original_response": "MPR",
                "target_label": "Responder",
                "target_index": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
