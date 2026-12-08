import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from research.testing import evaluate_cross_generator as evaluation


def row(split="diagnostic", **fields):
    return {
        "image_path": f"{split}/sample.png", "split": split,
        "sha256": "a" * 64, "perceptual_hash": "a" * 16,
        "kind": "generated", "label": "fake", "source": "fixture",
        "provenance_ref": "unit test fixture", "content_category": "fixture",
        "group_id": "batch", "prompt": "", **fields,
    }


class CrossGeneratorTests(unittest.TestCase):
    def test_duplicate_or_related_rows_cannot_cross_splits(self):
        first = row(prompt="Test Prompt")
        other = row("train", sha256="c" * 64, perceptual_hash="0" * 16, group_id="other")
        evaluation.validate_partitions([first, other])
        for override, reason in [
            ({"sha256": first["sha256"]}, "Duplicate file"),
            ({"group_id": "Batch"}, "group_id crosses"),
            ({"prompt": "test   prompt"}, "prompt crosses"),
            ({"perceptual_hash": "a" * 15 + "b"}, "Near-duplicate"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                evaluation.validate_partitions([first, {**other, **override}])

    def test_required_provenance_labels_and_split_paths(self):
        for changes in [
            {"provenance_ref": ""}, {"kind": "edited", "label": "real"},
            {"image_path": "../external_test/a.png"}, {"image_path": "train/a.png"},
            {"perceptual_hash": ""}, {"image_path": "C:/data/test/a.png"},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluation.validate_partitions([row(**changes)])

    def test_final_test_rows_are_metadata_only(self):
        sealed = row("final_test")
        evaluation.validate_partitions([sealed])
        with mock.patch.object(evaluation, "checked_path", side_effect=AssertionError):
            self.assertEqual(evaluation.evaluate([sealed], None), {})

    def test_score_actual_bytes_and_detect_replacement_or_missing_file(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(evaluation, "INTAKE", Path(temp).resolve()):
            record = row()
            path = Path(temp) / record["image_path"]
            path.parent.mkdir()
            Image.new("RGB", (31, 27), (10, 20, 30)).save(path)
            _, record["sha256"], record["perceptual_hash"] = evaluation.inspect_image(path)
            detector = mock.Mock()
            detector.predict_image_views.return_value = {
                "face_detection": {"status": "no_face"},
                "full_image": {"prediction": "fake", "fake_probability": 0.6},
                "face_analysis": {"prediction": None, "fake_probability": None},
            }
            group = evaluation.evaluate([record], detector)["diagnostic"]
            metrics = group["metrics"]["generated_vs_authentic"]
            self.assertEqual(metrics["full"]["recall_fake"], 1)
            self.assertIsNone(metrics["full"]["roc_auc_fake"])
            self.assertEqual(metrics["face"]["n"], 0)
            self.assertEqual(group["metrics"]["fully_generated_target_counts"]["Gemini"], 0)
            Image.new("RGB", (31, 27), (30, 20, 10)).save(path)
            with self.assertRaisesRegex(ValueError, "Fingerprint mismatch"):
                evaluation.evaluate([record], detector)
            with self.assertRaises(FileNotFoundError):
                evaluation.evaluate([{**record, "image_path": "diagnostic/missing.png"}], detector)
            detector.predict_image_views.assert_called_once()

    def test_edits_separate_from_generation(self):
        sample = {
            "kind": "edited", "source": "ChatGPT", "binary_label": 0,
            "full_prediction": 0, "full_fake_probability": 0.7,
            "face_prediction": 1, "face_fake_probability": 0.3,
            "face_detection_status": "detected",
        }
        cohort = evaluation.cohort([sample])
        self.assertEqual(cohort["generated_vs_authentic"]["n"], 0)
        self.assertEqual(cohort["fully_generated_target_counts"]["ChatGPT"], 0)
        self.assertEqual(cohort["by_source_and_kind"]["ChatGPT (edited)"]["disagreements"], 1)
