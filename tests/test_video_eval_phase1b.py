import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from research.video_evaluation.prepare_val_manifest import (
    MANIFEST_FIELDNAMES,
    compute_sha256,
)
from research.video_evaluation.run_val_baseline import (
    compute_baseline_metrics,
    load_and_verify_validation_manifest,
    run_baseline_evaluation,
)


def _write_synthetic_avi(path: Path, frame_count: int = 4, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (32, 32),
    )
    if not writer.isOpened():
        raise unittest.SkipTest("MJPG video encoder unavailable")
    try:
        for index in range(frame_count):
            writer.write(np.full((32, 32, 3), index * 20, dtype=np.uint8))
    finally:
        writer.release()


class FakeBaselineDetector:
    model_name = "experiment9"
    device = "cpu"

    def __init__(self, score_by_brightness):
        self.score_by_brightness = score_by_brightness
        self.calls = 0

    def predict_image_views(self, image: Image.Image):
        self.calls += 1
        # Deterministic behavior driven by pixel brightness or call sequence.
        face_score = self.score_by_brightness(self.calls, image)
        if face_score is None:
            return {
                "status": "success",
                "model": self.model_name,
                "device": self.device,
                "prediction": "real",
                "full_image": {
                    "prediction": "real",
                    "fake_probability": 0.25,
                    "real_probability": 0.75,
                },
                "face_detection": {"status": "no_face", "face_detected": False},
                "face_analysis": {
                    "status": "no_face",
                    "face_detected": False,
                    "prediction": None,
                    "fake_probability": None,
                    "real_probability": None,
                },
                "warning_codes": ["no_face_detected"],
            }

        pred = "fake" if face_score >= 0.5 else "real"
        return {
            "status": "success",
            "model": self.model_name,
            "device": self.device,
            "prediction": pred,
            "full_image": {
                "prediction": pred,
                "fake_probability": face_score,
                "real_probability": 1.0 - face_score,
            },
            "face_detection": {"status": "detected", "face_detected": True},
            "face_analysis": {
                "status": "detected",
                "face_detected": True,
                "prediction": pred,
                "fake_probability": face_score,
                "real_probability": 1.0 - face_score,
            },
            "warning_codes": [],
        }


class VideoEvalPhase1BTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        self.checkpoint_path = self.root / "models" / "efficientnet_b0_experiment9_best.pth"
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.write_bytes(b"fake-e9-weights")
        self.checkpoint_sha = compute_sha256(self.checkpoint_path)

        self.manifest_rel = "research/video_evaluation/manifests/ff_c23_val_manifest.csv"
        self.manifest_path = self.root / self.manifest_rel
        self.config_path = (
            self.root / "research" / "video_evaluation" / "configs" / "video_eval_e9_baseline.json"
        )
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps({
                "research_id": "video_eval_e9_baseline",
                "seed": 42,
                "checkpoint_path": "models/efficientnet_b0_experiment9_best.pth",
                "checkpoint_sha256": self.checkpoint_sha,
                "class_to_idx": {"fake": 0, "real": 1},
                "max_frames": 16,
                "max_duration_seconds": 60.0,
                "decision_threshold": 0.5,
                "min_face_coverage": 0.25,
                "aggregation_method": "mean_face_fake_score",
                "probability_type": "uncalibrated_softmax",
                "allowed_splits": ["val"],
                "excluded_splits": ["train", "test"],
                "manifest_path": self.manifest_rel,
            }),
            encoding="utf-8",
        )

        self.video_specs = [
            ("Deepfakes/001_002.mp4", 0, "fake", "Deepfakes", "001_002"),
            ("FaceShifter/001_002.mp4", 0, "fake", "FaceShifter", "001_002"),
            ("FaceSwap/001_002.mp4", 0, "fake", "FaceSwap", "001_002"),
            ("original/001.mp4", 1, "real", "original", "001_002"),
        ]
        manifest_rows = []
        for vid, b_label, l_name, method, comp_id in self.video_specs:
            rel_path = f"data/ff_c23_videos/FaceForensics++_C23/{vid}"
            abs_path = self.root / rel_path
            _write_synthetic_avi(abs_path)
            manifest_rows.append({
                "video_id": vid,
                "relative_path": rel_path,
                "binary_label": b_label,
                "label_name": l_name,
                "manipulation_method": method,
                "split": "val",
                "component_id": comp_id,
                "sha256": compute_sha256(abs_path),
                "file_exists": True,
                "validation_status": "valid",
                "duration_seconds": 0.4,
                "fps": 10.0,
                "frame_count": 4,
                "width": 32,
                "height": 32,
                "file_size_bytes": abs_path.stat().st_size,
                "e9_val_frame_overlap_count": 4,
            })

        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
            writer.writeheader()
            writer.writerows(manifest_rows)

        self.cache_path = self.root / "data" / "video_evaluation" / "caches" / "cache.jsonl"
        self.metrics_path = self.root / "research" / "video_evaluation" / "results" / "metrics.json"
        self.csv_path = self.root / "research" / "video_evaluation" / "results" / "preds.csv"
        self.report_path = self.root / "research" / "video_evaluation" / "results" / "report.md"

    def test_metrics_handle_inconclusive_and_class_imbalance_accurately(self):
        def make_record(
            vid,
            label,
            method,
            verdict,
            face_score,
            full_score,
            coverage=1.0,
            dropped=0,
            unavail=0,
            face_failed=0,
            latency=10.0,
        ):
            return {
                "video_id": vid,
                "relative_path": f"data/{vid}",
                "binary_label": label,
                "label_name": "real" if label == 1 else "fake",
                "manipulation_method": method,
                "split": "val",
                "component_id": "001_002",
                "inference_status": "completed",
                "verdict": verdict,
                "reason": "test",
                "scores": {
                    "mean_full_image_fake_score": full_score,
                    "mean_face_fake_score": face_score,
                },
                "frame_statistics": {
                    "frames_requested": 16,
                    "frames_analyzed": 16 - dropped,
                    "frames_dropped": dropped,
                    "faces_detected": 16 - dropped,
                    "usable_face_predictions": int((16 - dropped) * coverage),
                    "face_coverage": coverage,
                    "frames_without_face": 0,
                    "frames_face_detection_unavailable": unavail,
                    "frames_face_inference_failed": face_failed,
                },
                "warning_codes": [],
                "inference_time_ms": latency,
            }

        # 3 fake (2 correct, 1 inconclusive) + 1 real (0 correct, misclassified as fake)
        records = [
            make_record("f1", 0, "Deepfakes", "POTENTIALLY_MANIPULATED", 0.9, 0.8, latency=10.0),
            make_record("f2", 0, "FaceSwap", "POTENTIALLY_MANIPULATED", 0.8, 0.7, dropped=2, latency=20.0),
            make_record("f3", 0, "FaceShifter", "INCONCLUSIVE", None, 0.6, coverage=0.0, unavail=16, latency=30.0),
            make_record("r1", 1, "original", "POTENTIALLY_MANIPULATED", 0.6, 0.4, face_failed=1, latency=40.0),
        ]

        metrics = compute_baseline_metrics(records)
        self.assertEqual(metrics["counts"]["total_videos_attempted"], 4)
        self.assertEqual(metrics["counts"]["videos_completed"], 4)
        self.assertEqual(metrics["counts"]["decided_count"], 3)
        self.assertEqual(metrics["counts"]["inconclusive_count"], 1)
        self.assertAlmostEqual(metrics["counts"]["decision_coverage"], 0.75)
        self.assertAlmostEqual(metrics["counts"]["inconclusive_rate"], 0.25)

        decided = metrics["decided_metrics"]
        self.assertEqual(decided["denominator"], 3)
        self.assertAlmostEqual(decided["accuracy"], 2 / 3)
        self.assertAlmostEqual(decided["balanced_accuracy"], 0.5)  # 1.0 fake recall, 0.0 real recall
        self.assertEqual(
            decided["confusion_matrix_rows_true_fake_real_cols_pred_fake_real"],
            [[2, 0], [1, 0]],
        )

        e2e = metrics["end_to_end_metrics"]
        self.assertEqual(e2e["correct_decisions"], 2)
        self.assertAlmostEqual(e2e["correct_decision_rate_completed"], 0.5)
        self.assertAlmostEqual(e2e["effective_fake_recall"], 2 / 3)
        self.assertAlmostEqual(e2e["effective_real_recall"], 0.0)
        self.assertAlmostEqual(metrics["roc_auc"]["decided_face_score"]["roc_auc_fake"], 1.0)
        self.assertEqual(metrics["coverage_and_reliability"]["partial_decode_videos"], 1)
        self.assertEqual(metrics["coverage_and_reliability"]["videos_with_face_detection_unavailable"], 1)
        self.assertEqual(metrics["coverage_and_reliability"]["videos_with_face_inference_failed"], 1)
        self.assertEqual(metrics["latency"]["median_ms"], 25.0)

    def test_roc_auc_returns_none_when_only_one_class_is_decided(self):
        records = [
            {
                "video_id": "f1",
                "relative_path": "data/f1",
                "binary_label": 0,
                "label_name": "fake",
                "manipulation_method": "Deepfakes",
                "split": "val",
                "component_id": "001_002",
                "inference_status": "completed",
                "verdict": "POTENTIALLY_MANIPULATED",
                "reason": "ok",
                "scores": {"mean_full_image_fake_score": 0.9, "mean_face_fake_score": 0.9},
                "frame_statistics": {
                    "frames_requested": 4,
                    "frames_analyzed": 4,
                    "frames_dropped": 0,
                    "faces_detected": 4,
                    "usable_face_predictions": 4,
                    "face_coverage": 1.0,
                    "frames_without_face": 0,
                    "frames_face_detection_unavailable": 0,
                    "frames_face_inference_failed": 0,
                },
                "warning_codes": [],
                "inference_time_ms": 5.0,
            }
        ]
        metrics = compute_baseline_metrics(records)
        self.assertIsNone(metrics["decided_metrics"]["balanced_accuracy"])
        self.assertFalse(metrics["roc_auc"]["decided_face_score"]["valid"])
        self.assertIsNone(metrics["roc_auc"]["decided_face_score"]["roc_auc_fake"])

    def test_cache_serialization_and_resume_prevent_duplicates_and_preserve_order(self):
        detector = FakeBaselineDetector(
            lambda call, _img: None if call > 12 else 0.85
        )
        first_summary = run_baseline_evaluation(
            repo_root=self.root,
            config_path=self.config_path,
            cache_path=self.cache_path,
            metrics_path=self.metrics_path,
            predictions_csv_path=self.csv_path,
            report_path=self.report_path,
            detector=detector,
            resume=False,
        )
        self.assertEqual(first_summary["metrics"]["counts"]["videos_completed"], 4)
        self.assertEqual(first_summary["metrics"]["counts"]["decided_count"], 3)
        self.assertEqual(first_summary["metrics"]["counts"]["inconclusive_count"], 1)
        self.assertEqual(detector.calls, 16)

        lines = [json.loads(line) for line in self.cache_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(len(lines[0]["frames"]), 4)
        self.assertIn("fake_probability", lines[0]["frames"][0])
        self.assertIn("face_fake_probability", lines[0]["frames"][0])
        self.assertIn("timestamp_seconds", lines[0]["frames"][0])
        self.assertIn("face_detection_status", lines[0]["frames"][0])
        self.assertIn("face_analysis_status", lines[0]["frames"][0])

        # Simulate interrupted cache: keep first 2 records (with a duplicate) + truncated line.
        partial_text = (
            json.dumps(lines[1]) + "\n"
            + json.dumps(lines[0]) + "\n"
            + json.dumps(lines[1]) + "\n"
            + '{"video_id": "partial_corrupt'
        )
        self.cache_path.write_text(partial_text, encoding="utf-8")

        resumed_detector = FakeBaselineDetector(lambda _call, _img: 0.15)
        resumed_summary = run_baseline_evaluation(
            repo_root=self.root,
            config_path=self.config_path,
            cache_path=self.cache_path,
            metrics_path=self.metrics_path,
            predictions_csv_path=self.csv_path,
            report_path=self.report_path,
            detector=resumed_detector,
            resume=True,
        )
        # Only the 2 missing videos (4 frames each = 8 calls) should run.
        self.assertEqual(resumed_detector.calls, 8)
        self.assertEqual(resumed_summary["metrics"]["counts"]["videos_completed"], 4)

        final_lines = [
            json.loads(line) for line in self.cache_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(final_lines), 4)
        self.assertEqual(
            [row["video_id"] for row in final_lines],
            [spec[0] for spec in self.video_specs],
        )

    def test_manifest_validation_rejects_test_split_and_checksum_tampering(self):
        # Verify valid manifest loads first.
        rows = load_and_verify_validation_manifest(self.manifest_path, repo_root=self.root)
        self.assertEqual(len(rows), 4)

        # Tamper video bytes -> checksum mismatch.
        target_video = self.root / rows[0]["relative_path"]
        original_bytes = target_video.read_bytes()
        target_video.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            load_and_verify_validation_manifest(self.manifest_path, repo_root=self.root)
        target_video.write_bytes(original_bytes)

        # Inject a sealed 'test' row -> rejected.
        with self.manifest_path.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
        existing[0]["split"] = "test"
        with self.manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
            writer.writeheader()
            writer.writerows(existing)
        with self.assertRaisesRegex(ValueError, "only 'val' is permitted"):
            load_and_verify_validation_manifest(self.manifest_path, repo_root=self.root)

    def test_baseline_rejects_checkpoint_hash_mismatch_before_inference(self):
        bad_cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        bad_cfg["checkpoint_sha256"] = "0" * 64
        self.config_path.write_text(json.dumps(bad_cfg), encoding="utf-8")

        detector = mock.Mock()
        with self.assertRaisesRegex(ValueError, "Checkpoint SHA-256 mismatch"):
            run_baseline_evaluation(
                repo_root=self.root,
                config_path=self.config_path,
                cache_path=self.cache_path,
                metrics_path=self.metrics_path,
                predictions_csv_path=self.csv_path,
                report_path=self.report_path,
                detector=detector,
            )
        detector.predict_image_views.assert_not_called()


if __name__ == "__main__":
    unittest.main()
