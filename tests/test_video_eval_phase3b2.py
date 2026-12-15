import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from research.video_evaluation.acquire_test_dataset import run_acquisition_workflow
from research.video_evaluation.prepare_test_manifest import (
    PROTOCOL_VERSION,
    prepare_sealed_test_evaluation,
)
from research.video_evaluation.run_sealed_test import (
    compute_component_bootstrap_cis,
    evaluate_acceptance_criteria,
    run_sealed_test_evaluation,
    verify_sealed_test_inputs,
)
from research.video_evaluation.run_val_baseline import compute_baseline_metrics


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_synthetic_avi(path: Path, *, frame_count: int = 8, brightness_offset: int = 0) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (32, 32),
    )
    if not writer.isOpened():
        raise unittest.SkipTest("MJPG video encoder unavailable")
    try:
        for index in range(frame_count):
            val = (index * 20 + brightness_offset) % 255
            writer.write(np.full((32, 32, 3), val, dtype=np.uint8))
    finally:
        writer.release()
    return path.read_bytes()


def _component_rows(id_a: str, id_b: str, split: str) -> list[dict]:
    comp = f"{id_a}_{id_b}"
    return [
        {"file_path": f"original/{id_a}.mp4", "category": "original", "label": "REAL", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"original/{id_b}.mp4", "category": "original", "label": "REAL", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"Deepfakes/{id_a}_{id_b}.mp4", "category": "Deepfakes", "label": "FAKE", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"Deepfakes/{id_b}_{id_a}.mp4", "category": "Deepfakes", "label": "FAKE", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"FaceShifter/{id_a}_{id_b}.mp4", "category": "FaceShifter", "label": "FAKE", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"FaceShifter/{id_b}_{id_a}.mp4", "category": "FaceShifter", "label": "FAKE", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"FaceSwap/{id_a}_{id_b}.mp4", "category": "FaceSwap", "label": "FAKE", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
        {"file_path": f"FaceSwap/{id_b}_{id_a}.mp4", "category": "FaceSwap", "label": "FAKE", "split": split, "component_id": comp, "frame_count": "8", "file_size_mb": "0.004"},
    ]


class FakeSealedDetector:
    model_name = "experiment9"
    device = "cpu"

    def __init__(self, score_fn):
        self.score_fn = score_fn
        self.calls = 0

    def predict_image_views(self, image: Image.Image):
        self.calls += 1
        score = self.score_fn(self.calls, image)
        if score is None:
            return {
                "status": "success",
                "model": self.model_name,
                "device": self.device,
                "prediction": "real",
                "full_image": {"prediction": "real", "fake_probability": 0.2, "real_probability": 0.8},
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
        pred = "fake" if score >= 0.5 else "real"
        return {
            "status": "success",
            "model": self.model_name,
            "device": self.device,
            "prediction": pred,
            "full_image": {"prediction": pred, "fake_probability": score, "real_probability": 1.0 - score},
            "face_detection": {"status": "detected", "face_detected": True},
            "face_analysis": {
                "status": "detected",
                "face_detected": True,
                "prediction": pred,
                "fake_probability": score,
                "real_probability": 1.0 - score,
            },
            "warning_codes": [],
        }


class VideoEvalPhase3B2Tests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        ckpt = self.root / "models" / "efficientnet_b0_experiment9_best.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"e9-weights")

        yunet = self.root / "models" / "face_detection" / "yunet.onnx"
        yunet.parent.mkdir(parents=True, exist_ok=True)
        yunet.write_bytes(b"yunet-weights")

        self.splits_rows = []
        self.splits_rows.extend(_component_rows("000", "001", "train"))
        self.splits_rows.extend(_component_rows("002", "003", "val"))
        self.splits_rows.extend(_component_rows("100", "101", "test"))
        self.splits_rows.extend(_component_rows("102", "103", "test"))

        self.splits_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
        _write_csv(
            self.splits_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb"],
            self.splits_rows,
        )

        self.dl_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_download_manifest.csv"
        _write_csv(
            self.dl_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb", "kaggle_path"],
            [
                dict(r, kaggle_path=f"FaceForensics++_C23/{r['file_path']}")
                for r in self.splits_rows
                if r["split"] in {"train", "val"}
            ],
        )

        self.orig_csv_dir = self.root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
        for cat, lbl in (("original", "REAL"), ("Deepfakes", "FAKE"), ("FaceShifter", "FAKE"), ("FaceSwap", "FAKE")):
            _write_csv(
                self.orig_csv_dir / f"{cat}.csv",
                ["File Path", "Label"],
                [{"File Path": r["file_path"], "Label": lbl} for r in self.splits_rows if r["category"] == cat],
            )

        self.faces_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
        _write_csv(self.faces_csv, ["split", "component_id"], [])
        self.v4_csv = self.root / "data" / "dataset_v4_draft" / "manifest.csv"
        _write_csv(self.v4_csv, ["component_id"], [])

        self.manifest_path = (
            self.root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
        )
        self.protocol_path = (
            self.root / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
        )
        self.audit_path = self.root / "research" / "video_evaluation" / "results" / "audit.json"
        self.inventory_path = self.root / "data" / "video_evaluation" / "manifests" / "inventory.json"
        self.log_path = self.root / "data" / "video_evaluation" / "manifests" / "dl_log.csv"
        self.acq_report_path = self.root / "research" / "video_evaluation" / "results" / "acq.json"
        self.cache_path = self.root / "data" / "video_evaluation" / "caches" / "sealed_frames.jsonl"
        self.run_state_path = self.root / "data" / "video_evaluation" / "caches" / "run_state.json"
        self.metrics_path = self.root / "research" / "video_evaluation" / "results" / "sealed_metrics.json"
        self.csv_path = self.root / "research" / "video_evaluation" / "results" / "sealed_preds.csv"
        self.report_path = self.root / "research" / "video_evaluation" / "results" / "sealed_report.md"

        self.manifest_rows, self.protocol, _ = prepare_sealed_test_evaluation(
            repo_root=self.root,
            splits_csv=self.splits_csv,
            download_manifest_csv=self.dl_csv,
            original_csv_dir=self.orig_csv_dir,
            ff_faces_csv=self.faces_csv,
            dataset_v4_manifest=self.v4_csv,
            output_manifest_path=self.manifest_path,
            output_protocol_path=self.protocol_path,
            output_audit_path=self.audit_path,
            component_count=2,
            seed=42,
            verify_binary_hashes=False,
        )

        # Populate staged synthetic test videos & run Phase 3B-1 verify-only inventory build.
        for idx, row in enumerate(self.manifest_rows):
            dest = self.root / row["expected_local_relative_path"]
            _write_synthetic_avi(dest, frame_count=8, brightness_offset=idx * 13)

        run_acquisition_workflow(
            repo_root=self.root,
            manifest_path=self.manifest_path,
            protocol_path=self.protocol_path,
            inventory_path=self.inventory_path,
            download_log_path=self.log_path,
            report_path=self.acq_report_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
            verify_only=True,
        )

    def test_verify_sealed_inputs_rejects_protocol_override_and_checksum_tampering(self):
        rows, _, checksums = verify_sealed_test_inputs(
            repo_root=self.root,
            protocol_path=self.protocol_path,
            manifest_path=self.manifest_path,
            inventory_path=self.inventory_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
        )
        self.assertEqual(len(rows), 16)
        self.assertIn("protocol_sha256", checksums)

        # Tamper a video file on disk -> caught against acquisition inventory before inference.
        target = rows[0]["video_abs_path"]
        original_bytes = target.read_bytes()
        target.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify_sealed_test_inputs(
                repo_root=self.root,
                protocol_path=self.protocol_path,
                manifest_path=self.manifest_path,
                inventory_path=self.inventory_path,
                splits_csv=self.splits_csv,
                original_csv_dir=self.orig_csv_dir,
            )
        target.write_bytes(original_bytes)

        # Tamper frozen threshold -> blocked before inference.
        bad_proto = json.loads(self.protocol_path.read_text(encoding="utf-8"))
        bad_proto["aggregation"]["decision_threshold"] = 0.65
        self.protocol_path.write_text(json.dumps(bad_proto), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen aggregation parameters deviate"):
            verify_sealed_test_inputs(
                repo_root=self.root,
                protocol_path=self.protocol_path,
                manifest_path=self.manifest_path,
                inventory_path=self.inventory_path,
                splits_csv=self.splits_csv,
                original_csv_dir=self.orig_csv_dir,
            )

    def test_resume_preserves_run_id_blocks_config_drift_and_deduplicates(self):
        detector = FakeSealedDetector(lambda call, _img: 0.8 if call <= 64 else None)
        first = run_sealed_test_evaluation(
            repo_root=self.root,
            protocol_path=self.protocol_path,
            manifest_path=self.manifest_path,
            inventory_path=self.inventory_path,
            cache_path=self.cache_path,
            run_state_path=self.run_state_path,
            metrics_path=self.metrics_path,
            predictions_csv_path=self.csv_path,
            report_path=self.report_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
            detector=detector,
            bootstrap_replicates=50,
        )
        run_id = first["run_id"]
        self.assertEqual(first["metrics"]["counts"]["videos_completed"], 16)
        self.assertEqual(first["metrics"]["counts"]["decided_count"], 8)
        self.assertEqual(first["metrics"]["counts"]["inconclusive_count"], 8)
        self.assertEqual(detector.calls, 16 * 8)

        # Simulate interrupted cache containing first 4 entries (with duplicate + truncated line).
        lines = self.cache_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 16)
        partial = "\n".join([lines[2], lines[0], lines[2], lines[1], lines[3], '{"truncated'])
        self.cache_path.write_text(partial, encoding="utf-8")

        resumed_detector = FakeSealedDetector(lambda _call, _img: 0.2)
        resumed = run_sealed_test_evaluation(
            repo_root=self.root,
            protocol_path=self.protocol_path,
            manifest_path=self.manifest_path,
            inventory_path=self.inventory_path,
            cache_path=self.cache_path,
            run_state_path=self.run_state_path,
            metrics_path=self.metrics_path,
            predictions_csv_path=self.csv_path,
            report_path=self.report_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
            detector=resumed_detector,
            bootstrap_replicates=50,
        )
        self.assertEqual(resumed["run_id"], run_id)
        self.assertEqual(resumed_detector.calls, 12 * 8)  # 4 cached, 12 evaluated
        final_lines = [
            json.loads(line) for line in self.cache_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(final_lines), 16)
        self.assertEqual(
            [row["video_id"] for row in final_lines],
            [row["expected_local_relative_path"].split("FaceForensics++_C23/")[1] for row in self.manifest_rows],
        )

        # Changing run_state protocol_sha256 blocks mixed-config resume.
        state = json.loads(self.run_state_path.read_text(encoding="utf-8"))
        state["protocol_sha256"] = "0" * 64
        self.run_state_path.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "refusing to mix configurations on resume"):
            run_sealed_test_evaluation(
                repo_root=self.root,
                protocol_path=self.protocol_path,
                manifest_path=self.manifest_path,
                inventory_path=self.inventory_path,
                cache_path=self.cache_path,
                run_state_path=self.run_state_path,
                metrics_path=self.metrics_path,
                predictions_csv_path=self.csv_path,
                report_path=self.report_path,
                splits_csv=self.splits_csv,
                original_csv_dir=self.orig_csv_dir,
                detector=resumed_detector,
            )

    def test_acceptance_criteria_and_component_bootstrap_determinism(self):
        records = []
        for idx, row in enumerate(self.manifest_rows):
            b_label = int(row["binary_label"])
            method = row["manipulation_method"]
            # Predict all accurately except first original video is INCONCLUSIVE.
            if idx == 6:
                verdict = "INCONCLUSIVE"
                face_score = None
                cov = 0.0
            else:
                verdict = "LIKELY_AUTHENTIC" if b_label == 1 else "POTENTIALLY_MANIPULATED"
                face_score = 0.1 if b_label == 1 else 0.9
                cov = 1.0
            records.append({
                "video_id": row["video_id"],
                "relative_path": row["expected_local_relative_path"],
                "binary_label": b_label,
                "label_name": row["label_name"],
                "manipulation_method": method,
                "split": "test",
                "component_id": row["component_id"],
                "inference_status": "completed",
                "verdict": verdict,
                "reason": "test",
                "scores": {"mean_full_image_fake_score": 0.5, "mean_face_fake_score": face_score},
                "frame_statistics": {
                    "frames_requested": 8,
                    "frames_analyzed": 8,
                    "frames_dropped": 0,
                    "faces_detected": 8 if cov else 0,
                    "usable_face_predictions": 8 if cov else 0,
                    "face_coverage": cov,
                    "frames_without_face": 0 if cov else 8,
                    "frames_face_detection_unavailable": 0,
                    "frames_face_inference_failed": 0,
                },
                "warning_codes": [],
                "inference_time_ms": 100.0,
            })

        metrics = compute_baseline_metrics(records)
        acc = evaluate_acceptance_criteria(metrics, self.protocol, leakage_violations=0)
        self.assertTrue(acc["mandatory_functional_passed"])
        self.assertTrue(acc["aspirational_classification_min_passed"])

        # Force low decision coverage (< 0.90) -> mandatory gate fails.
        records[7]["verdict"] = "INCONCLUSIVE"
        records[7]["scores"]["mean_face_fake_score"] = None
        records[7]["frame_statistics"]["face_coverage"] = 0.0
        metrics_low_cov = compute_baseline_metrics(records)
        acc_low_cov = evaluate_acceptance_criteria(metrics_low_cov, self.protocol, leakage_violations=0)
        self.assertFalse(acc_low_cov["mandatory_functional_passed"])
        self.assertFalse(acc_low_cov["mandatory_functional"]["decision_coverage"]["passed"])

        ci_a = compute_component_bootstrap_cis(records, n_replicates=40, seed=42)
        ci_b = compute_component_bootstrap_cis(records, n_replicates=40, seed=42)
        self.assertEqual(ci_a, ci_b)
        self.assertEqual(ci_a["n_components"], 2)


if __name__ == "__main__":
    unittest.main()
