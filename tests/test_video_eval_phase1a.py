import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    build_validation_manifest,
    check_manifest_integrity,
    compute_sha256,
    load_original_ff_labels,
    validate_baseline_config,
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
            frame = np.full((32, 32, 3), index * 25, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class VideoEvalPhase1ATests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        self.checkpoint_path = self.root / "models" / "efficientnet_b0_experiment9_best.pth"
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.write_bytes(b"synthetic-e9-checkpoint")
        self.checkpoint_sha = compute_sha256(self.checkpoint_path)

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
            }),
            encoding="utf-8",
        )

        self.video_root = self.root / "data" / "ff_c23_videos" / "FaceForensics++_C23"
        for rel in (
            "original/001.mp4",
            "Deepfakes/001_002.mp4",
            "FaceSwap/001_002.mp4",
            "FaceShifter/001_002.mp4",
        ):
            _write_synthetic_avi(self.video_root / rel)

        self.splits_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
        self.splits_rows = [
            {
                "file_path": "original/000.mp4",
                "category": "original",
                "label": "REAL",
                "split": "train",
                "component_id": "000_003",
                "frame_count": "10",
                "file_size_mb": "0.1",
            },
            {
                "file_path": "original/001.mp4",
                "category": "original",
                "label": "REAL",
                "split": "val",
                "component_id": "001_002",
                "frame_count": "4",
                "file_size_mb": "0.1",
            },
            {
                "file_path": "Deepfakes/001_002.mp4",
                "category": "Deepfakes",
                "label": "FAKE",
                "split": "val",
                "component_id": "001_002",
                "frame_count": "4",
                "file_size_mb": "0.1",
            },
            {
                "file_path": "FaceSwap/001_002.mp4",
                "category": "FaceSwap",
                "label": "FAKE",
                "split": "val",
                "component_id": "001_002",
                "frame_count": "4",
                "file_size_mb": "0.1",
            },
            {
                "file_path": "FaceShifter/001_002.mp4",
                "category": "FaceShifter",
                "label": "FAKE",
                "split": "val",
                "component_id": "001_002",
                "frame_count": "4",
                "file_size_mb": "0.1",
            },
            {
                "file_path": "original/004.mp4",
                "category": "original",
                "label": "REAL",
                "split": "test",
                "component_id": "004_982",
                "frame_count": "10",
                "file_size_mb": "0.1",
            },
        ]
        _write_csv(
            self.splits_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb"],
            self.splits_rows,
        )

        self.download_manifest_csv = (
            self.root / "data" / "ff_c23_metadata" / "experiment7_download_manifest.csv"
        )
        _write_csv(
            self.download_manifest_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb", "kaggle_path"],
            [
                dict(row, kaggle_path=f"FaceForensics++_C23/{row['file_path']}")
                for row in self.splits_rows
                if row["split"] in {"train", "val"}
            ],
        )

        self.original_csv_dir = (
            self.root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
        )
        for category, label in (
            ("original", "REAL"),
            ("Deepfakes", "FAKE"),
            ("FaceSwap", "FAKE"),
            ("FaceShifter", "FAKE"),
        ):
            _write_csv(
                self.original_csv_dir / f"{category}.csv",
                ["File Path", "Label"],
                [
                    {"File Path": r["file_path"], "Label": label}
                    for r in self.splits_rows
                    if r["category"] == category
                ],
            )

        self.ff_faces_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
        _write_csv(
            self.ff_faces_csv,
            ["source_video", "split", "face_count", "crop_width", "crop_height"],
            [
                {
                    "source_video": "original/001.mp4",
                    "split": "val",
                    "face_count": "1",
                    "crop_width": "120",
                    "crop_height": "140",
                }
            ],
        )

        self.out_manifest = (
            self.root / "research" / "video_evaluation" / "manifests" / "ff_c23_val_manifest.csv"
        )
        self.out_audit = (
            self.root / "research" / "video_evaluation" / "results" / "phase1a_dataset_audit.json"
        )

    def _build(self):
        return build_validation_manifest(
            repo_root=self.root,
            splits_csv=self.splits_csv,
            download_manifest_csv=self.download_manifest_csv,
            original_csv_dir=self.original_csv_dir,
            ff_faces_csv=self.ff_faces_csv,
            video_root=self.video_root,
            output_manifest_path=self.out_manifest,
            output_audit_path=self.out_audit,
            config_path=self.config_path,
            verify_checkpoint_hash=True,
        )

    def test_manifest_construction_is_deterministic_and_excludes_train_and_test(self):
        rows_first, report_first = self._build()
        bytes_first = self.out_manifest.read_bytes()

        rows_second, _ = self._build()
        bytes_second = self.out_manifest.read_bytes()

        self.assertEqual(bytes_first, bytes_second)
        self.assertEqual(len(rows_first), 4)
        self.assertEqual(len(rows_second), 4)
        self.assertTrue(report_first["integrity_checks"]["passed"])
        self.assertEqual(
            [r["video_id"] for r in rows_first],
            [
                "Deepfakes/001_002.mp4",
                "FaceShifter/001_002.mp4",
                "FaceSwap/001_002.mp4",
                "original/001.mp4",
            ],
        )
        self.assertEqual(
            {r["video_id"]: r["binary_label"] for r in rows_first},
            {
                "Deepfakes/001_002.mp4": 0,
                "FaceShifter/001_002.mp4": 0,
                "FaceSwap/001_002.mp4": 0,
                "original/001.mp4": 1,
            },
        )
        self.assertFalse(report_first["leakage_and_isolation"]["subject_disjoint_verified"])
        self.assertTrue(report_first["leakage_and_isolation"]["sealed_test_split_untouched"])
        self.assertEqual(
            report_first["leakage_and_isolation"]["image_training_and_selection_overlap"][
                "e9_val_checkpoint_selection_videos"
            ],
            1,
        )

    def test_missing_and_corrupted_videos_fail_integrity(self):
        (self.video_root / "original" / "001.mp4").unlink()
        (self.video_root / "Deepfakes" / "001_002.mp4").write_bytes(b"corrupted bytes")

        rows, report = self._build()
        self.assertFalse(report["integrity_checks"]["passed"])
        self.assertEqual(len(rows), 4)
        self.assertIn(
            "data/ff_c23_videos/FaceForensics++_C23/original/001.mp4",
            report["integrity_checks"]["missing_files"],
        )
        self.assertTrue(
            any(
                item.startswith("data/ff_c23_videos/FaceForensics++_C23/Deepfakes/001_002.mp4")
                for item in report["integrity_checks"]["unreadable_videos"]
            )
        )

    def test_checksum_mismatch_duplicates_and_leakage_are_detected(self):
        rows, _ = self._build()
        original_labels = load_original_ff_labels(self.original_csv_dir)

        tampered = [dict(r) for r in rows]
        tampered[0]["sha256"] = "0" * 64
        tampered.append(dict(rows[1]))  # duplicate video_id and path
        tampered[1]["binary_label"] = 1  # wrong label for FaceShifter

        leaking_splits = list(self.splits_rows)
        leaking_splits.append({
            "file_path": "original/999.mp4",
            "category": "original",
            "label": "REAL",
            "split": "test",
            "component_id": "001_002",  # overlaps val component
            "frame_count": "5",
            "file_size_mb": "0.1",
        })

        integrity = check_manifest_integrity(
            tampered,
            splits_rows=leaking_splits,
            original_labels=original_labels,
            video_root=self.video_root,
            repo_root=self.root,
            verify_stored_sha256=True,
        )
        self.assertFalse(integrity["passed"])
        self.assertTrue(integrity["checksum_mismatches"])
        self.assertTrue(integrity["duplicate_video_ids"])
        self.assertTrue(integrity["duplicate_paths"])
        self.assertTrue(integrity["invalid_labels"])
        self.assertEqual(integrity["manifest_test_component_overlap"], ["001_002"])

    def test_local_sealed_test_video_triggers_leakage_failure(self):
        rows, _ = self._build()
        original_labels = load_original_ff_labels(self.original_csv_dir)
        _write_synthetic_avi(self.video_root / "original" / "004.mp4")

        integrity = check_manifest_integrity(
            rows,
            splits_rows=self.splits_rows,
            original_labels=original_labels,
            video_root=self.video_root,
            repo_root=self.root,
            verify_stored_sha256=True,
        )
        self.assertFalse(integrity["passed"])
        self.assertEqual(integrity["local_sealed_test_video_count"], 1)

    def test_baseline_config_rejects_checkpoint_hash_mismatch(self):
        validated = validate_baseline_config(self.config_path, repo_root=self.root)
        self.assertEqual(validated["research_id"], "video_eval_e9_baseline")

        bad_config = json.loads(self.config_path.read_text(encoding="utf-8"))
        bad_config["checkpoint_sha256"] = "f" * 64
        self.config_path.write_text(json.dumps(bad_config), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Checkpoint SHA-256 mismatch"):
            validate_baseline_config(self.config_path, repo_root=self.root)

    def test_real_repo_baseline_config_matches_pinned_checkpoint_sha256(self):
        repo_root = Path(__file__).resolve().parents[1]
        real_config = (
            repo_root / "research" / "video_evaluation" / "configs" / "video_eval_e9_baseline.json"
        )
        config = validate_baseline_config(real_config, repo_root=repo_root)
        self.assertEqual(config["checkpoint_sha256"], EXPECTED_CHECKPOINT_SHA256)


if __name__ == "__main__":
    unittest.main()
