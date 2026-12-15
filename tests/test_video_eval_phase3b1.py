import csv
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from research.video_evaluation.acquire_test_dataset import (
    AuthorizationRequiredError,
    build_official_relative_video_path,
    download_test_subset,
    load_official_downloader_spec,
    run_acquisition_workflow,
    validate_downloaded_videos,
    verify_frozen_artifacts,
)
from research.video_evaluation.prepare_test_manifest import (
    PROTOCOL_VERSION,
    prepare_sealed_test_evaluation,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_synthetic_avi(
    path: Path,
    *,
    frame_count: int = 10,
    fps: int = 10,
    brightness_offset: int = 0,
) -> bytes:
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
            val = (index * 20 + brightness_offset) % 255
            writer.write(np.full((32, 32, 3), val, dtype=np.uint8))
    finally:
        writer.release()
    return path.read_bytes()


def _component_rows(id_a: str, id_b: str, split: str) -> list[dict]:
    comp = f"{id_a}_{id_b}"
    return [
        {
            "file_path": f"original/{id_a}.mp4",
            "category": "original",
            "label": "REAL",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"original/{id_b}.mp4",
            "category": "original",
            "label": "REAL",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"Deepfakes/{id_a}_{id_b}.mp4",
            "category": "Deepfakes",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"Deepfakes/{id_b}_{id_a}.mp4",
            "category": "Deepfakes",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"FaceShifter/{id_a}_{id_b}.mp4",
            "category": "FaceShifter",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"FaceShifter/{id_b}_{id_a}.mp4",
            "category": "FaceShifter",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"FaceSwap/{id_a}_{id_b}.mp4",
            "category": "FaceSwap",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
        {
            "file_path": f"FaceSwap/{id_b}_{id_a}.mp4",
            "category": "FaceSwap",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "10",
            "file_size_mb": "0.005",
        },
    ]


class VideoEvalPhase3B1Tests(unittest.TestCase):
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
        for cat, lbl in (
            ("original", "REAL"),
            ("Deepfakes", "FAKE"),
            ("FaceShifter", "FAKE"),
            ("FaceSwap", "FAKE"),
        ):
            _write_csv(
                self.orig_csv_dir / f"{cat}.csv",
                ["File Path", "Label"],
                [
                    {"File Path": r["file_path"], "Label": lbl}
                    for r in self.splits_rows
                    if r["category"] == cat
                ],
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
        self.audit_path = (
            self.root / "research" / "video_evaluation" / "results" / "phase3a_audit.json"
        )
        self.inventory_path = (
            self.root / "data" / "video_evaluation" / "manifests" / "inventory.json"
        )
        self.log_path = self.root / "data" / "video_evaluation" / "manifests" / "dl_log.csv"
        self.report_path = (
            self.root / "research" / "video_evaluation" / "results" / "phase3b1_report.json"
        )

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
            component_count=1,
            seed=42,
            verify_binary_hashes=False,
        )

    def test_authorization_gate_blocks_download_without_confirmation(self):
        mock_dl = mock.Mock()
        with self.assertRaises(AuthorizationRequiredError):
            run_acquisition_workflow(
                repo_root=self.root,
                manifest_path=self.manifest_path,
                protocol_path=self.protocol_path,
                inventory_path=self.inventory_path,
                download_log_path=self.log_path,
                report_path=self.report_path,
                splits_csv=self.splits_csv,
                original_csv_dir=self.orig_csv_dir,
                authorization_confirmed=False,
                verify_only=False,
                downloader_fn=mock_dl,
            )
        mock_dl.assert_not_called()

    def test_frozen_artifact_verification_rejects_tampered_manifest(self):
        rows, _, validation = verify_frozen_artifacts(
            repo_root=self.root,
            manifest_path=self.manifest_path,
            protocol_path=self.protocol_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
        )
        self.assertEqual(len(rows), 8)
        self.assertTrue(validation["passed"])

        self.manifest_path.write_text(
            self.manifest_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Manifest SHA-256 mismatch"):
            verify_frozen_artifacts(
                repo_root=self.root,
                manifest_path=self.manifest_path,
                protocol_path=self.protocol_path,
                splits_csv=self.splits_csv,
                original_csv_dir=self.orig_csv_dir,
            )

    def test_official_relative_path_mapping_matches_ff_structure(self):
        datasets_map = {
            "original": "original_sequences/youtube",
            "Deepfakes": "manipulated_sequences/Deepfakes",
            "FaceShifter": "manipulated_sequences/FaceShifter",
            "FaceSwap": "manipulated_sequences/FaceSwap",
        }
        self.assertEqual(
            build_official_relative_video_path("original", "004", datasets_map),
            "original_sequences/youtube/c23/videos/004.mp4",
        )
        self.assertEqual(
            build_official_relative_video_path("FaceShifter", "004_982", datasets_map),
            "manipulated_sequences/FaceShifter/c23/videos/004_982.mp4",
        )

    def test_authorized_official_download_validates_metadata_and_resumes(self):
        requested_remote_paths = []
        video_bytes_by_stem = {}
        staging = self.root / "_staging"
        for idx, row in enumerate(self.manifest_rows):
            vid_bytes = _write_synthetic_avi(
                staging / f"v_{idx}.avi",
                frame_count=(12 if idx == 0 else 10),
                brightness_offset=idx * 17,
            )
            video_bytes_by_stem[row["video_id"]] = vid_bytes

        def fake_official_fetch(remote_rel_path: str, target_path: Path):
            requested_remote_paths.append(remote_rel_path)
            # Match remote_rel_path back to staged synthetic video bytes.
            method = (
                "original"
                if remote_rel_path.startswith("original_sequences/")
                else remote_rel_path.split("/")[1]
            )
            vid_id = f"{method}/{Path(remote_rel_path).name}"
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(video_bytes_by_stem[vid_id])

        report = run_acquisition_workflow(
            repo_root=self.root,
            manifest_path=self.manifest_path,
            protocol_path=self.protocol_path,
            inventory_path=self.inventory_path,
            download_log_path=self.log_path,
            report_path=self.report_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
            authorization_confirmed=True,
            verify_only=False,
            downloader_fn=fake_official_fetch,
            retry_delay_seconds=0.0,
        )

        self.assertEqual(len(requested_remote_paths), 8)
        self.assertTrue(
            any(p == "original_sequences/youtube/c23/videos/100.mp4" for p in requested_remote_paths)
        )
        self.assertTrue(
            any(p == "manipulated_sequences/Deepfakes/c23/videos/100_101.mp4" for p in requested_remote_paths)
        )
        self.assertEqual(report["download_summary"]["downloaded_count"], 8)
        self.assertEqual(report["download_summary"]["failed_count"], 0)
        vs = report["verification_summary"]
        self.assertTrue(vs["all_verified"])
        self.assertEqual(vs["verified_valid_videos"], 8)
        self.assertEqual(vs["complete_verified_components"], 1)
        self.assertEqual(vs["frame_count_deviations_count"], 1)
        self.assertEqual(vs["frame_count_deviations"][0]["delta"], 2)

        # Resume run: all 8 already exist & pass OpenCV metadata -> 0 new downloads.
        resume_mock = mock.Mock()
        resumed = run_acquisition_workflow(
            repo_root=self.root,
            manifest_path=self.manifest_path,
            protocol_path=self.protocol_path,
            inventory_path=self.inventory_path,
            download_log_path=self.log_path,
            report_path=self.report_path,
            splits_csv=self.splits_csv,
            original_csv_dir=self.orig_csv_dir,
            authorization_confirmed=True,
            verify_only=False,
            downloader_fn=resume_mock,
            retry_delay_seconds=0.0,
        )
        resume_mock.assert_not_called()
        self.assertEqual(resumed["download_summary"]["skipped_existing_count"], 8)
        self.assertTrue(resumed["verification_summary"]["all_verified"])

    def test_duplicate_files_and_failures_are_detected(self):
        duplicate_bytes = _write_synthetic_avi(self.root / "_dup.avi", frame_count=10)
        for idx, row in enumerate(self.manifest_rows):
            dest = self.root / row["expected_local_relative_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if idx in (0, 1):
                dest.write_bytes(duplicate_bytes)
            elif idx == 2:
                dest.write_bytes(b"corrupted non-video")
            else:
                _write_synthetic_avi(dest, frame_count=10, brightness_offset=idx * 23)

        verification = validate_downloaded_videos(self.manifest_rows, repo_root=self.root)
        self.assertFalse(verification["all_verified"])
        self.assertEqual(verification["invalid_count"], 1)
        self.assertEqual(len(verification["duplicate_sha256_groups"]), 1)

    def test_download_retries_and_logs_failures(self):
        attempts = {"count": 0}

        def failing_downloader(_remote_rel_path, _target_path):
            attempts["count"] += 1
            raise RuntimeError("transient network error")

        summary = download_test_subset(
            self.manifest_rows[:5],
            repo_root=self.root,
            download_log_path=self.log_path,
            authorization_confirmed=True,
            downloader_fn=failing_downloader,
            max_retries=2,
            max_consecutive_failures=2,
            retry_delay_seconds=0.0,
        )
        self.assertEqual(attempts["count"], 4)
        self.assertEqual(summary["failed_count"], 2)
        self.assertEqual(summary["downloaded_count"], 0)
        self.assertTrue(summary["aborted_early"])

    def test_real_repo_staged_official_script_and_frozen_artifacts_load(self):
        repo_root = Path(__file__).resolve().parents[1]
        script_path = repo_root / "data" / "ff_c23_metadata" / "download-FaceForensics.py"
        manifest_path = (
            repo_root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
        )
        protocol_path = (
            repo_root / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
        )
        if not script_path.is_file() or not manifest_path.is_file():
            self.skipTest("Staged official downloader or Phase 3A artifacts not present")

        base_url, datasets_map = load_official_downloader_spec(script_path, server="EU")
        self.assertTrue(base_url.startswith("http"))
        for key in ("original", "Deepfakes", "FaceShifter", "FaceSwap"):
            self.assertIn(key, datasets_map)

        rows, protocol, validation = verify_frozen_artifacts(
            repo_root=repo_root,
            manifest_path=manifest_path,
            protocol_path=protocol_path,
            verify_binary_hashes=True,
        )
        self.assertEqual(len(rows), 240)
        self.assertEqual(protocol["protocol_version"], PROTOCOL_VERSION)
        self.assertTrue(validation["passed"])


if __name__ == "__main__":
    unittest.main()
