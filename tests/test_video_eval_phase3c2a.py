import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

from research.video_evaluation import extract_celebdf_test as ext_mod
from research.video_evaluation import prepare_celebdf_eval as prep_mod
from research.video_evaluation.prepare_val_manifest import compute_sha256


def _make_synthetic_mp4(path: Path, *, color: tuple[int, int, int], fps: float = 10.0, frames: int = 10) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (64, 64),
    )
    try:
        frame = np.full((64, 64, 3), color, dtype=np.uint8)
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()
    data = path.read_bytes()
    assert len(data) > 0
    return data


class VideoEvalPhase3C2ATests(unittest.TestCase):
    def _setup_sandbox_repo(self, root: Path) -> tuple[dict[str, str], Path]:
        (root / "models" / "face_detection").mkdir(parents=True, exist_ok=True)
        (root / "models" / "efficientnet_b0_experiment9_best.pth").write_bytes(b"ckpt")
        (root / "models" / "face_detection" / "yunet.onnx").write_bytes(b"yunet")
        (root / "research" / "video_evaluation" / "configs").mkdir(parents=True, exist_ok=True)
        (root / "research" / "video_evaluation" / "manifests").mkdir(parents=True, exist_ok=True)
        (root / "research" / "video_evaluation" / "results").mkdir(parents=True, exist_ok=True)

        p_ff = root / "research" / "video_evaluation" / "configs" / "video_eval_e9_sealed_test_v1.json"
        m_ff = root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
        r_ff = root / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_metrics.json"
        p_cb = root / "research" / "video_evaluation" / "configs" / "video_eval_e9_celebdf_v2_v1.json"
        p_ff.write_text('{"ff": 1}\n', encoding="utf-8")
        m_ff.write_text("video_id\n", encoding="utf-8")
        r_ff.write_text('{"metrics": {}}\n', encoding="utf-8")
        p_cb.write_text('{"celebdf": 1}\n', encoding="utf-8")

        hashes = {
            "ff_proto": compute_sha256(p_ff),
            "ff_man": compute_sha256(m_ff),
            "ff_met": compute_sha256(r_ff),
            "cb_proto": compute_sha256(p_cb),
        }
        return hashes, p_cb

    def test_selective_extraction_resume_and_metadata_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes, proto_path = self._setup_sandbox_repo(root)
            celeb_root = root / "data" / "celeb_df_v2"
            celeb_root.mkdir(parents=True, exist_ok=True)
            staging = root / "staging"

            real_bytes = _make_synthetic_mp4(staging / "r1.mp4", color=(20, 120, 200))
            yt_bytes = _make_synthetic_mp4(staging / "yt1.mp4", color=(50, 180, 90))
            fake_bytes = _make_synthetic_mp4(staging / "f1.mp4", color=(200, 40, 60))
            extra_bytes = _make_synthetic_mp4(staging / "extra.mp4", color=(10, 10, 10))

            archive_path = celeb_root / "Celeb-DF-v2.zip"
            test_list_payload = (
                "1 Celeb-real/id1_0007.mp4\n"
                "1 YouTube-real/00170.mp4\n"
                "0 Celeb-synthesis/id1_id0_0007.mp4\n"
            ).encode("utf-8")

            with zipfile.ZipFile(archive_path, "w") as zf:
                zf.writestr("List_of_testing_videos.txt", test_list_payload)
                zf.writestr("Celeb-real/id1_0007.mp4", real_bytes)
                zf.writestr("YouTube-real/00170.mp4", yt_bytes)
                zf.writestr("Celeb-synthesis/id1_id0_0007.mp4", fake_bytes)
                # Non-test videos must NOT be extracted
                zf.writestr("Celeb-real/id99_0001.mp4", extra_bytes)
                zf.writestr("Celeb-synthesis/id99_id1_0001.mp4", extra_bytes)

            orig = (
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                ext_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
            )
            try:
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256 = hashes["ff_proto"]
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256 = hashes["ff_man"]
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256 = hashes["ff_met"]
                ext_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256 = hashes["cb_proto"]

                manifest_out = root / "research" / "video_evaluation" / "manifests" / "celeb.csv"
                inventory_out = root / "data" / "video_evaluation" / "manifests" / "inv.json"
                report_out = root / "research" / "video_evaluation" / "results" / "rep.json"

                report1 = ext_mod.run_celebdf_extraction_and_verification(
                    repo_root=root,
                    celebdf_root=celeb_root,
                    archive_path=archive_path,
                    protocol_path=proto_path,
                    manifest_output_path=manifest_out,
                    inventory_output_path=inventory_out,
                    report_output_path=report_out,
                    verify_official_count=False,
                    verify_binary_hashes=False,
                )

                self.assertEqual(report1["extraction_stats"]["extracted_new"], 3)
                self.assertEqual(report1["extraction_stats"]["reused_existing"], 0)
                self.assertEqual(report1["validation"]["verified_count"], 3)
                self.assertEqual(report1["validation"]["missing_count"], 0)
                self.assertEqual(report1["validation"]["corrupt_count"], 0)
                self.assertEqual(report1["validation"]["duplicate_content_group_count"], 0)
                self.assertTrue(report1["ready_for_phase_3c2b"])
                self.assertTrue((celeb_root / "List_of_testing_videos.txt").is_file())
                self.assertFalse((celeb_root / "Celeb-real" / "id99_0001.mp4").exists())
                self.assertFalse((celeb_root / "Celeb-synthesis" / "id99_id1_0001.mp4").exists())

                # Second run must reuse all 3 extracted files; corrupting 1 triggers re-extraction
                (celeb_root / "YouTube-real" / "00170.mp4").write_bytes(b"corrupt")
                report2 = ext_mod.run_celebdf_extraction_and_verification(
                    repo_root=root,
                    celebdf_root=celeb_root,
                    archive_path=archive_path,
                    protocol_path=proto_path,
                    manifest_output_path=manifest_out,
                    inventory_output_path=inventory_out,
                    report_output_path=report_out,
                    verify_official_count=False,
                    verify_binary_hashes=False,
                )
                self.assertEqual(report2["extraction_stats"]["extracted_new"], 1)
                self.assertEqual(report2["extraction_stats"]["reused_existing"], 2)
                self.assertEqual(report2["validation"]["verified_count"], 3)
                self.assertEqual(report2["validation"]["corrupt_count"], 0)

                # Tampered protocol file must be rejected before extraction
                proto_path.write_text('{"tampered": true}\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    ext_mod.run_celebdf_extraction_and_verification(
                        repo_root=root,
                        celebdf_root=celeb_root,
                        archive_path=archive_path,
                        protocol_path=proto_path,
                        manifest_output_path=manifest_out,
                        inventory_output_path=inventory_out,
                        report_output_path=report_out,
                        verify_official_count=False,
                        verify_binary_hashes=False,
                    )
            finally:
                (
                    prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                    ext_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
                ) = orig

    def test_detects_missing_test_video_and_duration_over_60s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes, proto_path = self._setup_sandbox_repo(root)
            celeb_root = root / "data" / "celeb_df_v2"
            celeb_root.mkdir(parents=True, exist_ok=True)
            staging = root / "staging"

            # 1 fps * 65 frames = 65s synthetic tiny video -> exceeds 60.0s limit cleanly!
            long_bytes = _make_synthetic_mp4(staging / "long.mp4", color=(90, 90, 90), fps=1.0, frames=65)
            archive_path = celeb_root / "Celeb-DF-v2.zip"
            with zipfile.ZipFile(archive_path, "w") as zf:
                zf.writestr("List_of_testing_videos.txt", b"1 YouTube-real/00999.mp4\n")
                zf.writestr("YouTube-real/00999.mp4", long_bytes)

            orig = (
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                ext_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
            )
            try:
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256 = hashes["ff_proto"]
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256 = hashes["ff_man"]
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256 = hashes["ff_met"]
                ext_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256 = hashes["cb_proto"]

                report = ext_mod.run_celebdf_extraction_and_verification(
                    repo_root=root,
                    celebdf_root=celeb_root,
                    archive_path=archive_path,
                    protocol_path=proto_path,
                    manifest_output_path=root / "m.csv",
                    inventory_output_path=root / "inv.json",
                    report_output_path=root / "rep.json",
                    verify_official_count=False,
                    verify_binary_hashes=False,
                )
                self.assertEqual(report["validation"]["verified_count"], 1)
                self.assertEqual(report["validation"]["duration_exceeded_60s_count"], 1)
                self.assertEqual(
                    report["validation"]["duration_exceeded_60s_videos"][0]["video_id"],
                    "YouTube-real/00999.mp4",
                )

                # Missing entry in archive raises FileNotFoundError before extraction
                with zipfile.ZipFile(archive_path, "w") as zf:
                    zf.writestr("List_of_testing_videos.txt", b"1 YouTube-real/00999.mp4\n")
                with self.assertRaises(FileNotFoundError):
                    ext_mod.inspect_celebdf_archive(
                        archive_path,
                        celebdf_root=celeb_root,
                        repo_root=root,
                        verify_official_count=False,
                    )
            finally:
                (
                    prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                    ext_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
                ) = orig


if __name__ == "__main__":
    unittest.main()
