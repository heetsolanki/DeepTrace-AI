import json
from pathlib import Path
import tempfile
import unittest

from research.video_evaluation.prepare_celebdf_eval import (
    EXPECTED_FF_SEALED_MANIFEST_SHA256,
    EXPECTED_FF_SEALED_METRICS_SHA256,
    EXPECTED_FF_SEALED_PROTOCOL_SHA256,
    PROTOCOL_VERSION,
    parse_celebdf_testing_list,
    prepare_celebdf_cross_domain_evaluation,
)


def _touch_dummy_artifacts(root: Path) -> None:
    (root / "models" / "face_detection").mkdir(parents=True, exist_ok=True)
    (root / "models" / "efficientnet_b0_experiment9_best.pth").write_bytes(b"ckpt")
    (root / "models" / "face_detection" / "yunet.onnx").write_bytes(b"yunet")

    (root / "research" / "video_evaluation" / "configs").mkdir(parents=True, exist_ok=True)
    (root / "research" / "video_evaluation" / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "research" / "video_evaluation" / "results").mkdir(parents=True, exist_ok=True)


class VideoEvalPhase3C1Tests(unittest.TestCase):
    def test_parse_celebdf_testing_list_derives_groupings_and_availability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            celeb_root = root / "data" / "celeb_df_v2"
            (celeb_root / "Celeb-real").mkdir(parents=True)
            (celeb_root / "YouTube-real").mkdir(parents=True)
            (celeb_root / "Celeb-synthesis").mkdir(parents=True)

            # Present only two of the three clips to verify availability reporting
            (celeb_root / "Celeb-real" / "id1_0007.mp4").write_bytes(b"mp4")
            (celeb_root / "Celeb-synthesis" / "id1_id0_0007.mp4").write_bytes(b"mp4")

            test_list = celeb_root / "List_of_testing_videos.txt"
            test_list.write_text(
                "\n".join(
                    [
                        "1 Celeb-real/id1_0007.mp4",
                        "0 Celeb-synthesis/id1_id0_0007.mp4",
                        "1 YouTube-real/00170.mp4",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rows = parse_celebdf_testing_list(
                test_list,
                celebdf_root=celeb_root,
                repo_root=root,
                verify_official_count=False,
            )
            self.assertEqual(len(rows), 3)

            by_id = {row["video_id"]: row for row in rows}
            real_row = by_id["Celeb-real/id1_0007.mp4"]
            self.assertEqual(real_row["binary_label"], 1)
            self.assertEqual(real_row["label_name"], "real")
            self.assertEqual(real_row["target_subject_id"], "id1")
            self.assertEqual(real_row["source_subject_id"], "")
            self.assertEqual(real_row["target_clip_id"], "id1_0007")
            self.assertEqual(real_row["cluster_id"], "celeb:id1")
            self.assertEqual(real_row["availability_status"], "available")

            fake_row = by_id["Celeb-synthesis/id1_id0_0007.mp4"]
            self.assertEqual(fake_row["binary_label"], 0)
            self.assertEqual(fake_row["label_name"], "fake")
            self.assertEqual(fake_row["target_subject_id"], "id1")
            self.assertEqual(fake_row["source_subject_id"], "id0")
            self.assertEqual(fake_row["target_clip_id"], "id1_0007")
            self.assertEqual(fake_row["cluster_id"], "celeb:id1")
            self.assertEqual(fake_row["availability_status"], "available")

            yt_row = by_id["YouTube-real/00170.mp4"]
            self.assertEqual(yt_row["binary_label"], 1)
            self.assertEqual(yt_row["label_name"], "real")
            self.assertEqual(yt_row["cluster_id"], "yt:00170")
            self.assertEqual(yt_row["availability_status"], "not_downloaded")

            with self.assertRaises(ValueError):
                parse_celebdf_testing_list(
                    test_list,
                    celebdf_root=celeb_root,
                    repo_root=root,
                    verify_official_count=True,
                )

    def test_parse_celebdf_testing_list_rejects_invalid_labels_duplicates_and_paths(self) -> None:
        invalid_cases = [
            "0 Celeb-real/id1_0007.mp4\n",
            "1 Celeb-synthesis/id1_id0_0007.mp4\n",
            "0 YouTube-real/00170.mp4\n",
            "1 Celeb-real/id1_0007.mp4\n1 Celeb-real/id1_0007.mp4\n",
            "1 ../Celeb-real/id1_0007.mp4\n",
            "1 Celeb-real/id1_0007.avi\n",
            "2 Celeb-real/id1_0007.mp4\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            celeb_root = Path(tmp)
            test_list = celeb_root / "List_of_testing_videos.txt"
            for payload in invalid_cases:
                test_list.write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_celebdf_testing_list(
                        test_list,
                        celebdf_root=celeb_root,
                        repo_root=celeb_root,
                    )

    def test_prepare_protocol_and_immutable_ff_c23_guard(self) -> None:
        import research.video_evaluation.prepare_celebdf_eval as mod
        from research.video_evaluation.prepare_val_manifest import compute_sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch_dummy_artifacts(root)

            proto_ff = root / "research" / "video_evaluation" / "configs" / "video_eval_e9_sealed_test_v1.json"
            man_ff = root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
            met_ff = root / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_metrics.json"
            proto_ff.write_text('{"ff": 1}\n', encoding="utf-8")
            man_ff.write_text("video_id\n", encoding="utf-8")
            met_ff.write_text('{"metrics": {}}\n', encoding="utf-8")

            orig_hashes = (
                mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                mod.EXPECTED_FF_SEALED_METRICS_SHA256,
            )
            try:
                mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256 = compute_sha256(proto_ff)
                mod.EXPECTED_FF_SEALED_MANIFEST_SHA256 = compute_sha256(man_ff)
                mod.EXPECTED_FF_SEALED_METRICS_SHA256 = compute_sha256(met_ff)

                out_proto = root / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
                out_man = root / "research" / "video_evaluation" / "manifests" / "celebdf_v2_test_manifest.csv"
                out_audit = root / "research" / "video_evaluation" / "results" / "phase3c1_audit.json"

                protocol, audit, rows = prepare_celebdf_cross_domain_evaluation(
                    repo_root=root,
                    celebdf_root=root / "data" / "celeb_df_v2",
                    output_protocol_path=out_proto,
                    output_manifest_path=out_man,
                    output_audit_path=out_audit,
                    verify_binary_hashes=False,
                )
                self.assertIsNone(rows)
                self.assertFalse(out_man.exists())
                self.assertEqual(protocol["protocol_version"], PROTOCOL_VERSION)
                self.assertEqual(protocol["aggregation"]["method"], "mean_face_fake_score")
                self.assertEqual(protocol["aggregation"]["decision_threshold"], 0.5)
                self.assertEqual(protocol["aggregation"]["min_face_coverage"], 0.25)
                self.assertEqual(protocol["aggregation"]["probability_type"], "uncalibrated_softmax")
                self.assertEqual(protocol["sampling"]["max_frames"], 16)
                self.assertTrue(audit["immutable_ff_c23_evidence"]["all_verified"])
                self.assertFalse(audit["local_dataset_status"]["ready_for_inference"])

                # Tampering with FF-C23 metrics file must be rejected
                met_ff.write_text('{"metrics": {"tampered": true}}\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    prepare_celebdf_cross_domain_evaluation(
                        repo_root=root,
                        celebdf_root=root / "data" / "celeb_df_v2",
                        output_protocol_path=out_proto,
                        output_manifest_path=out_man,
                        output_audit_path=out_audit,
                        verify_binary_hashes=False,
                    )
            finally:
                (
                    mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                    mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                    mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                ) = orig_hashes
                self.assertEqual(mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256, EXPECTED_FF_SEALED_PROTOCOL_SHA256)
                self.assertEqual(mod.EXPECTED_FF_SEALED_MANIFEST_SHA256, EXPECTED_FF_SEALED_MANIFEST_SHA256)
                self.assertEqual(mod.EXPECTED_FF_SEALED_METRICS_SHA256, EXPECTED_FF_SEALED_METRICS_SHA256)


if __name__ == "__main__":
    unittest.main()
