import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from research.video_evaluation import prepare_celebdf_eval as prep_mod
from research.video_evaluation import run_celebdf_test as celebdf_mod
from research.video_evaluation.prepare_val_manifest import compute_sha256


def _make_tiny_mp4(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 64),
    )
    try:
        frame = np.full((64, 64, 3), color, dtype=np.uint8)
        for _ in range(5):
            writer.write(frame)
    finally:
        writer.release()


def _create_sandbox_fixture(root: Path):
    (root / "models" / "face_detection").mkdir(parents=True, exist_ok=True)
    ckpt = root / "models" / "efficientnet_b0_experiment9_best.pth"
    yunet = root / "models" / "face_detection" / "yunet.onnx"
    ckpt.write_bytes(b"ckpt")
    yunet.write_bytes(b"yunet")

    (root / "research" / "video_evaluation" / "configs").mkdir(parents=True, exist_ok=True)
    (root / "research" / "video_evaluation" / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "research" / "video_evaluation" / "results").mkdir(parents=True, exist_ok=True)
    (root / "data" / "video_evaluation" / "manifests").mkdir(parents=True, exist_ok=True)

    # Immutable FF-C23 reference artifacts
    ff_proto = root / "research" / "video_evaluation" / "configs" / "video_eval_e9_sealed_test_v1.json"
    ff_man = root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
    ff_met = root / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_metrics.json"
    ff_proto.write_text('{"ff": 1}\n', encoding="utf-8")
    ff_man.write_text("video_id\n", encoding="utf-8")
    ff_met.write_text(
        json.dumps(
            {
                "metrics": {
                    "counts": {"videos_completed": 240, "decision_coverage": 0.9958333333333333},
                    "decided_metrics": {
                        "balanced_accuracy": 0.673929,
                        "accuracy": 0.644351,
                        "fake_recall": 0.614525,
                        "real_recall": 0.733333,
                        "macro_f1": 0.614991,
                    },
                    "roc_auc": {
                        "decided_face_score": {"roc_auc_fake": 0.727002},
                        "all_full_image_score": {"roc_auc_fake": 0.516481},
                    },
                    "end_to_end_metrics": {"correct_decision_rate_completed": 0.641667},
                    "latency": {"mean_ms": 2513.564},
                }
            }
        ),
        encoding="utf-8",
    )

    proto = prep_mod.default_celebdf_frozen_protocol()
    proto_path = root / "research" / "video_evaluation" / "configs" / f"{prep_mod.PROTOCOL_VERSION}.json"
    proto_path.write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")

    celeb_root = root / "data" / "celeb_df_v2"
    videos = [
        ("Celeb-real/id1_0001.mp4", "Celeb-real", 1, "real", "id1", "", "id1_0001", "celeb:id1", (20, 100, 180)),
        ("YouTube-real/00001.mp4", "YouTube-real", 1, "real", "", "", "yt:00001", "yt:00001", (40, 150, 90)),
        ("Celeb-synthesis/id1_id2_0001.mp4", "Celeb-synthesis", 0, "fake", "id1", "id2", "id1_0001", "celeb:id1", (180, 40, 60)),
        ("Celeb-synthesis/id3_id1_0002.mp4", "Celeb-synthesis", 0, "fake", "id3", "id1", "id3_0002", "celeb:id3", (210, 80, 30)),
    ]

    man_rows = []
    inv_entries = []
    for rel, subset, bin_lbl, lbl_name, tid, sid, tcid, cid, color in videos:
        vid_path = celeb_root / rel
        _make_tiny_mp4(vid_path, color)
        sha = compute_sha256(vid_path)
        exp_rel = f"data/celeb_df_v2/{rel}"
        method = "Celeb-synthesis" if lbl_name == "fake" else subset
        man_rows.append(
            {
                "video_id": rel,
                "relative_path": rel,
                "source_subset": subset,
                "manipulation_method": method,
                "binary_label": bin_lbl,
                "label_name": lbl_name,
                "target_subject_id": tid,
                "source_subject_id": sid,
                "target_clip_id": tcid,
                "cluster_id": cid,
                "split": "test",
                "expected_local_relative_path": exp_rel,
                "availability_status": "available",
            }
        )
        inv_entries.append(
            {
                "video_id": rel,
                "sha256": sha,
                "compatible_with_60s_limit": True,
                "metadata": {"fps": 10.0, "frame_count": 5, "duration_seconds": 0.5, "width": 64, "height": 64},
            }
        )

    man_path = root / "research" / "video_evaluation" / "manifests" / "celebdf_v2_test_manifest.csv"
    man_sha = prep_mod.write_celebdf_manifest(man_rows, man_path)
    inv_path = root / "data" / "video_evaluation" / "manifests" / "celebdf_v2_acquisition_inventory.json"
    inv_path.write_text(
        json.dumps({"manifest_sha256": man_sha, "inventory": inv_entries}, indent=2),
        encoding="utf-8",
    )

    hashes = {
        "ff_proto": compute_sha256(ff_proto),
        "ff_man": compute_sha256(ff_man),
        "ff_met": compute_sha256(ff_met),
        "cb_proto": compute_sha256(proto_path),
    }
    return proto_path, man_path, inv_path, ff_met, hashes


class VideoEvalPhase3C2BTests(unittest.TestCase):
    def test_preflight_rejects_ff_c23_tampering_and_inventory_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proto_path, man_path, inv_path, ff_met, hashes = _create_sandbox_fixture(root)

            orig = (
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                celebdf_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
            )
            try:
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256 = hashes["ff_proto"]
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256 = hashes["ff_man"]
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256 = hashes["ff_met"]
                celebdf_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256 = hashes["cb_proto"]

                # Baseline valid call succeeds
                rows, _, _ = celebdf_mod.verify_celebdf_eval_inputs(
                    repo_root=root,
                    protocol_path=proto_path,
                    manifest_path=man_path,
                    inventory_path=inv_path,
                    verify_official_count=False,
                    verify_binary_hashes=False,
                )
                self.assertEqual(len(rows), 4)

                # Reject wrong official count when enabled
                with self.assertRaises(ValueError):
                    celebdf_mod.verify_celebdf_eval_inputs(
                        repo_root=root,
                        protocol_path=proto_path,
                        manifest_path=man_path,
                        inventory_path=inv_path,
                        verify_official_count=True,
                        verify_binary_hashes=False,
                    )

                # Tampering with immutable FF-C23 metrics must fail preflight
                ff_met.write_text('{"tampered": true}\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    celebdf_mod.verify_celebdf_eval_inputs(
                        repo_root=root,
                        protocol_path=proto_path,
                        manifest_path=man_path,
                        inventory_path=inv_path,
                        verify_official_count=False,
                        verify_binary_hashes=False,
                    )
            finally:
                (
                    prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                    celebdf_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
                ) = orig

    def test_runner_metrics_inconclusive_resume_and_cluster_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proto_path, man_path, inv_path, ff_met, hashes = _create_sandbox_fixture(root)

            orig = (
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                celebdf_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
            )
            try:
                prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256 = hashes["ff_proto"]
                prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256 = hashes["ff_man"]
                prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256 = hashes["ff_met"]
                celebdf_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256 = hashes["cb_proto"]

                cache_path = root / "data" / "video_evaluation" / "caches" / "cache.jsonl"
                state_path = root / "data" / "video_evaluation" / "caches" / "state.json"
                metrics_path = root / "research" / "video_evaluation" / "results" / "metrics.json"
                csv_path = root / "research" / "video_evaluation" / "results" / "preds.csv"
                report_path = root / "research" / "video_evaluation" / "results" / "rep.md"

                def fake_analyze(video_path, detector, *, threshold, min_face_coverage, max_frames):
                    name = Path(video_path).as_posix()
                    if "Celeb-real/id1_0001.mp4" in name:
                        verdict, f_score, full_score, cov, reason = "LIKELY_AUTHENTIC", 0.2, 0.3, 1.0, "ok"
                    elif "YouTube-real/00001.mp4" in name:
                        verdict, f_score, full_score, cov, reason = "POTENTIALLY_MANIPULATED", 0.6, 0.6, 1.0, "ok"
                    elif "Celeb-synthesis/id1_id2_0001.mp4" in name:
                        verdict, f_score, full_score, cov, reason = "POTENTIALLY_MANIPULATED", 0.9, 0.4, 1.0, "ok"
                    else:
                        # One inconclusive fake clip
                        verdict, f_score, full_score, cov, reason = "INCONCLUSIVE", 0.8, 0.5, 0.1, "Insufficient face coverage."

                    return {
                        "status": "completed",
                        "verdict": verdict,
                        "reason": reason,
                        "scores": {
                            "mean_face_fake_score": f_score,
                            "mean_full_image_fake_score": full_score,
                            "probability_type": "uncalibrated_softmax",
                        },
                        "frame_statistics": {
                            "frames_requested": 16,
                            "frames_analyzed": 5,
                            "frames_dropped": 0,
                            "faces_detected": 5,
                            "usable_face_predictions": 5 if verdict != "INCONCLUSIVE" else 1,
                            "face_coverage": cov,
                            "frames_without_face": 0,
                            "frames_face_detection_unavailable": 0,
                            "frames_face_inference_failed": 0,
                        },
                        "metadata": {"duration_seconds": 0.5},
                        "warning_codes": [],
                        "frames": [],
                    }

                dummy_detector = mock.MagicMock()
                dummy_detector.device = "cpu"
                dummy_detector.model_name = "experiment9"

                with mock.patch.object(celebdf_mod, "analyze_video", side_effect=fake_analyze) as m_an:
                    summary1 = celebdf_mod.run_celebdf_test_evaluation(
                        repo_root=root,
                        protocol_path=proto_path,
                        manifest_path=man_path,
                        inventory_path=inv_path,
                        cache_path=cache_path,
                        run_state_path=state_path,
                        metrics_path=metrics_path,
                        predictions_csv_path=csv_path,
                        report_path=report_path,
                        ff_metrics_path=ff_met,
                        detector=dummy_detector,
                        verify_official_count=False,
                        verify_binary_hashes=False,
                        bootstrap_replicates=50,
                    )
                    self.assertEqual(m_an.call_count, 4)

                # Verify counts, decided vs end-to-end metrics, 2x3 matrix, per-subset, and bootstrap CIs
                counts = summary1["metrics"]["counts"]
                dec = summary1["metrics"]["decided_metrics"]
                e2e = summary1["metrics"]["end_to_end_metrics"]
                self.assertEqual(counts["videos_completed"], 4)
                self.assertEqual(counts["decided_count"], 3)
                self.assertEqual(counts["inconclusive_count"], 1)
                self.assertEqual(dec["confusion_matrix_rows_true_fake_real_cols_pred_fake_real"], [[1, 0], [1, 1]])
                self.assertEqual(summary1["confusion_matrix_with_inconclusive"], [[1, 0, 1], [1, 1, 0]])
                self.assertAlmostEqual(dec["accuracy"], 2 / 3)
                self.assertAlmostEqual(e2e["correct_decision_rate_completed"], 2 / 4)
                self.assertEqual(set(summary1["per_subset"].keys()), {"Celeb-real", "YouTube-real", "Celeb-synthesis"})
                self.assertEqual(summary1["bootstrap_cis"]["n_components"], 3)  # celeb:id1, celeb:id3, yt:00001

                # Inject duplicate cache line and confirm resume preserves run_id without calling analyze_video
                cache_path.write_text(
                    cache_path.read_text(encoding="utf-8") + cache_path.read_text(encoding="utf-8").splitlines()[0] + "\n",
                    encoding="utf-8",
                )
                with mock.patch.object(celebdf_mod, "analyze_video", side_effect=fake_analyze) as m_an2:
                    summary2 = celebdf_mod.run_celebdf_test_evaluation(
                        repo_root=root,
                        protocol_path=proto_path,
                        manifest_path=man_path,
                        inventory_path=inv_path,
                        cache_path=cache_path,
                        run_state_path=state_path,
                        metrics_path=metrics_path,
                        predictions_csv_path=csv_path,
                        report_path=report_path,
                        ff_metrics_path=ff_met,
                        detector=dummy_detector,
                        verify_official_count=False,
                        verify_binary_hashes=False,
                        bootstrap_replicates=50,
                    )
                    self.assertEqual(m_an2.call_count, 0)
                self.assertEqual(summary2["run_id"], summary1["run_id"])
                self.assertEqual(len(cache_path.read_text(encoding="utf-8").splitlines()), 4)
                self.assertEqual(
                    summary2["bootstrap_cis"]["metrics"]["decided_balanced_accuracy"],
                    summary1["bootstrap_cis"]["metrics"]["decided_balanced_accuracy"],
                )

                # Changing run state checksum must block accidental configuration drift
                state = json.loads(state_path.read_text(encoding="utf-8"))
                state["protocol_sha256"] = "0" * 64
                state_path.write_text(json.dumps(state), encoding="utf-8")
                with self.assertRaises(ValueError):
                    celebdf_mod.run_celebdf_test_evaluation(
                        repo_root=root,
                        protocol_path=proto_path,
                        manifest_path=man_path,
                        inventory_path=inv_path,
                        cache_path=cache_path,
                        run_state_path=state_path,
                        metrics_path=metrics_path,
                        predictions_csv_path=csv_path,
                        report_path=report_path,
                        ff_metrics_path=ff_met,
                        detector=dummy_detector,
                        verify_official_count=False,
                        verify_binary_hashes=False,
                        bootstrap_replicates=50,
                    )
            finally:
                (
                    prep_mod.EXPECTED_FF_SEALED_PROTOCOL_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_MANIFEST_SHA256,
                    prep_mod.EXPECTED_FF_SEALED_METRICS_SHA256,
                    celebdf_mod.EXPECTED_CELEBDF_PROTOCOL_SHA256,
                ) = orig


if __name__ == "__main__":
    unittest.main()
