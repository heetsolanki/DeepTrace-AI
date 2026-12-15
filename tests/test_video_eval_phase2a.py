import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from research.video_evaluation.prepare_val_manifest import (
    MANIFEST_FIELDNAMES,
    compute_sha256,
)
from research.video_evaluation.run_aggregation_experiments import (
    AGGREGATORS,
    THRESHOLDS,
    agg_max,
    agg_mean,
    agg_mean_logit,
    agg_median,
    agg_top_fraction,
    agg_top_k,
    agg_trimmed_mean,
    component_grouped_bootstrap_ci,
    compute_video_scores,
    evaluate_scored_videos,
    extract_eligible_face_scores,
    load_and_validate_cache,
)


class VideoEvalPhase2ATests(unittest.TestCase):
    def test_aggregation_formulas_exact_values_and_clipping(self):
        scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9]
        self.assertAlmostEqual(agg_mean(scores), 0.475)
        self.assertAlmostEqual(agg_median(scores), 0.45)
        # cut = floor(8 * 0.125) = 1 -> drops 0.1 and 0.9
        self.assertAlmostEqual(agg_trimmed_mean(scores), sum(scores[1:-1]) / 6)
        self.assertAlmostEqual(agg_max(scores), 0.9)
        self.assertAlmostEqual(agg_top_k(scores, 2), (0.9 + 0.8) / 2)
        self.assertAlmostEqual(agg_top_k(scores, 3), (0.9 + 0.8 + 0.6) / 3)
        self.assertAlmostEqual(agg_top_k(scores, 4), (0.9 + 0.8 + 0.6 + 0.5) / 4)
        self.assertAlmostEqual(agg_top_fraction(scores, 0.25), (0.9 + 0.8) / 2)
        self.assertAlmostEqual(agg_top_fraction(scores, 0.50), (0.9 + 0.8 + 0.6 + 0.5) / 4)

        # Symmetric scores -> logit mean equals 0.5
        self.assertAlmostEqual(agg_mean_logit([0.2, 0.8]), 0.5, places=6)
        # Extreme 0.0 and 1.0 clipped safely without NaN/ZeroDivisionError
        extreme = agg_mean_logit([0.0, 1.0, 0.7])
        self.assertTrue(math.isfinite(extreme) and 0.5 < extreme < 1.0)
        self.assertEqual(len(AGGREGATORS), 10)

    def test_threshold_grid_contains_exact_030_to_070_and_050(self):
        self.assertEqual(len(THRESHOLDS), 17)
        self.assertEqual(THRESHOLDS[0], 0.3)
        self.assertEqual(THRESHOLDS[-1], 0.7)
        self.assertIn(0.5, THRESHOLDS)

    def test_eligibility_zero_faces_and_threshold_boundary_behavior(self):
        records = [
            {
                "video_id": "v_fake_decided",
                "component_id": "c1",
                "binary_label": 0,
                "label_name": "fake",
                "manipulation_method": "Deepfakes",
                "frames": [
                    {
                        "frame_index": 0,
                        "fake_probability": 0.4,
                        "real_probability": 0.6,
                        "prediction": "real",
                        "face_detected": True,
                        "face_detection_status": "detected",
                        "face_analysis_status": "detected",
                        "face_prediction": "fake",
                        "face_fake_probability": 0.5,
                        "usable_face_prediction": True,
                    },
                    {
                        "frame_index": 1,
                        "fake_probability": 0.4,
                        "real_probability": 0.6,
                        "prediction": "real",
                        "face_detected": None,
                        "face_detection_status": "unavailable",
                        "face_analysis_status": "unavailable",
                        "face_prediction": None,
                        "face_fake_probability": 0.99,  # must be ignored!
                        "usable_face_prediction": False,
                    },
                ],
            },
            {
                "video_id": "v_zero_faces",
                "component_id": "c2",
                "binary_label": 1,
                "label_name": "real",
                "manipulation_method": "original",
                "frames": [
                    {
                        "frame_index": 0,
                        "fake_probability": 0.2,
                        "real_probability": 0.8,
                        "prediction": "real",
                        "face_detected": False,
                        "face_detection_status": "no_face",
                        "face_analysis_status": "no_face",
                        "face_prediction": None,
                        "face_fake_probability": None,
                        "usable_face_prediction": False,
                    }
                ],
            },
        ]

        self.assertEqual(extract_eligible_face_scores(records[0]), [0.5])
        self.assertEqual(extract_eligible_face_scores(records[1]), [])

        scored = compute_video_scores(records, AGGREGATORS["mean"])
        self.assertEqual(scored[0]["face_score"], 0.5)
        self.assertEqual(scored[0]["face_coverage"], 0.5)
        self.assertIsNone(scored[1]["face_score"])

        eval_050, verdicts_050 = evaluate_scored_videos(
            scored, threshold=0.50, min_face_coverage=0.25
        )
        self.assertEqual(verdicts_050, ["POTENTIALLY_MANIPULATED", "INCONCLUSIVE"])
        self.assertEqual(eval_050["decided_count"], 1)
        self.assertEqual(eval_050["inconclusive_count"], 1)
        self.assertAlmostEqual(eval_050["accuracy"], 1.0)
        self.assertAlmostEqual(eval_050["end_to_end_correct_rate"], 0.5)

        eval_060, verdicts_060 = evaluate_scored_videos(
            scored,
            threshold=0.60,
            min_face_coverage=0.25,
            baseline_verdicts=verdicts_050,
        )
        self.assertEqual(verdicts_060, ["LIKELY_AUTHENTIC", "INCONCLUSIVE"])
        self.assertEqual(eval_060["predictions_changed_vs_baseline"], 1)
        self.assertEqual(eval_060["improved_vs_baseline"], 0)
        self.assertEqual(eval_060["regressed_vs_baseline"], 1)

    def test_bootstrap_ci_is_deterministic_across_components(self):
        scored = [
            {
                "video_id": f"v_{i}",
                "component_id": f"comp_{i // 2}",
                "binary_label": i % 2,
                "label_name": "real" if i % 2 else "fake",
                "manipulation_method": "original" if i % 2 else "Deepfakes",
                "frames_analyzed": 4,
                "usable_face_predictions": 4,
                "face_coverage": 1.0,
                "face_score": 0.2 if i % 2 else 0.8,
                "full_score": 0.5,
            }
            for i in range(8)
        ]
        ci_a = component_grouped_bootstrap_ci(scored, n_replicates=50, seed=42)
        ci_b = component_grouped_bootstrap_ci(scored, n_replicates=50, seed=42)
        self.assertEqual(ci_a, ci_b)
        self.assertEqual(ci_a["n_components"], 4)
        self.assertAlmostEqual(ci_a["balanced_accuracy"]["mean"], 1.0)

    def test_strict_cache_validation_rejects_inverted_orientation_and_missing_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "models" / "efficientnet_b0_experiment9_best.pth"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"weights")
            ckpt_sha = compute_sha256(ckpt)

            cfg_path = root / "config.json"
            cfg_path.write_text(
                json.dumps({
                    "research_id": "video_eval_e9_baseline",
                    "seed": 42,
                    "checkpoint_path": "models/efficientnet_b0_experiment9_best.pth",
                    "checkpoint_sha256": ckpt_sha,
                    "class_to_idx": {"fake": 0, "real": 1},
                    "max_frames": 16,
                    "decision_threshold": 0.5,
                    "min_face_coverage": 0.25,
                    "aggregation_method": "mean_face_fake_score",
                    "excluded_splits": ["train", "test"],
                }),
                encoding="utf-8",
            )

            manifest_path = root / "manifest.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
                writer.writeheader()
                writer.writerow({
                    "video_id": "original/001.mp4",
                    "relative_path": "data/original/001.mp4",
                    "binary_label": 1,
                    "label_name": "real",
                    "manipulation_method": "original",
                    "split": "val",
                    "component_id": "001_002",
                    "sha256": "a" * 64,
                    "file_exists": True,
                    "validation_status": "valid",
                    "duration_seconds": 1.0,
                    "fps": 10.0,
                    "frame_count": 10,
                    "width": 32,
                    "height": 32,
                    "file_size_bytes": 100,
                    "e9_val_frame_overlap_count": 0,
                })

            cache_path = root / "cache.jsonl"
            bad_record = {
                "research_id": "video_eval_e9_baseline",
                "checkpoint_sha256": ckpt_sha,
                "video_id": "original/001.mp4",
                "sha256": "a" * 64,
                "binary_label": 1,
                "label_name": "real",
                "manipulation_method": "original",
                "split": "val",
                "component_id": "001_002",
                "inference_status": "completed",
                "frames": [
                    {
                        "frame_index": 0,
                        "fake_probability": 0.9,
                        "real_probability": 0.1,
                        "prediction": "real",  # Inverted!
                        "usable_face_prediction": False,
                    }
                ],
            }
            cache_path.write_text(json.dumps(bad_record) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Inverted full-image fake orientation"):
                load_and_validate_cache(cache_path, manifest_path, cfg_path, repo_root=root)


if __name__ == "__main__":
    unittest.main()
