import unittest

from research.experiment12 import run_phase7e_eval as p7e


def _make_vid(vid: str, comp: str, method: str, label: int, verdict: str, score: float | None, lat: float = 100.0) -> dict:
    return {
        "video_id": vid,
        "component_id": comp,
        "manipulation_method": method,
        "binary_label": label,
        "label_name": "real" if label == 1 else "fake",
        "verdict": verdict,
        "mean_face_fake_score_unrounded": score,
        "latency_ms": lat,
    }


class Phase7EEvalTests(unittest.TestCase):
    def test_coverage_aware_metrics_and_subgroup_grouping(self) -> None:
        recs = [
            _make_vid("original/1.mp4", "c1", "original", 1, "LIKELY_AUTHENTIC", 0.2),
            _make_vid("original/2.mp4", "c2", "original", 1, "INCONCLUSIVE", None),
            _make_vid("Deepfakes/1_2.mp4", "c1", "Deepfakes", 0, "POTENTIALLY_MANIPULATED", 0.8),
            _make_vid("Face2Face/1_2.mp4", "c1", "Face2Face", 0, "LIKELY_AUTHENTIC", 0.3),
            _make_vid("NeuralTextures/2_1.mp4", "c2", "NeuralTextures", 0, "POTENTIALLY_MANIPULATED", 0.7),
        ]
        sg = p7e.compute_subgroup_metrics(recs)
        full = sg["full_552_primary"]
        fam = sg["familiar_368_secondary"]
        unfam = sg["unfamiliar_276_secondary"]

        self.assertEqual(full["total_videos"], 5)
        self.assertEqual(full["decided_videos"], 4)
        self.assertEqual(full["inconclusive_videos"], 1)
        self.assertAlmostEqual(full["authentic_recall_cov"]["value"], 0.5)   # 1 / 2
        self.assertAlmostEqual(full["manipulated_recall_cov"]["value"], 2 / 3)
        self.assertAlmostEqual(full["coverage_aware_video_balanced_accuracy"], 0.5 * (0.5 + 2 / 3))
        self.assertAlmostEqual(fam["manipulated_recall_cov"]["value"], 1.0)
        self.assertAlmostEqual(unfam["manipulated_recall_cov"]["value"], 0.5)
        # Usable AUC n=4 (original/2 has None score)
        self.assertEqual(full["roc_auc_all_usable"]["n"], 4)
        self.assertEqual(full["roc_auc_decided"]["n"], 4)

    def test_paired_component_bootstrap_reproducible_and_tracks_ci(self) -> None:
        e9 = []
        e12 = []
        for i in range(10):
            c = f"c{i}"
            e9.append(_make_vid(f"original/{i}.mp4", c, "original", 1, "LIKELY_AUTHENTIC" if i < 6 else "POTENTIALLY_MANIPULATED", 0.3 if i < 6 else 0.7))
            e9.append(_make_vid(f"Deepfakes/{i}.mp4", c, "Deepfakes", 0, "POTENTIALLY_MANIPULATED" if i < 5 else "LIKELY_AUTHENTIC", 0.8 if i < 5 else 0.3))
            e12.append(_make_vid(f"original/{i}.mp4", c, "original", 1, "LIKELY_AUTHENTIC" if i < 9 else "POTENTIALLY_MANIPULATED", 0.2 if i < 9 else 0.6))
            e12.append(_make_vid(f"Deepfakes/{i}.mp4", c, "Deepfakes", 0, "POTENTIALLY_MANIPULATED" if i < 9 else "LIKELY_AUTHENTIC", 0.85 if i < 9 else 0.4))

        b1 = p7e.paired_component_bootstrap(e9, e12, n_replicates=200, seed=42)
        b2 = p7e.paired_component_bootstrap(e9, e12, n_replicates=200, seed=42)
        self.assertEqual(b1, b2)
        self.assertGreater(b1["paired_delta_e12a_minus_e9"]["balanced_accuracy_cov"]["mean"], 0.2)
        self.assertFalse(b1["paired_delta_e12a_minus_e9"]["includes_zero"])

    def test_acceptance_gates_and_scenarios_a_b_c(self) -> None:
        def _fake_sg(bacc: float, real_r: float, fam_f: float, f2f: float, nt: float, cov: float = 1.0, lat_mean: float = 1200.0, lat_p95: float = 2000.0) -> dict:
            full = {
                "total_videos": 552, "completed_videos": 552, "decision_coverage": cov,
                "coverage_aware_video_balanced_accuracy": bacc,
                "authentic_recall_cov": {"value": real_r},
                "per_method_recall": {
                    "Face2Face": {"recall_coverage_aware": f2f},
                    "NeuralTextures": {"recall_coverage_aware": nt},
                },
                "latency_ms": {"mean": lat_mean, "p95": lat_p95},
            }
            fam = {"manipulated_recall_cov": {"value": fam_f}}
            return {"full_552_primary": full, "familiar_368_secondary": fam, "unfamiliar_276_secondary": full}

        e9_sg = _fake_sg(0.68, 0.70, 0.70, 0.50, 0.50)
        e12_pass = _fake_sg(0.75, 0.72, 0.69, 0.58, 0.56)
        e9_img = {"full_image": {"balanced_accuracy": 0.85}}
        e12_img_pass = {"full_image": {"balanced_accuracy": 0.84}}
        e12_img_fail = {"full_image": {"balanced_accuracy": 0.82}}

        ga = p7e.evaluate_final_acceptance_gates(e9_subgroups=e9_sg, e12a_subgroups=e12_pass, e9_image=e9_img, e12a_image=e12_img_pass, leakage_violations=0)
        gb = p7e.evaluate_final_acceptance_gates(e9_subgroups=e9_sg, e12a_subgroups=e12_pass, e9_image=e9_img, e12a_image=e12_img_fail, leakage_violations=0)
        gc = p7e.evaluate_final_acceptance_gates(e9_subgroups=e9_sg, e12a_subgroups=_fake_sg(0.75, 0.72, 0.69, 0.54, 0.60), e9_image=e9_img, e12a_image=e12_img_pass, leakage_violations=0)

        self.assertEqual(ga["scenario"], "Scenario A")
        self.assertEqual(gb["scenario"], "Scenario B")
        self.assertEqual(gc["scenario"], "Scenario C")
        self.assertIn("face2face_recall_cov", gc["failed_video_gates"])

    def test_image_cohort_metrics_and_disagreement(self) -> None:
        rows = [
            {"record_id": "1", "source": "ffhq", "binary_label": 1, "label_name": "real", "full_prediction": "real", "full_fake_probability": 0.1, "face_detected": True, "face_prediction": "real", "face_fake_probability": 0.2},
            {"record_id": "2", "source": "ffhq", "binary_label": 1, "label_name": "real", "full_prediction": "fake", "full_fake_probability": 0.8, "face_detected": True, "face_prediction": "real", "face_fake_probability": 0.3},
            {"record_id": "3", "source": "stylegan", "binary_label": 0, "label_name": "fake", "full_prediction": "fake", "full_fake_probability": 0.9, "face_detected": False, "face_prediction": "", "face_fake_probability": ""},
        ]
        m = p7e.compute_image_cohort_metrics(rows)
        self.assertAlmostEqual(m["full_image"]["authentic_recall"]["value"], 0.5)
        self.assertAlmostEqual(m["full_image"]["manipulated_recall"]["value"], 1.0)
        self.assertAlmostEqual(m["face_detection_coverage"]["coverage"], 2 / 3)
        self.assertAlmostEqual(m["full_vs_face_agreement"]["disagreement_rate"], 0.5)
