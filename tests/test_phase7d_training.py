from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from torch import nn

from backend.services.inference import EXPERIMENT9_MODEL_PATH
from research.experiment12 import exp12_data as e12
from research.experiment12 import train_exp12a as t12


class Phase7DTrainingTests(unittest.TestCase):
    def test_cyclic_sampler_guarantees_full_fake_video_coverage_in_1_5_epochs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            # Scale down 1/10th of real FF++ counts: 42 real vids, 42 per fake method (126 fake), quota 84/class -> 28/method
            # 28/42 = 0.667 -> guaranteed 100% unique fake videos by Epoch 1 (1.5 epochs)!
            for v in range(42):
                for f in range(4):
                    p = root / f"r_{v}_{f}.png"
                    p.write_bytes(b"")
                    records.append(e12.Exp12CropRecord(p, 1, "ff_video", "original", f"original/{v}.mp4", f"c{v}", f))
            for method in ("Deepfakes", "FaceShifter", "FaceSwap"):
                for v in range(42):
                    for f in range(4):
                        p = root / f"{method}_{v}_{f}.png"
                        p.write_bytes(b"")
                        records.append(e12.Exp12CropRecord(p, 0, "ff_video", method, f"{method}/{v}.mp4", f"c{v}", f))
            for src, lbl in (("ffhq", 1), ("wiki", 1), ("stylegan", 0), ("sd15_dff", 0)):
                for i in range(60):
                    p = root / f"{src}_{i}.png"
                    p.write_bytes(b"")
                    records.append(e12.Exp12CropRecord(p, lbl, "legacy_image", src))

            s1 = e12.Exp12CyclicEpochSampler(records, seed=42, ff_per_class=84, legacy_per_class=42)
            s2 = e12.Exp12CyclicEpochSampler(records, seed=42, ff_per_class=84, legacy_per_class=42)

            ep0_a, st0 = s1.sample_epoch(0)
            ep0_b, _ = s2.sample_epoch(0)
            self.assertEqual(ep0_a, ep0_b)
            self.assertEqual(st0["total_samples"], 252)
            self.assertEqual(st0["repeated_samples_in_epoch"], 0)
            self.assertEqual(st0["unique_ff_real_videos_in_epoch"], 42)
            self.assertEqual(st0["unique_ff_fake_videos_in_epoch"], 84)
            self.assertEqual(st0["cumulative_unique_ff_fake_videos"], 84)

            ep1, st1 = s1.sample_epoch(1)
            self.assertEqual(len(ep1), 252)
            self.assertEqual(st1["repeated_samples_in_epoch"], 0)
            # GUARANTEED 100% cumulative unique fake video coverage by Epoch 1!
            self.assertEqual(st1["cumulative_unique_ff_fake_videos"], 126)
            self.assertEqual(st1["cumulative_unique_ff_fake_by_method"], {
                "Deepfakes": 42, "FaceShifter": 42, "FaceSwap": 42
            })
            # Zero repeated frames across Epochs 0 and 1 (only 1-2 frames/vid out of 4 drawn so far)
            self.assertEqual(st1["repeated_samples_vs_prior_epochs"], 0)

    def test_sampler_rejects_unfamiliar_sealed_methods(self) -> None:
        for method in ("Face2Face", "NeuralTextures"):
            with self.assertRaises(ValueError):
                e12.Exp12CyclicEpochSampler(
                    [e12.Exp12CropRecord(Path("x.png"), 0, "ff_video", method, f"{method}/1.mp4")]
                )

    def test_frozen_batchnorm_running_stats_stay_identical_after_forward(self) -> None:
        if not EXPERIMENT9_MODEL_PATH.is_file():
            self.skipTest("Experiment 9 checkpoint not present.")
        model, _, _, _ = e12.build_exp12a_model_and_optimizer(device="cpu")
        self.assertFalse(any(p.requires_grad for p in model.features[:-3].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.features[-3:].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))

        bn_before = {
            name: (m.running_mean.clone(), m.running_var.clone())
            for name, m in model.features.named_modules()
            if isinstance(m, nn.BatchNorm2d)
        }
        model.train()
        e12.freeze_feature_batchnorm_stats(model)
        x = torch.randn(4, 3, 224, 224)
        _ = model(x)
        for name, m in model.features.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                self.assertFalse(m.training)
                self.assertTrue(torch.equal(m.running_mean, bn_before[name][0]))
                self.assertTrue(torch.equal(m.running_var, bn_before[name][1]))

    def test_coverage_aware_video_metrics_count_inconclusive_as_unsuccessful(self) -> None:
        videos = {
            "original/1.mp4": {"component_id": "c1", "manipulation_method": "original", "binary_label": "1", "label_name": "real", "frames_decoded": "4"},
            "original/2.mp4": {"component_id": "c2", "manipulation_method": "original", "binary_label": "1", "label_name": "real", "frames_decoded": "4"},
            "Deepfakes/1_2.mp4": {"component_id": "c1", "manipulation_method": "Deepfakes", "binary_label": "0", "label_name": "fake", "frames_decoded": "4"},
            "FaceSwap/2_1.mp4": {"component_id": "c2", "manipulation_method": "FaceSwap", "binary_label": "0", "label_name": "fake", "frames_decoded": "4"},
        }
        # original/1: 4/4 frames score 0.2 -> LIKELY_AUTHENTIC (correct)
        # original/2: 0/4 frames -> INCONCLUSIVE (unsuccessful for real!)
        # Deepfakes/1_2: 4/4 frames score 0.8 -> POTENTIALLY_MANIPULATED (correct)
        # FaceSwap/2_1: 4/4 frames score 0.3 -> LIKELY_AUTHENTIC (wrong)
        recs = (
            [e12.Exp12CropRecord(Path("a"), 1, "ff_video", "original", "original/1.mp4")] * 4
            + [e12.Exp12CropRecord(Path("b"), 0, "ff_video", "Deepfakes", "Deepfakes/1_2.mp4")] * 4
            + [e12.Exp12CropRecord(Path("c"), 0, "ff_video", "FaceSwap", "FaceSwap/2_1.mp4")] * 4
        )
        scores = [0.2] * 4 + [0.8] * 4 + [0.3] * 4
        m, _ = t12.compute_video_metrics(videos, recs, scores)
        self.assertEqual(m["total_videos"], 4)
        self.assertEqual(m["decided_videos"], 3)
        self.assertEqual(m["inconclusive_videos"], 1)
        self.assertAlmostEqual(m["decision_coverage"], 0.75)
        self.assertAlmostEqual(m["authentic_recall_cov"], 0.50)       # 1 / 2
        self.assertAlmostEqual(m["authentic_recall_decided"], 1.00)   # 1 / 1
        self.assertAlmostEqual(m["manipulated_recall_cov"], 0.50)     # 1 / 2
        self.assertAlmostEqual(m["coverage_aware_video_balanced_accuracy"], 0.50)
        self.assertAlmostEqual(m["decided_only_balanced_accuracy"], 0.75)
        self.assertEqual(m["confusion_matrix_2x3_end_to_end"]["real"]["INCONCLUSIVE"], 1)

    def test_gates_selection_ranking_and_early_stopping(self) -> None:
        e9 = {
            "coverage_aware_video_balanced_accuracy": 0.65,
            "authentic_recall_cov": 0.60,
            "manipulated_recall_cov": 0.70,
        }
        pass_cand = {
            "total_videos": 368, "completed_videos": 368, "decision_coverage": 1.0,
            "coverage_aware_video_balanced_accuracy": 0.72, "authentic_recall_cov": 0.74,
            "manipulated_recall_cov": 0.70, "roc_auc_decided": 0.80,
        }
        fail_auth = {**pass_cand, "authentic_recall_cov": 0.70}
        self.assertTrue(t12.evaluate_development_gates(pass_cand, e9)["eligible"])
        g_fail = t12.evaluate_development_gates(fail_auth, e9)
        self.assertFalse(g_fail["eligible"])
        self.assertIn("authentic_recall_cov_ge_72pct", g_fail["failed_gates"])

        # Ranking favors higher BAcc, then higher AUC, then earliest epoch
        r1 = t12.selection_rank_key(2, {"coverage_aware_video_balanced_accuracy": 0.72, "roc_auc_decided": 0.80})
        r2 = t12.selection_rank_key(4, {"coverage_aware_video_balanced_accuracy": 0.72, "roc_auc_decided": 0.80})
        r3 = t12.selection_rank_key(5, {"coverage_aware_video_balanced_accuracy": 0.72, "roc_auc_decided": 0.82})
        self.assertGreater(r1, r2)
        self.assertGreater(r3, r1)

        # Early stopping patience=3 strictly on bacc_cov
        best, best_ep, wait, stop = t12.update_early_stopping(1, 0.70, -1.0, 0, 0, patience=3)
        self.assertEqual((best_ep, wait, stop), (1, 0, False))
        best, best_ep, wait, stop = t12.update_early_stopping(2, 0.70, best, best_ep, wait, patience=3)
        self.assertEqual((best_ep, wait, stop), (1, 1, False))
        best, best_ep, wait, stop = t12.update_early_stopping(3, 0.69, best, best_ep, wait, patience=3)
        self.assertEqual((best_ep, wait, stop), (1, 2, False))
        best, best_ep, wait, stop = t12.update_early_stopping(4, 0.70, best, best_ep, wait, patience=3)
        self.assertEqual((best_ep, wait, stop), (1, 3, True))
