import csv
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
import torch

from backend.services.inference import EXPERIMENT9_MODEL_PATH
from research.experiment12 import exp12_data as e12
from research.experiment12 import prepare_phase7c_crops as p7c


def _write_test_mp4(path: Path, *, frames: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 128))
    try:
        for i in range(frames):
            img = np.full((128, 128, 3), (30 + i * 5, 80, 140), dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


class Phase7CInfraTests(unittest.TestCase):
    def test_sealed_eval_and_unfamiliar_methods_are_blocked_from_preprocessing(self) -> None:
        sample_row = {
            "partition": "exp12_sealed_eval",
            "video_id": "Face2Face/001_002.mp4",
            "manipulation_method": "Face2Face",
            "component_id": "001_002",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                p7c.preprocess_partition_crops(
                    [sample_row],
                    partition="exp12_sealed_eval",
                    max_frames=16,
                    crop_output_root=root / "crops",
                    repo_root=root,
                )
            with self.assertRaises(ValueError):
                p7c.preprocess_partition_crops(
                    [{**sample_row, "partition": "exp12_train"}],
                    partition="exp12_train",
                    max_frames=12,
                    crop_output_root=root / "crops",
                    repo_root=root,
                )
            with self.assertRaises(ValueError):
                p7c.preprocess_partition_crops(
                    [
                        {
                            "partition": "exp12_train",
                            "video_id": "original/001.mp4",
                            "manipulation_method": "original",
                            "component_id": "001_002",
                        }
                    ],
                    partition="exp12_train",
                    max_frames=12,
                    crop_output_root=root / "crops",
                    repo_root=root,
                    sealed_eval_rows=[sample_row],
                )

    def test_preprocessing_records_no_face_and_decode_failures_without_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_vid = root / "data/experiment12/ff_c23_videos/exp12_train/original/001.mp4"
            bad_vid = root / "data/experiment12/ff_c23_videos/exp12_train/Deepfakes/001_002.mp4"
            _write_test_mp4(good_vid, frames=24)
            bad_vid.parent.mkdir(parents=True, exist_ok=True)
            bad_vid.write_bytes(b"corrupt_not_an_mp4")

            rows = [
                {
                    "partition": "exp12_train",
                    "video_id": "original/001.mp4",
                    "source_video_id": "001",
                    "local_relative_path": good_vid.relative_to(root).as_posix(),
                    "component_id": "001_002",
                    "manipulation_method": "original",
                    "binary_label": "1",
                    "label_name": "real",
                    "actual_sha256": "a" * 64,
                },
                {
                    "partition": "exp12_train",
                    "video_id": "Deepfakes/001_002.mp4",
                    "source_video_id": "001",
                    "local_relative_path": bad_vid.relative_to(root).as_posix(),
                    "component_id": "001_002",
                    "manipulation_method": "Deepfakes",
                    "binary_label": "0",
                    "label_name": "fake",
                    "actual_sha256": "b" * 64,
                },
            ]
            vrows, frows, stats = p7c.preprocess_partition_crops(
                rows,
                partition="exp12_train",
                max_frames=12,
                crop_output_root=root / "data/experiment12/crops",
                repo_root=root,
                max_workers=1,
                progress_every=0,
            )
            self.assertEqual(stats["videos_total"], 2)
            self.assertEqual(stats["decode_failed_videos"], 1)
            self.assertEqual(stats["frames_decoded_total"], 12)
            self.assertEqual(stats["faces_detected_total"], 0)
            self.assertEqual(stats["no_face_frames_total"], 12)
            self.assertTrue(all(f["crop_status"] == "no_face" and f["crop_relative_path"] == "" for f in frows))
            self.assertTrue(any(v["decode_error"] != "" for v in vrows))

    def test_video_level_balanced_sampler_and_augmentation_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            # 4 FF real videos x 6 crops each = 24
            for v in range(4):
                for f in range(6):
                    p = root / f"ff_real_{v}_{f}.png"
                    Image.new("RGB", (64, 64), (20 * v + f, 120, 180)).save(p)
                    records.append(e12.Exp12CropRecord(p, 1, "ff_video", "original", f"original/{v}.mp4", f"c{v}", f))
            # 6 FF fake videos (2 per method) x 6 crops = 36
            for m_idx, method in enumerate(("Deepfakes", "FaceShifter", "FaceSwap")):
                for v in range(2):
                    for f in range(6):
                        p = root / f"ff_{method}_{v}_{f}.png"
                        Image.new("RGB", (64, 64), (200, 30 * m_idx + v, f * 15)).save(p)
                        records.append(e12.Exp12CropRecord(p, 0, "ff_video", method, f"{method}/{v}.mp4", f"c{v}", f))
            # Legacy still crops: 4 real + 4 fake
            for src_idx, (src, lbl) in enumerate([("ffhq", 1), ("wiki", 1), ("stylegan", 0), ("sd15_dff", 0)]):
                for i in range(4):
                    p = root / f"leg_{src}_{i}.png"
                    Image.new("RGB", (64, 64), (src_idx * 40 + i, 50, 90)).save(p)
                    records.append(e12.Exp12CropRecord(p, lbl, "legacy_image", src))

            idx_a, sum_a = e12.build_exp12_epoch_indices(records, epoch=0, seed=42, ff_per_class=6, legacy_per_class=4)
            idx_b, _ = e12.build_exp12_epoch_indices(records, epoch=0, seed=42, ff_per_class=6, legacy_per_class=4)
            self.assertEqual(idx_a, idx_b)
            self.assertEqual(len(idx_a), 20)
            self.assertEqual(sum_a["unique_samples"], 20)
            # Round-robin must cover ALL 4 unique FF real videos before any repeats (max 2 frames per video for 6 draws)
            self.assertEqual(sum_a["unique_ff_real_videos_drawn"], 4)
            self.assertLessEqual(sum_a["max_frames_per_ff_real_video"], 2)
            # Balanced across the 3 FF fake methods (2 each) and 2 legacy real/fake sources (2 each)
            self.assertEqual(sum_a["source_counts"]["Deepfakes"], 2)
            self.assertEqual(sum_a["source_counts"]["FaceShifter"], 2)
            self.assertEqual(sum_a["source_counts"]["FaceSwap"], 2)
            self.assertEqual(sum_a["domain_label_counts"], {"ff_video:0": 6, "ff_video:1": 6, "legacy_image:0": 4, "legacy_image:1": 4})

            # Sampler rejects unfamiliar methods
            with self.assertRaises(ValueError):
                e12.build_exp12_epoch_indices(
                    [e12.Exp12CropRecord(root / "ff_real_0_0.png", 0, "ff_video", "Face2Face", "Face2Face/1.mp4")],
                    epoch=0,
                    ff_per_class=1,
                    legacy_per_class=0,
                )

            # Dataset: augment=False must remain strictly unaugmented and deterministic; augment=True reproducible with seed
            ds_val = e12.Exp12FaceCropsDataset(records[:2], augment=False)
            x1, y1 = ds_val[0]
            x2, y2 = ds_val[0]
            self.assertEqual(y1, 1)
            self.assertEqual(tuple(x1.shape), (3, 224, 224))
            self.assertTrue(torch.equal(x1, x2))

            ds_aug1 = e12.Exp12FaceCropsDataset(records[:2], augment=True, seed=42)
            ds_aug2 = e12.Exp12FaceCropsDataset(records[:2], augment=True, seed=42)
            ax1, _ = ds_aug1[0]
            ax2, _ = ds_aug2[0]
            self.assertTrue(torch.equal(ax1, ax2))

    def test_exp12a_model_builder_sets_freezing_and_bn_without_stepping(self) -> None:
        if not EXPERIMENT9_MODEL_PATH.is_file():
            self.skipTest("Experiment 9 checkpoint not present.")
        model, opt, sched, crit = e12.build_exp12a_model_and_optimizer(device="cpu")
        self.assertFalse(any(p.requires_grad for p in model.features[:-3].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.features[-3:].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))
        self.assertTrue(all(not m.training for m in model.features.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        self.assertEqual([g["lr"] for g in opt.param_groups], [1e-5, 5e-5])
        self.assertEqual(crit.label_smoothing, 0.05)
        self.assertEqual(sched.T_max, 10)

    def test_load_verified_inputs_blocks_cross_partition_and_sealed_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            man7b = root / "research/experiment12/manifests"
            man7b.mkdir(parents=True)
            img_path = root / "data/experiment12/crops/exp12_train/original/crop.png"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (48, 48), (90, 120, 150)).save(img_path)
            from research.video_evaluation.prepare_val_manifest import compute_sha256
            crop_sha = compute_sha256(img_path)

            def write_rows(name: str, fields: list[str], rows: list[dict]) -> None:
                with (man7b / name).open("w", newline="", encoding="utf-8") as h:
                    w = csv.DictWriter(h, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)

            write_rows("ff_c23_exp12_sealed_eval.csv", ["video_id", "component_id", "actual_sha256"], [
                {"video_id": "Face2Face/001_002.mp4", "component_id": "999_998", "actual_sha256": "f" * 64}
            ])
            write_rows("exp12_image_regression_cohort.csv", ["local_relative_path", "sha256"], [
                {"local_relative_path": "data/raw/x.jpg", "sha256": "e" * 64}
            ])
            v_fields = ["video_id", "split", "component_id", "manipulation_method", "binary_label", "label_name", "source_sha256"]
            f_fields = ["record_id", "split", "video_id", "component_id", "manipulation_method", "binary_label", "label_name", "frame_index", "crop_status", "crop_relative_path", "crop_sha256"]
            # Inject train and val sharing component "100_101" -> must raise ValueError
            write_rows("ff_c23_exp12_train_videos.csv", v_fields, [
                {"video_id": "original/100.mp4", "split": "exp12_train", "component_id": "100_101", "manipulation_method": "original", "binary_label": "1", "label_name": "real", "source_sha256": "1" * 64}
            ])
            write_rows("ff_c23_exp12_val_videos.csv", v_fields, [
                {"video_id": "original/101.mp4", "split": "exp12_val", "component_id": "100_101", "manipulation_method": "original", "binary_label": "1", "label_name": "real", "source_sha256": "2" * 64}
            ])
            write_rows("ff_c23_exp12_train_frames.csv", f_fields, [
                {"record_id": "r1", "split": "exp12_train", "video_id": "original/100.mp4", "component_id": "100_101", "manipulation_method": "original", "binary_label": "1", "label_name": "real", "frame_index": "0", "crop_status": "detected", "crop_relative_path": img_path.relative_to(root).as_posix(), "crop_sha256": crop_sha}
            ])
            write_rows("ff_c23_exp12_val_frames.csv", f_fields, [])
            with self.assertRaises(ValueError):
                e12.load_verified_exp12_inputs(repo_root=root, include_legacy_train=False)

    def test_augmentation_is_symmetric_across_real_and_fake_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_real = root / "r.png"
            p_fake = root / "f.png"
            img = Image.new("RGB", (96, 96), (110, 140, 170))
            img.save(p_real)
            img.save(p_fake)
            ds = e12.Exp12FaceCropsDataset(
                [
                    e12.Exp12CropRecord(p_real, 1, "ff_video", "original", "original/1.mp4"),
                    e12.Exp12CropRecord(p_fake, 0, "ff_video", "Deepfakes", "Deepfakes/1_2.mp4"),
                ],
                augment=True,
                seed=77,
            )
            xr, yr = ds[0]
            # Re-create with same seed so class 0 gets identical RNG draws
            ds_fake = e12.Exp12FaceCropsDataset(
                [e12.Exp12CropRecord(p_fake, 0, "ff_video", "Deepfakes", "Deepfakes/1_2.mp4")],
                augment=True,
                seed=77,
            )
            xf, yf = ds_fake[0]
            self.assertEqual((yr, yf), (1, 0))
            self.assertTrue(torch.equal(xr, xf))

