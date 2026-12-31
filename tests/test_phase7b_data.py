import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from research.experiment12 import prepare_phase7b_data as p7b


def _make_mp4_bytes(path: Path, color: tuple[int, int, int], *, frames: int = 4) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    try:
        frame = np.full((64, 64, 3), color, dtype=np.uint8)
        for idx in range(frames):
            f = frame.copy()
            f[:, : (idx + 1) * 8, :] = (255, 255, 255)
            writer.write(f)
    finally:
        writer.release()
    return path.read_bytes()


class Phase7BDataTests(unittest.TestCase):
    def test_deterministic_70_15_15_partition_isolates_historical_and_unfamiliar_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta_dir = root / "data" / "ff_c23_metadata"
            csv_dir = meta_dir / "FaceForensics++_C23" / "csv"
            csv_dir.mkdir(parents=True)
            (root / "data" / "ff_c23_videos" / "FaceForensics++_C23").mkdir(parents=True)
            (root / "research" / "video_evaluation" / "manifests").mkdir(parents=True)
            (root / "research" / "experiment11" / "manifests").mkdir(parents=True)
            (root / "research" / "experiment11" / "results").mkdir(parents=True)

            # Build 20 clean unused components + 1 historical train + 1 historical test + 1 source-ID collision
            splits_rows = []
            f2f_rows = []
            nt_rows = []
            eu2_pairs = []

            def add_comp(a: str, b: str, sp: str):
                comp = "_".join(sorted((a, b)))
                eu2_pairs.append([a, b])
                for cat, lbl, fp in [
                    ("original", "REAL", f"original/{a}.mp4"),
                    ("original", "REAL", f"original/{b}.mp4"),
                    ("Deepfakes", "FAKE", f"Deepfakes/{a}_{b}.mp4"),
                    ("Deepfakes", "FAKE", f"Deepfakes/{b}_{a}.mp4"),
                    ("FaceShifter", "FAKE", f"FaceShifter/{a}_{b}.mp4"),
                    ("FaceShifter", "FAKE", f"FaceShifter/{b}_{a}.mp4"),
                    ("FaceSwap", "FAKE", f"FaceSwap/{a}_{b}.mp4"),
                    ("FaceSwap", "FAKE", f"FaceSwap/{b}_{a}.mp4"),
                ]:
                    splits_rows.append({
                        "file_path": fp, "category": cat, "label": lbl,
                        "split": sp, "component_id": comp, "frame_count": "300", "file_size_mb": "0.001",
                    })
                for stem in (f"{a}_{b}", f"{b}_{a}"):
                    f2f_rows.append({"File Path": f"Face2Face/{stem}.mp4", "Frame Count": "300", "File Size(MB)": "0.001"})
                    nt_rows.append({"File Path": f"NeuralTextures/{stem}.mp4", "Frame Count": "300", "File Size(MB)": "0.001"})

            for i in range(20):
                add_comp(f"{100+2*i:03d}", f"{101+2*i:03d}", "train" if i < 15 else "val")
            # Historical test & historical local train + source-ID collision component
            add_comp("900", "901", "test")
            add_comp("800", "801", "train")
            add_comp("800", "950", "train")  # Shares original 800 -> MUST be excluded!

            splits_csv = meta_dir / "experiment7_splits.csv"
            with splits_csv.open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb"])
                w.writeheader()
                w.writerows(splits_rows)

            with (csv_dir / "Face2Face.csv").open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["File Path", "Frame Count", "File Size(MB)"])
                w.writeheader()
                w.writerows(f2f_rows)

            with (csv_dir / "NeuralTextures.csv").open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["File Path", "Frame Count", "File Size(MB)"])
                w.writeheader()
                w.writerows(nt_rows)

            # Record 800_801 in historical e7_download_manifest
            with (meta_dir / "experiment7_download_manifest.csv").open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["component_id", "file_path"])
                w.writeheader()
                w.writerow({"component_id": "800_801", "file_path": "original/800.mp4"})

            rows1, audit1 = p7b.audit_and_partition_unused_ff_components(
                repo_root=root, splits_csv_path=splits_csv, official_csv_dir=csv_dir, eu2_pairs=eu2_pairs, seed=42
            )
            rows2, _ = p7b.audit_and_partition_unused_ff_components(
                repo_root=root, splits_csv_path=splits_csv, official_csv_dir=csv_dir, eu2_pairs=eu2_pairs, seed=42
            )
            self.assertEqual([r["video_id"] for r in rows1], [r["video_id"] for r in rows2])
            self.assertEqual(audit1["eligible_components_total"], 20)
            self.assertEqual(audit1["partition_component_counts"], {"exp12_train": 14, "exp12_val": 3, "exp12_sealed_eval": 3})
            self.assertTrue(audit1["unfamiliar_methods_restricted_to_sealed_eval"])
            self.assertEqual(audit1["excluded_components_by_reason"]["source_video_id_overlap_with_historical_ff"], 1)
            self.assertEqual(audit1["excluded_components_by_reason"]["historical_sealed_or_reserved_test_component"], 1)
            self.assertEqual(audit1["excluded_components_by_reason"]["historical_manifest_or_local_component"], 1)

            # Verify acquisition + dHash screening via mocked downloader
            staging = root / "_staging"
            def mock_dl(official_rel: str, dest: Path) -> None:
                c_val = abs(hash(official_rel)) % 200 + 20
                payload = _make_mp4_bytes(staging / official_rel.replace("/", "_"), (c_val, (c_val * 2) % 255, 90))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)

            acq = p7b.acquire_ff_prospective_dataset(
                rows1, repo_root=root, max_workers=2, downloader_fn=mock_dl
            )
            self.assertEqual(acq["failed_count"], 0)
            self.assertEqual(acq["downloaded_new"], len(rows1))
            self.assertTrue(all(len(r["actual_sha256"]) == 64 for r in rows1))
            self.assertTrue(all(len(r["midframe_dhash"]) == 16 for r in rows1))

    def test_prospective_image_regression_excludes_used_and_flags_dhash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            used_img = root / "data/raw/real_vs_fake/real-vs-fake/test/real/used.jpg"
            fresh_img = root / "data/raw/real_vs_fake/real-vs-fake/test/real/fresh.jpg"
            dup_hash_img = root / "data/raw/deepfakeface/wiki/wiki/dup.jpg"
            fresh2_img = root / "data/raw/deepfakeface/wiki/wiki/fresh2.jpg"
            for p in (used_img, fresh_img, dup_hash_img, fresh2_img):
                p.parent.mkdir(parents=True, exist_ok=True)

            Image.new("RGB", (32, 32), (10, 20, 30)).save(used_img)
            Image.new("RGB", (32, 32), (10, 20, 30)).save(dup_hash_img)  # same SHA-256 as used_img!
            Image.new("RGB", (32, 32), (200, 120, 40)).save(fresh_img)
            Image.new("RGB", (32, 32), (40, 180, 220)).save(fresh2_img)

            (root / "data/multigenerator").mkdir(parents=True, exist_ok=True)
            with (root / "data/multigenerator/manifest.csv").open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["original_path", "output_path"])
                w.writeheader()
                w.writerow({"original_path": used_img.relative_to(root).as_posix(), "output_path": ""})

            # Inject used_img SHA into v4 manifest so dup_hash_img is also caught by SHA-256!
            from research.video_evaluation.prepare_val_manifest import compute_sha256
            (root / "data/dataset_v4_draft").mkdir(parents=True, exist_ok=True)
            with (root / "data/dataset_v4_draft/manifest.csv").open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["image_path", "sha256"])
                w.writeheader()
                w.writerow({"image_path": "other.jpg", "sha256": compute_sha256(used_img)})

            rows, audit = p7b.reserve_prospective_image_regression_cohort(repo_root=root, per_source_target=5, seed=42)
            picked_paths = {r["local_relative_path"] for r in rows}
            self.assertEqual(picked_paths, {
                "data/raw/real_vs_fake/real-vs-fake/test/real/fresh.jpg",
                "data/raw/deepfakeface/wiki/wiki/fresh2.jpg",
            })
            self.assertEqual(audit["total_images"], 2)


if __name__ == "__main__":
    unittest.main()
