import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import cv2
import numpy as np
from PIL import Image

from backend.services.detector import FaceDetection
from backend.services.video_processor import VideoDurationError, extract_video_frames_with_metadata
from research.experiment11 import prepare_exp11_data as prep11
from research.video_evaluation.prepare_val_manifest import compute_sha256


def _make_dummy_mp4(
    path: Path, color: tuple[int, int, int], *, frames: int = 4, fps: float = 10.0
) -> None:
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


class Experiment11DataPrepTests(unittest.TestCase):
    def test_deterministic_component_split_label_mapping_and_leakage_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta_dir = root / "data" / "ff_c23_metadata"
            vid_root = root / "data" / "ff_c23_videos" / "FaceForensics++_C23"
            meta_dir.mkdir(parents=True)

            split_rows = []
            # 6 complete train components + 1 legacy val + 1 sealed test
            comps = [
                ("train", f"c{idx:03d}_9{idx:02d}") for idx in range(6)
            ] + [("val", "v001_v002"), ("test", "t001_t002")]

            for comp_idx, (split_name, comp) in enumerate(comps):
                a, b = comp.split("_")
                entries = [
                    ("original", "REAL", f"original/{a}.mp4"),
                    ("original", "REAL", f"original/{b}.mp4"),
                    ("Deepfakes", "FAKE", f"Deepfakes/{a}_{b}.mp4"),
                    ("Deepfakes", "FAKE", f"Deepfakes/{b}_{a}.mp4"),
                    ("FaceShifter", "FAKE", f"FaceShifter/{a}_{b}.mp4"),
                    ("FaceShifter", "FAKE", f"FaceShifter/{b}_{a}.mp4"),
                    ("FaceSwap", "FAKE", f"FaceSwap/{a}_{b}.mp4"),
                    ("FaceSwap", "FAKE", f"FaceSwap/{b}_{a}.mp4"),
                ]
                for idx, (cat, lbl, fp) in enumerate(entries):
                    split_rows.append(
                        {
                            "file_path": fp,
                            "category": cat,
                            "label": lbl,
                            "split": split_name,
                            "component_id": comp,
                        }
                    )
                    if split_name == "train":
                        _make_dummy_mp4(
                            vid_root / fp,
                            color=(30 * (comp_idx + 1), 25 * (idx + 1), 80 + 15 * comp_idx),
                            frames=3 + (comp_idx % 4),
                        )

            splits_csv = meta_dir / "experiment7_splits.csv"
            with splits_csv.open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["file_path", "category", "label", "split", "component_id"])
                w.writeheader()
                w.writerows(split_rows)

            t1, v1, a1 = prep11.build_ff_c23_exp11_video_split(
                repo_root=root,
                splits_csv_path=splits_csv,
                video_root=root / "data" / "ff_c23_videos",
                seed=42,
                train_component_count=4,
                val_component_count=2,
            )
            t2, v2, a2 = prep11.build_ff_c23_exp11_video_split(
                repo_root=root,
                splits_csv_path=splits_csv,
                video_root=root / "data" / "ff_c23_videos",
                seed=42,
                train_component_count=4,
                val_component_count=2,
            )
            self.assertEqual([r["video_id"] for r in t1], [r["video_id"] for r in t2])
            self.assertEqual([r["video_id"] for r in v1], [r["video_id"] for r in v2])
            self.assertEqual(len(t1), 32)
            self.assertEqual(len(v1), 16)
            self.assertEqual(a1["component_overlap_exp11_train_vs_val"], [])
            self.assertEqual(a1["component_overlap_exp11_vs_legacy_val"], [])
            self.assertEqual(a1["component_overlap_exp11_vs_sealed_test"], [])
            self.assertTrue(all(r["binary_label"] == (1 if r["manipulation_method"] == "original" else 0) for r in t1 + v1))

            # Inject component collision with sealed test and verify rejection
            with splits_csv.open("a", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["file_path", "category", "label", "split", "component_id"])
                w.writerow(
                    {
                        "file_path": "original/c000_dup.mp4",
                        "category": "original",
                        "label": "REAL",
                        "split": "test",
                        "component_id": a1["exp11_train_component_ids"][0],
                    }
                )
            with self.assertRaises(ValueError):
                prep11.build_ff_c23_exp11_video_split(
                    repo_root=root,
                    splits_csv_path=splits_csv,
                    video_root=root / "data" / "ff_c23_videos",
                    seed=42,
                    train_component_count=4,
                    val_component_count=2,
                )

    def test_runtime_crop_extraction_allows_small_multiface_and_logs_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vpath = root / "sample.mp4"
            _make_dummy_mp4(vpath, (50, 100, 150), frames=3)
            recs = [
                {
                    "video_id": "original/sample.mp4",
                    "relative_path": "sample.mp4",
                    "abs_path": vpath,
                    "split": "exp11_train",
                    "component_id": "c1_c2",
                    "manipulation_method": "original",
                    "binary_label": 1,
                    "label_name": "real",
                    "source_sha256": compute_sha256(vpath),
                    "max_frames_target": 3,
                }
            ]

            small_crop = Image.new("RGB", (48, 48), (10, 20, 30))
            side_effects = [
                # Small <96px + multi-face (face_count=2) must NOT be filtered out like E9!
                FaceDetection(face=small_crop, face_count=2, face_box=(1, 2, 48, 48), face_index=0),
                # No face on frame 1 must still be logged cleanly!
                FaceDetection(face=None, face_count=0, face_box=None, face_index=None),
                FaceDetection(face=small_crop, face_count=1, face_box=(2, 3, 48, 48), face_index=0),
            ]
            with mock.patch.object(prep11, "detect_largest_face", side_effect=side_effects):
                vsumm, frows, stats = prep11.extract_runtime_crops_for_videos(
                    recs,
                    crop_output_root=root / "data" / "experiment11" / "crops",
                    repo_root=root,
                    progress_every=0,
                )

            self.assertEqual(stats["frames_decoded_total"], 3)
            self.assertEqual(stats["faces_detected_total"], 2)
            self.assertEqual(stats["missing_face_total"], 1)
            self.assertEqual(vsumm[0]["faces_detected"], 2)
            self.assertEqual(vsumm[0]["missing_face_frames"], 1)
            self.assertEqual([f["crop_status"] for f in frows], ["detected", "no_face", "detected"])
            self.assertEqual(frows[0]["face_count"], 2)
            self.assertEqual(frows[0]["crop_width"], 48)
            self.assertTrue((root / frows[0]["crop_relative_path"]).is_file())

    def test_long_training_clip_sampling_and_cached_crop_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "Deepfakes/423_421.mp4"
            _make_dummy_mp4(path, (20, 40, 60), frames=65, fps=1.0)
            video_id = path.relative_to(root).as_posix()
            record = {
                "video_id": video_id, "relative_path": video_id, "abs_path": path,
                "split": "exp11_train", "component_id": "421_423",
                "manipulation_method": "Deepfakes", "binary_label": 0, "label_name": "fake",
                "source_sha256": compute_sha256(path), "max_frames_target": 12,
            }
            indices = [0, 5, 11, 17, 23, 29, 34, 40, 46, 52, 58, 64]
            with self.assertRaisesRegex(VideoDurationError, "60-second limit"):
                extract_video_frames_with_metadata(path, max_frames=12)

            def sample():
                with mock.patch.object(
                    prep11, "detect_largest_face",
                    return_value=FaceDetection(Image.new("RGB", (12, 15)), 1, (1, 2, 12, 15), 0),
                ):
                    return prep11.extract_runtime_crops_for_videos(
                        [record], crop_output_root=root / "crops", repo_root=root, progress_every=0
                    )

            videos, frames, stats = sample()
            self.assertEqual([row["frame_index"] for row in frames], indices)
            self.assertEqual(stats["faces_detected_total"], 12)
            self.assertEqual(videos[0]["frames_decoded"], len(frames))
            self.assertEqual(len({row["record_id"] for row in frames}), 12)
            for row in frames:
                for field in ("video_id", "split", "component_id", "manipulation_method",
                              "binary_label", "label_name"):
                    self.assertEqual(row[field], record[field])
                self.assertEqual(json.loads(row["face_box"]), [1, 2, 12, 15])
                self.assertEqual((row["crop_width"], row["crop_height"]), (12, 15))
                self.assertEqual(compute_sha256(root / row["crop_relative_path"]), row["crop_sha256"])

            manifest = root / "frames.csv"
            digest = prep11._write_csv(manifest, prep11.FRAME_MANIFEST_FIELDS, frames)
            self.assertEqual(digest, hashlib.sha256(manifest.read_bytes()).hexdigest())
            with manifest.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(list(csv.DictReader(handle)), [
                    {key: str(value) for key, value in row.items()} for row in frames
                ])

            paths = [root / row["crop_relative_path"] for row in frames]
            kept = {p: p.stat().st_mtime_ns for p in paths[1:]}
            paths[0].unlink()
            retried_videos, retried_frames, retried_stats = sample()
            self.assertEqual((retried_videos, retried_frames, retried_stats), (videos, frames, stats))
            self.assertEqual(compute_sha256(paths[0]), frames[0]["crop_sha256"])
            self.assertEqual({p: p.stat().st_mtime_ns for p in kept}, kept)
            self.assertEqual(prep11._write_csv(manifest, prep11.FRAME_MANIFEST_FIELDS, retried_frames), digest)

    def test_celebdf_supplementary_isolation_and_multigen_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Celeb-DF zip with test overlap + YouTube-real + strict disjoint id59/id60
            celeb_dir = root / "data" / "celeb_df_v2"
            celeb_dir.mkdir(parents=True)
            tman = root / "test_man.csv"
            with tman.open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(
                    h,
                    fieldnames=["video_id", "source_subset", "target_subject_id", "source_subject_id", "target_clip_id"],
                )
                w.writeheader()
                w.writerow({
                    "video_id": "Celeb-synthesis/id1_id2_0001.mp4",
                    "source_subset": "Celeb-synthesis",
                    "target_subject_id": "id1",
                    "source_subject_id": "id2",
                    "target_clip_id": "id1_0001",
                })

            mp4_tmp = root / "tiny.mp4"
            _make_dummy_mp4(mp4_tmp, (120, 60, 40), frames=2)
            mp4_bytes = mp4_tmp.read_bytes()
            zpath = celeb_dir / "Celeb-DF-v2.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("Celeb-synthesis/id1_id2_0001.mp4", mp4_bytes)
                zf.writestr("Celeb-real/id1_0001.mp4", mp4_bytes)  # exact source reuse -> EXCLUDE
                zf.writestr("Celeb-synthesis/id59_id1_0000.mp4", mp4_bytes)  # source id1 -> EXCLUDE
                zf.writestr("YouTube-real/00001.mp4", mp4_bytes)  # unverifiable -> EXCLUDE
                zf.writestr("Celeb-real/id59_0000.mp4", mp4_bytes)  # KEEP
                zf.writestr("Celeb-synthesis/id59_id60_0000.mp4", mp4_bytes)  # KEEP

            with mock.patch.object(
                prep11,
                "detect_largest_face",
                return_value=FaceDetection(Image.new("RGB", (64, 64), (1, 2, 3)), 1, (0, 0, 64, 64), 0),
            ):
                m_vids, _, m_audit = prep11.audit_and_stage_celebdf_supplementary_pool(
                    repo_root=root,
                    archive_path=zpath,
                    test_manifest_path=tman,
                    monitor_dir=root / "data" / "experiment11" / "celeb_dev_monitor",
                    crop_output_root=root / "data" / "experiment11" / "crops",
                )
            self.assertEqual([r["video_id"] for r in m_vids], ["Celeb-real/id59_0000.mp4", "Celeb-synthesis/id59_id60_0000.mp4"])
            self.assertFalse(m_audit["governance"]["eligible_for_training"])
            self.assertFalse(m_audit["governance"]["eligible_for_primary_selection"])
            self.assertFalse((root / "data" / "experiment11" / "celeb_dev_monitor" / "YouTube-real" / "00001.mp4").exists())
            self.assertFalse((root / "data" / "experiment11" / "celeb_dev_monitor" / "Celeb-synthesis" / "id59_id1_0000.mp4").exists())

            # 2) Multigenerator duplicate / overlap audit + runtime fallback crop recovery
            mg_dir = root / "data" / "multigenerator"
            (mg_dir / "train" / "real").mkdir(parents=True)
            (mg_dir / "valid" / "real").mkdir(parents=True)
            p_train = mg_dir / "train" / "real" / "a.jpg"
            p_val_dup = mg_dir / "valid" / "real" / "b_dup.jpg"
            p_val_uniq = mg_dir / "valid" / "real" / "c_uniq.jpg"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(p_train)
            Image.new("RGB", (32, 32), (10, 20, 30)).save(p_val_dup)
            Image.new("RGB", (32, 32), (200, 150, 50)).save(p_val_uniq)

            mg_csv = mg_dir / "manifest.csv"
            with mg_csv.open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=["split", "label", "source", "generator", "output_path"])
                w.writeheader()
                w.writerow({"split": "train", "label": "real", "source": "ffhq", "generator": "camera", "output_path": p_train.relative_to(root).as_posix()})
                w.writerow({"split": "valid", "label": "real", "source": "ffhq", "generator": "camera", "output_path": p_val_dup.relative_to(root).as_posix()})
                w.writerow({"split": "valid", "label": "real", "source": "ffhq", "generator": "camera", "output_path": p_val_uniq.relative_to(root).as_posix()})

            with mock.patch.object(
                prep11,
                "detect_largest_face",
                return_value=FaceDetection(Image.new("RGB", (24, 24), (5, 5, 5)), 1, (1, 1, 24, 24), 0),
            ):
                ref_rows, mg_audit = prep11.audit_and_reference_multigenerator_crops(
                    repo_root=root,
                    multigen_manifest_path=mg_csv,
                    e9_crop_cache_dir=root / "empty_e9_cache",
                    fallback_crop_dir=root / "data" / "experiment11" / "crops" / "multigen_missing",
                )
            self.assertEqual(mg_audit["valid_excluded_train_overlap"], 1)
            by_name = {Path(r["image_relative_path"]).name: r for r in ref_rows}
            self.assertTrue(by_name["b_dup.jpg"]["excluded_overlap_or_duplicate"])
            self.assertFalse(by_name["c_uniq.jpg"]["excluded_overlap_or_duplicate"])
            self.assertEqual(by_name["c_uniq.jpg"]["crop_status"], "detected_runtime_recovery")

            # 3) Immutable artifact check rejects tampering
            bad_file = root / "bad.txt"
            bad_file.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                prep11.verify_immutable_artifacts(
                    repo_root=root,
                    artifact_hashes={"bad": ("bad.txt", "0" * 64)},
                )


if __name__ == "__main__":
    unittest.main()
