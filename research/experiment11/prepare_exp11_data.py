"""Phase 4B-1: Leakage-controlled dataset preparation and face-crop caching
for Experiment 11.

Prepares:
1. Deterministic 80/20 component-disjoint split across the 100 local FF-C23
   training components (640 train / 160 val videos), verified disjoint from
   FF-C23 legacy val and sealed test partitions.
2. Runtime-aligned YuNet largest-face crops using backend.services.video_processor
   (12 frames/video for train, 16 frames/video for val) and
   backend.services.detector.detect_largest_face (no single-face or 96px floor).
3. Isolated audit & selective extraction of ONLY the 75 identity-disjoint
   Celeb-DF supplementary monitor clips (id59, id60, id61), excluded from
   training and primary checkpoint selection, with full documentation of
   unverified cross-corpus IMDb-Wiki portrait overlap.
4. Legacy data/multigenerator/ train/valid SHA-256 content-overlap audit and
   YuNet crop-reference verification without altering original images or
   existing manifests.

Strictly protects Experiment 9/10 artifacts and FF-C23/Celeb-DF test results.
Does NOT perform model training, fine-tuning, or test-set inference.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any
import zipfile
import zlib

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import FaceDetectionError, detect_largest_face
from backend.services.video_processor import (
    VideoProcessingError,
    extract_video_frames_with_metadata,
)
from research.video_evaluation.prepare_test_manifest import EXPECTED_YUNET_SHA256
from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_CLASS_TO_IDX,
    compute_sha256,
)


SEED = 42
FF_TRAIN_COMPONENT_COUNT = 80
FF_VAL_COMPONENT_COUNT = 20
FF_TRAIN_FRAMES_PER_VIDEO = 12
FF_VAL_FRAMES_PER_VIDEO = 16
CELEB_MONITOR_FRAMES_PER_VIDEO = 16
E9_CACHE_VERSION = "yunet-score070-nms030-largest-tight-v1"
CELEB_DISJOINT_IDS = frozenset({"id59", "id60", "id61"})

IMMUTABLE_ARTIFACT_HASHES = {
    "experiment9_checkpoint": (
        "models/efficientnet_b0_experiment9_best.pth",
        EXPECTED_CHECKPOINT_SHA256,
    ),
    "experiment10_checkpoint": (
        "models/efficientnet_b0_experiment10_best.pth",
        "86561948adc4dc3b1fe849a5423b3b5b70ff9bc62152d919d87dddd96b13781b",
    ),
    "experiment10_evaluation": (
        "research/experiment10_evaluation.json",
        "7cddc06e1908aa443b9e95ae0941aba44d6e33581c356ac8bf65c457bded0819",
    ),
    "yunet_model": (
        "models/face_detection/yunet.onnx",
        EXPECTED_YUNET_SHA256,
    ),
    "ff_c23_sealed_protocol": (
        "research/video_evaluation/configs/video_eval_e9_sealed_test_v1.json",
        "4d3a77b548bf2971461df7b07c4b690a2adfba58a4c69b5afae96c5a8acd5a02",
    ),
    "ff_c23_sealed_manifest": (
        "research/video_evaluation/manifests/ff_c23_test_subset_manifest.csv",
        "64715a6be78f6ac13a2eb13964be41c9accd0e2cb722af2828d4315194b12651",
    ),
    "ff_c23_sealed_metrics": (
        "research/video_evaluation/results/phase3b2_sealed_test_metrics.json",
        "0db6d14917bebf3dead984eac5745f1951187328ba849e6dc23b4add3ee211b9",
    ),
    "celebdf_frozen_protocol": (
        "research/video_evaluation/configs/video_eval_e9_celebdf_v2_v1.json",
        "8225686cdd500648c4cd6cd0ab8730e1bd4d8b350de4e5d94d3fb8987312c8ec",
    ),
    "celebdf_test_manifest": (
        "research/video_evaluation/manifests/celebdf_v2_test_manifest.csv",
        "d8f6298b530e4c614ebd01768a6d6a476d7c3808b4709af908e3188a32e4c0bb",
    ),
    "celebdf_test_metrics": (
        "research/video_evaluation/results/phase3c2b_celebdf_metrics.json",
        "0da68b62edcb89d126595591ddde96d4a9a46e6bcae9e95716576b2527ee72cc",
    ),
    "ff_c23_splits_csv": (
        "data/ff_c23_metadata/experiment7_splits.csv",
        "15e5c53c431e2d7da7729a165d4762d9c3afcd284609d98c9a48434f8f0e86be",
    ),
    "multigenerator_manifest": (
        "data/multigenerator/manifest.csv",
        "0c823713735500e41eb1e796296048bc31f0e9116697698a46e19a06ced41b56",
    ),
}

FF_CATEGORY_TO_LABEL = {
    "original": (1, "real"),
    "Deepfakes": (0, "fake"),
    "FaceShifter": (0, "fake"),
    "FaceSwap": (0, "fake"),
}

VIDEO_MANIFEST_FIELDS = [
    "video_id",
    "relative_path",
    "split",
    "component_id",
    "manipulation_method",
    "binary_label",
    "label_name",
    "source_sha256",
    "max_frames_target",
    "frames_decoded",
    "frames_dropped",
    "is_partially_decoded",
    "faces_detected",
    "missing_face_frames",
    "face_detection_error_frames",
    "decode_error",
]

FRAME_MANIFEST_FIELDS = [
    "record_id",
    "split",
    "video_id",
    "relative_video_path",
    "component_id",
    "manipulation_method",
    "binary_label",
    "label_name",
    "frame_index",
    "timestamp_seconds",
    "crop_status",
    "face_count",
    "face_box",
    "crop_width",
    "crop_height",
    "crop_relative_path",
    "crop_sha256",
    "error_message",
]

CELEB_MONITOR_VIDEO_FIELDS = [
    "video_id",
    "relative_path",
    "source_subset",
    "target_subject_id",
    "source_subject_id",
    "target_clip_id",
    "binary_label",
    "label_name",
    "source_sha256",
    "eligible_for_training",
    "eligible_for_primary_selection",
    "cross_corpus_portrait_identity_verified",
    "frames_decoded",
    "faces_detected",
    "missing_face_frames",
    "error_message",
]

MULTIGEN_REF_FIELDS = [
    "record_id",
    "split",
    "effective_split",
    "label",
    "binary_label",
    "source",
    "generator",
    "image_relative_path",
    "image_sha256",
    "excluded_overlap_or_duplicate",
    "exclusion_reason",
    "crop_status",
    "crop_relative_path",
    "crop_width",
    "crop_height",
    "crop_sha256",
]


def verify_immutable_artifacts(
    repo_root: Path = ROOT,
    *,
    artifact_hashes: dict[str, tuple[str, str]] = IMMUTABLE_ARTIFACT_HASHES,
) -> dict[str, Any]:
    """Verify frozen models, configs, manifests, and evaluation reports."""
    verified: dict[str, Any] = {}
    for name, (rel_path, expected_sha) in artifact_hashes.items():
        abs_path = repo_root / rel_path
        if not abs_path.is_file():
            raise FileNotFoundError(f"Immutable artifact missing ({name}): {abs_path}")
        actual_sha = compute_sha256(abs_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Immutable artifact hash mismatch for {rel_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        verified[name] = {
            "path": rel_path,
            "sha256": actual_sha,
            "verified": True,
        }
    return verified


def build_ff_c23_exp11_video_split(
    *,
    repo_root: Path = ROOT,
    splits_csv_path: Path | None = None,
    video_root: Path | None = None,
    seed: int = SEED,
    train_component_count: int = FF_TRAIN_COMPONENT_COUNT,
    val_component_count: int = FF_VAL_COMPONENT_COUNT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministically partition the 100 local FF-C23 train components 80/20."""
    splits_csv = splits_csv_path or (
        repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
    )
    vid_root = video_root or (repo_root / "data" / "ff_c23_videos")
    if not splits_csv.is_file():
        raise FileNotFoundError(f"FF-C23 splits CSV missing: {splits_csv}")
    if not vid_root.is_dir():
        raise FileNotFoundError(f"FF-C23 videos directory missing: {vid_root}")

    local_mp4s: dict[str, Path] = {
        "/".join(path.parts[-2:]): path for path in vid_root.rglob("*.mp4")
    }

    split_rows = list(csv.DictReader(splits_csv.open(newline="", encoding="utf-8-sig")))
    legacy_val_components: set[str] = set()
    sealed_test_components: set[str] = set()
    legacy_val_paths: set[str] = set()
    sealed_test_paths: set[str] = set()
    train_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in split_rows:
        fp = row["file_path"].replace("\\", "/").strip()
        comp = row["component_id"].strip()
        orig_split = row["split"].strip()
        cat = row["category"].strip()
        if orig_split == "val":
            legacy_val_components.add(comp)
            legacy_val_paths.add(fp)
        elif orig_split == "test":
            sealed_test_components.add(comp)
            sealed_test_paths.add(fp)
        elif orig_split == "train":
            if fp in local_mp4s:
                local_path = local_mp4s[fp]
                binary_label, label_name = FF_CATEGORY_TO_LABEL[cat]
                expected_label_str = "REAL" if binary_label == 1 else "FAKE"
                if row["label"].strip().upper() != expected_label_str:
                    raise ValueError(f"Label contradiction in splits CSV for {fp}: {row['label']}")
                train_by_comp[comp].append(
                    {
                        "video_id": fp,
                        "relative_path": local_path.relative_to(repo_root).as_posix(),
                        "abs_path": local_path,
                        "component_id": comp,
                        "manipulation_method": cat,
                        "binary_label": binary_label,
                        "label_name": label_name,
                    }
                )
        else:
            raise ValueError(f"Unexpected split in {splits_csv}: {orig_split!r}")

    if legacy_val_components & sealed_test_components:
        raise ValueError("Legacy FF val and test splits share components.")

    available_train_comps = sorted(train_by_comp)
    expected_total_comps = train_component_count + val_component_count
    if len(available_train_comps) != expected_total_comps:
        raise ValueError(
            f"Expected {expected_total_comps} local FF-C23 train components, "
            f"found {len(available_train_comps)}."
        )

    for comp in available_train_comps:
        items = train_by_comp[comp]
        if comp in legacy_val_components or comp in sealed_test_components:
            raise ValueError(f"Train component leaks into legacy val/test: {comp}")
        if len(items) != 8:
            raise ValueError(f"Incomplete FF-C23 component {comp}: expected 8 videos, got {len(items)}")
        method_counts = Counter(item["manipulation_method"] for item in items)
        if dict(method_counts) != {"original": 2, "Deepfakes": 2, "FaceShifter": 2, "FaceSwap": 2}:
            raise ValueError(f"Unbalanced methods in component {comp}: {dict(method_counts)}")

    shuffled_comps = list(available_train_comps)
    random.Random(seed).shuffle(shuffled_comps)
    train_comps = sorted(shuffled_comps[:train_component_count])
    val_comps = sorted(shuffled_comps[train_component_count:])

    train_videos: list[dict[str, Any]] = []
    val_videos: list[dict[str, Any]] = []
    seen_sha_train: set[str] = set()
    seen_sha_val: set[str] = set()

    for split_name, comp_list, out_list, max_f in (
        ("exp11_train", train_comps, train_videos, FF_TRAIN_FRAMES_PER_VIDEO),
        ("exp11_val", val_comps, val_videos, FF_VAL_FRAMES_PER_VIDEO),
    ):
        for comp in comp_list:
            for item in sorted(train_by_comp[comp], key=lambda x: x["video_id"]):
                if item["video_id"] in legacy_val_paths or item["video_id"] in sealed_test_paths:
                    raise ValueError(f"File path leakage detected: {item['video_id']}")
                sha = compute_sha256(item["abs_path"])
                if split_name == "exp11_train":
                    seen_sha_train.add(sha)
                else:
                    seen_sha_val.add(sha)
                out_list.append(
                    {
                        **item,
                        "split": split_name,
                        "source_sha256": sha,
                        "max_frames_target": max_f,
                    }
                )

    cross_sha = seen_sha_train & seen_sha_val
    if cross_sha:
        raise ValueError(f"Identical video SHA-256 found across train and val splits: {len(cross_sha)}")

    audit = {
        "seed": seed,
        "local_train_components_total": len(available_train_comps),
        "exp11_train_components": len(train_comps),
        "exp11_val_components": len(val_comps),
        "exp11_train_component_ids": train_comps,
        "exp11_val_component_ids": val_comps,
        "exp11_train_videos": len(train_videos),
        "exp11_val_videos": len(val_videos),
        "train_method_counts": dict(sorted(Counter(r["manipulation_method"] for r in train_videos).items())),
        "val_method_counts": dict(sorted(Counter(r["manipulation_method"] for r in val_videos).items())),
        "train_label_counts": dict(sorted(Counter(r["label_name"] for r in train_videos).items())),
        "val_label_counts": dict(sorted(Counter(r["label_name"] for r in val_videos).items())),
        "component_overlap_exp11_train_vs_val": sorted(set(train_comps) & set(val_comps)),
        "component_overlap_exp11_vs_legacy_val": sorted((set(train_comps) | set(val_comps)) & legacy_val_components),
        "component_overlap_exp11_vs_sealed_test": sorted((set(train_comps) | set(val_comps)) & sealed_test_components),
        "duplicate_video_sha256_train_vs_val": len(cross_sha),
    }
    return train_videos, val_videos, audit


def _atomic_save_png(image: Image.Image, dest_path: Path) -> str:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return compute_sha256(dest_path)
    with tempfile.NamedTemporaryFile(
        dir=dest_path.parent,
        prefix=f".{dest_path.stem}_",
        suffix=".png",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        image.save(tmp_path, format="PNG")
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return compute_sha256(dest_path)


def extract_runtime_crops_for_videos(
    video_records: list[dict[str, Any]],
    *,
    crop_output_root: Path,
    repo_root: Path = ROOT,
    default_split_key: str = "split",
    progress_every: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Extract runtime-aligned YuNet face crops without E9 single-face or 96px filters."""
    video_summary_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []

    frames_decoded_total = 0
    frames_dropped_total = 0
    partial_decode_videos = 0
    faces_detected_total = 0
    missing_face_total = 0
    face_error_total = 0
    decode_failed_videos = 0

    for idx, vrec in enumerate(video_records, start=1):
        split_name = str(vrec.get(default_split_key, "unknown"))
        video_id = str(vrec["video_id"])
        abs_path = Path(vrec["abs_path"])
        max_frames = int(vrec["max_frames_target"])
        comp_id = str(vrec.get("component_id") or vrec.get("target_subject_id") or "")
        method = str(vrec.get("manipulation_method") or vrec.get("source_subset") or "")
        vid_slug = hashlib.sha256(f"{split_name}|{video_id}".encode("utf-8")).hexdigest()[:12]
        vid_stem = Path(video_id).stem

        faces_detected = 0
        missing_face_frames = 0
        face_err_frames = 0
        decoded_count = 0
        dropped_count = 0
        partially_decoded = False
        decode_error_msg = ""

        try:
            extraction = extract_video_frames_with_metadata(
                abs_path,
                max_frames=max_frames,
                enforce_duration_limit=(split_name != "exp11_train"),
            )
            decoded_count = extraction.decoded_frame_count
            dropped_count = extraction.dropped_frame_count
            partially_decoded = extraction.is_partially_decoded
            frames_decoded_total += decoded_count
            frames_dropped_total += dropped_count
            if partially_decoded:
                partial_decode_videos += 1

            for frame in extraction.frames:
                crop_rel = ""
                crop_sha = ""
                crop_w = ""
                crop_h = ""
                face_box_str = ""
                face_count = 0
                err_msg = ""

                try:
                    det = detect_largest_face(frame.image)
                    face_count = det.face_count
                    if det.face is not None and det.face_box is not None:
                        faces_detected += 1
                        faces_detected_total += 1
                        crop_status = "detected"
                        face_box_str = json.dumps(list(det.face_box))
                        crop_w, crop_h = det.face.size
                        crop_dest = (
                            crop_output_root
                            / split_name
                            / method
                            / f"{vid_stem}_{vid_slug}_f{frame.frame_index:04d}.png"
                        )
                        crop_sha = _atomic_save_png(det.face, crop_dest)
                        crop_rel = crop_dest.relative_to(repo_root).as_posix()
                    else:
                        missing_face_frames += 1
                        missing_face_total += 1
                        crop_status = "no_face"
                except FaceDetectionError as error:
                    face_err_frames += 1
                    face_error_total += 1
                    crop_status = "face_detection_error"
                    err_msg = str(error)

                ts = "" if frame.timestamp_seconds is None else frame.timestamp_seconds
                frame_rows.append(
                    {
                        "record_id": f"{split_name}:{video_id}:f{frame.frame_index}",
                        "split": split_name,
                        "video_id": video_id,
                        "relative_video_path": vrec["relative_path"],
                        "component_id": comp_id,
                        "manipulation_method": method,
                        "binary_label": vrec["binary_label"],
                        "label_name": vrec["label_name"],
                        "frame_index": frame.frame_index,
                        "timestamp_seconds": ts,
                        "crop_status": crop_status,
                        "face_count": face_count,
                        "face_box": face_box_str,
                        "crop_width": crop_w,
                        "crop_height": crop_h,
                        "crop_relative_path": crop_rel,
                        "crop_sha256": crop_sha,
                        "error_message": err_msg,
                    }
                )
        except VideoProcessingError as error:
            decode_failed_videos += 1
            decode_error_msg = str(error)

        video_summary_rows.append(
            {
                **{k: v for k, v in vrec.items() if k != "abs_path"},
                "frames_decoded": decoded_count,
                "frames_dropped": dropped_count,
                "is_partially_decoded": partially_decoded,
                "faces_detected": faces_detected,
                "missing_face_frames": missing_face_frames,
                "face_detection_error_frames": face_err_frames,
                "decode_error": decode_error_msg,
            }
        )
        if progress_every and (idx % progress_every == 0 or idx == len(video_records)):
            print(
                f"  [{split_name}] {idx}/{len(video_records)} videos | "
                f"detected={faces_detected_total} no_face={missing_face_total} err={face_error_total}"
            )

    stats = {
        "videos_total": len(video_records),
        "decode_failed_videos": decode_failed_videos,
        "partial_decode_videos": partial_decode_videos,
        "frames_decoded_total": frames_decoded_total,
        "frames_dropped_total": frames_dropped_total,
        "faces_detected_total": faces_detected_total,
        "missing_face_total": missing_face_total,
        "face_error_total": face_error_total,
        "crop_extraction_rate": (
            faces_detected_total / frames_decoded_total if frames_decoded_total else 0.0
        ),
    }
    return video_summary_rows, frame_rows, stats


def audit_and_stage_celebdf_supplementary_pool(
    *,
    repo_root: Path = ROOT,
    archive_path: Path | None = None,
    test_manifest_path: Path | None = None,
    monitor_dir: Path | None = None,
    crop_output_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Audit the 75 id59/id60/id61 Celeb-DF clips, extract ONLY those 75 into
    an isolated supplementary monitor pool, and exclude all other 5,936 clips.
    """
    arch = archive_path or (repo_root / "data" / "celeb_df_v2" / "Celeb-DF-v2.zip")
    tman = test_manifest_path or (
        repo_root / "research" / "video_evaluation" / "manifests" / "celebdf_v2_test_manifest.csv"
    )
    mon_root = monitor_dir or (repo_root / "data" / "experiment11" / "celeb_dev_monitor")
    crop_root = crop_output_root or (repo_root / "data" / "experiment11" / "crops")

    if not arch.is_file():
        raise FileNotFoundError(f"Celeb-DF archive missing: {arch}")
    if not tman.is_file():
        raise FileNotFoundError(f"Celeb-DF test manifest missing: {tman}")

    test_rows = list(csv.DictReader(tman.open(newline="", encoding="utf-8-sig")))
    test_video_ids = {r["video_id"] for r in test_rows}
    test_target_ids = {r["target_subject_id"] for r in test_rows if r["target_subject_id"]}
    test_source_ids = {r["source_subject_id"] for r in test_rows if r["source_subject_id"]}
    test_all_celeb_ids = test_target_ids | test_source_ids
    test_target_clips = {r["target_clip_id"] for r in test_rows if r["target_clip_id"]}

    if CELEB_DISJOINT_IDS & test_all_celeb_ids:
        raise AssertionError("Disjoint Celeb-DF IDs overlap test identities!")

    # Verify portrait manifests have no identifiable Celeb-DF filenames
    portrait_matches = []
    for rel_manifest in (
        "data/multigenerator/manifest.csv",
        "data/finetuning/manifest.csv",
        "data/ff_c23_metadata/experiment7_faces.csv",
    ):
        p = repo_root / rel_manifest
        if p.is_file():
            txt = p.read_text(encoding="utf-8-sig", errors="ignore").lower()
            if "celeb-df" in txt or "celeb-real" in txt or "celeb-synthesis" in txt:
                portrait_matches.append(rel_manifest)

    excluded_counts: Counter[str] = Counter()
    selected_members: list[dict[str, Any]] = []

    with zipfile.ZipFile(arch, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".mp4"):
                continue
            rel = info.filename.replace("\\", "/").lstrip("/")
            if rel in test_video_ids:
                excluded_counts["official_test_split"] += 1
                continue

            sub, fname = rel.split("/", 1)
            stem = Path(fname).stem
            if sub == "YouTube-real":
                excluded_counts["youtube_real_unverifiable_channel_or_speaker"] += 1
                continue
            if sub == "Celeb-real":
                tid, clip = stem.split("_")
                tclip = f"{tid}_{clip}"
                if tclip in test_target_clips:
                    excluded_counts["celeb_real_exact_test_source_clip_reuse"] += 1
                    continue
                if tid not in CELEB_DISJOINT_IDS:
                    excluded_counts["celeb_real_shares_test_celebrity_identity"] += 1
                    continue
                selected_members.append(
                    {
                        "video_id": rel,
                        "source_subset": sub,
                        "target_subject_id": tid,
                        "source_subject_id": "",
                        "target_clip_id": tclip,
                        "binary_label": 1,
                        "label_name": "real",
                        "zip_size": info.file_size,
                        "zip_crc": info.CRC & 0xFFFFFFFF,
                    }
                )
            elif sub == "Celeb-synthesis":
                tid, sid, clip = stem.split("_")
                tclip = f"{tid}_{clip}"
                if tclip in test_target_clips:
                    excluded_counts["celeb_synth_exact_test_source_clip_reuse"] += 1
                    continue
                if tid not in CELEB_DISJOINT_IDS or sid not in CELEB_DISJOINT_IDS:
                    excluded_counts["celeb_synth_shares_test_target_or_source_id"] += 1
                    continue
                selected_members.append(
                    {
                        "video_id": rel,
                        "source_subset": sub,
                        "target_subject_id": tid,
                        "source_subject_id": sid,
                        "target_clip_id": tclip,
                        "binary_label": 0,
                        "label_name": "fake",
                        "zip_size": info.file_size,
                        "zip_crc": info.CRC & 0xFFFFFFFF,
                    }
                )

        selected_members.sort(key=lambda x: x["video_id"])
        for item in selected_members:
            dest = mon_root / item["video_id"]
            if not (dest.is_file() and dest.stat().st_size == item["zip_size"]):
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(item["video_id"], "r") as src:
                    data = src.read()
                if len(data) != item["zip_size"] or (zlib.crc32(data) & 0xFFFFFFFF) != item["zip_crc"]:
                    raise RuntimeError(f"CRC mismatch extracting supplementary clip {item['video_id']}")
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                    tmp.write(data)
                os.replace(tmp_path, dest)
            item["abs_path"] = dest
            item["relative_path"] = dest.relative_to(repo_root).as_posix()
            item["source_sha256"] = compute_sha256(dest)
            item["split"] = "celeb_dev_monitor"
            item["component_id"] = f"celeb:{item['target_subject_id']}"
            item["manipulation_method"] = item["source_subset"]
            item["max_frames_target"] = CELEB_MONITOR_FRAMES_PER_VIDEO

    vid_summaries, frame_rows, crop_stats = extract_runtime_crops_for_videos(
        selected_members,
        crop_output_root=crop_root,
        repo_root=repo_root,
        progress_every=25,
    )

    monitor_video_rows: list[dict[str, Any]] = []
    for raw_item, vsumm in zip(selected_members, vid_summaries):
        monitor_video_rows.append(
            {
                "video_id": raw_item["video_id"],
                "relative_path": raw_item["relative_path"],
                "source_subset": raw_item["source_subset"],
                "target_subject_id": raw_item["target_subject_id"],
                "source_subject_id": raw_item["source_subject_id"],
                "target_clip_id": raw_item["target_clip_id"],
                "binary_label": raw_item["binary_label"],
                "label_name": raw_item["label_name"],
                "source_sha256": raw_item["source_sha256"],
                # Strictly separated from training and primary selection
                "eligible_for_training": False,
                "eligible_for_primary_selection": False,
                "cross_corpus_portrait_identity_verified": False,
                "frames_decoded": vsumm["frames_decoded"],
                "faces_detected": vsumm["faces_detected"],
                "missing_face_frames": vsumm["missing_face_frames"],
                "error_message": vsumm["decode_error"],
            }
        )

    audit = {
        "disjoint_celebrity_ids": sorted(CELEB_DISJOINT_IDS),
        "selected_monitor_videos": len(monitor_video_rows),
        "selected_subset_counts": dict(sorted(Counter(r["source_subset"] for r in monitor_video_rows).items())),
        "selected_label_counts": dict(sorted(Counter(r["label_name"] for r in monitor_video_rows).items())),
        "excluded_non_test_counts": dict(sorted(excluded_counts.items())),
        "excluded_non_test_total": sum(excluded_counts.values()),
        "overlap_checks": {
            "celebdf_test_target_id_overlap": [],
            "celebdf_test_source_id_overlap": [],
            "celebdf_test_source_clip_reuse": [],
            "portrait_manifest_filename_matches": portrait_matches,
            "cross_corpus_imdb_wiki_ffhq_identity_verified": False,
        },
        "governance": {
            "eligible_for_training": False,
            "eligible_for_primary_selection": False,
            "representative_cross_domain_benchmark": False,
            "rationale": (
                "All 75 clips (id59, id60, id61) have zero known target/source identity or "
                "source-clip overlap with the 518-video Celeb-DF official test split; all 5,936 "
                "other non-test clips were excluded and left unextracted. However, cross-corpus "
                "celebrity identity overlap with IMDb-Wiki/FFHQ static portraits in Experiment 9 "
                "cannot be excluded due to anonymized Celeb-DF IDs, and 3 celebrities cannot form a "
                "representative cross-domain benchmark. Pool is strictly kept separate from training "
                "and primary checkpoint selection."
            ),
        },
        "crop_extraction": crop_stats,
    }
    return monitor_video_rows, frame_rows, audit


def audit_and_reference_multigenerator_crops(
    *,
    repo_root: Path = ROOT,
    multigen_manifest_path: Path | None = None,
    e9_crop_cache_dir: Path | None = None,
    fallback_crop_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit multigenerator train/valid splits and resolve YuNet face-crop refs."""
    mpath = multigen_manifest_path or (repo_root / "data" / "multigenerator" / "manifest.csv")
    e9_cache = e9_crop_cache_dir or (repo_root / "data" / "experiment9_crop_cache")
    fb_dir = fallback_crop_dir or (repo_root / "data" / "experiment11" / "crops" / "multigen_missing")

    if not mpath.is_file():
        raise FileNotFoundError(f"Multigenerator manifest missing: {mpath}")

    raw_rows = [
        r for r in csv.DictReader(mpath.open(newline="", encoding="utf-8-sig"))
        if r["split"] in ("train", "valid")
    ]

    train_hashes: set[str] = set()
    train_seen: set[str] = set()
    valid_seen: set[str] = set()
    ref_rows: list[dict[str, Any]] = []

    overlap_excluded_valid = 0
    dup_valid = 0
    dup_train = 0
    cache_hits = 0
    runtime_recovered = 0
    no_face_count = 0
    split_source_counts: Counter[tuple[str, str]] = Counter()
    split_crop_counts: Counter[tuple[str, str]] = Counter()

    # Process train first so train_hashes is complete before filtering valid
    ordered = sorted(raw_rows, key=lambda r: (0 if r["split"] == "train" else 1, r["output_path"]))
    for idx, row in enumerate(ordered, start=1):
        img_rel = row["output_path"].replace("\\", "/").strip()
        img_abs = (repo_root / img_rel).resolve()
        if not img_abs.is_file():
            raise FileNotFoundError(f"Multigenerator image missing: {img_abs}")
        img_sha = compute_sha256(img_abs)

        orig_split = row["split"].strip()
        excluded = False
        reason = ""
        if orig_split == "train":
            if img_sha in train_seen:
                dup_train += 1
            train_seen.add(img_sha)
            train_hashes.add(img_sha)
            eff_split = "legacy_train"
        else:
            if img_sha in train_hashes:
                excluded = True
                reason = "exact_sha256_overlap_with_train"
                overlap_excluded_valid += 1
                eff_split = "excluded"
            elif img_sha in valid_seen:
                excluded = True
                reason = "duplicate_sha256_within_valid"
                dup_valid += 1
                eff_split = "excluded"
            else:
                valid_seen.add(img_sha)
                eff_split = "legacy_valid"

        stat = img_abs.stat()
        cache_key = f"{E9_CACHE_VERSION}|{img_abs}|{stat.st_size}|{stat.st_mtime_ns}"
        e9_png = e9_cache / f"{hashlib.sha256(cache_key.encode('utf-8')).hexdigest()}.png"

        crop_status = "no_face"
        crop_rel = ""
        crop_sha = ""
        crop_w: int | str = ""
        crop_h: int | str = ""

        if e9_png.is_file() and e9_png.stat().st_size > 0:
            crop_status = "detected_e9_cache"
            cache_hits += 1
            with Image.open(e9_png) as cimg:
                crop_w, crop_h = cimg.size
            crop_rel = e9_png.relative_to(repo_root).as_posix()
            crop_sha = compute_sha256(e9_png)
        else:
            fb_png = fb_dir / orig_split / f"{img_abs.stem}_{img_sha[:10]}.png"
            if fb_png.is_file() and fb_png.stat().st_size > 0:
                crop_status = "detected_runtime_recovery"
                runtime_recovered += 1
                with Image.open(fb_png) as cimg:
                    crop_w, crop_h = cimg.size
                crop_rel = fb_png.relative_to(repo_root).as_posix()
                crop_sha = compute_sha256(fb_png)
            else:
                with Image.open(img_abs) as pil_img:
                    det = detect_largest_face(pil_img)
                if det.face is not None:
                    crop_status = "detected_runtime_recovery"
                    runtime_recovered += 1
                    crop_w, crop_h = det.face.size
                    crop_sha = _atomic_save_png(det.face, fb_png)
                    crop_rel = fb_png.relative_to(repo_root).as_posix()
                else:
                    no_face_count += 1

        label_str = row["label"].strip()
        bin_lbl = EXPECTED_CLASS_TO_IDX[label_str]
        src = row["source"].strip()
        if not excluded:
            split_source_counts[(eff_split, src)] += 1
            split_crop_counts[(eff_split, "detected" if crop_rel else "no_face")] += 1

        ref_rows.append(
            {
                "record_id": f"multigen:{orig_split}:{Path(img_rel).name}",
                "split": orig_split,
                "effective_split": eff_split,
                "label": label_str,
                "binary_label": bin_lbl,
                "source": src,
                "generator": row["generator"].strip(),
                "image_relative_path": img_rel,
                "image_sha256": img_sha,
                "excluded_overlap_or_duplicate": excluded,
                "exclusion_reason": reason,
                "crop_status": crop_status,
                "crop_relative_path": crop_rel,
                "crop_width": crop_w,
                "crop_height": crop_h,
                "crop_sha256": crop_sha,
            }
        )
        if idx % 2000 == 0 or idx == len(ordered):
            print(
                f"  [multigen] {idx}/{len(ordered)} audited | "
                f"e9_hits={cache_hits} runtime_rec={runtime_recovered} no_face={no_face_count}"
            )

    audit = {
        "raw_train_plus_valid": len(raw_rows),
        "train_duplicate_sha256_within_train": dup_train,
        "valid_excluded_train_overlap": overlap_excluded_valid,
        "valid_excluded_duplicate_within_valid": dup_valid,
        "effective_split_source_counts": {
            f"{sp}:{src}": cnt for (sp, src), cnt in sorted(split_source_counts.items())
        },
        "effective_split_crop_counts": {
            f"{sp}:{st}": cnt for (sp, st), cnt in sorted(split_crop_counts.items())
        },
        "e9_cache_hits": cache_hits,
        "runtime_recovered_crops": runtime_recovered,
        "no_face_images": no_face_count,
    }
    return ref_rows, audit


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return compute_sha256(path)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    stack = [str(path)]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                elif entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
    return total


def run_exp11_data_preparation(
    *,
    repo_root: Path = ROOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run complete Phase 4B-1 preparation and verification."""
    t_start = time.perf_counter()

    immutable = verify_immutable_artifacts(repo_root=repo_root)

    man_dir = repo_root / "research" / "experiment11" / "manifests"
    res_dir = repo_root / "research" / "experiment11" / "results"
    data_exp11_dir = repo_root / "data" / "experiment11"
    crop_root = data_exp11_dir / "crops"

    t_ff_split = time.perf_counter()
    ff_train_vids, ff_val_vids, ff_split_audit = build_ff_c23_exp11_video_split(
        repo_root=repo_root,
        seed=seed,
    )
    ff_split_seconds = round(time.perf_counter() - t_ff_split, 2)

    print("Extracting runtime-aligned FF-C23 training crops (12 frames/video)...")
    t_ff_train_crops = time.perf_counter()
    ff_train_vid_rows, ff_train_frame_rows, ff_train_crop_stats = extract_runtime_crops_for_videos(
        ff_train_vids,
        crop_output_root=crop_root,
        repo_root=repo_root,
        progress_every=80,
    )
    ff_train_crop_seconds = round(time.perf_counter() - t_ff_train_crops, 2)

    print("Extracting runtime-aligned FF-C23 validation crops (16 frames/video)...")
    t_ff_val_crops = time.perf_counter()
    ff_val_vid_rows, ff_val_frame_rows, ff_val_crop_stats = extract_runtime_crops_for_videos(
        ff_val_vids,
        crop_output_root=crop_root,
        repo_root=repo_root,
        progress_every=40,
    )
    ff_val_crop_seconds = round(time.perf_counter() - t_ff_val_crops, 2)

    print("Auditing & staging Celeb-DF supplementary pool (id59, id60, id61 only)...")
    t_celeb = time.perf_counter()
    celeb_vid_rows, celeb_frame_rows, celeb_audit = audit_and_stage_celebdf_supplementary_pool(
        repo_root=repo_root,
        crop_output_root=crop_root,
    )
    celeb_seconds = round(time.perf_counter() - t_celeb, 2)

    print("Auditing legacy multigenerator image pool & YuNet crop references...")
    t_mg = time.perf_counter()
    mg_ref_rows, mg_audit = audit_and_reference_multigenerator_crops(repo_root=repo_root)
    mg_seconds = round(time.perf_counter() - t_mg, 2)

    # Write deterministic CSV manifests
    manifests = {
        "ff_c23_train_videos": (
            man_dir / "ff_c23_exp11_train_videos.csv",
            VIDEO_MANIFEST_FIELDS,
            ff_train_vid_rows,
        ),
        "ff_c23_val_videos": (
            man_dir / "ff_c23_exp11_val_videos.csv",
            VIDEO_MANIFEST_FIELDS,
            ff_val_vid_rows,
        ),
        "ff_c23_train_frames": (
            man_dir / "ff_c23_exp11_train_frames.csv",
            FRAME_MANIFEST_FIELDS,
            ff_train_frame_rows,
        ),
        "ff_c23_val_frames": (
            man_dir / "ff_c23_exp11_val_frames.csv",
            FRAME_MANIFEST_FIELDS,
            ff_val_frame_rows,
        ),
        "celeb_monitor_videos": (
            man_dir / "celeb_dev_monitor_videos.csv",
            CELEB_MONITOR_VIDEO_FIELDS,
            celeb_vid_rows,
        ),
        "celeb_monitor_frames": (
            man_dir / "celeb_dev_monitor_frames.csv",
            FRAME_MANIFEST_FIELDS,
            celeb_frame_rows,
        ),
        "multigenerator_crop_refs": (
            man_dir / "multigenerator_exp11_crop_refs.csv",
            MULTIGEN_REF_FIELDS,
            mg_ref_rows,
        ),
    }

    manifest_hashes: dict[str, Any] = {}
    for key, (path, fields, rows) in manifests.items():
        sha = _write_csv(path, fields, rows)
        manifest_hashes[key] = {
            "path": path.relative_to(repo_root).as_posix(),
            "rows": len(rows),
            "sha256": sha,
        }

    # Re-verify immutable artifacts remained untouched
    verify_immutable_artifacts(repo_root=repo_root)

    exp11_cache_bytes = _dir_size_bytes(data_exp11_dir)
    free_gb = round(shutil.disk_usage(repo_root).free / (1024**3), 2)
    total_seconds = round(time.perf_counter() - t_start, 2)

    report = {
        "phase": "Phase 4B-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "immutable_artifacts_verified": immutable,
        "ff_c23_split_audit": ff_split_audit,
        "ff_c23_train_crop_extraction": ff_train_crop_stats,
        "ff_c23_val_crop_extraction": ff_val_crop_stats,
        "celebdf_supplementary_audit": celeb_audit,
        "multigenerator_audit": mg_audit,
        "manifests": manifest_hashes,
        "storage_and_timing": {
            "data_experiment11_bytes": exp11_cache_bytes,
            "data_experiment11_mb": round(exp11_cache_bytes / (1024**2), 2),
            "workspace_free_gb": free_gb,
            "timings_seconds": {
                "ff_split_hashing": ff_split_seconds,
                "ff_train_crop_extraction": ff_train_crop_seconds,
                "ff_val_crop_extraction": ff_val_crop_seconds,
                "celeb_monitor_extraction": celeb_seconds,
                "multigen_audit_and_refs": mg_seconds,
                "total": total_seconds,
            },
        },
        "ready_for_experiment_11a_training": (
            ff_train_crop_stats["decode_failed_videos"] == 0
            and ff_val_crop_stats["decode_failed_videos"] == 0
            and len(ff_split_audit["component_overlap_exp11_train_vs_val"]) == 0
            and len(ff_split_audit["component_overlap_exp11_vs_legacy_val"]) == 0
            and len(ff_split_audit["component_overlap_exp11_vs_sealed_test"]) == 0
            and ff_split_audit["duplicate_video_sha256_train_vs_val"] == 0
            and celeb_audit["crop_extraction"]["decode_failed_videos"] == 0
        ),
    }

    report_path = res_dir / "phase4b1_data_prep_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 4B-1: Experiment 11 leakage-controlled data preparation."
    )
    parser.parse_args()
    report = run_exp11_data_preparation()
    print("=" * 60)
    print(f"FF-C23 train components: {report['ff_c23_split_audit']['exp11_train_components']} ({report['ff_c23_split_audit']['exp11_train_videos']} videos)")
    print(f"FF-C23 val components: {report['ff_c23_split_audit']['exp11_val_components']} ({report['ff_c23_split_audit']['exp11_val_videos']} videos)")
    print(f"FF-C23 train crops detected: {report['ff_c23_train_crop_extraction']['faces_detected_total']}/{report['ff_c23_train_crop_extraction']['frames_decoded_total']}")
    print(f"FF-C23 val crops detected: {report['ff_c23_val_crop_extraction']['faces_detected_total']}/{report['ff_c23_val_crop_extraction']['frames_decoded_total']}")
    print(f"Celeb-DF supplementary monitor: {report['celebdf_supplementary_audit']['selected_monitor_videos']} videos, crops={report['celebdf_supplementary_audit']['crop_extraction']['faces_detected_total']}")
    print(f"data/experiment11 size: {report['storage_and_timing']['data_experiment11_mb']} MB")
    print(f"Ready for Experiment 11A training: {report['ready_for_experiment_11a_training']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
