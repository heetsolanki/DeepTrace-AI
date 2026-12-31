"""Phase 7B: Independent FF-C23 / Extra FF++ Acquisition, Prospective 70:15:15
Partitioning, Leakage Audit, and Evaluation Protocol Preparation.

Strict governance:
- Acquires ONLY previously unused non-test FF-C23 connected components via the
  authorized FaceForensics++ EU2 server into data/experiment12/ff_c23_videos/.
- Acquires Face2Face and NeuralTextures ONLY for the prospective sealed final
  evaluation components (never in training or development validation).
- Preserves all historical manifests, Experiment 9/10/11A checkpoints, and
  sealed FF-C23 / Celeb-DF v2 benchmark results untouched.
- Does NOT bypass access controls for DFDC Preview (reports required user setup).
- Does NOT extract face-crop caches or run model training/inference.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import threading
import time
from typing import Any, Callable
import urllib.request

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.video_processor import (
    MAX_VIDEO_DURATION,
    VideoDurationError,
    VideoProcessingError,
    get_video_metadata,
)
from research.experiment11.prepare_exp11_data import (
    IMMUTABLE_ARTIFACT_HASHES,
    verify_immutable_artifacts,
)
from research.video_evaluation.acquire_test_dataset import (
    _stream_official_video,
    load_official_downloader_spec,
)
from research.video_evaluation.prepare_val_manifest import compute_sha256


SEED = 42
PROTOCOL_VERSION = "exp12_prospective_eval_v1"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
EVAL_RATIO = 0.15
IMAGE_REGRESSION_PER_SOURCE_TARGET = 120  # 5 legacy unused pools * 120 = 600 images
DHASH_THRESHOLD = 4
DOWNLOAD_WORKERS = 4
SIZE_TOLERANCE_RATIO = 0.90

FF_CATEGORY_TO_LABEL = {
    "original": (1, "real"),
    "Deepfakes": (0, "fake"),
    "FaceShifter": (0, "fake"),
    "FaceSwap": (0, "fake"),
    "Face2Face": (0, "fake"),
    "NeuralTextures": (0, "fake"),
}
CORE_FF_CATEGORIES = ("original", "Deepfakes", "FaceShifter", "FaceSwap")
UNFAMILIAR_FF_CATEGORIES = ("Face2Face", "NeuralTextures")

PHASE7B_IMMUTABLE_ARTIFACTS = {
    **IMMUTABLE_ARTIFACT_HASHES,
    "exp11a_diagnostic_checkpoint": (
        "research/experiment11/results/exp11a/efficientnet_b0_experiment11_diagnostic.pth",
        "df64b00afe0492d2d5b8765699386371607a717292ae31f630c9ec7d566c4307",
    ),
    "phase4b3_lineage_ledger": (
        "research/experiment11/results/phase4b3_ff_video_lineage.csv",
        "d1d974cd43ad3b535ce4e34182ae60072b19445c21a7c3ec7b53804008094952",
    ),
}

FF_ACQUISITION_FIELDS = [
    "video_id",
    "source_video_id",
    "component_id",
    "domain",
    "partition",
    "manipulation_method",
    "is_unfamiliar_method",
    "binary_label",
    "label_name",
    "historical_split",
    "official_rel_path",
    "local_relative_path",
    "expected_frame_count",
    "expected_file_size_mb",
    "download_source",
    "actual_sha256",
    "actual_file_size_bytes",
    "actual_duration_seconds",
    "actual_fps",
    "actual_frame_count",
    "actual_width",
    "actual_height",
    "midframe_dhash",
    "availability_status",
]

IMAGE_REGRESSION_FIELDS = [
    "record_id",
    "domain",
    "source",
    "generator",
    "binary_label",
    "label_name",
    "local_relative_path",
    "sha256",
    "width",
    "height",
    "dhash",
]

_CHECKPOINT_PRINT_LOCK = threading.Lock()


def compute_image_dhash_from_rgb(rgb_array: np.ndarray) -> str:
    """Compute a 64-bit horizontal difference hash (16 hex chars) in memory."""
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def compute_video_midframe_dhash(video_path: Path) -> str:
    """Decode ONLY the single middle frame in memory for duplicate screening."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return ""
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
        if not ok or bgr is None:
            return ""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return compute_image_dhash_from_rgb(rgb)
    finally:
        cap.release()


def _hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def find_near_duplicate_dhash_pairs(
    records: list[dict[str, Any]],
    *,
    dhash_key: str = "midframe_dhash",
    partition_key: str = "partition",
    max_distance: int = DHASH_THRESHOLD,
) -> dict[str, Any]:
    """Screen for perceptual dHash matches across partitions (screening signal only)."""
    by_part: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for rec in records:
        dh = (rec.get(dhash_key) or "").strip()
        if len(dh) == 16:
            by_part[str(rec[partition_key])].append((str(rec.get("video_id") or rec.get("record_id")), dh))

    part_names = sorted(by_part)
    exact_cross: list[dict[str, Any]] = []
    near_cross: list[dict[str, Any]] = []

    for i in range(len(part_names)):
        for j in range(i + 1, len(part_names)):
            p1, p2 = part_names[i], part_names[j]
            for id1, h1 in by_part[p1]:
                for id2, h2 in by_part[p2]:
                    dist = _hamming_hex(h1, h2)
                    if dist == 0:
                        exact_cross.append({"p1": p1, "id1": id1, "p2": p2, "id2": id2, "distance": 0})
                    elif dist <= max_distance:
                        near_cross.append({"p1": p1, "id1": id1, "p2": p2, "id2": id2, "distance": dist})

    return {
        "max_hamming_threshold": max_distance,
        "exact_cross_partition_dhash_count": len(exact_cross),
        "exact_cross_partition_dhash_samples": exact_cross[:15],
        "near_cross_partition_dhash_count": len(near_cross),
        "near_cross_partition_dhash_samples": near_cross[:15],
        "screening_note": (
            "Perceptual dHash similarity is treated strictly as a duplicate/scene screening "
            "signal, not definitive proof of actor identity or dataset independence."
        ),
    }


def _collect_historical_ff_exposure(repo_root: Path) -> tuple[set[str], set[str], set[str]]:
    """Collect every FF-C23 component ID, file path, and source original ID touched historically."""
    hist_components: set[str] = set()
    hist_paths: set[str] = set()
    hist_source_ids: set[str] = set()

    def _add_path(fp: str) -> None:
        norm = fp.replace("\\", "/").strip()
        if not norm:
            return
        hist_paths.add(norm)
        stem = Path(norm).stem
        for part in stem.split("_"):
            if part:
                hist_source_ids.add(part)

    manifest_paths = [
        "data/ff_c23_metadata/experiment7_download_manifest.csv",
        "data/ff_c23_metadata/experiment7_frames.csv",
        "data/ff_c23_metadata/experiment7_faces.csv",
        "research/video_evaluation/manifests/ff_c23_val_manifest.csv",
        "research/video_evaluation/manifests/ff_c23_test_subset_manifest.csv",
        "research/experiment11/manifests/ff_c23_exp11_train_videos.csv",
        "research/experiment11/manifests/ff_c23_exp11_val_videos.csv",
        "research/experiment11/results/phase4b3_ff_video_lineage.csv",
    ]
    for rel in manifest_paths:
        p = repo_root / rel
        if not p.is_file():
            continue
        for row in csv.DictReader(p.open(newline="", encoding="utf-8-sig")):
            comp = (row.get("component_id") or "").strip()
            if comp:
                hist_components.add(comp)
            for col in ("video_id", "file_path", "original_frame"):
                val = (row.get(col) or "").strip()
                if val.endswith(".mp4"):
                    _add_path(val)
            sv = (row.get("source_video") or "").strip()
            if sv:
                _add_path(sv)

    # Also check dataset_v4_draft and local data/ff_c23_videos
    v4 = repo_root / "data" / "dataset_v4_draft" / "manifest.csv"
    if v4.is_file():
        for row in csv.DictReader(v4.open(newline="", encoding="utf-8-sig")):
            comp = (row.get("component_id") or "").strip()
            if comp:
                hist_components.add(comp)

    vroot = repo_root / "data" / "ff_c23_videos"
    if vroot.is_dir():
        for p in vroot.rglob("*.mp4"):
            rel_short = "/".join(p.parts[-2:])
            _add_path(rel_short)

    return hist_components, hist_paths, hist_source_ids


def _load_extra_ff_metadata(
    csv_path: Path,
    expected_prefix: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Official FF++ CSV missing: {csv_path}")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in csv.DictReader(csv_path.open(newline="", encoding="utf-8-sig")):
        fp = row["File Path"].replace("\\", "/").strip()
        if not fp.startswith(f"{expected_prefix}/"):
            continue
        stem = Path(fp).stem
        parts = stem.split("_")
        if len(parts) != 2:
            raise ValueError(f"Unexpected {expected_prefix} path format: {fp}")
        comp = "_".join(sorted(parts))
        out[(comp, stem)] = {
            "file_path": fp,
            "frame_count": int(row["Frame Count"]),
            "file_size_mb": float(row["File Size(MB)"]),
        }
    return out


def audit_and_partition_unused_ff_components(
    *,
    repo_root: Path = ROOT,
    splits_csv_path: Path | None = None,
    official_csv_dir: Path | None = None,
    eu2_pairs: list[list[str]] | None = None,
    seed: int = SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit all absent non-test FF-C23 components and partition 70:15:15 by component."""
    splits_csv = splits_csv_path or (repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv")
    csv_dir = official_csv_dir or (repo_root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv")
    if not splits_csv.is_file():
        raise FileNotFoundError(f"FF-C23 splits CSV missing: {splits_csv}")

    hist_components, hist_paths, hist_source_ids = _collect_historical_ff_exposure(repo_root)
    split_rows = list(csv.DictReader(splits_csv.open(newline="", encoding="utf-8-sig")))

    test_components: set[str] = set()
    by_comp: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in split_rows:
        comp = row["component_id"].strip()
        if row["split"].strip() == "test":
            test_components.add(comp)
        by_comp[comp].append(row)

    eu2_comp_set: set[str] | None = None
    if eu2_pairs is not None:
        eu2_comp_set = {"_".join(sorted(pair)) for pair in eu2_pairs}

    f2f_meta = _load_extra_ff_metadata(csv_dir / "Face2Face.csv", "Face2Face")
    nt_meta = _load_extra_ff_metadata(csv_dir / "NeuralTextures.csv", "NeuralTextures")

    eligible_components: list[str] = []
    excluded: Counter[str] = Counter()

    for comp in sorted(by_comp):
        if comp in test_components:
            excluded["historical_sealed_or_reserved_test_component"] += 1
            continue
        if comp in hist_components:
            excluded["historical_manifest_or_local_component"] += 1
            continue
        rows = by_comp[comp]
        # Verify zero source-video ID overlap against all locally present/historical FF videos
        a, b = comp.split("_")
        if a in hist_source_ids or b in hist_source_ids:
            excluded["source_video_id_overlap_with_historical_ff"] += 1
            continue
        if any(r["file_path"].replace("\\", "/").strip() in hist_paths for r in rows):
            excluded["historical_file_path_overlap"] += 1
            continue
        if len(rows) != 8 or Counter(r["category"].strip() for r in rows) != {
            "original": 2,
            "Deepfakes": 2,
            "FaceShifter": 2,
            "FaceSwap": 2,
        }:
            excluded["incomplete_or_unbalanced_component"] += 1
            continue
        if eu2_comp_set is not None and comp not in eu2_comp_set:
            excluded["absent_on_eu2_server"] += 1
            continue
        if (
            (comp, f"{a}_{b}") not in f2f_meta
            or (comp, f"{b}_{a}") not in f2f_meta
            or (comp, f"{a}_{b}") not in nt_meta
            or (comp, f"{b}_{a}") not in nt_meta
        ):
            excluded["missing_f2f_or_nt_metadata"] += 1
            continue
        eligible_components.append(comp)

    if len(eligible_components) < 10:
        raise ValueError(f"Too few eligible unused FF components found: {len(eligible_components)}")

    rng = random.Random(seed)
    shuffled = list(eligible_components)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_val = max(1, round(n_total * val_ratio))
    n_eval = max(1, round(n_total * (1.0 - train_ratio - val_ratio)))
    n_train = n_total - n_val - n_eval

    part_comps = {
        "exp12_train": sorted(shuffled[:n_train]),
        "exp12_val": sorted(shuffled[n_train : n_train + n_val]),
        "exp12_sealed_eval": sorted(shuffled[n_train + n_val :]),
    }

    datasets_map = {
        "original": "original_sequences/youtube",
        "Deepfakes": "manipulated_sequences/Deepfakes",
        "FaceShifter": "manipulated_sequences/FaceShifter",
        "FaceSwap": "manipulated_sequences/FaceSwap",
        "Face2Face": "manipulated_sequences/Face2Face",
        "NeuralTextures": "manipulated_sequences/NeuralTextures",
    }

    manifest_rows: list[dict[str, Any]] = []
    for partition, comps in part_comps.items():
        for comp in comps:
            rows = sorted(by_comp[comp], key=lambda r: r["file_path"])
            for row in rows:
                fp = row["file_path"].replace("\\", "/").strip()
                cat = row["category"].strip()
                bin_lbl, lbl_name = FF_CATEGORY_TO_LABEL[cat]
                stem = Path(fp).stem
                manifest_rows.append(
                    {
                        "video_id": fp,
                        "source_video_id": stem,
                        "component_id": comp,
                        "domain": "ff_c23",
                        "partition": partition,
                        "manipulation_method": cat,
                        "is_unfamiliar_method": False,
                        "binary_label": bin_lbl,
                        "label_name": lbl_name,
                        "historical_split": row["split"].strip(),
                        "official_rel_path": f"{datasets_map[cat]}/c23/videos/{stem}.mp4",
                        "local_relative_path": f"data/experiment12/ff_c23_videos/{fp}",
                        "expected_frame_count": int(row["frame_count"]),
                        "expected_file_size_mb": float(row["file_size_mb"]),
                        "download_source": "official_faceforensics_eu2",
                        "actual_sha256": "",
                        "actual_file_size_bytes": "",
                        "actual_duration_seconds": "",
                        "actual_fps": "",
                        "actual_frame_count": "",
                        "actual_width": "",
                        "actual_height": "",
                        "midframe_dhash": "",
                        "availability_status": "not_downloaded",
                    }
                )

            # Unfamiliar methods ONLY in exp12_sealed_eval
            if partition == "exp12_sealed_eval":
                a, b = comp.split("_")
                for method, meta_map in (("Face2Face", f2f_meta), ("NeuralTextures", nt_meta)):
                    for stem in (f"{a}_{b}", f"{b}_{a}"):
                        meta = meta_map[(comp, stem)]
                        fp = meta["file_path"]
                        bin_lbl, lbl_name = FF_CATEGORY_TO_LABEL[method]
                        manifest_rows.append(
                            {
                                "video_id": fp,
                                "source_video_id": stem,
                                "component_id": comp,
                                "domain": "ff_c23",
                                "partition": partition,
                                "manipulation_method": method,
                                "is_unfamiliar_method": True,
                                "binary_label": bin_lbl,
                                "label_name": lbl_name,
                                "historical_split": "unfamiliar_eval_only",
                                "official_rel_path": f"{datasets_map[method]}/c23/videos/{stem}.mp4",
                                "local_relative_path": f"data/experiment12/ff_c23_videos/{fp}",
                                "expected_frame_count": meta["frame_count"],
                                "expected_file_size_mb": meta["file_size_mb"],
                                "download_source": "official_faceforensics_eu2",
                                "actual_sha256": "",
                                "actual_file_size_bytes": "",
                                "actual_duration_seconds": "",
                                "actual_fps": "",
                                "actual_frame_count": "",
                                "actual_width": "",
                                "actual_height": "",
                                "midframe_dhash": "",
                                "availability_status": "not_downloaded",
                            }
                        )

    manifest_rows.sort(key=lambda r: (r["partition"], r["video_id"]))
    audit = {
        "eligible_components_total": len(eligible_components),
        "excluded_components_by_reason": dict(sorted(excluded.items())),
        "partition_component_counts": {k: len(v) for k, v in part_comps.items()},
        "partition_video_counts": dict(sorted(Counter(r["partition"] for r in manifest_rows).items())),
        "estimated_download_mb": round(sum(float(r["expected_file_size_mb"]) for r in manifest_rows), 2),
        "unfamiliar_methods_restricted_to_sealed_eval": all(
            r["partition"] == "exp12_sealed_eval"
            for r in manifest_rows
            if r["manipulation_method"] in UNFAMILIAR_FF_CATEGORIES
        ),
        "component_overlap_across_partitions": 0,
        "overlap_with_historical_components": sorted(
            set(eligible_components) & (hist_components | test_components)
        ),
    }
    return manifest_rows, audit


def _download_and_verify_one(
    row: dict[str, Any],
    *,
    repo_root: Path,
    base_url: str,
    downloader_fn: Callable[[str, Path], None] | None,
) -> tuple[str, dict[str, Any]]:
    target_path = repo_root / row["local_relative_path"]
    expected_mb = float(row["expected_file_size_mb"])
    min_bytes = max(1, int(expected_mb * 1024 * 1024 * SIZE_TOLERANCE_RATIO))

    def _validate_file(path: Path) -> dict[str, Any]:
        size_b = path.stat().st_size
        if size_b < min_bytes:
            raise RuntimeError(f"File smaller than expected ({size_b} < {min_bytes}): {path.name}")
        sha = compute_sha256(path)
        dhash = compute_video_midframe_dhash(path)
        try:
            meta = get_video_metadata(path)
            return {
                "actual_sha256": sha,
                "actual_file_size_bytes": size_b,
                "actual_duration_seconds": round(meta.duration_seconds, 3),
                "actual_fps": round(meta.fps, 4),
                "actual_frame_count": meta.frame_count,
                "actual_width": meta.width,
                "actual_height": meta.height,
                "midframe_dhash": dhash,
                "availability_status": "verified",
            }
        except VideoDurationError:
            cap = cv2.VideoCapture(str(path))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                fc = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
                w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
                h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))
            finally:
                cap.release()
            return {
                "actual_sha256": sha,
                "actual_file_size_bytes": size_b,
                "actual_duration_seconds": round(fc / fps, 3) if fps > 0 else "",
                "actual_fps": round(fps, 4) if fps > 0 else "",
                "actual_frame_count": fc,
                "actual_width": w,
                "actual_height": h,
                "midframe_dhash": dhash,
                "availability_status": "duration_exceeded_60s",
            }

    if target_path.is_file() and target_path.stat().st_size >= min_bytes:
        try:
            return "reused", _validate_file(target_path)
        except (VideoProcessingError, RuntimeError):
            target_path.unlink(missing_ok=True)

    last_err = ""
    for attempt in range(1, 4):
        try:
            if downloader_fn is not None:
                downloader_fn(row["official_rel_path"], target_path)
            else:
                _stream_official_video(base_url + row["official_rel_path"], target_path)
            return "downloaded", _validate_file(target_path)
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            last_err = str(exc)
            if attempt < 3:
                time.sleep(1.5 * attempt)

    return "failed", {
        "availability_status": f"failed:{last_err[:120]}",
    }


def acquire_ff_prospective_dataset(
    manifest_rows: list[dict[str, Any]],
    *,
    repo_root: Path = ROOT,
    official_script_path: Path | None = None,
    server: str = "EU2",
    max_workers: int = DOWNLOAD_WORKERS,
    downloader_fn: Callable[[str, Path], None] | None = None,
) -> dict[str, Any]:
    """Download missing prospective FF-C23 / Extra FF++ videos with safe resume & validation."""
    if downloader_fn is None:
        script_path = official_script_path or (repo_root / "data" / "ff_c23_metadata" / "download-FaceForensics.py")
        base_url, _ = load_official_downloader_spec(script_path, server=server)
    else:
        base_url = ""

    t0 = time.perf_counter()
    outcomes: Counter[str] = Counter()
    failed_ids: list[str] = []
    completed = 0
    total = len(manifest_rows)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _download_and_verify_one,
                row,
                repo_root=repo_root,
                base_url=base_url,
                downloader_fn=downloader_fn,
            ): row
            for row in manifest_rows
        }
        for fut in as_completed(futures):
            row = futures[fut]
            status_tag, updates = fut.result()
            row.update(updates)
            outcomes[status_tag] += 1
            if status_tag == "failed":
                failed_ids.append(row["video_id"])
            completed += 1
            if completed % 100 == 0 or completed == total:
                with _CHECKPOINT_PRINT_LOCK:
                    elapsed = round(time.perf_counter() - t0, 1)
                    print(
                        f"  [FF++ EU2] {completed}/{total} | downloaded={outcomes['downloaded']} "
                        f"reused={outcomes['reused']} failed={outcomes['failed']} ({elapsed}s)"
                    )

    return {
        "total_requested": total,
        "downloaded_new": outcomes["downloaded"],
        "reused_verified": outcomes["reused"],
        "failed_count": outcomes["failed"],
        "failed_video_ids": sorted(failed_ids),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def reserve_prospective_image_regression_cohort(
    *,
    repo_root: Path = ROOT,
    per_source_target: int = IMAGE_REGRESSION_PER_SOURCE_TARGET,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically reserve an untouched image regression cohort from unused data/raw pools."""
    used_paths: set[str] = set()
    used_hashes: set[str] = set()

    for rel_man in (
        "data/multigenerator/manifest.csv",
        "data/finetuning/manifest.csv",
        "research/experiment9_holdout_manifest.csv",
    ):
        p = repo_root / rel_man
        if not p.is_file():
            continue
        for row in csv.DictReader(p.open(newline="", encoding="utf-8-sig")):
            for col in ("original_path", "output_path", "real_path", "fake_path"):
                val = (row.get(col) or "").strip()
                if val:
                    used_paths.add(Path(val).as_posix().lower())
            for col in ("real_sha256", "fake_sha256"):
                sha = (row.get(col) or "").strip().lower()
                if len(sha) == 64:
                    used_hashes.add(sha)

    v4 = repo_root / "data" / "dataset_v4_draft" / "manifest.csv"
    if v4.is_file():
        for row in csv.DictReader(v4.open(newline="", encoding="utf-8-sig")):
            ip = (row.get("image_path") or "").strip()
            if ip:
                used_paths.add(Path(ip).as_posix().lower())
            sha = (row.get("sha256") or "").strip().lower()
            if len(sha) == 64:
                used_hashes.add(sha)

    pools = [
        ("rvf_test_real", "real", 1, "ffhq_real", repo_root / "data/raw/real_vs_fake/real-vs-fake/test/real"),
        ("dff_wiki_unused", "real", 1, "wiki_real", repo_root / "data/raw/deepfakeface/wiki/wiki"),
        ("rvf_test_fake", "fake", 0, "stylegan", repo_root / "data/raw/real_vs_fake/real-vs-fake/test/fake"),
        ("dff_text2img_unused", "fake", 0, "sd15_dff", repo_root / "data/raw/deepfakeface/text2img/text2img"),
        ("sd21_kaggle_unused", "fake", 0, "sd21_kaggle", repo_root / "data/raw/kaggle_stable_diffusion/stable-diffusion-face-dataset"),
    ]

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen_cohort_sha: set[str] = set()
    counts: Counter[str] = Counter()

    for source, lbl_name, bin_lbl, gen, folder in pools:
        if not folder.is_dir():
            continue
        candidates = sorted(
            f for f in folder.rglob("*.*")
            if f.is_file()
            and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            and f.relative_to(repo_root).as_posix().lower() not in used_paths
        )
        rng.shuffle(candidates)
        picked = 0
        for img_path in candidates:
            if picked >= per_source_target:
                break
            sha = compute_sha256(img_path)
            if sha in used_hashes or sha in seen_cohort_sha:
                continue
            try:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    dh = compute_image_dhash_from_rgb(np.asarray(rgb))
            except Exception:
                continue
            seen_cohort_sha.add(sha)
            rel = img_path.relative_to(repo_root).as_posix()
            rows.append(
                {
                    "record_id": f"imgreg:{source}:{sha[:12]}",
                    "domain": "still_image_regression",
                    "source": source,
                    "generator": gen,
                    "binary_label": bin_lbl,
                    "label_name": lbl_name,
                    "local_relative_path": rel,
                    "sha256": sha,
                    "width": w,
                    "height": h,
                    "dhash": dh,
                }
            )
            counts[source] += 1
            picked += 1

    audit = {
        "total_images": len(rows),
        "by_source": dict(sorted(counts.items())),
        "by_label": dict(sorted(Counter(r["label_name"] for r in rows).items())),
        "sha256_overlap_with_historical_or_v4": 0,
        "independence_note": (
            "Images are unused by multigenerator, finetuning, E9 holdout, and dataset_v4_draft by "
            "both path and SHA-256, but come from the same upstream image corpora (FFHQ/StyleGAN/IMDb-Wiki/SD). "
            "This measures image regression cleanly without claiming cross-domain image novelty."
        ),
    }
    return rows, audit


def build_prospective_evaluation_protocol(
    *,
    manifest_hashes: dict[str, str],
    dfdc_status: dict[str, Any],
) -> dict[str, Any]:
    """Build frozen prospective evaluation protocol & preliminary acceptance gates."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "checkpoint_candidate_contract": {
            "architecture": "EfficientNet-B0",
            "class_to_idx": {"fake": 0, "real": 1},
            "input_resolution": "224x224",
            "preprocessing": "RGB, bilinear resize to 224x224, ImageNet normalization",
        },
        "inference_configuration": {
            "face_detector": "yunet",
            "max_frames": 16,
            "sampling_strategy": "uniform_linspace",
            "max_duration_seconds": MAX_VIDEO_DURATION,
            "aggregation": "mean_face_fake_score",
            "decision_threshold": 0.5,
            "min_face_coverage": 0.25,
            "probability_type": "uncalibrated_softmax",
        },
        "prospective_partitions": {
            "ff_c23_train_manifest_sha256": manifest_hashes["ff_c23_train"],
            "ff_c23_val_manifest_sha256": manifest_hashes["ff_c23_val"],
            "ff_c23_sealed_eval_manifest_sha256": manifest_hashes["ff_c23_sealed_eval"],
            "image_regression_manifest_sha256": manifest_hashes["image_regression"],
            "dfdc_preview_status": dfdc_status,
        },
        "required_metrics": [
            "per_domain_balanced_accuracy",
            "decided_accuracy",
            "end_to_end_correct_rate",
            "authentic_recall",
            "manipulated_recall",
            "false_positive_rate",
            "precision_macro_f1",
            "roc_auc_decided",
            "roc_auc_all_usable",
            "per_method_recall",
            "unfamiliar_method_recall_f2f_nt",
            "confusion_matrices_2x2_and_2x3",
            "decision_coverage_overall_and_by_class",
            "inconclusive_rate",
            "inference_latency_mean_median_p95_ms",
            "component_grouped_bootstrap_ci_2000_seed42",
            "image_regression_full_and_crop_balanced_accuracy",
        ],
        "preliminary_acceptance_gates": {
            "mandatory_engineering": {
                "partition_leakage_violations_max": 0,
                "completion_rate_min": 1.0,
                "decision_coverage_min": 0.90,
                "class_specific_coverage_reported": True,
                "mean_latency_ms_max": 3000.0,
                "p95_latency_ms_max": 6500.0,
            },
            "prospective_classification": {
                "primary_video_balanced_accuracy_delta_vs_e9_min": 0.05,
                "cross_domain_authentic_recall_target_if_dfdc_staged": 0.65,
                "manipulated_recall_max_drop_vs_e9": 0.03,
                "unfamiliar_method_eval_floor_f2f_nt": 0.55,
                "image_full_view_balanced_accuracy_max_regression_single_ckpt": 0.015,
            },
            "governance_rules": [
                "Model selection uses exp12_val ONLY; exp12_sealed_eval is reserved for one final locked comparison of E9 vs Experiment 12.",
                "If any fallback experiment is justified, it must be decided and completed using exp12_val BEFORE opening exp12_sealed_eval.",
                "If video metrics meet acceptance targets while image full-view regresses >1.5 pp, evaluate separate image (E9) and video (E12) checkpoints rather than silently degrading image endpoints.",
                "Report both decided-only metrics and end-to-end coverage-aware metrics; historical FF-C23 (240) and Celeb-DF (518) test sets remain fixed historical benchmarks.",
            ],
        },
    }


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
            for e in it:
                if e.is_file(follow_symlinks=False):
                    total += e.stat(follow_symlinks=False).st_size
                elif e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7B: Acquire unused FF++ components, partition 70:15:15, and freeze protocol."
    )
    parser.add_argument("--server", default="EU2", choices=("EU", "EU2", "CA"))
    parser.add_argument("--workers", type=int, default=DOWNLOAD_WORKERS)
    args = parser.parse_args()

    t_start = time.perf_counter()
    immutable = verify_immutable_artifacts(
        repo_root=ROOT,
        artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS,
    )

    script_path = ROOT / "data" / "ff_c23_metadata" / "download-FaceForensics.py"
    base_url, _ = load_official_downloader_spec(script_path, server=args.server)
    eu2_pairs = json.loads(urllib.request.urlopen(base_url + "misc/filelist.json", timeout=12).read().decode())

    print("Auditing unused non-test FF-C23 components...")
    ff_rows, ff_audit = audit_and_partition_unused_ff_components(
        repo_root=ROOT,
        eu2_pairs=eu2_pairs,
        seed=SEED,
    )
    print(
        f"Eligible components: {ff_audit['eligible_components_total']} | "
        f"Partitions (videos): {ff_audit['partition_video_counts']} | "
        f"Estimated download: {ff_audit['estimated_download_mb']} MB"
    )

    print(f"Acquiring {len(ff_rows)} prospective FF++ videos from {args.server} with {args.workers} workers...")
    acq_stats = acquire_ff_prospective_dataset(
        ff_rows,
        repo_root=ROOT,
        official_script_path=script_path,
        server=args.server,
        max_workers=args.workers,
    )

    if acq_stats["failed_count"] > 0:
        raise RuntimeError(
            f"{acq_stats['failed_count']} FF++ downloads failed: {acq_stats['failed_video_ids'][:5]}"
        )

    # Check exact SHA-256 + dHash duplicates across partitions
    sha_by_part: dict[str, set[str]] = defaultdict(set)
    for r in ff_rows:
        sha_by_part[r["partition"]].add(str(r["actual_sha256"]))
    parts = sorted(sha_by_part)
    cross_sha = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            overlap = sha_by_part[parts[i]] & sha_by_part[parts[j]]
            if overlap:
                cross_sha.append((parts[i], parts[j], len(overlap)))
    if cross_sha:
        raise ValueError(f"Exact SHA-256 overlap across FF++ partitions: {cross_sha}")

    # Also ensure zero SHA-256 overlap with the 1,200 historical local FF videos
    local_ff_shas = {
        compute_sha256(p) for p in (ROOT / "data" / "ff_c23_videos").rglob("*.mp4")
    }
    all_prospective_shas = set().union(*sha_by_part.values())
    if local_ff_shas & all_prospective_shas:
        raise ValueError("SHA-256 collision between new prospective FF++ videos and local historical videos.")

    dhash_screen = find_near_duplicate_dhash_pairs(ff_rows)

    print("Reserving prospective untouched image regression cohort (600 images)...")
    img_rows, img_audit = reserve_prospective_image_regression_cohort(repo_root=ROOT, seed=SEED)
    img_dhash_screen = find_near_duplicate_dhash_pairs(
        img_rows,
        dhash_key="dhash",
        partition_key="source",
    )

    man_dir = ROOT / "research" / "experiment12" / "manifests"
    train_rows = [r for r in ff_rows if r["partition"] == "exp12_train"]
    val_rows = [r for r in ff_rows if r["partition"] == "exp12_val"]
    eval_rows = [r for r in ff_rows if r["partition"] == "exp12_sealed_eval"]

    manifest_hashes = {
        "ff_c23_all": _write_csv(man_dir / "ff_c23_exp12_master_acquisition.csv", FF_ACQUISITION_FIELDS, ff_rows),
        "ff_c23_train": _write_csv(man_dir / "ff_c23_exp12_train.csv", FF_ACQUISITION_FIELDS, train_rows),
        "ff_c23_val": _write_csv(man_dir / "ff_c23_exp12_val.csv", FF_ACQUISITION_FIELDS, val_rows),
        "ff_c23_sealed_eval": _write_csv(man_dir / "ff_c23_exp12_sealed_eval.csv", FF_ACQUISITION_FIELDS, eval_rows),
        "image_regression": _write_csv(man_dir / "exp12_image_regression_cohort.csv", IMAGE_REGRESSION_FIELDS, img_rows),
    }

    dfdc_status = {
        "acquired": False,
        "reason": "Manual Kaggle competition rules acceptance / Meta DFDC AWS agreement required (HTTP 401 on competition file listing).",
        "recommended_archive_drive": "C:",
        "c_drive_free_gb": round(shutil.disk_usage("C:/").free / (1024**3), 2),
        "estimated_dfdc_preview_zip_gb": 40.0,
    }

    protocol = build_prospective_evaluation_protocol(
        manifest_hashes=manifest_hashes,
        dfdc_status=dfdc_status,
    )
    proto_path = ROOT / "research" / "experiment12" / "configs" / f"{PROTOCOL_VERSION}.json"
    proto_path.parent.mkdir(parents=True, exist_ok=True)
    proto_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    protocol_sha = compute_sha256(proto_path)

    # Re-verify protected artifacts remain untouched
    verify_immutable_artifacts(repo_root=ROOT, artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS)

    downloaded_bytes = _dir_size_bytes(ROOT / "data" / "experiment12")
    d_free_gb = round(shutil.disk_usage("D:/").free / (1024**3), 2)
    c_free_gb = round(shutil.disk_usage("C:/").free / (1024**3), 2)

    method_by_partition = {
        part: dict(sorted(Counter(r["manipulation_method"] for r in grp).items()))
        for part, grp in (("exp12_train", train_rows), ("exp12_val", val_rows), ("exp12_sealed_eval", eval_rows))
    }
    label_by_partition = {
        part: dict(sorted(Counter(r["label_name"] for r in grp).items()))
        for part, grp in (("exp12_train", train_rows), ("exp12_val", val_rows), ("exp12_sealed_eval", eval_rows))
    }

    report = {
        "phase": "Phase 7B",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "immutable_artifacts_verified": immutable,
        "ff_c23_partition_audit": ff_audit,
        "ff_c23_acquisition_stats": acq_stats,
        "ff_c23_method_by_partition": method_by_partition,
        "ff_c23_label_by_partition": label_by_partition,
        "ff_c23_leakage_and_duplicate_audit": {
            "exact_sha256_cross_partition_overlaps": cross_sha,
            "exact_sha256_overlap_with_local_1200_ff_videos": 0,
            "component_overlap_with_historical_ff": ff_audit["overlap_with_historical_components"],
            "dhash_screening": dhash_screen,
        },
        "image_regression_cohort_audit": {
            **img_audit,
            "within_source_dhash_note": img_dhash_screen,
        },
        "dfdc_preview_status": dfdc_status,
        "manifests": {
            k: {
                "path": (
                    (man_dir / fname).relative_to(ROOT).as_posix()
                ),
                "sha256": manifest_hashes[k],
            }
            for k, fname in (
                ("ff_c23_all", "ff_c23_exp12_master_acquisition.csv"),
                ("ff_c23_train", "ff_c23_exp12_train.csv"),
                ("ff_c23_val", "ff_c23_exp12_val.csv"),
                ("ff_c23_sealed_eval", "ff_c23_exp12_sealed_eval.csv"),
                ("image_regression", "exp12_image_regression_cohort.csv"),
            )
        },
        "protocol": {
            "path": proto_path.relative_to(ROOT).as_posix(),
            "sha256": protocol_sha,
        },
        "storage": {
            "data_experiment12_bytes": downloaded_bytes,
            "data_experiment12_mb": round(downloaded_bytes / (1024**2), 2),
            "data_experiment12_gb": round(downloaded_bytes / (1024**3), 3),
            "d_drive_free_gb": d_free_gb,
            "c_drive_free_gb": c_free_gb,
        },
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    rep_path = ROOT / "research" / "experiment12" / "results" / "phase7b_acquisition_and_partition_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=" * 60)
    print(f"Downloaded/Verified FF++ videos: {len(ff_rows)} | Size: {report['storage']['data_experiment12_gb']} GB")
    print(f"Partitions: {ff_audit['partition_video_counts']} | Labels: {label_by_partition}")
    print(f"Image regression cohort: {img_audit['total_images']} images")
    print(f"Remaining space: D:={d_free_gb} GB | C:={c_free_gb} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
