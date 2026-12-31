"""Phase 7C: Face-Crop Preprocessing, Legacy Image Provenance Audit,
Experiment 12A Configuration Preparation, and Evaluation Protocol v2.

Strict governance:
- Uses ONLY frozen Phase 7B exp12_train (1,704 videos) and exp12_val (368 videos).
- NEVER accesses, decodes, or extracts crops from exp12_sealed_eval (552 videos)
  or unfamiliar methods (Face2Face, NeuralTextures).
- Preserves exp12_prospective_eval_v1.json and all 14 protected artifacts unchanged.
- Does NOT run model training, optimizer steps, or classification inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import FaceDetectionError, detect_largest_face
from backend.services.video_processor import (
    VideoProcessingError,
    extract_video_frames_with_metadata,
)
from research.experiment12.exp12_data import (
    ALLOWED_TRAIN_VAL_FF_METHODS,
    EXP12A_TRAIN_CONFIG_TEMPLATE,
    SEED,
    SEALED_EVAL_PARTITION,
    TRAIN_PARTITION,
    UNFAMILIAR_METHODS,
    VAL_PARTITION,
    build_exp12_epoch_indices,
    load_verified_exp12_inputs,
)
from research.experiment12.prepare_phase7b_data import (
    DHASH_THRESHOLD,
    PHASE7B_IMMUTABLE_ARTIFACTS,
    compute_image_dhash_from_rgb,
    verify_immutable_artifacts,
)
from research.video_evaluation.prepare_val_manifest import compute_sha256


TRAIN_FRAMES_PER_VIDEO = 12
VAL_FRAMES_PER_VIDEO = 16
PREPROCESS_WORKERS = 4
PROTOCOL_V2_NAME = "exp12_prospective_eval_v2"

VIDEO_CROP_MANIFEST_FIELDS = [
    "video_id",
    "source_video_id",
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

FRAME_CROP_MANIFEST_FIELDS = [
    "record_id",
    "split",
    "video_id",
    "source_video_id",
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


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def verify_phase7c_preflight(
    *,
    repo_root: Path = ROOT,
    check_git_branch: bool = True,
) -> dict[str, Any]:
    """Verify branch, immutable artifacts, Phase 7B manifests, and all 2,624 videos."""
    branch = None
    if check_git_branch:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "branch", "--show-current"],
            capture_output=True,
            text=True,
            check=True,
        )
        branch = proc.stdout.strip()
        if branch != "research/final-model-refinement":
            raise RuntimeError(
                f"Expected branch 'research/final-model-refinement', got {branch!r}"
            )

    immutable = verify_immutable_artifacts(
        repo_root=repo_root,
        artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS,
    )

    p7b_report_path = (
        repo_root
        / "research"
        / "experiment12"
        / "results"
        / "phase7b_acquisition_and_partition_report.json"
    )
    p7b_report = json.loads(p7b_report_path.read_text(encoding="utf-8"))

    manifest_checks: dict[str, Any] = {}
    for key, entry in p7b_report["manifests"].items():
        mpath = repo_root / entry["path"]
        actual_sha = compute_sha256(mpath)
        if actual_sha != entry["sha256"]:
            raise ValueError(
                f"Phase 7B manifest {key} checksum mismatch: {actual_sha} != {entry['sha256']}"
            )
        manifest_checks[key] = {"path": entry["path"], "sha256": actual_sha, "verified": True}

    proto_v1_path = repo_root / p7b_report["protocol"]["path"]
    proto_v1_sha = compute_sha256(proto_v1_path)
    if proto_v1_sha != p7b_report["protocol"]["sha256"]:
        raise ValueError(
            f"Frozen protocol v1 checksum mismatch: {proto_v1_sha} != {p7b_report['protocol']['sha256']}"
        )

    master_rows = _read_csv_rows(repo_root / manifest_checks["ff_c23_all"]["path"])
    missing_videos = [
        r["video_id"]
        for r in master_rows
        if not (repo_root / r["local_relative_path"]).is_file()
    ]
    if missing_videos:
        raise FileNotFoundError(
            f"{len(missing_videos)} FF++ videos missing, e.g. {missing_videos[:5]}"
        )

    d_free_gb = round(shutil.disk_usage(repo_root).free / (1024**3), 2)
    return {
        "git_branch": branch,
        "immutable_artifacts_verified": immutable,
        "phase7b_manifests_verified": manifest_checks,
        "protocol_v1_verified": {"path": p7b_report["protocol"]["path"], "sha256": proto_v1_sha},
        "total_acquired_videos_verified": len(master_rows),
        "missing_acquired_videos": 0,
        "d_drive_free_gb": d_free_gb,
        "dfdc_closure": {
            "status": "deferred",
            "reason": "Kaggle restricts access following competition conclusion (HTTP 401 Unauthorized); no unofficial mirrors or alternative datasets used.",
            "cross_domain_video_generalization_claimed": False,
        },
    }


def _process_single_video_crops(task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract runtime-aligned YuNet largest-face crops for one video."""
    repo_root = Path(task["repo_root"])
    crop_output_root = Path(task["crop_output_root"])
    row = task["row"]
    max_frames = int(task["max_frames"])

    partition = row["partition"]
    video_id = row["video_id"]
    abs_path = repo_root / row["local_relative_path"]
    method = row["manipulation_method"]
    comp_id = row["component_id"]
    src_vid = row["source_video_id"]
    vid_slug = hashlib.sha256(f"{partition}|{video_id}".encode("utf-8")).hexdigest()[:12]
    vid_stem = Path(video_id).stem

    decoded_count = 0
    dropped_count = 0
    partially_decoded = False
    faces_detected = 0
    missing_face_frames = 0
    face_error_frames = 0
    decode_error_msg = ""
    frame_rows: list[dict[str, Any]] = []

    try:
        extraction = extract_video_frames_with_metadata(
            abs_path,
            max_frames=max_frames,
            enforce_duration_limit=True,
        )
        decoded_count = extraction.decoded_frame_count
        dropped_count = extraction.dropped_frame_count
        partially_decoded = extraction.is_partially_decoded

        for frame in extraction.frames:
            crop_rel = ""
            crop_sha = ""
            crop_w: int | str = ""
            crop_h: int | str = ""
            face_box_str = ""
            face_count = 0
            err_msg = ""

            try:
                det = detect_largest_face(frame.image)
                face_count = det.face_count
                if det.face is not None and det.face_box is not None:
                    faces_detected += 1
                    crop_status = "detected"
                    face_box_str = json.dumps(list(det.face_box))
                    crop_w, crop_h = det.face.size
                    crop_dest = (
                        crop_output_root
                        / partition
                        / method
                        / f"{vid_stem}_{vid_slug}_f{frame.frame_index:04d}.png"
                    )
                    crop_sha = _atomic_save_png(det.face, crop_dest)
                    crop_rel = crop_dest.relative_to(repo_root).as_posix()
                else:
                    missing_face_frames += 1
                    crop_status = "no_face"
            except FaceDetectionError as error:
                face_error_frames += 1
                crop_status = "face_detection_error"
                err_msg = str(error)

            ts = "" if frame.timestamp_seconds is None else frame.timestamp_seconds
            frame_rows.append(
                {
                    "record_id": f"{partition}:{video_id}:f{frame.frame_index}",
                    "split": partition,
                    "video_id": video_id,
                    "source_video_id": src_vid,
                    "relative_video_path": row["local_relative_path"],
                    "component_id": comp_id,
                    "manipulation_method": method,
                    "binary_label": row["binary_label"],
                    "label_name": row["label_name"],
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
        decode_error_msg = str(error)

    video_row = {
        "video_id": video_id,
        "source_video_id": src_vid,
        "relative_path": row["local_relative_path"],
        "split": partition,
        "component_id": comp_id,
        "manipulation_method": method,
        "binary_label": row["binary_label"],
        "label_name": row["label_name"],
        "source_sha256": row["actual_sha256"],
        "max_frames_target": max_frames,
        "frames_decoded": decoded_count,
        "frames_dropped": dropped_count,
        "is_partially_decoded": partially_decoded,
        "faces_detected": faces_detected,
        "missing_face_frames": missing_face_frames,
        "face_detection_error_frames": face_error_frames,
        "decode_error": decode_error_msg,
    }
    return video_row, frame_rows


def preprocess_partition_crops(
    manifest_rows: list[dict[str, str]],
    *,
    partition: str,
    max_frames: int,
    crop_output_root: Path,
    repo_root: Path = ROOT,
    sealed_eval_rows: list[dict[str, str]] | None = None,
    max_workers: int = PREPROCESS_WORKERS,
    progress_every: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Extract YuNet face crops for ONLY exp12_train or exp12_val."""
    if partition not in (TRAIN_PARTITION, VAL_PARTITION):
        raise ValueError(
            f"Refusing to preprocess forbidden partition {partition!r}; "
            f"only {TRAIN_PARTITION!r} and {VAL_PARTITION!r} are allowed."
        )

    sealed_ids = {r["video_id"] for r in (sealed_eval_rows or [])}
    sealed_comps = {r["component_id"] for r in (sealed_eval_rows or [])}

    ordered_rows = sorted(manifest_rows, key=lambda r: r["video_id"])
    for r in ordered_rows:
        if r["partition"] != partition:
            raise ValueError(f"Partition mismatch in manifest: {r['partition']!r} != {partition!r}")
        if r["manipulation_method"] not in ALLOWED_TRAIN_VAL_FF_METHODS:
            raise ValueError(
                f"Forbidden manipulation method {r['manipulation_method']!r} in {partition}; "
                f"{sorted(UNFAMILIAR_METHODS)} must stay sealed."
            )
        if r["video_id"] in sealed_ids or r["component_id"] in sealed_comps:
            raise ValueError(f"Sealed evaluation leak detected: {r['video_id']}")

    tasks = [
        {
            "repo_root": str(repo_root),
            "crop_output_root": str(crop_output_root),
            "row": r,
            "max_frames": max_frames,
        }
        for r in ordered_rows
    ]

    video_results: list[dict[str, Any]] = []
    frame_results: list[dict[str, Any]] = []

    if max_workers <= 1:
        for idx, task in enumerate(tasks, start=1):
            vrow, frows = _process_single_video_crops(task)
            video_results.append(vrow)
            frame_results.extend(frows)
            if progress_every and (idx % progress_every == 0 or idx == len(tasks)):
                print(f"  [{partition}] {idx}/{len(tasks)} videos preprocessed")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_single_video_crops, t) for t in tasks]
            completed = 0
            for fut in as_completed(futures):
                vrow, frows = fut.result()
                video_results.append(vrow)
                frame_results.extend(frows)
                completed += 1
                if progress_every and (completed % progress_every == 0 or completed == len(tasks)):
                    print(f"  [{partition}] {completed}/{len(tasks)} videos preprocessed")

    video_results.sort(key=lambda r: r["video_id"])
    frame_results.sort(key=lambda r: (r["video_id"], int(r["frame_index"])))

    stats = summarize_preprocessing_stats(video_results, frame_results, max_frames=max_frames)
    return video_results, frame_results, stats


def summarize_preprocessing_stats(
    video_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    *,
    max_frames: int,
) -> dict[str, Any]:
    """Compute exact aggregate, per-class, and per-method crop/failure statistics."""
    videos_total = len(video_rows)
    candidate_frames = videos_total * max_frames
    frames_decoded = sum(int(r["frames_decoded"]) for r in video_rows)
    frames_dropped = sum(int(r["frames_dropped"]) for r in video_rows)
    partial_decode_videos = sum(1 for r in video_rows if bool(r["is_partially_decoded"]))
    decode_failed_videos = sum(1 for r in video_rows if bool(r["decode_error"]))
    faces_detected = sum(int(r["faces_detected"]) for r in video_rows)
    no_face_frames = sum(int(r["missing_face_frames"]) for r in video_rows)
    face_error_frames = sum(int(r["face_detection_error_frames"]) for r in video_rows)

    by_class: dict[str, dict[str, Any]] = {}
    for cls_name in ("real", "fake"):
        sub = [r for r in video_rows if r["label_name"] == cls_name]
        dec = sum(int(r["frames_decoded"]) for r in sub)
        det = sum(int(r["faces_detected"]) for r in sub)
        nf = sum(int(r["missing_face_frames"]) for r in sub)
        fe = sum(int(r["face_detection_error_frames"]) for r in sub)
        by_class[cls_name] = {
            "videos": len(sub),
            "candidate_frames": len(sub) * max_frames,
            "frames_decoded": dec,
            "faces_detected": det,
            "no_face_frames": nf,
            "face_error_frames": fe,
            "decode_failed_videos": sum(1 for r in sub if bool(r["decode_error"])),
            "face_detection_rate": round(det / dec, 6) if dec else 0.0,
        }

    by_method: dict[str, dict[str, Any]] = {}
    for method in sorted({r["manipulation_method"] for r in video_rows}):
        sub = [r for r in video_rows if r["manipulation_method"] == method]
        dec = sum(int(r["frames_decoded"]) for r in sub)
        det = sum(int(r["faces_detected"]) for r in sub)
        nf = sum(int(r["missing_face_frames"]) for r in sub)
        fe = sum(int(r["face_detection_error_frames"]) for r in sub)
        by_method[method] = {
            "videos": len(sub),
            "candidate_frames": len(sub) * max_frames,
            "frames_decoded": dec,
            "faces_detected": det,
            "no_face_frames": nf,
            "face_error_frames": fe,
            "decode_failed_videos": sum(1 for r in sub if bool(r["decode_error"])),
            "face_detection_rate": round(det / dec, 6) if dec else 0.0,
        }

    videos_zero_faces = sum(1 for r in video_rows if int(r["faces_detected"]) == 0)
    videos_below_25pct_cov = sum(
        1
        for r in video_rows
        if int(r["frames_decoded"]) == 0
        or (int(r["faces_detected"]) / int(r["frames_decoded"])) < 0.25
    )

    return {
        "videos_total": videos_total,
        "candidate_frames_target": candidate_frames,
        "frames_decoded_total": frames_decoded,
        "frames_dropped_total": frames_dropped,
        "partial_decode_videos": partial_decode_videos,
        "decode_failed_videos": decode_failed_videos,
        "decode_failure_rate": round(decode_failed_videos / videos_total, 6) if videos_total else 0.0,
        "faces_detected_total": faces_detected,
        "no_face_frames_total": no_face_frames,
        "face_error_frames_total": face_error_frames,
        "face_detection_rate": round(faces_detected / frames_decoded, 6) if frames_decoded else 0.0,
        "no_face_rate": round(no_face_frames / frames_decoded, 6) if frames_decoded else 0.0,
        "videos_with_zero_faces": videos_zero_faces,
        "videos_below_25pct_coverage": videos_below_25pct_cov,
        "frame_manifest_rows": len(frame_rows),
        "by_class": by_class,
        "by_method": by_method,
    }


def audit_legacy_and_regression_provenance(
    *,
    repo_root: Path = ROOT,
    compute_dhash: bool = True,
) -> dict[str, Any]:
    """Audit legacy multigenerator crops and the 600-image regression cohort beyond exact hashes."""
    mg_refs_path = (
        repo_root / "research" / "experiment11" / "manifests" / "multigenerator_exp11_crop_refs.csv"
    )
    raw_mg_path = repo_root / "data" / "multigenerator" / "manifest.csv"
    img_reg_path = (
        repo_root / "research" / "experiment12" / "manifests" / "exp12_image_regression_cohort.csv"
    )
    e9_hold_path = repo_root / "research" / "experiment9_holdout_manifest.csv"

    mg_refs = _read_csv_rows(mg_refs_path)
    raw_mg = _read_csv_rows(raw_mg_path)
    img_reg = _read_csv_rows(img_reg_path)
    e9_hold = _read_csv_rows(e9_hold_path) if e9_hold_path.is_file() else []

    lt_usable = [
        r for r in mg_refs if r["effective_split"] == "legacy_train" and r["crop_status"] != "no_face"
    ]
    lv_usable = [
        r for r in mg_refs if r["effective_split"] == "legacy_valid" and r["crop_status"] != "no_face"
    ]

    lt_missing = sum(1 for r in lt_usable if not (repo_root / r["crop_relative_path"]).is_file())
    lv_missing = sum(1 for r in lv_usable if not (repo_root / r["crop_relative_path"]).is_file())

    reg_shas = {r["sha256"] for r in img_reg}
    lt_shas = {r["image_sha256"] for r in lt_usable}
    lv_shas = {r["image_sha256"] for r in lv_usable}

    mg_orig_names_by_split: dict[str, set[str]] = {"train": set(), "valid": set(), "test": set()}
    for r in raw_mg:
        sp = r["split"].strip()
        if sp in mg_orig_names_by_split:
            mg_orig_names_by_split[sp].add(Path(r["original_path"]).name.lower())

    reg_names = [Path(r["local_relative_path"]).name.lower() for r in img_reg]
    reg_name_set = set(reg_names)
    internal_dup_filenames = len(reg_names) - len(reg_name_set)
    e9_hold_names = {
        Path(r[c]).name.lower() for r in e9_hold for c in ("real_path", "fake_path") if r.get(c)
    }

    near_dhash_matches = 0
    exact_dhash_matches = 0
    if compute_dhash and img_reg and raw_mg:
        reg_hashes = [int(r["dhash"], 16) for r in img_reg if r.get("dhash")]
        for r in raw_mg:
            if r["split"] not in ("train", "valid"):
                continue
            p = repo_root / r["output_path"]
            if not p.is_file():
                continue
            with Image.open(p) as im:
                dh = int(compute_image_dhash_from_rgb(np.asarray(im.convert("RGB"))), 16)
            for rdh in reg_hashes:
                dist = (dh ^ rdh).bit_count()
                if dist == 0:
                    exact_dhash_matches += 1
                if dist <= DHASH_THRESHOLD:
                    near_dhash_matches += 1

    return {
        "legacy_train_usable_crops": len(lt_usable),
        "legacy_train_by_source": dict(sorted(Counter(r["source"] for r in lt_usable).items())),
        "legacy_train_by_label": dict(sorted(Counter(r["label"] for r in lt_usable).items())),
        "legacy_train_missing_files": lt_missing,
        "legacy_valid_usable_crops": len(lv_usable),
        "legacy_valid_missing_files": lv_missing,
        "legacy_excluded_train_valid_overlap_rows": sum(
            1 for r in mg_refs if r["excluded_overlap_or_duplicate"] == "True"
        ),
        "exact_sha256_overlap_reg_vs_legacy_train": len(reg_shas & lt_shas),
        "exact_sha256_overlap_reg_vs_legacy_valid": len(reg_shas & lv_shas),
        "filename_collisions": {
            "reg_internal_wiki_text2img_pair_count": internal_dup_filenames,
            "reg_vs_mg_train_shared_basename_count": len(reg_name_set & mg_orig_names_by_split["train"]),
            "reg_vs_mg_valid_shared_basename_count": len(reg_name_set & mg_orig_names_by_split["valid"]),
            "reg_vs_mg_test_shared_basename_count": len(reg_name_set & mg_orig_names_by_split["test"]),
            "reg_vs_e9_holdout_shared_basename_count": len(reg_name_set & e9_hold_names),
        },
        "dhash_screening_reg_vs_mg_train_valid": {
            "computed": compute_dhash,
            "max_hamming_threshold": DHASH_THRESHOLD,
            "exact_dhash_matches": exact_dhash_matches,
            "near_dhash_matches": near_dhash_matches,
        },
        "retain_legacy_train_for_anti_forgetting": True,
        "legacy_train_exclusion_guarantees": [
            "Only effective_split == 'legacy_train' (11,885 crops) is permitted in training sampling.",
            "legacy_valid (1,589 crops), multigenerator test (620 images), and exp12_image_regression_cohort (600 images) are strictly excluded from fitting.",
        ],
        "regression_cohort_independence_classification": "in_corpus_forgetting_check_only",
        "regression_cohort_limitations": [
            "The 600 reserved image regression candidates come from the same upstream corpora (FFHQ, StyleGAN, IMDb-Wiki, SD 1.5, SD 2.1) used in Experiment 9.",
            f"Beyond exact SHA-256 non-overlap, perceptual screening detected {near_dhash_matches} near-duplicate dHash<=4 pairs with multigenerator train/valid.",
            "SD 2.1 subfolder resolution splits share numbered basenames (e.g., woman_1178.jpg) across 512/768/1024 pools, and 1 internal wiki/text2img pair shares a filename inside the 600-image set.",
            "Must NOT be reported as an untouched independent cross-domain image benchmark.",
        ],
    }


def build_prospective_eval_protocol_v2(
    *,
    manifest_hashes: dict[str, str],
) -> dict[str, Any]:
    """Create exp12_prospective_eval_v2 reflecting FF++-only scope without altering v1."""
    return {
        "protocol_version": PROTOCOL_V2_NAME,
        "supersedes_for_ff_only_scope": "exp12_prospective_eval_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "dfdc_status": {
            "acquired": False,
            "status": "deferred",
            "reason": "Kaggle competition access restricted following conclusion (HTTP 401 Unauthorized); Experiment 12 evaluates FF++ source-component and unfamiliar-method generalization only.",
        },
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
            "max_duration_seconds": 60.0,
            "aggregation": "mean_face_fake_score",
            "decision_threshold": 0.50,
            "min_face_coverage": 0.25,
            "probability_type": "uncalibrated_softmax",
        },
        "manifest_hashes": manifest_hashes,
        "metric_definitions": {
            "primary_metric": "coverage_aware_video_balanced_accuracy",
            "coverage_aware_video_balanced_accuracy_formula": "0.5 * (correct_real / total_real + correct_fake / total_fake); INCONCLUSIVE counts as unsuccessful in total_real / total_fake.",
            "secondary_metric": "decided_only_balanced_accuracy",
            "decided_only_balanced_accuracy_formula": "0.5 * (correct_real / decided_real + correct_fake / decided_fake)",
            "authentic_recall_coverage_aware": "correct_real / total_real",
            "manipulated_recall_coverage_aware": "correct_fake / total_fake",
            "class_specific_decision_coverage": {"real": "decided_real / total_real", "fake": "decided_fake / total_fake"},
            "false_positive_rate_coverage_aware": "predicted_fake_on_real / total_real",
            "macro_f1": "unweighted mean of fake F1 and real F1 (reported on decided videos and end-to-end)",
            "roc_auc": ["roc_auc_all_usable", "roc_auc_decided"],
            "confusion_matrices": ["2x2_decided", "2x3_end_to_end_with_inconclusive"],
            "per_manipulation_method_recall": ["original", "Deepfakes", "FaceShifter", "FaceSwap", "Face2Face", "NeuralTextures"],
            "familiar_vs_unfamiliar_breakdown": {
                "familiar_manipulated": ["Deepfakes", "FaceShifter", "FaceSwap"],
                "unfamiliar_manipulated": ["Face2Face", "NeuralTextures"],
            },
            "uncertainty": "component_grouped_bootstrap_95ci_2000_replicates_seed42",
            "latency_metrics_ms": ["mean", "median", "p95"],
        },
        "acceptance_gates": {
            "mandatory_engineering": {
                "partition_leakage_violations_max": 0,
                "evaluation_completion_rate_min": 1.0,
                "decision_coverage_min": 0.90,
                "mean_latency_ms_max": 3000.0,
                "p95_latency_ms_max": 6500.0,
            },
            "classification_and_regression": {
                "primary_video_balanced_accuracy_delta_vs_e9_min": 0.05,
                "ff_val_authentic_recall_cov_min": 0.72,
                "ff_sealed_eval_authentic_recall_cov_min": 0.70,
                "ff_authentic_recall_max_drop_vs_e9": 0.0,
                "familiar_manipulated_recall_max_drop_vs_e9": 0.03,
                "unfamiliar_method_face2face_recall_cov_min": 0.55,
                "unfamiliar_method_neuraltextures_recall_cov_min": 0.55,
                "image_full_view_balanced_accuracy_max_regression_shared_ckpt": 0.015,
            },
            "governance_rules": [
                "Use exp12_val ONLY for epoch selection, early stopping, candidate comparison, and any justified fallback experiment.",
                "Do not run inference on exp12_sealed_eval until one final candidate is locked.",
                "Preserve FF-C23 (240) and Celeb-DF v2 (518) as fixed historical benchmarks; do not use them for training, checkpoint selection, or threshold tuning.",
                "If video gates pass while image full-view regresses >1.5 pp on in-corpus regression check, evaluate separate image (E9) and video (E12) checkpoints.",
            ],
        },
    }


def run_phase7c_preparation(
    *,
    repo_root: Path = ROOT,
    workers: int = PREPROCESS_WORKERS,
    check_git_branch: bool = True,
    compute_img_dhash: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 7C preflight, preprocessing, audits, and config serialization."""
    t_start = time.perf_counter()

    preflight = verify_phase7c_preflight(
        repo_root=repo_root,
        check_git_branch=check_git_branch,
    )

    man_dir = repo_root / "research" / "experiment12" / "manifests"
    cfg_dir = repo_root / "research" / "experiment12" / "configs"
    res_dir = repo_root / "research" / "experiment12" / "results"
    crop_root = repo_root / "data" / "experiment12" / "crops"

    train_manifest = _read_csv_rows(man_dir / "ff_c23_exp12_train.csv")
    val_manifest = _read_csv_rows(man_dir / "ff_c23_exp12_val.csv")
    sealed_manifest = _read_csv_rows(man_dir / "ff_c23_exp12_sealed_eval.csv")

    print("Preprocessing exp12_train face crops (1,704 videos x 12 frames = 20,448)...")
    t_tr = time.perf_counter()
    tr_vids, tr_frames, tr_stats = preprocess_partition_crops(
        train_manifest,
        partition=TRAIN_PARTITION,
        max_frames=TRAIN_FRAMES_PER_VIDEO,
        crop_output_root=crop_root,
        repo_root=repo_root,
        sealed_eval_rows=sealed_manifest,
        max_workers=workers,
    )
    tr_sec = round(time.perf_counter() - t_tr, 2)

    print("Preprocessing exp12_val face crops (368 videos x 16 frames = 5,888)...")
    t_va = time.perf_counter()
    va_vids, va_frames, va_stats = preprocess_partition_crops(
        val_manifest,
        partition=VAL_PARTITION,
        max_frames=VAL_FRAMES_PER_VIDEO,
        crop_output_root=crop_root,
        repo_root=repo_root,
        sealed_eval_rows=sealed_manifest,
        max_workers=workers,
    )
    va_sec = round(time.perf_counter() - t_va, 2)

    crop_manifests = {
        "ff_c23_exp12_train_videos": {
            "path": (man_dir / "ff_c23_exp12_train_videos.csv").relative_to(repo_root).as_posix(),
            "rows": len(tr_vids),
            "sha256": _write_csv(man_dir / "ff_c23_exp12_train_videos.csv", VIDEO_CROP_MANIFEST_FIELDS, tr_vids),
        },
        "ff_c23_exp12_train_frames": {
            "path": (man_dir / "ff_c23_exp12_train_frames.csv").relative_to(repo_root).as_posix(),
            "rows": len(tr_frames),
            "sha256": _write_csv(man_dir / "ff_c23_exp12_train_frames.csv", FRAME_CROP_MANIFEST_FIELDS, tr_frames),
        },
        "ff_c23_exp12_val_videos": {
            "path": (man_dir / "ff_c23_exp12_val_videos.csv").relative_to(repo_root).as_posix(),
            "rows": len(va_vids),
            "sha256": _write_csv(man_dir / "ff_c23_exp12_val_videos.csv", VIDEO_CROP_MANIFEST_FIELDS, va_vids),
        },
        "ff_c23_exp12_val_frames": {
            "path": (man_dir / "ff_c23_exp12_val_frames.csv").relative_to(repo_root).as_posix(),
            "rows": len(va_frames),
            "sha256": _write_csv(man_dir / "ff_c23_exp12_val_frames.csv", FRAME_CROP_MANIFEST_FIELDS, va_frames),
        },
    }

    print("Auditing legacy multigenerator crops and 600-image provenance...")
    provenance = audit_legacy_and_regression_provenance(
        repo_root=repo_root,
        compute_dhash=compute_img_dhash,
    )

    print("Verifying Dataset/Sampler pipeline and serializing configs (NO training)...")
    records, _, dataset_audit = load_verified_exp12_inputs(
        repo_root=repo_root,
        include_legacy_train=True,
        verify_file_hashes=True,
    )
    train_pool = records["ff_train"] + records["legacy_train"]
    _, epoch0_stats = build_exp12_epoch_indices(train_pool, epoch=0, seed=SEED)
    _, epoch1_stats = build_exp12_epoch_indices(train_pool, epoch=1, seed=SEED)

    all_manifest_hashes = {
        **{k: v["sha256"] for k, v in preflight["phase7b_manifests_verified"].items()},
        **{k: v["sha256"] for k, v in crop_manifests.items()},
    }

    train_cfg = {
        **EXP12A_TRAIN_CONFIG_TEMPLATE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": all_manifest_hashes,
        "dataset_pool_summary": dataset_audit,
        "verified_epoch0_coverage": epoch0_stats,
        "verified_epoch1_coverage": epoch1_stats,
        "estimated_resources": {
            "gpu_target": "NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)",
            "estimated_peak_vram_mb": "350-650 MiB with batch_size=32 and torch.autocast('cuda')",
            "estimated_epoch_time_seconds": "15-30 seconds/epoch including validation (~3-6 minutes total for 10 epochs)",
        },
    }
    train_cfg_path = cfg_dir / "exp12a_train_config.json"
    train_cfg_path.write_text(json.dumps(train_cfg, indent=2) + "\n", encoding="utf-8")

    proto_v2 = build_prospective_eval_protocol_v2(manifest_hashes=all_manifest_hashes)
    proto_v2_path = cfg_dir / f"{PROTOCOL_V2_NAME}.json"
    proto_v2_path.write_text(json.dumps(proto_v2, indent=2) + "\n", encoding="utf-8")

    # Re-verify protected artifacts and v1 protocol remained strictly unmodified
    verify_immutable_artifacts(repo_root=repo_root, artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS)
    if compute_sha256(cfg_dir / "exp12_prospective_eval_v1.json") != preflight["protocol_v1_verified"]["sha256"]:
        raise RuntimeError("exp12_prospective_eval_v1.json was modified!")

    crops_bytes = _dir_size_bytes(crop_root)
    total_exp12_data_bytes = _dir_size_bytes(repo_root / "data" / "experiment12")
    d_free_gb = round(shutil.disk_usage(repo_root).free / (1024**3), 2)

    report = {
        "phase": "Phase 7C",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "preflight": preflight,
        "sealed_eval_untouched": {
            "sealed_eval_videos": len(sealed_manifest),
            "sealed_eval_crops_dir_exists": (crop_root / SEALED_EVAL_PARTITION).exists(),
            "f2f_nt_in_train_or_val": False,
        },
        "train_preprocessing": tr_stats,
        "val_preprocessing": va_stats,
        "combined_preprocessing_totals": {
            "videos_total": tr_stats["videos_total"] + va_stats["videos_total"],
            "candidate_frames_target": tr_stats["candidate_frames_target"] + va_stats["candidate_frames_target"],
            "frames_decoded_total": tr_stats["frames_decoded_total"] + va_stats["frames_decoded_total"],
            "faces_detected_total": tr_stats["faces_detected_total"] + va_stats["faces_detected_total"],
            "no_face_frames_total": tr_stats["no_face_frames_total"] + va_stats["no_face_frames_total"],
            "face_error_frames_total": tr_stats["face_error_frames_total"] + va_stats["face_error_frames_total"],
            "decode_failed_videos": tr_stats["decode_failed_videos"] + va_stats["decode_failed_videos"],
        },
        "timings_seconds": {
            "train_preprocessing": tr_sec,
            "val_preprocessing": va_sec,
            "total": round(time.perf_counter() - t_start, 2),
        },
        "crop_manifests": crop_manifests,
        "legacy_image_provenance_audit": provenance,
        "dataset_and_sampler_verification": {
            "pool_audit": dataset_audit,
            "epoch0_coverage": epoch0_stats,
            "epoch1_coverage": epoch1_stats,
        },
        "configs_written": {
            "exp12a_train_config": {
                "path": train_cfg_path.relative_to(repo_root).as_posix(),
                "sha256": compute_sha256(train_cfg_path),
            },
            "exp12_prospective_eval_v2": {
                "path": proto_v2_path.relative_to(repo_root).as_posix(),
                "sha256": compute_sha256(proto_v2_path),
            },
        },
        "storage": {
            "crops_bytes": crops_bytes,
            "crops_mb": round(crops_bytes / (1024**2), 2),
            "crops_gb": round(crops_bytes / (1024**3), 3),
            "total_data_experiment12_bytes": total_exp12_data_bytes,
            "total_data_experiment12_gb": round(total_exp12_data_bytes / (1024**3), 3),
            "d_drive_free_gb": d_free_gb,
        },
        "ready_for_exp12a_training_pending_approval": (
            tr_stats["decode_failed_videos"] == 0
            and va_stats["decode_failed_videos"] == 0
            and not (crop_root / SEALED_EVAL_PARTITION).exists()
        ),
    }

    res_dir.mkdir(parents=True, exist_ok=True)
    rep_path = res_dir / "phase7c_preprocessing_and_infra_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7C: Preprocess FF++ train/val YuNet face crops and prepare Exp 12A config."
    )
    parser.add_argument("--workers", type=int, default=PREPROCESS_WORKERS)
    args = parser.parse_args()
    report = run_phase7c_preparation(workers=args.workers)
    print("=" * 60)
    print(f"Train crops: {report['train_preprocessing']['faces_detected_total']}/{report['train_preprocessing']['frames_decoded_total']}")
    print(f"Val crops:   {report['val_preprocessing']['faces_detected_total']}/{report['val_preprocessing']['frames_decoded_total']}")
    print(f"Crops size:  {report['storage']['crops_mb']} MB | D: free={report['storage']['d_drive_free_gb']} GB")
    print(f"Ready for Exp12A approval: {report['ready_for_exp12a_training_pending_approval']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
