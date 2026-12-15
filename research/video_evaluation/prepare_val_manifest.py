"""Phase 1A: FF-C23 validation video audit, manifest generation, and integrity checks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.video_processor import VideoProcessingError, get_video_metadata

RESEARCH_ID = "video_eval_e9_baseline"
SEED = 42
EXPECTED_CHECKPOINT_SHA256 = (
    "ad7a3d5644c591b0627c386f6110749db8e9c7f8288796247cc8698307039106"
)
EXPECTED_CLASS_TO_IDX = {"fake": 0, "real": 1}
CATEGORY_TO_LABEL = {
    "original": ("REAL", "real", 1),
    "Deepfakes": ("FAKE", "fake", 0),
    "FaceSwap": ("FAKE", "fake", 0),
    "FaceShifter": ("FAKE", "fake", 0),
}
MANIFEST_FIELDNAMES = [
    "video_id",
    "relative_path",
    "binary_label",
    "label_name",
    "manipulation_method",
    "split",
    "component_id",
    "sha256",
    "file_exists",
    "validation_status",
    "duration_seconds",
    "fps",
    "frame_count",
    "width",
    "height",
    "file_size_bytes",
    "e9_val_frame_overlap_count",
]


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_original_ff_labels(metadata_csv_dir: Path) -> dict[str, str]:
    """Load ground-truth REAL/FAKE labels from original FF-C23 category CSVs."""
    labels: dict[str, str] = {}
    for category, (expected_raw_label, _, _) in CATEGORY_TO_LABEL.items():
        csv_path = metadata_csv_dir / f"{category}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Original FF-C23 metadata CSV missing: {csv_path}"
            )
        for row in read_csv_rows(csv_path):
            file_path = row["File Path"].replace("\\", "/").strip()
            raw_label = row["Label"].strip().upper()
            if raw_label != expected_raw_label:
                raise ValueError(
                    f"Unexpected label {raw_label!r} for {file_path} in {csv_path}; "
                    f"expected {expected_raw_label!r}."
                )
            labels[file_path] = raw_label
    return labels


def validate_baseline_config(
    config_path: Path,
    *,
    repo_root: Path = ROOT,
    verify_checkpoint_hash: bool = True,
) -> dict[str, Any]:
    """Load and validate the Phase 1A baseline evaluation configuration."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("research_id") != RESEARCH_ID:
        raise ValueError(
            f"Unexpected research_id {config.get('research_id')!r}; expected {RESEARCH_ID!r}."
        )
    if config.get("class_to_idx") != EXPECTED_CLASS_TO_IDX:
        raise ValueError(
            f"Unexpected class_to_idx {config.get('class_to_idx')!r}; "
            f"expected {EXPECTED_CLASS_TO_IDX!r}."
        )
    if config.get("max_frames") != 16:
        raise ValueError("Baseline max_frames must be 16.")
    if config.get("decision_threshold") != 0.5:
        raise ValueError("Baseline decision_threshold must be 0.5.")
    if config.get("min_face_coverage") != 0.25:
        raise ValueError("Baseline min_face_coverage must be 0.25.")
    if config.get("aggregation_method") != "mean_face_fake_score":
        raise ValueError("Baseline aggregation_method must be 'mean_face_fake_score'.")
    if config.get("seed") != SEED:
        raise ValueError(f"Baseline seed must be {SEED}.")
    if "test" not in (config.get("excluded_splits") or []):
        raise ValueError("Sealed 'test' split must be listed in excluded_splits.")

    checkpoint_rel = Path(config["checkpoint_path"])
    checkpoint_abs = (
        checkpoint_rel if checkpoint_rel.is_absolute() else repo_root / checkpoint_rel
    )
    if not checkpoint_abs.is_file():
        raise FileNotFoundError(f"Experiment 9 checkpoint not found: {checkpoint_abs}")

    if verify_checkpoint_hash:
        actual_hash = compute_sha256(checkpoint_abs)
        if actual_hash != config.get("checkpoint_sha256"):
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: got {actual_hash}, "
                f"expected {config.get('checkpoint_sha256')}."
            )

    return config


def _collect_image_overlap(
    *,
    val_components: set[str],
    val_file_paths: set[str],
    ff_faces_csv: Path,
    dataset_v4_manifest: Path | None,
    multigenerator_manifest: Path | None,
    holdout_manifest: Path | None,
) -> dict[str, Any]:
    e9_eligible_val_frames_by_video: Counter[str] = Counter()
    e9_eligible_train_frames = 0
    ff_faces_val_rows = 0

    if ff_faces_csv.is_file():
        for row in read_csv_rows(ff_faces_csv):
            split = row["split"].strip()
            crop_ok = int(row["crop_width"]) >= 96 and int(row["crop_height"]) >= 96
            one_face = int(row["face_count"]) == 1
            if split == "val":
                ff_faces_val_rows += 1
                if crop_ok and one_face and row["source_video"] in val_file_paths:
                    e9_eligible_val_frames_by_video[row["source_video"]] += 1
            elif split == "train" and crop_ok and one_face:
                e9_eligible_train_frames += 1

    v4_overlap_splits: Counter[str] = Counter()
    if dataset_v4_manifest is not None and dataset_v4_manifest.is_file():
        for row in read_csv_rows(dataset_v4_manifest):
            if row.get("component_id") in val_components:
                v4_overlap_splits[row.get("v4_proposed_split", "unknown")] += 1

    multigenerator_sources: Counter[str] = Counter()
    if multigenerator_manifest is not None and multigenerator_manifest.is_file():
        for row in read_csv_rows(multigenerator_manifest):
            multigenerator_sources[row.get("source", "unknown")] += 1

    holdout_pairs = 0
    if holdout_manifest is not None and holdout_manifest.is_file():
        holdout_pairs = len(read_csv_rows(holdout_manifest))

    return {
        "e9_val_checkpoint_selection_videos": len(e9_eligible_val_frames_by_video),
        "e9_val_checkpoint_selection_frames": sum(
            e9_eligible_val_frames_by_video.values()
        ),
        "e9_val_frames_by_video": dict(e9_eligible_val_frames_by_video),
        "e9_ff_train_eligible_frames": e9_eligible_train_frames,
        "ff_faces_total_val_rows": ff_faces_val_rows,
        "dataset_v4_overlapping_component_rows": dict(v4_overlap_splits),
        "multigenerator_manifest_sources": dict(multigenerator_sources),
        "experiment9_dff_holdout_pairs": holdout_pairs,
    }


def check_manifest_integrity(
    manifest_rows: list[dict[str, Any]],
    *,
    splits_rows: list[dict[str, str]],
    original_labels: dict[str, str],
    video_root: Path,
    repo_root: Path = ROOT,
    verify_stored_sha256: bool = True,
) -> dict[str, Any]:
    """Run deterministic integrity, label, checksum, and leakage checks."""
    issues: list[str] = []

    split_components: dict[str, set[str]] = defaultdict(set)
    for row in splits_rows:
        split_components[row["split"].strip()].add(row["component_id"].strip())

    cross_split_overlaps = {
        "train_val": sorted(split_components["train"] & split_components["val"]),
        "train_test": sorted(split_components["train"] & split_components["test"]),
        "val_test": sorted(split_components["val"] & split_components["test"]),
    }
    for pair_name, overlap_ids in cross_split_overlaps.items():
        if overlap_ids:
            issues.append(
                f"Component overlap across splits ({pair_name}): {overlap_ids[:5]}"
            )

    seen_video_ids: set[str] = set()
    seen_paths: set[str] = set()
    duplicate_video_ids: list[str] = []
    duplicate_paths: list[str] = []
    missing_files: list[str] = []
    unreadable_videos: list[str] = []
    invalid_labels: list[str] = []
    checksum_mismatches: list[str] = []
    non_val_rows: list[str] = []
    manifest_components: set[str] = set()

    for row in manifest_rows:
        video_id = str(row["video_id"])
        rel_path = str(row["relative_path"]).replace("\\", "/")
        split = str(row["split"]).strip()
        method = str(row["manipulation_method"]).strip()
        component_id = str(row["component_id"]).strip()

        if video_id in seen_video_ids:
            duplicate_video_ids.append(video_id)
        seen_video_ids.add(video_id)

        if rel_path in seen_paths:
            duplicate_paths.append(rel_path)
        seen_paths.add(rel_path)

        if split != "val":
            non_val_rows.append(f"{video_id}:{split}")

        manifest_components.add(component_id)

        expected = CATEGORY_TO_LABEL.get(method)
        try:
            binary_label = int(row["binary_label"])
        except (TypeError, ValueError):
            binary_label = -1

        if (
            expected is None
            or binary_label != expected[2]
            or str(row["label_name"]) != expected[1]
        ):
            invalid_labels.append(video_id)
        else:
            meta_key = f"{method}/{Path(rel_path).name}"
            original_raw = original_labels.get(meta_key)
            if original_raw != expected[0]:
                invalid_labels.append(f"{video_id} (original={original_raw})")

        abs_path = repo_root / rel_path
        if not abs_path.is_file():
            missing_files.append(rel_path)
            continue

        if str(row["validation_status"]) != "valid":
            unreadable_videos.append(f"{rel_path}:{row['validation_status']}")

        if verify_stored_sha256:
            actual_sha = compute_sha256(abs_path)
            if actual_sha != row["sha256"]:
                checksum_mismatches.append(rel_path)

    if duplicate_video_ids:
        issues.append(f"Duplicate video_id entries: {duplicate_video_ids}")
    if duplicate_paths:
        issues.append(f"Duplicate relative_path entries: {duplicate_paths}")
    if non_val_rows:
        issues.append(f"Non-validation rows present: {non_val_rows}")
    if missing_files:
        issues.append(f"Missing video files ({len(missing_files)}): {missing_files[:5]}")
    if unreadable_videos:
        issues.append(
            f"Unreadable/invalid videos ({len(unreadable_videos)}): {unreadable_videos[:5]}"
        )
    if invalid_labels:
        issues.append(f"Invalid or mismatched labels: {invalid_labels[:5]}")
    if checksum_mismatches:
        issues.append(f"SHA-256 mismatches: {checksum_mismatches[:5]}")

    manifest_train_overlap = sorted(manifest_components & split_components["train"])
    manifest_test_overlap = sorted(manifest_components & split_components["test"])
    if manifest_train_overlap:
        issues.append(
            f"Validation manifest overlaps train components: {manifest_train_overlap}"
        )
    if manifest_test_overlap:
        issues.append(
            f"Validation manifest overlaps sealed test components: {manifest_test_overlap}"
        )

    local_test_videos = []
    splits_by_file = {
        row["file_path"].replace("\\", "/"): row["split"].strip()
        for row in splits_rows
    }
    if video_root.is_dir():
        for video_file in sorted(video_root.rglob("*.mp4")):
            rel_video = video_file.relative_to(video_root).as_posix()
            if splits_by_file.get(rel_video) == "test":
                local_test_videos.append(rel_video)
    if local_test_videos:
        issues.append(
            f"Sealed test videos unexpectedly present locally: {len(local_test_videos)}"
        )

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "duplicate_video_ids": duplicate_video_ids,
        "duplicate_paths": duplicate_paths,
        "missing_files": missing_files,
        "unreadable_videos": unreadable_videos,
        "invalid_labels": invalid_labels,
        "checksum_mismatches": checksum_mismatches,
        "non_val_rows": non_val_rows,
        "cross_split_component_overlaps": cross_split_overlaps,
        "manifest_train_component_overlap": manifest_train_overlap,
        "manifest_test_component_overlap": manifest_test_overlap,
        "local_sealed_test_video_count": len(local_test_videos),
    }


def build_validation_manifest(
    *,
    repo_root: Path = ROOT,
    splits_csv: Path | None = None,
    download_manifest_csv: Path | None = None,
    original_csv_dir: Path | None = None,
    ff_faces_csv: Path | None = None,
    video_root: Path | None = None,
    dataset_v4_manifest: Path | None = None,
    multigenerator_manifest: Path | None = None,
    holdout_manifest: Path | None = None,
    output_manifest_path: Path | None = None,
    output_audit_path: Path | None = None,
    config_path: Path | None = None,
    verify_checkpoint_hash: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit existing FF-C23 validation videos and write the Phase 1A manifest."""
    splits_csv = splits_csv or (repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv")
    download_manifest_csv = download_manifest_csv or (
        repo_root / "data" / "ff_c23_metadata" / "experiment7_download_manifest.csv"
    )
    original_csv_dir = original_csv_dir or (
        repo_root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
    )
    ff_faces_csv = ff_faces_csv or (repo_root / "data" / "ff_c23_metadata" / "experiment7_faces.csv")
    video_root = video_root or (repo_root / "data" / "ff_c23_videos" / "FaceForensics++_C23")
    dataset_v4_manifest = dataset_v4_manifest or (
        repo_root / "data" / "dataset_v4_draft" / "manifest.csv"
    )
    multigenerator_manifest = multigenerator_manifest or (
        repo_root / "data" / "multigenerator" / "manifest.csv"
    )
    holdout_manifest = holdout_manifest or (
        repo_root / "research" / "experiment9_holdout_manifest.csv"
    )
    config_path = config_path or (
        repo_root / "research" / "video_evaluation" / "configs" / "video_eval_e9_baseline.json"
    )
    output_manifest_path = output_manifest_path or (
        repo_root / "research" / "video_evaluation" / "manifests" / "ff_c23_val_manifest.csv"
    )
    output_audit_path = output_audit_path or (
        repo_root / "research" / "video_evaluation" / "results" / "phase1a_dataset_audit.json"
    )

    config = validate_baseline_config(
        config_path,
        repo_root=repo_root,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )

    splits_rows = read_csv_rows(splits_csv)
    download_rows = read_csv_rows(download_manifest_csv)
    original_labels = load_original_ff_labels(original_csv_dir)

    splits_lookup = {
        row["file_path"].replace("\\", "/").strip(): row
        for row in splits_rows
    }

    val_candidates = [
        row for row in download_rows
        if row["split"].strip() == "val"
    ]
    val_candidates.sort(
        key=lambda r: (
            r["component_id"].strip(),
            r["category"].strip(),
            r["file_path"].replace("\\", "/").strip(),
        )
    )

    val_components = {row["component_id"].strip() for row in val_candidates}
    val_file_paths = {row["file_path"].replace("\\", "/").strip() for row in val_candidates}
    image_overlap = _collect_image_overlap(
        val_components=val_components,
        val_file_paths=val_file_paths,
        ff_faces_csv=ff_faces_csv,
        dataset_v4_manifest=dataset_v4_manifest,
        multigenerator_manifest=multigenerator_manifest,
        holdout_manifest=holdout_manifest,
    )

    manifest_rows: list[dict[str, Any]] = []
    for candidate in val_candidates:
        rel_ff_path = candidate["file_path"].replace("\\", "/").strip()
        category = candidate["category"].strip()
        component_id = candidate["component_id"].strip()

        split_row = splits_lookup.get(rel_ff_path)
        if split_row is None:
            raise ValueError(f"Video missing from experiment7_splits.csv: {rel_ff_path}")
        if split_row["split"].strip() != "val":
            raise ValueError(
                f"Split mismatch for {rel_ff_path}: download manifest='val', "
                f"splits.csv={split_row['split']!r}"
            )
        if split_row["component_id"].strip() != component_id:
            raise ValueError(f"Component mismatch for {rel_ff_path}")

        expected_raw, label_name, binary_label = CATEGORY_TO_LABEL[category]
        if candidate["label"].strip().upper() != expected_raw:
            raise ValueError(f"Download manifest label mismatch for {rel_ff_path}")

        video_abs = video_root / rel_ff_path
        relative_path = video_abs.relative_to(repo_root).as_posix()
        file_exists = video_abs.is_file()

        sha256_hex = ""
        file_size_bytes = 0
        validation_status = "missing"
        duration_seconds = ""
        fps = ""
        frame_count = ""
        width = ""
        height = ""

        if file_exists:
            file_size_bytes = video_abs.stat().st_size
            sha256_hex = compute_sha256(video_abs)
            try:
                meta = get_video_metadata(video_abs)
                validation_status = "valid"
                duration_seconds = meta.duration_seconds
                fps = meta.fps
                frame_count = meta.frame_count
                width = meta.width
                height = meta.height
            except VideoProcessingError as error:
                validation_status = f"invalid:{error}"

        manifest_rows.append({
            "video_id": rel_ff_path,
            "relative_path": relative_path,
            "binary_label": binary_label,
            "label_name": label_name,
            "manipulation_method": category,
            "split": "val",
            "component_id": component_id,
            "sha256": sha256_hex,
            "file_exists": file_exists,
            "validation_status": validation_status,
            "duration_seconds": duration_seconds,
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "file_size_bytes": file_size_bytes,
            "e9_val_frame_overlap_count": image_overlap["e9_val_frames_by_video"].get(
                rel_ff_path, 0
            ),
        })

    integrity = check_manifest_integrity(
        manifest_rows,
        splits_rows=splits_rows,
        original_labels=original_labels,
        video_root=video_root,
        repo_root=repo_root,
        verify_stored_sha256=True,
    )

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(manifest_rows)

    label_counts = Counter(row["label_name"] for row in manifest_rows)
    method_counts = Counter(row["manipulation_method"] for row in manifest_rows)
    valid_count = sum(1 for row in manifest_rows if row["validation_status"] == "valid")

    audit_report = {
        "research_id": RESEARCH_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config["seed"],
        "checkpoint": {
            "path": config["checkpoint_path"],
            "sha256": config["checkpoint_sha256"],
            "class_to_idx": config["class_to_idx"],
        },
        "dataset_audit": {
            "splits_csv_counts": {
                f"{split}:{cat}": count
                for (split, cat), count in sorted(
                    Counter((r["split"], r["category"]) for r in splits_rows).items()
                )
            },
            "download_manifest_counts": {
                f"{split}:{cat}": count
                for (split, cat), count in sorted(
                    Counter((r["split"], r["category"]) for r in download_rows).items()
                )
            },
            "validation_videos_total": len(manifest_rows),
            "validation_videos_readable": valid_count,
            "validation_components": len(val_components),
            "class_distribution": dict(sorted(label_counts.items())),
            "manipulation_method_distribution": dict(sorted(method_counts.items())),
            "manifest_sha256": compute_sha256(output_manifest_path),
        },
        "leakage_and_isolation": {
            "component_disjoint_across_ff_splits": (
                not any(integrity["cross_split_component_overlaps"].values())
            ),
            "subject_disjoint_verified": False,
            "subject_disjoint_note": (
                "FF-C23 original metadata provides no actor or speaker identity IDs; "
                "component-disjointness does not establish identity-disjointness."
            ),
            "sealed_test_split_untouched": (
                integrity["local_sealed_test_video_count"] == 0
                and not integrity["manifest_test_component_overlap"]
            ),
            "image_training_and_selection_overlap": {
                "e9_val_checkpoint_selection_videos": image_overlap[
                    "e9_val_checkpoint_selection_videos"
                ],
                "e9_val_checkpoint_selection_frames": image_overlap[
                    "e9_val_checkpoint_selection_frames"
                ],
                "e9_ff_train_eligible_frames": image_overlap["e9_ff_train_eligible_frames"],
                "dataset_v4_overlapping_component_rows": image_overlap[
                    "dataset_v4_overlapping_component_rows"
                ],
                "multigenerator_manifest_sources": image_overlap[
                    "multigenerator_manifest_sources"
                ],
                "experiment9_dff_holdout_pairs": image_overlap[
                    "experiment9_dff_holdout_pairs"
                ],
                "overlap_assessment": (
                    "Validation videos are component-disjoint from E9 FF-C23 training videos, "
                    "but 145 of 160 validation videos contributed 702 frames to E9 checkpoint "
                    "selection (development validation). This benchmark measures in-domain "
                    "validation performance, not unseen generalization."
                ),
            },
        },
        "integrity_checks": integrity,
    }

    output_audit_path.parent.mkdir(parents=True, exist_ok=True)
    output_audit_path.write_text(
        json.dumps(audit_report, indent=2) + "\n",
        encoding="utf-8",
    )

    return manifest_rows, audit_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit local FF-C23 validation videos and build Phase 1A manifest."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any integrity check fails.",
    )
    args = parser.parse_args()

    rows, report = build_validation_manifest()
    print(f"Research ID: {report['research_id']}")
    print(f"Validation videos: {len(rows)} (readable: {report['dataset_audit']['validation_videos_readable']})")
    print(f"Classes: {report['dataset_audit']['class_distribution']}")
    print(f"Methods: {report['dataset_audit']['manipulation_method_distribution']}")
    print(f"Integrity passed: {report['integrity_checks']['passed']}")
    if report["integrity_checks"]["issues"]:
        for issue in report["integrity_checks"]["issues"]:
            print(f"ISSUE: {issue}")
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
