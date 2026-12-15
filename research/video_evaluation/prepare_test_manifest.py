"""Phase 3A: Sealed FF-C23 test metadata audit, deterministic 240-video subset selection,
download manifest generation, and frozen evaluation protocol verification.

Does NOT download media or decode/run inference on test videos.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.video_evaluation.prepare_val_manifest import (
    CATEGORY_TO_LABEL,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_CLASS_TO_IDX,
    compute_sha256,
    load_original_ff_labels,
    read_csv_rows,
)


PROTOCOL_VERSION = "video_eval_e9_sealed_test_v1"
SEED = 42
TARGET_COMPONENT_COUNT = 30  # 30 components * 8 videos = 240 videos (60 per method)
EXPECTED_YUNET_SHA256 = (
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
)
OFFICIAL_FF_SOURCE_REF = (
    "FaceForensics++ (c23 / HQ) - Rossler et al., ICCV 2019 "
    "(official FF++ Terms of Use authorization required)"
)
KAGGLE_MIRROR_DATASET = "xdxd003/ff-c23"

TEST_MANIFEST_FIELDNAMES = [
    "video_id",
    "source_video_id",
    "component_id",
    "split",
    "manipulation_method",
    "binary_label",
    "label_name",
    "expected_local_relative_path",
    "official_source_reference",
    "download_source",
    "kaggle_path",
    "expected_frame_count",
    "expected_file_size_mb",
    "availability_status",
]


def default_frozen_protocol_template() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "research_id": PROTOCOL_VERSION,
        "description": (
            "Frozen independent video evaluation protocol on the component-disjoint "
            "FF-C23 sealed test subset (240 videos across 30 complete components)."
        ),
        "seed": SEED,
        "checkpoint_path": "models/efficientnet_b0_experiment9_best.pth",
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "class_to_idx": dict(EXPECTED_CLASS_TO_IDX),
        "sampling": {
            "max_frames": 16,
            "strategy": "uniform_linspace",
            "max_duration_seconds": 60.0,
        },
        "face_detection": {
            "detector": "yunet",
            "model_path": "models/face_detection/yunet.onnx",
            "model_sha256": EXPECTED_YUNET_SHA256,
            "score_threshold": 0.7,
            "nms_threshold": 0.3,
            "top_k": 5000,
            "selection_policy": "largest_valid_area_then_detector_order",
            "margin": 0.0,
        },
        "aggregation": {
            "method": "mean_face_fake_score",
            "decision_threshold": 0.5,
            "min_face_coverage": 0.25,
            "probability_type": "uncalibrated_softmax",
        },
        "metrics": [
            "decided_accuracy",
            "decided_balanced_accuracy",
            "fake_precision",
            "fake_recall",
            "fake_f1",
            "real_precision",
            "real_recall",
            "real_f1",
            "macro_f1",
            "confusion_matrix",
            "roc_auc_decided",
            "roc_auc_all_usable",
            "decision_coverage",
            "inconclusive_rate",
            "end_to_end_correct_rate",
            "per_method_decided_recall",
            "component_grouped_bootstrap_ci",
            "inference_latency_ms",
        ],
        "inconclusive_handling": (
            "Exclude INCONCLUSIVE predictions from decided-only metrics (always reporting "
            "decided_count / completed_count), count INCONCLUSIVE as not correctly classified "
            "in end_to_end_correct_rate, and report inconclusive_rate plus reason breakdown."
        ),
        "dataset_manifest": {
            "path": "research/video_evaluation/manifests/ff_c23_test_subset_manifest.csv",
            "sha256": "",
            "expected_video_count": TARGET_COMPONENT_COUNT * 8,
            "expected_component_count": TARGET_COMPONENT_COUNT,
            "split": "test",
            "allowed_splits": ["test"],
            "excluded_splits": ["train", "val"],
        },
        "acceptance_criteria": {
            "mandatory_functional": {
                "completion_rate_min": 1.0,
                "leakage_violations_max": 0,
                "decision_coverage_min": 0.9,
                "mean_latency_ms_max": 3000.0,
                "p95_latency_ms_max": 6500.0,
                "probability_type_required": "uncalibrated_softmax",
            },
            "aspirational_classification": {
                "decided_balanced_accuracy_min": 0.68,
                "decided_balanced_accuracy_strong": 0.72,
                "decided_fake_recall_min": 0.70,
                "decided_real_recall_min": 0.65,
                "roc_auc_decided_min": 0.72,
                "per_method_recall_floor": 0.50,
            },
            "governance_note": (
                "Failing aspirational classification targets triggers model/calibration "
                "improvement recommendations rather than post-hoc threshold tuning on test."
            ),
        },
    }


def audit_sealed_test_metadata(
    *,
    splits_rows: list[dict[str, str]],
    download_rows: list[dict[str, str]],
    original_labels: dict[str, str],
    ff_faces_csv: Path | None = None,
    dataset_v4_manifest: Path | None = None,
) -> dict[str, Any]:
    """Audit all FF-C23 test-split records for completeness and cross-split isolation."""
    by_split_comp: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in splits_rows:
        split = row["split"].strip()
        comp_id = row["component_id"].strip()
        by_split_comp[split][comp_id].append(row)

    train_comps = set(by_split_comp["train"])
    val_comps = set(by_split_comp["val"])
    test_comps = set(by_split_comp["test"])

    train_source_ids = {vid for comp in train_comps for vid in comp.split("_")}
    val_source_ids = {vid for comp in val_comps for vid in comp.split("_")}
    test_source_ids = {vid for comp in test_comps for vid in comp.split("_")}

    dl_test_rows = [r for r in download_rows if r["split"].strip() == "test"]
    dl_components = {r["component_id"].strip() for r in download_rows}

    faces_test_overlap = 0
    if ff_faces_csv is not None and ff_faces_csv.is_file():
        for row in read_csv_rows(ff_faces_csv):
            if row["split"].strip() == "test" or row["component_id"].strip() in test_comps:
                faces_test_overlap += 1

    v4_test_overlap = 0
    if dataset_v4_manifest is not None and dataset_v4_manifest.is_file():
        for row in read_csv_rows(dataset_v4_manifest):
            if row.get("component_id", "").strip() in test_comps:
                v4_test_overlap += 1

    test_rows = [r for rows in by_split_comp["test"].values() for r in rows]
    category_counts = Counter(r["category"].strip() for r in test_rows)
    label_counts = Counter(r["label"].strip().upper() for r in test_rows)

    complete_test_components = []
    incomplete_test_components = []
    label_mismatches = []
    for comp_id in sorted(test_comps):
        comp_rows = by_split_comp["test"][comp_id]
        cat_hist = Counter(r["category"].strip() for r in comp_rows)
        if dict(cat_hist) == {
            "original": 2,
            "Deepfakes": 2,
            "FaceShifter": 2,
            "FaceSwap": 2,
        }:
            complete_test_components.append(comp_id)
        else:
            incomplete_test_components.append(comp_id)

        for r in comp_rows:
            fp = r["file_path"].replace("\\", "/").strip()
            cat = r["category"].strip()
            expected_raw = CATEGORY_TO_LABEL[cat][0]
            if r["label"].strip().upper() != expected_raw or original_labels.get(fp) != expected_raw:
                label_mismatches.append(fp)

    total_test_mb = sum(float(r["file_size_mb"]) for r in test_rows)
    frame_counts = [int(r["frame_count"]) for r in test_rows]

    return {
        "total_test_components": len(test_comps),
        "complete_test_components": len(complete_test_components),
        "incomplete_test_components": incomplete_test_components,
        "total_test_videos": len(test_rows),
        "test_class_distribution": dict(sorted(label_counts.items())),
        "test_category_distribution": dict(sorted(category_counts.items())),
        "total_test_size_mb": round(total_test_mb, 2),
        "test_frame_count_min": min(frame_counts) if frame_counts else None,
        "test_frame_count_max": max(frame_counts) if frame_counts else None,
        "isolation_checks": {
            "component_overlap_train_test": sorted(train_comps & test_comps),
            "component_overlap_val_test": sorted(val_comps & test_comps),
            "source_video_id_overlap_train_test": sorted(train_source_ids & test_source_ids),
            "source_video_id_overlap_val_test": sorted(val_source_ids & test_source_ids),
            "download_manifest_test_rows": len(dl_test_rows),
            "download_manifest_test_component_overlap": sorted(dl_components & test_comps),
            "e9_faces_csv_test_overlap": faces_test_overlap,
            "dataset_v4_test_component_overlap": v4_test_overlap,
            "label_mismatches": label_mismatches,
        },
        "subject_disjoint_verified": False,
        "subject_disjoint_note": (
            "FF-C23 original metadata includes no actor or speaker identity IDs; "
            "component- and source-video-ID disjointness are verified, while cross-clip "
            "actor identity overlap cannot be excluded from metadata alone."
        ),
        "complete_component_ids": complete_test_components,
        "by_test_component": dict(by_split_comp["test"]),
    }


def select_deterministic_test_subset(
    audit: dict[str, Any],
    *,
    component_count: int = TARGET_COMPONENT_COUNT,
    seed: int = SEED,
) -> tuple[list[str], list[dict[str, str]]]:
    """Deterministically sample complete test components without splitting groups."""
    eligible = sorted(audit["complete_component_ids"])
    if len(eligible) < component_count:
        raise ValueError(
            f"Requested {component_count} complete test components, "
            f"only {len(eligible)} available."
        )
    rng = random.Random(seed)
    selected_components = sorted(rng.sample(eligible, component_count))

    selected_rows: list[dict[str, str]] = []
    for comp_id in selected_components:
        comp_rows = sorted(
            audit["by_test_component"][comp_id],
            key=lambda r: (r["category"].strip(), r["file_path"].replace("\\", "/").strip()),
        )
        selected_rows.extend(comp_rows)

    return selected_components, selected_rows


def validate_test_manifest_and_protocol(
    manifest_rows: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    manifest_path: Path,
    splits_rows: list[dict[str, str]],
    original_labels: dict[str, str],
    repo_root: Path = ROOT,
    verify_binary_hashes: bool = True,
) -> dict[str, Any]:
    """Validate frozen test manifest structure, isolation, labels, and protocol hashes."""
    issues: list[str] = []

    train_comps = {r["component_id"].strip() for r in splits_rows if r["split"].strip() == "train"}
    val_comps = {r["component_id"].strip() for r in splits_rows if r["split"].strip() == "val"}
    test_splits_lookup = {
        r["file_path"].replace("\\", "/").strip(): r
        for r in splits_rows
        if r["split"].strip() == "test"
    }

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    selected_comps: set[str] = set()
    comp_categories: dict[str, Counter[str]] = defaultdict(Counter)

    for row in manifest_rows:
        vid = str(row["video_id"]).strip()
        rel_path = str(row["expected_local_relative_path"]).replace("\\", "/").strip()
        comp_id = str(row["component_id"]).strip()
        method = str(row["manipulation_method"]).strip()
        split = str(row["split"]).strip()

        if not vid or vid in seen_ids:
            issues.append(f"Duplicate or missing video_id: {vid!r}")
        seen_ids.add(vid)

        if not rel_path or rel_path in seen_paths:
            issues.append(f"Duplicate or missing local path: {rel_path!r}")
        seen_paths.add(rel_path)

        if split != "test":
            issues.append(f"Non-test split in test manifest: {vid}:{split}")
        if comp_id in train_comps or comp_id in val_comps:
            issues.append(f"Test component overlaps train/val: {comp_id}")
        if vid not in test_splits_lookup:
            issues.append(f"Video not in sealed test split: {vid}")
        elif test_splits_lookup[vid]["component_id"].strip() != comp_id:
            issues.append(f"Component mismatch for {vid}")

        expected = CATEGORY_TO_LABEL.get(method)
        try:
            b_label = int(row["binary_label"])
        except (TypeError, ValueError):
            b_label = -1

        if (
            expected is None
            or b_label != expected[2]
            or str(row["label_name"]).strip() != expected[1]
            or original_labels.get(vid) != expected[0]
        ):
            issues.append(f"Label mismatch for {vid}")

        selected_comps.add(comp_id)
        comp_categories[comp_id][method] += 1

    incomplete_groups = [
        c for c, cnt in comp_categories.items()
        if dict(cnt) != {"original": 2, "Deepfakes": 2, "FaceShifter": 2, "FaceSwap": 2}
    ]
    if incomplete_groups:
        issues.append(f"Incomplete component groups in subset: {incomplete_groups}")

    # Validate frozen protocol invariants and SHA-256 hashes
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        issues.append(f"Unexpected protocol_version: {protocol.get('protocol_version')!r}")
    if protocol.get("class_to_idx") != EXPECTED_CLASS_TO_IDX:
        issues.append(f"Unexpected class_to_idx: {protocol.get('class_to_idx')!r}")
    if protocol.get("seed") != SEED:
        issues.append(f"Unexpected seed: {protocol.get('seed')!r}")

    sampling = protocol.get("sampling") or {}
    agg = protocol.get("aggregation") or {}
    if sampling.get("max_frames") != 16 or sampling.get("max_duration_seconds") != 60.0:
        issues.append("Frozen sampling parameters deviate from production baseline.")
    if (
        agg.get("method") != "mean_face_fake_score"
        or agg.get("decision_threshold") != 0.5
        or agg.get("min_face_coverage") != 0.25
        or agg.get("probability_type") != "uncalibrated_softmax"
    ):
        issues.append("Frozen aggregation parameters deviate from production baseline.")

    ds_cfg = protocol.get("dataset_manifest") or {}
    if ds_cfg.get("expected_video_count") != len(manifest_rows):
        issues.append(
            f"Expected video count {ds_cfg.get('expected_video_count')} != {len(manifest_rows)}"
        )
    if ds_cfg.get("expected_component_count") != len(selected_comps):
        issues.append(
            f"Expected component count {ds_cfg.get('expected_component_count')} != {len(selected_comps)}"
        )

    actual_manifest_sha = compute_sha256(manifest_path)
    if ds_cfg.get("sha256") != actual_manifest_sha:
        issues.append(
            f"Manifest SHA-256 mismatch: protocol={ds_cfg.get('sha256')}, actual={actual_manifest_sha}"
        )

    if verify_binary_hashes:
        ckpt_path = repo_root / protocol["checkpoint_path"]
        if not ckpt_path.is_file() or compute_sha256(ckpt_path) != protocol.get("checkpoint_sha256"):
            issues.append("Experiment 9 checkpoint missing or SHA-256 mismatch.")
        yunet_rel = (protocol.get("face_detection") or {}).get("model_path", "")
        yunet_path = repo_root / yunet_rel
        expected_yunet_sha = (protocol.get("face_detection") or {}).get("model_sha256")
        if not yunet_path.is_file() or compute_sha256(yunet_path) != expected_yunet_sha:
            issues.append("YuNet ONNX model missing or SHA-256 mismatch.")

    if not (protocol.get("acceptance_criteria") or {}).get("mandatory_functional"):
        issues.append("Missing mandatory_functional acceptance criteria.")
    if not (protocol.get("acceptance_criteria") or {}).get("aspirational_classification"):
        issues.append("Missing aspirational_classification acceptance criteria.")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "manifest_video_count": len(manifest_rows),
        "manifest_component_count": len(selected_comps),
        "manifest_sha256": actual_manifest_sha,
    }


def prepare_sealed_test_evaluation(
    *,
    repo_root: Path = ROOT,
    splits_csv: Path | None = None,
    download_manifest_csv: Path | None = None,
    original_csv_dir: Path | None = None,
    ff_faces_csv: Path | None = None,
    dataset_v4_manifest: Path | None = None,
    video_root: Path | None = None,
    output_manifest_path: Path | None = None,
    output_protocol_path: Path | None = None,
    output_audit_path: Path | None = None,
    component_count: int = TARGET_COMPONENT_COUNT,
    seed: int = SEED,
    verify_binary_hashes: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    splits_csv = splits_csv or (repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv")
    download_manifest_csv = download_manifest_csv or (
        repo_root / "data" / "ff_c23_metadata" / "experiment7_download_manifest.csv"
    )
    original_csv_dir = original_csv_dir or (
        repo_root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
    )
    ff_faces_csv = ff_faces_csv or (repo_root / "data" / "ff_c23_metadata" / "experiment7_faces.csv")
    dataset_v4_manifest = dataset_v4_manifest or (
        repo_root / "data" / "dataset_v4_draft" / "manifest.csv"
    )
    video_root = video_root or (repo_root / "data" / "ff_c23_videos" / "FaceForensics++_C23")
    output_manifest_path = output_manifest_path or (
        repo_root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
    )
    output_protocol_path = output_protocol_path or (
        repo_root / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
    )
    output_audit_path = output_audit_path or (
        repo_root / "research" / "video_evaluation" / "results" / "phase3a_test_preparation_audit.json"
    )

    splits_rows = read_csv_rows(splits_csv)
    download_rows = read_csv_rows(download_manifest_csv)
    original_labels = load_original_ff_labels(original_csv_dir)

    audit = audit_sealed_test_metadata(
        splits_rows=splits_rows,
        download_rows=download_rows,
        original_labels=original_labels,
        ff_faces_csv=ff_faces_csv,
        dataset_v4_manifest=dataset_v4_manifest,
    )

    iso = audit["isolation_checks"]
    if any([
        iso["component_overlap_train_test"],
        iso["component_overlap_val_test"],
        iso["source_video_id_overlap_train_test"],
        iso["source_video_id_overlap_val_test"],
        iso["download_manifest_test_rows"] > 0,
        iso["download_manifest_test_component_overlap"],
        iso["e9_faces_csv_test_overlap"] > 0,
        iso["dataset_v4_test_component_overlap"] > 0,
        iso["label_mismatches"],
    ]):
        raise ValueError(f"Sealed test isolation/metadata check failed: {iso}")

    selected_components, selected_rows = select_deterministic_test_subset(
        audit,
        component_count=component_count,
        seed=seed,
    )

    manifest_rows: list[dict[str, Any]] = []
    for row in selected_rows:
        fp = row["file_path"].replace("\\", "/").strip()
        method = row["category"].strip()
        comp_id = row["component_id"].strip()
        _, label_name, binary_label = CATEGORY_TO_LABEL[method]
        local_abs = video_root / fp
        expected_rel = local_abs.relative_to(repo_root).as_posix()
        availability = "available" if local_abs.is_file() else "not_downloaded"
        manifest_rows.append({
            "video_id": fp,
            "source_video_id": Path(fp).stem,
            "component_id": comp_id,
            "split": "test",
            "manipulation_method": method,
            "binary_label": binary_label,
            "label_name": label_name,
            "expected_local_relative_path": expected_rel,
            "official_source_reference": OFFICIAL_FF_SOURCE_REF,
            "download_source": f"kaggle:{KAGGLE_MIRROR_DATASET} (authorization_check_required)",
            "kaggle_path": f"FaceForensics++_C23/{fp}",
            "expected_frame_count": int(row["frame_count"]),
            "expected_file_size_mb": float(row["file_size_mb"]),
            "availability_status": availability,
        })

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEST_MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(manifest_rows)

    manifest_sha256 = compute_sha256(output_manifest_path)

    protocol = default_frozen_protocol_template()
    protocol["dataset_manifest"]["path"] = (
        output_manifest_path.relative_to(repo_root).as_posix()
        if output_manifest_path.is_relative_to(repo_root)
        else str(output_manifest_path)
    )
    protocol["dataset_manifest"]["sha256"] = manifest_sha256
    protocol["dataset_manifest"]["expected_video_count"] = len(manifest_rows)
    protocol["dataset_manifest"]["expected_component_count"] = len(selected_components)
    if not verify_binary_hashes:
        ckpt_abs = repo_root / protocol["checkpoint_path"]
        if ckpt_abs.is_file():
            protocol["checkpoint_sha256"] = compute_sha256(ckpt_abs)
        yunet_abs = repo_root / protocol["face_detection"]["model_path"]
        if yunet_abs.is_file():
            protocol["face_detection"]["model_sha256"] = compute_sha256(yunet_abs)

    output_protocol_path.parent.mkdir(parents=True, exist_ok=True)
    output_protocol_path.write_text(
        json.dumps(protocol, indent=2) + "\n",
        encoding="utf-8",
    )

    validation = validate_test_manifest_and_protocol(
        manifest_rows,
        protocol,
        manifest_path=output_manifest_path,
        splits_rows=splits_rows,
        original_labels=original_labels,
        repo_root=repo_root,
        verify_binary_hashes=verify_binary_hashes,
    )

    subset_size_mb = round(sum(float(r["expected_file_size_mb"]) for r in manifest_rows), 2)
    subset_class_dist = dict(sorted(Counter(r["label_name"] for r in manifest_rows).items()))
    subset_method_dist = dict(
        sorted(Counter(r["manipulation_method"] for r in manifest_rows).items())
    )
    availability_dist = dict(
        sorted(Counter(r["availability_status"] for r in manifest_rows).items())
    )

    audit_report = {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "sealed_pool_audit": {
            "total_test_components": audit["total_test_components"],
            "complete_test_components": audit["complete_test_components"],
            "incomplete_test_components": audit["incomplete_test_components"],
            "total_test_videos": audit["total_test_videos"],
            "test_class_distribution": audit["test_class_distribution"],
            "test_category_distribution": audit["test_category_distribution"],
            "total_test_size_mb": audit["total_test_size_mb"],
            "test_frame_count_min": audit["test_frame_count_min"],
            "test_frame_count_max": audit["test_frame_count_max"],
            "isolation_checks": audit["isolation_checks"],
            "subject_disjoint_verified": audit["subject_disjoint_verified"],
            "subject_disjoint_note": audit["subject_disjoint_note"],
        },
        "selected_subset": {
            "selected_components_count": len(selected_components),
            "selected_component_ids": selected_components,
            "selected_videos_count": len(manifest_rows),
            "class_distribution": subset_class_dist,
            "manipulation_method_distribution": subset_method_dist,
            "estimated_download_size_mb": subset_size_mb,
            "estimated_download_size_gb": round(subset_size_mb / 1024.0, 3),
            "availability_distribution": availability_dist,
            "manifest_sha256": manifest_sha256,
        },
        "validation": validation,
    }

    output_audit_path.parent.mkdir(parents=True, exist_ok=True)
    output_audit_path.write_text(
        json.dumps(audit_report, indent=2) + "\n",
        encoding="utf-8",
    )

    return manifest_rows, protocol, audit_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3A: Audit sealed FF-C23 test metadata and freeze subset/protocol."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if validation fails.",
    )
    args = parser.parse_args()

    rows, protocol, audit_report = prepare_sealed_test_evaluation()
    sub = audit_report["selected_subset"]
    val = audit_report["validation"]
    print(f"Protocol: {protocol['protocol_version']}")
    print(
        f"Selected: {sub['selected_components_count']} components, "
        f"{sub['selected_videos_count']} videos (~{sub['estimated_download_size_mb']} MB)"
    )
    print(f"Classes: {sub['class_distribution']}")
    print(f"Methods: {sub['manipulation_method_distribution']}")
    print(f"Availability: {sub['availability_distribution']}")
    print(f"Validation passed: {val['passed']}")
    if not val["passed"]:
        for issue in val["issues"]:
            print(f"ISSUE: {issue}")
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
