"""Phase 1B: Baseline video inference and evaluation on FF-C23 development validation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import FaceDetectionError
from backend.services.inference import DeepfakeDetector
from backend.services.video_inference import VideoInferenceError, analyze_video
from backend.services.video_processor import VideoProcessingError
from research.video_evaluation.prepare_val_manifest import (
    CATEGORY_TO_LABEL,
    MANIFEST_FIELDNAMES,
    RESEARCH_ID,
    compute_sha256,
    read_csv_rows,
    validate_baseline_config,
)


DEFAULT_CONFIG_PATH = (
    ROOT / "research" / "video_evaluation" / "configs" / "video_eval_e9_baseline.json"
)
DEFAULT_CACHE_PATH = (
    ROOT / "data" / "video_evaluation" / "caches" / "video_eval_e9_baseline_frames.jsonl"
)
DEFAULT_METRICS_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase1b_baseline_metrics.json"
)
DEFAULT_PREDICTIONS_CSV_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "video_predictions_baseline.csv"
)
DEFAULT_REPORT_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase1b_baseline_report.md"
)
PREDICTIONS_CSV_FIELDS = [
    "video_id",
    "relative_path",
    "binary_label",
    "label_name",
    "manipulation_method",
    "split",
    "component_id",
    "inference_status",
    "status",
    "verdict",
    "predicted_binary_label",
    "correctly_classified",
    "reason",
    "mean_full_image_fake_score",
    "mean_face_fake_score",
    "frames_requested",
    "frames_analyzed",
    "frames_dropped",
    "faces_detected",
    "usable_face_predictions",
    "face_coverage",
    "frames_without_face",
    "frames_face_detection_unavailable",
    "frames_face_inference_failed",
    "warning_codes",
    "inference_time_ms",
    "error_type",
    "error_message",
]


def _resolve_repo_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else repo_root / path


def load_and_verify_validation_manifest(
    manifest_path: Path,
    *,
    repo_root: Path = ROOT,
    splits_csv: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Validate manifest schema, split isolation, labels, file existence, and SHA-256
    checksums before timed inference begins.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Validation manifest not found: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != MANIFEST_FIELDNAMES:
            raise ValueError(
                f"Unexpected manifest header in {manifest_path}: {reader.fieldnames}"
            )
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"Validation manifest is empty: {manifest_path}")

    sealed_test_paths: set[str] = set()
    sealed_test_components: set[str] = set()
    splits_csv = splits_csv or (
        repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
    )
    if splits_csv.is_file():
        for split_row in read_csv_rows(splits_csv):
            if split_row["split"].strip() == "test":
                sealed_test_paths.add(split_row["file_path"].replace("\\", "/").strip())
                sealed_test_components.add(split_row["component_id"].strip())

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    verified_rows: list[dict[str, Any]] = []

    for row in raw_rows:
        video_id = row["video_id"].strip()
        rel_path = row["relative_path"].replace("\\", "/").strip()
        split = row["split"].strip()
        method = row["manipulation_method"].strip()
        component_id = row["component_id"].strip()

        if not video_id or video_id in seen_ids:
            raise ValueError(f"Missing or duplicate video_id: {video_id!r}")
        seen_ids.add(video_id)

        if not rel_path or rel_path in seen_paths:
            raise ValueError(f"Missing or duplicate relative_path: {rel_path!r}")
        seen_paths.add(rel_path)

        if split != "val":
            raise ValueError(
                f"Unexpected split {split!r} for {video_id}; only 'val' is permitted."
            )
        if video_id in sealed_test_paths or component_id in sealed_test_components:
            raise ValueError(
                f"Sealed test leakage detected for {video_id} (component {component_id})."
            )

        expected_label = CATEGORY_TO_LABEL.get(method)
        try:
            binary_label = int(row["binary_label"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid binary_label for {video_id}") from error

        if (
            expected_label is None
            or binary_label != expected_label[2]
            or row["label_name"].strip() != expected_label[1]
        ):
            raise ValueError(
                f"Label mismatch for {video_id}: method={method!r}, "
                f"label_name={row['label_name']!r}, binary_label={binary_label}."
            )

        video_abs = _resolve_repo_path(rel_path, repo_root)
        if not video_abs.is_file():
            raise FileNotFoundError(f"Validation video missing: {video_abs}")

        expected_sha = row["sha256"].strip()
        actual_sha = compute_sha256(video_abs)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}."
            )

        verified_rows.append({
            "video_id": video_id,
            "relative_path": rel_path,
            "video_abs_path": video_abs,
            "binary_label": binary_label,
            "label_name": row["label_name"].strip(),
            "manipulation_method": method,
            "split": split,
            "component_id": component_id,
            "sha256": expected_sha,
        })

    return verified_rows


def _is_matching_cached_record(
    record: dict[str, Any],
    row: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    return (
        isinstance(record, dict)
        and record.get("inference_status") == "completed"
        and record.get("research_id") == config["research_id"]
        and record.get("checkpoint_sha256") == config["checkpoint_sha256"]
        and record.get("sha256") == row["sha256"]
        and record.get("binary_label") == row["binary_label"]
        and record.get("max_frames") == config["max_frames"]
        and record.get("threshold") == config["decision_threshold"]
        and record.get("min_face_coverage") == config["min_face_coverage"]
        and isinstance(record.get("frames"), list)
    )


def load_cached_records(
    cache_path: Path,
    manifest_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load valid completed cache entries keyed by video_id without duplicates."""
    if not cache_path.is_file():
        return {}

    manifest_by_id = {row["video_id"]: row for row in manifest_rows}
    cached: dict[str, dict[str, Any]] = {}
    with cache_path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Tolerate a truncated trailing line from an interrupted run.
                continue
            video_id = record.get("video_id")
            manifest_row = manifest_by_id.get(video_id)
            if manifest_row is None:
                continue
            if _is_matching_cached_record(record, manifest_row, config):
                cached[video_id] = record
    return cached


def write_deduplicated_cache(
    cache_path: Path,
    records_in_order: list[dict[str, Any]],
) -> None:
    """Atomically rewrite cache JSONL in deterministic manifest order."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records_in_order:
            handle.write(json.dumps(record) + "\n")
        handle.flush()
    os.replace(tmp_path, cache_path)


def _append_cache_record(cache_path: Path, record: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def _safe_roc_auc(labels: list[int], scores: list[float]) -> dict[str, Any]:
    unique = set(labels)
    if len(labels) < 2 or len(unique) < 2:
        return {
            "roc_auc_fake": None,
            "valid": False,
            "n": len(labels),
            "reason": "ROC-AUC requires at least one sample from both fake and real classes.",
        }
    y_fake = np.asarray([1 if label == 0 else 0 for label in labels], dtype=int)
    y_score = np.asarray(scores, dtype=float)
    return {
        "roc_auc_fake": float(roc_auc_score(y_fake, y_score)),
        "valid": True,
        "n": len(labels),
        "n_fake": int(np.sum(y_fake == 1)),
        "n_real": int(np.sum(y_fake == 0)),
    }


def _verdict_to_binary_label(verdict: str | None) -> int | None:
    if verdict == "POTENTIALLY_MANIPULATED":
        return 0
    if verdict == "LIKELY_AUTHENTIC":
        return 1
    return None


def compute_baseline_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute video-level classification, coverage, failure, and latency metrics."""
    attempted = len(records)
    completed_records = [r for r in records if r.get("inference_status") == "completed"]
    failed_records = [r for r in records if r.get("inference_status") != "completed"]
    completed = len(completed_records)
    failed = len(failed_records)

    decided_records = [
        r for r in completed_records
        if _verdict_to_binary_label(r.get("verdict")) is not None
    ]
    inconclusive_records = [
        r for r in completed_records
        if r.get("verdict") == "INCONCLUSIVE"
    ]
    decided_count = len(decided_records)
    inconclusive_count = len(inconclusive_records)

    y_true_decided = [int(r["binary_label"]) for r in decided_records]
    y_pred_decided = [_verdict_to_binary_label(r["verdict"]) for r in decided_records]

    if decided_count > 0:
        precision, recall, class_f1, support = precision_recall_fscore_support(
            y_true_decided,
            y_pred_decided,
            labels=[0, 1],
            zero_division=0,
        )
        present_classes = sorted(set(y_true_decided))
        decided_balanced_accuracy = (
            float(balanced_accuracy_score(y_true_decided, y_pred_decided))
            if len(present_classes) == 2
            else None
        )
        macro_f1 = (
            float(
                f1_score(
                    y_true_decided,
                    y_pred_decided,
                    labels=[0, 1],
                    average="macro",
                    zero_division=0,
                )
            )
            if len(present_classes) == 2
            else None
        )
        cm_decided = confusion_matrix(
            y_true_decided, y_pred_decided, labels=[0, 1]
        ).tolist()
        decided_metrics = {
            "denominator": decided_count,
            "total_completed_denominator": completed,
            "class_counts_true": {
                "fake": int(support[0]),
                "real": int(support[1]),
            },
            "accuracy": float(accuracy_score(y_true_decided, y_pred_decided)),
            "balanced_accuracy": decided_balanced_accuracy,
            "macro_f1": macro_f1,
            "fake_precision": float(precision[0]),
            "fake_recall": float(recall[0]),
            "fake_f1": float(class_f1[0]),
            "real_precision": float(precision[1]),
            "real_recall": float(recall[1]),
            "real_f1": float(class_f1[1]),
            "confusion_matrix_rows_true_fake_real_cols_pred_fake_real": cm_decided,
        }
    else:
        decided_metrics = {
            "denominator": 0,
            "total_completed_denominator": completed,
            "class_counts_true": {"fake": 0, "real": 0},
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "fake_precision": None,
            "fake_recall": None,
            "fake_f1": None,
            "real_precision": None,
            "real_recall": None,
            "real_f1": None,
            "confusion_matrix_rows_true_fake_real_cols_pred_fake_real": [[0, 0], [0, 0]],
        }

    end_to_end_correct = sum(
        1 for yt, yp in zip(y_true_decided, y_pred_decided) if yt == yp
    )
    total_fake_completed = sum(1 for r in completed_records if r["binary_label"] == 0)
    total_real_completed = sum(1 for r in completed_records if r["binary_label"] == 1)
    correct_fake_completed = sum(
        1 for r in decided_records
        if r["binary_label"] == 0 and _verdict_to_binary_label(r["verdict"]) == 0
    )
    correct_real_completed = sum(
        1 for r in decided_records
        if r["binary_label"] == 1 and _verdict_to_binary_label(r["verdict"]) == 1
    )
    e2e_fake_recall = (
        correct_fake_completed / total_fake_completed if total_fake_completed else None
    )
    e2e_real_recall = (
        correct_real_completed / total_real_completed if total_real_completed else None
    )
    e2e_balanced_correct_rate = (
        (e2e_fake_recall + e2e_real_recall) / 2.0
        if e2e_fake_recall is not None and e2e_real_recall is not None
        else None
    )

    # ROC-AUC subsets
    decided_face_scores = [
        float(r["scores"]["mean_face_fake_score"]) for r in decided_records
    ]
    usable_face_records = [
        r for r in completed_records
        if r.get("scores", {}).get("mean_face_fake_score") is not None
    ]
    usable_face_labels = [int(r["binary_label"]) for r in usable_face_records]
    usable_face_scores = [
        float(r["scores"]["mean_face_fake_score"]) for r in usable_face_records
    ]
    full_labels = [int(r["binary_label"]) for r in completed_records]
    full_scores = [
        float(r["scores"]["mean_full_image_fake_score"]) for r in completed_records
    ]

    # Per-method metrics
    per_method: dict[str, Any] = {}
    methods = sorted({r["manipulation_method"] for r in records})
    for method in methods:
        m_all = [r for r in records if r["manipulation_method"] == method]
        m_comp = [r for r in completed_records if r["manipulation_method"] == method]
        m_dec = [r for r in decided_records if r["manipulation_method"] == method]
        m_inc = [r for r in inconclusive_records if r["manipulation_method"] == method]
        m_correct = sum(
            1 for r in m_dec
            if _verdict_to_binary_label(r["verdict"]) == int(r["binary_label"])
        )
        m_face_scores = [
            float(r["scores"]["mean_face_fake_score"])
            for r in m_comp
            if r.get("scores", {}).get("mean_face_fake_score") is not None
        ]
        m_full_scores = [
            float(r["scores"]["mean_full_image_fake_score"])
            for r in m_comp
            if r.get("scores", {}).get("mean_full_image_fake_score") is not None
        ]
        m_covs = [
            float(r["frame_statistics"]["face_coverage"])
            for r in m_comp
        ]
        per_method[method] = {
            "binary_label": int(m_all[0]["binary_label"]),
            "label_name": m_all[0]["label_name"],
            "total": len(m_all),
            "completed": len(m_comp),
            "failed": len(m_all) - len(m_comp),
            "decided": len(m_dec),
            "inconclusive": len(m_inc),
            "inconclusive_rate": (
                len(m_inc) / len(m_comp) if m_comp else None
            ),
            "correct_decided": m_correct,
            "decided_recall": (
                m_correct / len(m_dec) if m_dec else None
            ),
            "decided_denominator": len(m_dec),
            "end_to_end_recall": (
                m_correct / len(m_comp) if m_comp else None
            ),
            "end_to_end_denominator": len(m_comp),
            "mean_face_fake_score": (
                statistics.mean(m_face_scores) if m_face_scores else None
            ),
            "mean_full_image_fake_score": (
                statistics.mean(m_full_scores) if m_full_scores else None
            ),
            "mean_face_coverage": (
                statistics.mean(m_covs) if m_covs else None
            ),
        }

    # Inconclusive breakdown & frame diagnostics
    inconclusive_reasons = Counter(
        r.get("reason") or "unknown" for r in inconclusive_records
    )
    warning_counts = Counter()
    for r in completed_records:
        for code in r.get("warning_codes") or []:
            warning_counts[code] += 1

    coverages = [float(r["frame_statistics"]["face_coverage"]) for r in completed_records]
    frames_requested = [int(r["frame_statistics"]["frames_requested"]) for r in completed_records]
    frames_analyzed = [int(r["frame_statistics"]["frames_analyzed"]) for r in completed_records]
    usable_faces = [int(r["frame_statistics"]["usable_face_predictions"]) for r in completed_records]
    partial_decode_videos = sum(
        1 for r in completed_records if r["frame_statistics"]["frames_dropped"] > 0
    )
    face_det_unavail_videos = sum(
        1 for r in completed_records
        if r["frame_statistics"]["frames_face_detection_unavailable"] > 0
    )
    face_inf_failed_videos = sum(
        1 for r in completed_records
        if r["frame_statistics"]["frames_face_inference_failed"] > 0
    )
    full_face_disagreements = sum(
        1 for r in decided_records
        if (float(r["scores"]["mean_full_image_fake_score"]) >= 0.5)
        != (float(r["scores"]["mean_face_fake_score"]) >= 0.5)
    )

    latencies = sorted(
        float(r["inference_time_ms"])
        for r in completed_records
        if r.get("inference_time_ms") is not None
    )
    if latencies:
        p95_index = min(
            len(latencies) - 1,
            max(0, math.ceil(0.95 * len(latencies)) - 1),
        )
        latency_stats = {
            "n_timed_videos": len(latencies),
            "mean_ms": round(statistics.mean(latencies), 3),
            "median_ms": round(statistics.median(latencies), 3),
            "p95_ms": round(latencies[p95_index], 3),
            "min_ms": round(latencies[0], 3),
            "max_ms": round(latencies[-1], 3),
            "total_inference_seconds": round(sum(latencies) / 1000.0, 3),
        }
    else:
        latency_stats = {
            "n_timed_videos": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
            "total_inference_seconds": 0.0,
        }

    return {
        "counts": {
            "total_videos_attempted": attempted,
            "videos_completed": completed,
            "videos_failed": failed,
            "decided_count": decided_count,
            "inconclusive_count": inconclusive_count,
            "decision_coverage": (decided_count / completed if completed else None),
            "inconclusive_rate": (inconclusive_count / completed if completed else None),
        },
        "decided_metrics": decided_metrics,
        "end_to_end_metrics": {
            "completed_denominator": completed,
            "attempted_denominator": attempted,
            "correct_decisions": end_to_end_correct,
            "correct_decision_rate_completed": (
                end_to_end_correct / completed if completed else None
            ),
            "correct_decision_rate_attempted": (
                end_to_end_correct / attempted if attempted else None
            ),
            "effective_fake_recall": e2e_fake_recall,
            "effective_real_recall": e2e_real_recall,
            "effective_balanced_correct_rate": e2e_balanced_correct_rate,
        },
        "roc_auc": {
            "decided_face_score": _safe_roc_auc(y_true_decided, decided_face_scores),
            "all_usable_face_score": _safe_roc_auc(usable_face_labels, usable_face_scores),
            "all_full_image_score": _safe_roc_auc(full_labels, full_scores),
        },
        "per_method": per_method,
        "coverage_and_reliability": {
            "mean_frames_requested": (statistics.mean(frames_requested) if frames_requested else None),
            "mean_frames_analyzed": (statistics.mean(frames_analyzed) if frames_analyzed else None),
            "mean_usable_face_predictions": (statistics.mean(usable_faces) if usable_faces else None),
            "mean_face_coverage": (statistics.mean(coverages) if coverages else None),
            "median_face_coverage": (statistics.median(coverages) if coverages else None),
            "min_face_coverage": (min(coverages) if coverages else None),
            "max_face_coverage": (max(coverages) if coverages else None),
            "partial_decode_videos": partial_decode_videos,
            "partial_decode_rate": (partial_decode_videos / completed if completed else None),
            "videos_with_face_detection_unavailable": face_det_unavail_videos,
            "face_detection_unavailable_rate": (
                face_det_unavail_videos / completed if completed else None
            ),
            "videos_with_face_inference_failed": face_inf_failed_videos,
            "face_inference_failed_rate": (
                face_inf_failed_videos / completed if completed else None
            ),
            "full_vs_face_disagreements_on_decided": full_face_disagreements,
            "inconclusive_reasons": dict(sorted(inconclusive_reasons.items())),
            "warning_code_video_counts": dict(sorted(warning_counts.items())),
        },
        "latency": latency_stats,
        "failed_videos": [
            {
                "video_id": r["video_id"],
                "error_type": r.get("error_type"),
                "error_message": r.get("error_message"),
            }
            for r in failed_records
        ],
    }


def _build_environment_metadata(detector: DeepfakeDetector | None) -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "detector_device": str(detector.device) if detector is not None else None,
        "model_name": detector.model_name if detector is not None else None,
    }


def _write_predictions_csv(csv_path: Path, records: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTIONS_CSV_FIELDS)
        writer.writeheader()
        for r in records:
            stats = r.get("frame_statistics") or {}
            scores = r.get("scores") or {}
            pred_label = _verdict_to_binary_label(r.get("verdict"))
            correct = (
                pred_label == int(r["binary_label"])
                if r.get("inference_status") == "completed" and pred_label is not None
                else False
                if r.get("inference_status") == "completed"
                else None
            )
            writer.writerow({
                "video_id": r["video_id"],
                "relative_path": r["relative_path"],
                "binary_label": r["binary_label"],
                "label_name": r["label_name"],
                "manipulation_method": r["manipulation_method"],
                "split": r["split"],
                "component_id": r["component_id"],
                "inference_status": r.get("inference_status"),
                "status": r.get("status"),
                "verdict": r.get("verdict"),
                "predicted_binary_label": pred_label,
                "correctly_classified": correct,
                "reason": r.get("reason"),
                "mean_full_image_fake_score": scores.get("mean_full_image_fake_score"),
                "mean_face_fake_score": scores.get("mean_face_fake_score"),
                "frames_requested": stats.get("frames_requested"),
                "frames_analyzed": stats.get("frames_analyzed"),
                "frames_dropped": stats.get("frames_dropped"),
                "faces_detected": stats.get("faces_detected"),
                "usable_face_predictions": stats.get("usable_face_predictions"),
                "face_coverage": stats.get("face_coverage"),
                "frames_without_face": stats.get("frames_without_face"),
                "frames_face_detection_unavailable": stats.get("frames_face_detection_unavailable"),
                "frames_face_inference_failed": stats.get("frames_face_inference_failed"),
                "warning_codes": ";".join(r.get("warning_codes") or []),
                "inference_time_ms": r.get("inference_time_ms"),
                "error_type": r.get("error_type"),
                "error_message": r.get("error_message"),
            })


def _format_pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "n/a"


def _format_float(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def _write_markdown_report(
    report_path: Path,
    summary: dict[str, Any],
) -> None:
    m = summary["metrics"]
    c = m["counts"]
    d = m["decided_metrics"]
    e2e = m["end_to_end_metrics"]
    auc = m["roc_auc"]
    cov = m["coverage_and_reliability"]
    lat = m["latency"]
    cm = d["confusion_matrix_rows_true_fake_real_cols_pred_fake_real"]

    lines = [
        f"# Phase 1B Baseline Video Evaluation ({summary['research_id']})",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "> **Scope Warning:** 145 of the 160 FF-C23 validation videos contributed frames to Experiment 9 checkpoint selection. This is an **overlapping development evaluation set**, not an independent generalization benchmark.",
        "",
        "## Summary Counts",
        "",
        f"- Attempted / Completed / Failed: {c['total_videos_attempted']} / {c['videos_completed']} / {c['videos_failed']}",
        f"- Decided / Inconclusive: {c['decided_count']} / {c['inconclusive_count']} (Decision coverage: {_format_pct(c['decision_coverage'])}, Inconclusive rate: {_format_pct(c['inconclusive_rate'])})",
        f"- End-to-end correct decisions (inconclusive counted as incorrect): {e2e['correct_decisions']}/{e2e['completed_denominator']} ({_format_pct(e2e['correct_decision_rate_completed'])})",
        f"- End-to-end effective recall (Fake / Real / Balanced): {_format_pct(e2e['effective_fake_recall'])} / {_format_pct(e2e['effective_real_recall'])} / {_format_pct(e2e['effective_balanced_correct_rate'])}",
        "",
        f"## Decided-Only Classification Metrics (n = {d['denominator']} / {d['total_completed_denominator']})",
        "",
        f"- Accuracy: {_format_pct(d['accuracy'])}",
        f"- Balanced Accuracy: {_format_pct(d['balanced_accuracy'])}",
        f"- Macro-F1: {_format_float(d['macro_f1'])}",
        f"- Fake (0) Precision / Recall / F1: {_format_float(d['fake_precision'])} / {_format_float(d['fake_recall'])} / {_format_float(d['fake_f1'])}",
        f"- Real (1) Precision / Recall / F1: {_format_float(d['real_precision'])} / {_format_float(d['real_recall'])} / {_format_float(d['real_f1'])}",
        f"- ROC-AUC (Decided face score, n={auc['decided_face_score']['n']}): {_format_float(auc['decided_face_score']['roc_auc_fake'])}",
        f"- ROC-AUC (All usable face scores, n={auc['all_usable_face_score']['n']}): {_format_float(auc['all_usable_face_score']['roc_auc_fake'])}",
        f"- ROC-AUC (All full-image scores, n={auc['all_full_image_score']['n']}): {_format_float(auc['all_full_image_score']['roc_auc_fake'])}",
        "",
        "Confusion Matrix (`rows = true [fake, real]`, `cols = pred [fake, real]`):",
        "",
        f"- True Fake: `{cm[0]}`",
        f"- True Real: `{cm[1]}`",
        "",
        "## Per-Method Breakdown",
        "",
        "| Method | Label | Completed | Decided | Inconclusive | Decided Recall (denom) | End-to-End Recall | Mean Face Score | Mean Full Score | Mean Face Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for method, row in m["per_method"].items():
        lines.append(
            f"| {method} | {row['label_name']} | {row['completed']} | {row['decided']} | "
            f"{row['inconclusive']} | {_format_pct(row['decided_recall'])} ({row['decided_denominator']}) | "
            f"{_format_pct(row['end_to_end_recall'])} | {_format_float(row['mean_face_fake_score'])} | "
            f"{_format_float(row['mean_full_image_fake_score'])} | {_format_pct(row['mean_face_coverage'])} |"
        )

    lines.extend([
        "",
        "## Coverage, Failures & Latency",
        "",
        f"- Mean frames requested / analyzed: {_format_float(cov['mean_frames_requested'], 2)} / {_format_float(cov['mean_frames_analyzed'], 2)}",
        f"- Mean / Median face coverage: {_format_pct(cov['mean_face_coverage'])} / {_format_pct(cov['median_face_coverage'])} (range {_format_pct(cov['min_face_coverage'])}–{_format_pct(cov['max_face_coverage'])})",
        f"- Partial decode rate: {cov['partial_decode_videos']}/{c['videos_completed']} ({_format_pct(cov['partial_decode_rate'])})",
        f"- Face detection unavailable videos: {cov['videos_with_face_detection_unavailable']}/{c['videos_completed']} ({_format_pct(cov['face_detection_unavailable_rate'])})",
        f"- Face inference failed videos: {cov['videos_with_face_inference_failed']}/{c['videos_completed']} ({_format_pct(cov['face_inference_failed_rate'])})",
        f"- Latency (ms/video, n={lat['n_timed_videos']}): mean {lat['mean_ms']}, median {lat['median_ms']}, p95 {lat['p95_ms']} (total {lat['total_inference_seconds']} s)",
        "",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_baseline_evaluation(
    *,
    repo_root: Path = ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    predictions_csv_path: Path = DEFAULT_PREDICTIONS_CSV_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    splits_csv: Path | None = None,
    detector: DeepfakeDetector | None = None,
    resume: bool = True,
    verify_checkpoint_hash: bool = True,
) -> dict[str, Any]:
    """Verify manifest/checkpoint integrity, run sequential baseline video inference, and export metrics."""
    config = validate_baseline_config(
        config_path,
        repo_root=repo_root,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )
    manifest_path = _resolve_repo_path(config["manifest_path"], repo_root)
    manifest_rows = load_and_verify_validation_manifest(
        manifest_path,
        repo_root=repo_root,
        splits_csv=splits_csv,
    )
    manifest_sha256 = compute_sha256(manifest_path)

    cached_by_id = (
        load_cached_records(cache_path, manifest_rows, config)
        if resume
        else {}
    )
    if not resume and cache_path.is_file():
        cache_path.unlink()

    pending_count = sum(1 for row in manifest_rows if row["video_id"] not in cached_by_id)
    if detector is None and pending_count > 0:
        checkpoint_abs = _resolve_repo_path(config["checkpoint_path"], repo_root)
        detector = DeepfakeDetector(model_path=checkpoint_abs)
        # Warm up model and YuNet once outside per-video timing.
        detector.predict_image_views(Image.new("RGB", (224, 224), (128, 128, 128)))

    ordered_records: list[dict[str, Any]] = []
    for index, row in enumerate(manifest_rows, start=1):
        video_id = row["video_id"]
        if video_id in cached_by_id:
            ordered_records.append(cached_by_id[video_id])
            continue

        assert detector is not None
        started = time.perf_counter()
        try:
            analysis = analyze_video(
                row["video_abs_path"],
                detector,
                threshold=config["decision_threshold"],
                min_face_coverage=config["min_face_coverage"],
                max_frames=config["max_frames"],
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            record = {
                "research_id": config["research_id"],
                "checkpoint_sha256": config["checkpoint_sha256"],
                "max_frames": config["max_frames"],
                "threshold": config["decision_threshold"],
                "min_face_coverage": config["min_face_coverage"],
                "video_id": video_id,
                "relative_path": row["relative_path"],
                "sha256": row["sha256"],
                "binary_label": row["binary_label"],
                "label_name": row["label_name"],
                "manipulation_method": row["manipulation_method"],
                "split": row["split"],
                "component_id": row["component_id"],
                "inference_status": "completed",
                "error_type": None,
                "error_message": None,
                "inference_time_ms": elapsed_ms,
                "status": analysis["status"],
                "verdict": analysis["verdict"],
                "reason": analysis["reason"],
                "scores": analysis["scores"],
                "frame_statistics": analysis["frame_statistics"],
                "metadata": analysis["metadata"],
                "warning_codes": analysis["warning_codes"],
                "frames": analysis["frames"],
            }
        except (VideoProcessingError, VideoInferenceError, FaceDetectionError, RuntimeError) as error:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            record = {
                "research_id": config["research_id"],
                "checkpoint_sha256": config["checkpoint_sha256"],
                "max_frames": config["max_frames"],
                "threshold": config["decision_threshold"],
                "min_face_coverage": config["min_face_coverage"],
                "video_id": video_id,
                "relative_path": row["relative_path"],
                "sha256": row["sha256"],
                "binary_label": row["binary_label"],
                "label_name": row["label_name"],
                "manipulation_method": row["manipulation_method"],
                "split": row["split"],
                "component_id": row["component_id"],
                "inference_status": "failed",
                "error_type": type(error).__name__,
                "error_message": str(error),
                "inference_time_ms": elapsed_ms,
                "status": None,
                "verdict": None,
                "reason": None,
                "scores": {},
                "frame_statistics": {},
                "metadata": {},
                "warning_codes": [],
                "frames": [],
            }

        _append_cache_record(cache_path, record)
        cached_by_id[video_id] = record
        ordered_records.append(record)

        if index % 20 == 0 or index == len(manifest_rows):
            print(
                f"[{index}/{len(manifest_rows)}] {video_id} -> "
                f"{record.get('verdict') or record.get('error_type')} ({elapsed_ms:.1f} ms)"
            )

    # Rewrite deduplicated cache in exact manifest order.
    write_deduplicated_cache(cache_path, ordered_records)

    metrics = compute_baseline_metrics(ordered_records)
    summary = {
        "research_id": config["research_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_classification": "overlapping_development_evaluation_set",
        "generalization_disclaimer": (
            "145 of 160 FF-C23 validation videos contributed 702 frames to Experiment 9 "
            "checkpoint selection. Do not report these metrics as unseen generalization performance."
        ),
        "config": config,
        "manifest": {
            "path": config["manifest_path"],
            "sha256": manifest_sha256,
            "total_rows": len(manifest_rows),
        },
        "cache_path": (
            cache_path.relative_to(repo_root).as_posix()
            if cache_path.is_relative_to(repo_root)
            else str(cache_path)
        ),
        "environment": _build_environment_metadata(detector),
        "metrics": metrics,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_predictions_csv(predictions_csv_path, ordered_records)
    _write_markdown_report(report_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1B baseline video inference on FF-C23 validation videos."
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard any cached frames and recompute all videos.",
    )
    args = parser.parse_args()

    summary = run_baseline_evaluation(resume=not args.no_resume)
    counts = summary["metrics"]["counts"]
    decided = summary["metrics"]["decided_metrics"]
    print("=" * 60)
    print(f"Completed: {counts['videos_completed']}/{counts['total_videos_attempted']}")
    print(f"Decided: {counts['decided_count']} | Inconclusive: {counts['inconclusive_count']}")
    print(f"Decided Balanced Accuracy: {decided['balanced_accuracy']}")
    print(f"Latency mean (ms): {summary['metrics']['latency']['mean_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
