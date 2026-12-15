"""Phase 3C-2B: One-time frozen zero-shot cross-domain evaluation on Celeb-DF v2.

Enforces strict preflight verification of the frozen Celeb-DF protocol, 518-video
manifest, SHA-256 inventory checksums, 60-second duration limit, Experiment 9 and
YuNet checksums, and FF-C23 sealed-test immutability before running sequential
CUDA inference via unmodified production analyze_video().
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import FaceDetectionError
from backend.services.inference import DeepfakeDetector
from backend.services.video_inference import VideoInferenceError, analyze_video
from backend.services.video_processor import (
    MAX_VIDEO_DURATION,
    VideoProcessingError,
    get_video_metadata,
)
from research.video_evaluation.extract_celebdf_test import EXPECTED_CELEBDF_PROTOCOL_SHA256
from research.video_evaluation.prepare_celebdf_eval import (
    CELEBDF_EXPECTED_TEST_COUNTS,
    CELEBDF_MANIFEST_FIELDNAMES,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_PROTOCOL_PATH,
    PROTOCOL_VERSION,
    audit_experiment9_training_sources,
    verify_immutable_ff_c23_artifacts,
)
from research.video_evaluation.prepare_test_manifest import EXPECTED_YUNET_SHA256
from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    compute_sha256,
)
from research.video_evaluation.run_sealed_test import (
    BOOTSTRAP_REPLICATES,
    _resolve_or_initialize_run_state,
    compute_component_bootstrap_cis,
)
from research.video_evaluation.run_val_baseline import (
    PREDICTIONS_CSV_FIELDS,
    _append_cache_record,
    _build_environment_metadata,
    _verdict_to_binary_label,
    compute_baseline_metrics,
    write_deduplicated_cache,
)


DEFAULT_INVENTORY_PATH = (
    ROOT / "data" / "video_evaluation" / "manifests" / "celebdf_v2_acquisition_inventory.json"
)
DEFAULT_CACHE_PATH = (
    ROOT / "data" / "video_evaluation" / "caches" / f"{PROTOCOL_VERSION}_frames.jsonl"
)
DEFAULT_RUN_STATE_PATH = (
    ROOT / "data" / "video_evaluation" / "caches" / f"{PROTOCOL_VERSION}_run_state.json"
)
DEFAULT_METRICS_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3c2b_celebdf_metrics.json"
)
DEFAULT_PREDICTIONS_CSV_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "video_predictions_celebdf_v2.csv"
)
DEFAULT_REPORT_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3c2b_celebdf_report.md"
)
DEFAULT_FF_SEALED_METRICS_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_metrics.json"
)

CELEBDF_PREDICTIONS_CSV_FIELDS = [
    "video_id",
    "relative_path",
    "binary_label",
    "label_name",
    "source_subset",
    "target_subject_id",
    "source_subject_id",
    "target_clip_id",
    "cluster_id",
    *PREDICTIONS_CSV_FIELDS[7:],
]


def verify_celebdf_eval_inputs(
    *,
    repo_root: Path = ROOT,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    inventory_path: Path = DEFAULT_INVENTORY_PATH,
    verify_official_count: bool = True,
    verify_binary_hashes: bool = True,
    verify_video_checksums_and_readability: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Verify frozen protocol, manifest, SHA-256 inventory, models, and FF-C23 immutability."""
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Celeb-DF protocol not found: {protocol_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Celeb-DF manifest not found: {manifest_path}")
    if not inventory_path.is_file():
        raise FileNotFoundError(f"Celeb-DF acquisition inventory not found: {inventory_path}")

    protocol_sha = compute_sha256(protocol_path)
    if verify_binary_hashes and protocol_sha != EXPECTED_CELEBDF_PROTOCOL_SHA256:
        raise ValueError(
            f"Frozen Celeb-DF protocol SHA-256 mismatch: expected "
            f"{EXPECTED_CELEBDF_PROTOCOL_SHA256}, got {protocol_sha}"
        )

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(
            f"Unexpected Celeb-DF protocol_version: {protocol.get('protocol_version')!r}"
        )

    ckpt_rel = Path(protocol["checkpoint_path"])
    ckpt_abs = ckpt_rel if ckpt_rel.is_absolute() else repo_root / ckpt_rel
    yunet_rel = Path(protocol["face_detection"]["model_path"])
    yunet_abs = yunet_rel if yunet_rel.is_absolute() else repo_root / yunet_rel
    if verify_binary_hashes:
        if not ckpt_abs.is_file() or compute_sha256(ckpt_abs) != EXPECTED_CHECKPOINT_SHA256:
            raise ValueError("Experiment 9 checkpoint missing or SHA-256 mismatch.")
        if not yunet_abs.is_file() or compute_sha256(yunet_abs) != EXPECTED_YUNET_SHA256:
            raise ValueError("YuNet ONNX missing or SHA-256 mismatch.")

    immutable_ff = verify_immutable_ff_c23_artifacts(repo_root=repo_root)
    overlap_audit = audit_experiment9_training_sources(repo_root=repo_root)
    if overlap_audit["verified_non_overlap"]["celebdf_video_overlap_in_manifests"]:
        raise ValueError("Leakage check failed: Celeb-DF entries found in training manifests.")

    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CELEBDF_MANIFEST_FIELDNAMES:
            raise ValueError(f"Unexpected Celeb-DF manifest columns: {reader.fieldnames}")
        manifest_rows = list(reader)

    manifest_sha = compute_sha256(manifest_path)
    inventory_payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory_payload.get("manifest_sha256") != manifest_sha:
        raise ValueError(
            "Acquisition inventory manifest_sha256 does not match Celeb-DF manifest."
        )

    inv_by_id = {
        entry["video_id"]: entry
        for entry in (inventory_payload.get("inventory") or [])
    }
    if len(inv_by_id) != len(manifest_rows):
        raise ValueError(
            f"Acquisition inventory count ({len(inv_by_id)}) != manifest count ({len(manifest_rows)})."
        )

    if verify_official_count:
        n_real = sum(1 for r in manifest_rows if r["label_name"] == "real")
        n_fake = sum(1 for r in manifest_rows if r["label_name"] == "fake")
        if (
            len(manifest_rows) != CELEBDF_EXPECTED_TEST_COUNTS["total"]
            or n_real != CELEBDF_EXPECTED_TEST_COUNTS["real"]
            or n_fake != CELEBDF_EXPECTED_TEST_COUNTS["fake"]
        ):
            raise ValueError(
                f"Official Celeb-DF test split mismatch: total={len(manifest_rows)}, "
                f"real={n_real}, fake={n_fake}."
            )

    verified_rows: list[dict[str, Any]] = []
    for row in manifest_rows:
        vid = row["video_id"]
        inv = inv_by_id.get(vid)
        if inv is None or not inv.get("sha256") or inv.get("metadata") is None:
            raise ValueError(f"Video missing verified inventory entry/metadata: {vid}")
        if not inv.get("compatible_with_60s_limit", False):
            raise ValueError(f"Video exceeds 60s compatibility limit: {vid}")

        rel_path = row["expected_local_relative_path"].replace("\\", "/")
        abs_path = repo_root / rel_path
        if not abs_path.is_file():
            raise FileNotFoundError(f"Verified Celeb-DF video missing: {abs_path}")

        expected_sha = str(inv["sha256"])
        if verify_video_checksums_and_readability:
            actual_sha = compute_sha256(abs_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Checksum mismatch for {vid}: expected {expected_sha}, got {actual_sha}."
                )
            meta = get_video_metadata(abs_path)
            if meta.duration_seconds > MAX_VIDEO_DURATION:
                raise ValueError(
                    f"Duration exceeds {MAX_VIDEO_DURATION}s for {vid}: {meta.duration_seconds}s"
                )

        cluster_id = row["cluster_id"].strip()
        verified_rows.append(
            {
                "video_id": vid,
                "relative_path": row["relative_path"].replace("\\", "/"),
                "video_abs_path": abs_path,
                "binary_label": int(row["binary_label"]),
                "label_name": row["label_name"].strip(),
                "source_subset": row["source_subset"].strip(),
                "manipulation_method": row["manipulation_method"].strip(),
                "target_subject_id": row["target_subject_id"].strip(),
                "source_subject_id": row["source_subject_id"].strip(),
                "target_clip_id": row["target_clip_id"].strip(),
                "cluster_id": cluster_id,
                # Alias component_id & manipulation_method so shared metrics/bootstrap helpers work verbatim
                "component_id": cluster_id,
                "split": row["split"].strip(),
                "sha256": expected_sha,
            }
        )

    # Also organize per_subset cleanly by source_subset for reporting
    checksums = {
        "protocol_sha256": protocol_sha,
        "manifest_sha256": manifest_sha,
        "checkpoint_sha256": str(protocol["checkpoint_sha256"]),
        "yunet_sha256": str(protocol["face_detection"]["model_sha256"]),
        "inventory_sha256": compute_sha256(inventory_path),
        "immutable_ff_c23": immutable_ff,
        "overlap_audit": overlap_audit,
    }
    return verified_rows, protocol, checksums


def _is_matching_celebdf_cache_record(
    record: dict[str, Any],
    row: dict[str, Any],
    protocol: dict[str, Any],
    checksums: dict[str, str],
) -> bool:
    sampling = protocol["sampling"]
    agg = protocol["aggregation"]
    return (
        isinstance(record, dict)
        and record.get("inference_status") == "completed"
        and record.get("protocol_version") == protocol["protocol_version"]
        and record.get("protocol_sha256") == checksums["protocol_sha256"]
        and record.get("checkpoint_sha256") == checksums["checkpoint_sha256"]
        and record.get("yunet_sha256") == checksums["yunet_sha256"]
        and record.get("sha256") == row["sha256"]
        and record.get("binary_label") == row["binary_label"]
        and record.get("source_subset") == row["source_subset"]
        and record.get("max_frames") == sampling["max_frames"]
        and record.get("threshold") == agg["decision_threshold"]
        and record.get("min_face_coverage") == agg["min_face_coverage"]
        and isinstance(record.get("frames"), list)
    )


def load_celebdf_cached_records(
    cache_path: Path,
    manifest_rows: list[dict[str, Any]],
    protocol: dict[str, Any],
    checksums: dict[str, str],
) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    by_id = {row["video_id"]: row for row in manifest_rows}
    cached: dict[str, dict[str, Any]] = {}
    with cache_path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = record.get("video_id")
            row = by_id.get(vid)
            if row is not None and _is_matching_celebdf_cache_record(
                record, row, protocol, checksums
            ):
                cached[vid] = record
    return cached


def _compute_per_subset_and_cm_with_inconclusive(
    records: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> tuple[dict[str, Any], list[list[int]]]:
    """Compute per-subset metrics for Celeb-real/YouTube-real/Celeb-synthesis and 2x3 matrix."""
    completed = [r for r in records if r.get("inference_status") == "completed"]
    # Rows: true fake (0), true real (1); Cols: pred fake (0), pred real (1), inconclusive (2)
    cm_with_inc = [[0, 0, 0], [0, 0, 0]]
    for rec in completed:
        t = int(rec["binary_label"])
        p = _verdict_to_binary_label(rec.get("verdict"))
        col = p if p is not None else 2
        cm_with_inc[t][col] += 1

    # Compute per_subset using source_subset explicitly (since manipulation_method mapped Celeb-real/YouTube-real/Celeb-synthesis)
    per_subset: dict[str, Any] = {}
    for subset_name, row_metrics in metrics["per_method"].items():
        per_subset[subset_name] = row_metrics
    return per_subset, cm_with_inc


def _write_celebdf_predictions_csv(csv_path: Path, records: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CELEBDF_PREDICTIONS_CSV_FIELDS)
        writer.writeheader()
        for r in records:
            fs = r.get("frame_statistics") or {}
            sc = r.get("scores") or {}
            pred_label = _verdict_to_binary_label(r.get("verdict"))
            correct = (
                pred_label == int(r["binary_label"])
                if pred_label is not None and r.get("inference_status") == "completed"
                else False
            )
            writer.writerow(
                {
                    "video_id": r["video_id"],
                    "relative_path": r["relative_path"],
                    "binary_label": r["binary_label"],
                    "label_name": r["label_name"],
                    "source_subset": r["source_subset"],
                    "target_subject_id": r["target_subject_id"],
                    "source_subject_id": r["source_subject_id"],
                    "target_clip_id": r["target_clip_id"],
                    "cluster_id": r["cluster_id"],
                    "inference_status": r.get("inference_status"),
                    "status": r.get("status"),
                    "verdict": r.get("verdict"),
                    "predicted_binary_label": pred_label,
                    "correctly_classified": correct,
                    "reason": r.get("reason"),
                    "mean_full_image_fake_score": sc.get("mean_full_image_fake_score"),
                    "mean_face_fake_score": sc.get("mean_face_fake_score"),
                    "frames_requested": fs.get("frames_requested"),
                    "frames_analyzed": fs.get("frames_analyzed"),
                    "frames_dropped": fs.get("frames_dropped"),
                    "faces_detected": fs.get("faces_detected"),
                    "usable_face_predictions": fs.get("usable_face_predictions"),
                    "face_coverage": fs.get("face_coverage"),
                    "frames_without_face": fs.get("frames_without_face"),
                    "frames_face_detection_unavailable": fs.get("frames_face_detection_unavailable"),
                    "frames_face_inference_failed": fs.get("frames_face_inference_failed"),
                    "warning_codes": "|".join(r.get("warning_codes") or []),
                    "inference_time_ms": r.get("inference_time_ms"),
                    "error_type": r.get("error_type"),
                    "error_message": r.get("error_message"),
                }
            )


def evaluate_celebdf_acceptance_criteria(
    metrics: dict[str, Any],
    protocol: dict[str, Any],
    per_subset: dict[str, Any],
    *,
    leakage_violations: int = 0,
    ff_c23_immutable_verified: bool = True,
) -> dict[str, Any]:
    """Evaluate exact Phase 3C-1 pre-registered mandatory and transfer criteria."""
    criteria = protocol["acceptance_criteria"]
    mf = criteria["mandatory_functional"]
    ct = criteria["cross_domain_transfer_targets"]

    counts = metrics["counts"]
    decided = metrics["decided_metrics"]
    latency = metrics["latency"]
    roc_decided = metrics["roc_auc"]["decided_face_score"]["roc_auc_fake"]

    completion_rate = (
        counts["videos_completed"] / counts["total_videos_attempted"]
        if counts["total_videos_attempted"]
        else 0.0
    )
    decision_coverage = counts["decision_coverage"] or 0.0

    mandatory_checks = {
        "completion_rate": {
            "required": f">= {mf['completion_rate_min']:.2f}",
            "actual": completion_rate,
            "passed": completion_rate >= mf["completion_rate_min"],
        },
        "leakage_violations": {
            "required": f"<= {mf['leakage_violations_max']}",
            "actual": leakage_violations,
            "passed": leakage_violations <= mf["leakage_violations_max"],
        },
        "decision_coverage": {
            "required": f">= {mf['decision_coverage_min']:.2f}",
            "actual": decision_coverage,
            "passed": decision_coverage >= mf["decision_coverage_min"],
        },
        "mean_latency_ms": {
            "required": f"<= {mf['mean_latency_ms_max']:.1f} ms",
            "actual": latency["mean_ms"],
            "passed": (
                latency["mean_ms"] is not None
                and latency["mean_ms"] <= mf["mean_latency_ms_max"]
            ),
        },
        "p95_latency_ms": {
            "required": f"<= {mf['p95_latency_ms_max']:.1f} ms",
            "actual": latency["p95_ms"],
            "passed": (
                latency["p95_ms"] is not None
                and latency["p95_ms"] <= mf["p95_latency_ms_max"]
            ),
        },
        "probability_type": {
            "required": mf["probability_type_required"],
            "actual": protocol["aggregation"]["probability_type"],
            "passed": (
                protocol["aggregation"]["probability_type"]
                == mf["probability_type_required"]
            ),
        },
        "ff_c23_sealed_results_immutable": {
            "required": mf["ff_c23_sealed_results_immutable"],
            "actual": ff_c23_immutable_verified,
            "passed": ff_c23_immutable_verified == mf["ff_c23_sealed_results_immutable"],
        },
    }

    subset_recalls = {
        name: row["decided_recall"]
        for name, row in per_subset.items()
    }
    min_subset_recall = (
        min(v for v in subset_recalls.values() if v is not None)
        if any(v is not None for v in subset_recalls.values())
        else None
    )

    transfer_checks = {
        "roc_auc_decided_viable": {
            "target": f">= {ct['roc_auc_decided_viable_min']:.2f}",
            "actual": roc_decided,
            "passed": (
                roc_decided is not None and roc_decided >= ct["roc_auc_decided_viable_min"]
            ),
        },
        "roc_auc_decided_strong": {
            "target": f">= {ct['roc_auc_decided_strong_min']:.2f}",
            "actual": roc_decided,
            "passed": (
                roc_decided is not None and roc_decided >= ct["roc_auc_decided_strong_min"]
            ),
        },
        "decided_balanced_accuracy_viable": {
            "target": f">= {ct['decided_balanced_accuracy_viable_min']:.2f}",
            "actual": decided["balanced_accuracy"],
            "passed": (
                decided["balanced_accuracy"] is not None
                and decided["balanced_accuracy"] >= ct["decided_balanced_accuracy_viable_min"]
            ),
        },
        "decided_balanced_accuracy_strong": {
            "target": f">= {ct['decided_balanced_accuracy_strong_min']:.2f}",
            "actual": decided["balanced_accuracy"],
            "passed": (
                decided["balanced_accuracy"] is not None
                and decided["balanced_accuracy"] >= ct["decided_balanced_accuracy_strong_min"]
            ),
        },
        "decided_fake_recall": {
            "target": f">= {ct['decided_fake_recall_min']:.2f}",
            "actual": decided["fake_recall"],
            "passed": (
                decided["fake_recall"] is not None
                and decided["fake_recall"] >= ct["decided_fake_recall_min"]
            ),
        },
        "decided_real_recall": {
            "target": f">= {ct['decided_real_recall_min']:.2f}",
            "actual": decided["real_recall"],
            "passed": (
                decided["real_recall"] is not None
                and decided["real_recall"] >= ct["decided_real_recall_min"]
            ),
        },
        "per_subset_recall_floor": {
            "target": f">= {ct['per_subset_recall_floor']:.2f} (all subsets)",
            "actual": min_subset_recall,
            "per_subset": subset_recalls,
            "passed": (
                min_subset_recall is not None
                and len(subset_recalls) == 3
                and all(
                    v is not None and v >= ct["per_subset_recall_floor"]
                    for v in subset_recalls.values()
                )
            ),
        },
    }

    viable_passed = (
        transfer_checks["roc_auc_decided_viable"]["passed"]
        and transfer_checks["decided_balanced_accuracy_viable"]["passed"]
        and transfer_checks["decided_fake_recall"]["passed"]
        and transfer_checks["decided_real_recall"]["passed"]
        and transfer_checks["per_subset_recall_floor"]["passed"]
    )

    return {
        "mandatory_functional_passed": all(v["passed"] for v in mandatory_checks.values()),
        "mandatory_functional": mandatory_checks,
        "cross_domain_transfer_viable_passed": viable_passed,
        "cross_domain_transfer_targets": transfer_checks,
    }


def build_ff_c23_vs_celebdf_comparison(
    celeb_metrics: dict[str, Any],
    ff_metrics_path: Path = DEFAULT_FF_SEALED_METRICS_PATH,
) -> dict[str, Any]:
    """Build side-by-side comparison between frozen FF-C23 sealed test and Celeb-DF v2."""
    if not ff_metrics_path.is_file():
        raise FileNotFoundError(f"Immutable FF-C23 metrics not found: {ff_metrics_path}")
    ff_payload = json.loads(ff_metrics_path.read_text(encoding="utf-8"))
    ff_m = ff_payload["metrics"]

    def _extract_row(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "completed_videos": m["counts"]["videos_completed"],
            "decision_coverage": m["counts"]["decision_coverage"],
            "decided_balanced_accuracy": m["decided_metrics"]["balanced_accuracy"],
            "decided_accuracy": m["decided_metrics"]["accuracy"],
            "decided_fake_recall": m["decided_metrics"]["fake_recall"],
            "decided_real_recall": m["decided_metrics"]["real_recall"],
            "macro_f1": m["decided_metrics"]["macro_f1"],
            "roc_auc_decided": m["roc_auc"]["decided_face_score"]["roc_auc_fake"],
            "roc_auc_full_image": m["roc_auc"]["all_full_image_score"]["roc_auc_fake"],
            "end_to_end_correct_rate": m["end_to_end_metrics"]["correct_decision_rate_completed"],
            "mean_latency_ms": m["latency"]["mean_ms"],
        }

    ff_vals = _extract_row(ff_m)
    cb_vals = _extract_row(celeb_metrics)
    deltas = {
        k: (
            round(float(cb_vals[k]) - float(ff_vals[k]), 6)
            if cb_vals[k] is not None and ff_vals[k] is not None
            else None
        )
        for k in ff_vals
        if k != "completed_videos"
    }
    return {
        "ff_c23_sealed_test_phase3b2": ff_vals,
        "celebdf_v2_phase3c2b": cb_vals,
        "delta_celebdf_minus_ffc23": deltas,
        "comparative_context_note": (
            "FF-C23 sealed test consists of 240 clips (180 fake [75.0%] across Deepfakes/FaceShifter/FaceSwap "
            "and 60 real [25.0%]), whereas Celeb-DF v2 consists of 518 YouTube clips (340 fake [65.6%] from "
            "Celeb-synthesis and 178 real [34.4%] from Celeb-real + YouTube-real). Raw decided accuracy, F1, and "
            "precision depend directly on these different class proportions, while balanced accuracy and ROC-AUC "
            "normalize class weighting across domains; differences reflect joint manipulation, codec, resolution, "
            "and domain shift rather than a single isolated factor."
        ),
    }


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "n/a"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def _write_celebdf_report_md(report_path: Path, summary: dict[str, Any]) -> None:
    m = summary["metrics"]
    c = m["counts"]
    d = m["decided_metrics"]
    e2e = m["end_to_end_metrics"]
    auc = m["roc_auc"]
    cov = m["coverage_and_reliability"]
    lat = m["latency"]
    cm2 = d["confusion_matrix_rows_true_fake_real_cols_pred_fake_real"]
    cm3 = summary["confusion_matrix_with_inconclusive"]
    ci = summary["bootstrap_cis"]["metrics"]
    comp = summary["ff_c23_vs_celebdf_comparison"]
    acc = summary["acceptance_results"]

    lines = [
        f"# Phase 3C-2B One-Time Celeb-DF v2 Cross-Domain Evaluation ({summary['run_id']})",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        f"> **Grouping & Independence Note:** {summary['bootstrap_cis']['independence_disclaimer']}",
        "",
        "## 1. Frozen Checksums & Provenance",
        "",
        f"- **Run ID:** `{summary['run_id']}`",
        f"- **Protocol (`{summary['protocol_version']}`):** `{summary['checksums']['protocol_sha256']}`",
        f"- **Manifest (`518` videos, `{summary['bootstrap_cis']['n_components']}` target clusters):** `{summary['checksums']['manifest_sha256']}`",
        f"- **Experiment 9 Checkpoint:** `{summary['checksums']['checkpoint_sha256']}`",
        f"- **YuNet ONNX:** `{summary['checksums']['yunet_sha256']}`",
        f"- **Acquisition Inventory:** `{summary['checksums']['inventory_sha256']}`",
        f"- **FF-C23 Sealed Results Immutable:** `{acc['mandatory_functional']['ff_c23_sealed_results_immutable']['passed']}`",
        "",
        "## 2. Classification Metrics",
        "",
        f"- Attempted / Completed / Failed: {c['total_videos_attempted']} / {c['videos_completed']} / {c['videos_failed']}",
        f"- Decided / Inconclusive: {c['decided_count']} / {c['inconclusive_count']} (Decision coverage: {_fmt_pct(c['decision_coverage'])}, Inconclusive rate: {_fmt_pct(c['inconclusive_rate'])})",
        f"- **Decided Accuracy (`n = {d['denominator']} / {d['total_completed_denominator']}`):** {_fmt_pct(d['accuracy'])} (95% CI: {_fmt_pct(ci['decided_accuracy']['ci_low'])}–{_fmt_pct(ci['decided_accuracy']['ci_high'])})",
        f"- **Decided Balanced Accuracy:** {_fmt_pct(d['balanced_accuracy'])} (95% CI: {_fmt_pct(ci['decided_balanced_accuracy']['ci_low'])}–{_fmt_pct(ci['decided_balanced_accuracy']['ci_high'])})",
        f"- **Macro-F1:** {_fmt_num(d['macro_f1'])} (95% CI: {_fmt_num(ci['macro_f1']['ci_low'])}–{_fmt_num(ci['macro_f1']['ci_high'])})",
        f"- Fake (`0`) Precision / Recall / F1: {_fmt_num(d['fake_precision'])} / {_fmt_num(d['fake_recall'])} / {_fmt_num(d['fake_f1'])}",
        f"- Real (`1`) Precision / Recall / F1: {_fmt_num(d['real_precision'])} / {_fmt_num(d['real_recall'])} / {_fmt_num(d['real_f1'])}",
        f"- **ROC-AUC (Decided face score, `n={auc['decided_face_score']['n']}`):** {_fmt_num(auc['decided_face_score']['roc_auc_fake'])} (95% CI: {_fmt_num(ci['roc_auc_decided']['ci_low'])}–{_fmt_num(ci['roc_auc_decided']['ci_high'])})",
        f"- **ROC-AUC (All usable face scores, `n={auc['all_usable_face_score']['n']}`):** {_fmt_num(auc['all_usable_face_score']['roc_auc_fake'])}",
        f"- **ROC-AUC (Diagnostic full-image, `n={auc['all_full_image_score']['n']}`):** {_fmt_num(auc['all_full_image_score']['roc_auc_fake'])}",
        f"- **End-to-end correct-decision rate (`n={e2e['completed_denominator']}`):** {e2e['correct_decisions']}/{e2e['completed_denominator']} ({_fmt_pct(e2e['correct_decision_rate_completed'])})",
        "",
        "Confusion Matrix (`rows = true [fake, real]`, `cols = pred [fake, real, inconclusive]`):",
        "",
        f"- Decided 2x2: Fake `{cm2[0]}`, Real `{cm2[1]}`",
        f"- Complete 2x3 (including Inconclusive): Fake `{cm3[0]}`, Real `{cm3[1]}`",
        "",
        "## 3. Per-Subset Performance",
        "",
        "| Subset | Label | Completed | Decided | Inconclusive | Decided Recall (denom) | End-to-End Recall | Mean Face Score | Mean Full Score | Mean Face Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for subset, row in summary["per_subset"].items():
        lines.append(
            f"| {subset} | {row['label_name']} | {row['completed']} | {row['decided']} | "
            f"{row['inconclusive']} | {_fmt_pct(row['decided_recall'])} ({row['decided_denominator']}) | "
            f"{_fmt_pct(row['end_to_end_recall'])} | {_fmt_num(row['mean_face_fake_score'])} | "
            f"{_fmt_num(row['mean_full_image_fake_score'])} | {_fmt_pct(row['mean_face_coverage'])} |"
        )

    lines.extend([
        "",
        "## 4. FF-C23 Sealed Test vs Celeb-DF v2",
        "",
        "| Metric | FF-C23 Sealed Test (n=240) | Celeb-DF v2 (n=518) | Delta (Celeb-DF - FF-C23) |",
        "|---|---:|---:|---:|",
    ])
    for key in (
        "decision_coverage",
        "decided_balanced_accuracy",
        "decided_accuracy",
        "decided_fake_recall",
        "decided_real_recall",
        "macro_f1",
        "roc_auc_decided",
        "roc_auc_full_image",
        "end_to_end_correct_rate",
    ):
        lines.append(
            f"| {key} | {_fmt_num(comp['ff_c23_sealed_test_phase3b2'][key])} | "
            f"{_fmt_num(comp['celebdf_v2_phase3c2b'][key])} | "
            f"{comp['delta_celebdf_minus_ffc23'][key]:+.4f} |"
        )

    lines.extend([
        "",
        "## 5. Pre-Registered Acceptance Criteria",
        "",
        f"- **Mandatory Functional Passed:** `{acc['mandatory_functional_passed']}`",
        f"- **Cross-Domain Transfer Viable Passed:** `{acc['cross_domain_transfer_viable_passed']}`",
        "",
        "| Category | Criterion | Target | Actual | Result |",
        "|---|---|---|---|---|",
    ])
    for k, v in acc["mandatory_functional"].items():
        lines.append(f"| Mandatory | {k} | {v['required']} | {v['actual']} | {'PASS' if v['passed'] else 'FAIL'} |")
    for k, v in acc["cross_domain_transfer_targets"].items():
        lines.append(f"| Transfer | {k} | {v['target']} | {v['actual']} | {'PASS' if v['passed'] else 'FAIL'} |")

    lines.extend([
        "",
        "## 6. Latency & Reliability",
        "",
        f"- Mean / Median / p95 Latency (ms): {lat['mean_ms']} / {lat['median_ms']} / {lat['p95_ms']} (total {lat['total_inference_seconds']} s)",
        f"- Partial decode videos: {cov['partial_decode_videos']}/{c['videos_completed']}",
        f"- Face detection unavailable / inference failed videos: {cov['videos_with_face_detection_unavailable']} / {cov['videos_with_face_inference_failed']}",
        "",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_celebdf_test_evaluation(
    *,
    repo_root: Path = ROOT,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    inventory_path: Path = DEFAULT_INVENTORY_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    run_state_path: Path = DEFAULT_RUN_STATE_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    predictions_csv_path: Path = DEFAULT_PREDICTIONS_CSV_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    ff_metrics_path: Path = DEFAULT_FF_SEALED_METRICS_PATH,
    detector: DeepfakeDetector | None = None,
    verify_official_count: bool = True,
    verify_binary_hashes: bool = True,
    verify_video_checksums_and_readability: bool = True,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Run the one-time frozen Celeb-DF v2 evaluation without overrides."""
    manifest_rows, protocol, provenance = verify_celebdf_eval_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        manifest_path=manifest_path,
        inventory_path=inventory_path,
        verify_official_count=verify_official_count,
        verify_binary_hashes=verify_binary_hashes,
        verify_video_checksums_and_readability=verify_video_checksums_and_readability,
    )

    flat_checksums = {
        k: provenance[k]
        for k in (
            "protocol_sha256",
            "manifest_sha256",
            "checkpoint_sha256",
            "yunet_sha256",
            "inventory_sha256",
        )
    }

    run_state = _resolve_or_initialize_run_state(
        run_state_path,
        flat_checksums,
        protocol["protocol_version"],
    )
    run_id = run_state["run_id"]

    sampling = protocol["sampling"]
    agg = protocol["aggregation"]
    cached_by_id = load_celebdf_cached_records(cache_path, manifest_rows, protocol, flat_checksums)

    pending_count = sum(1 for row in manifest_rows if row["video_id"] not in cached_by_id)
    if detector is None and pending_count > 0:
        checkpoint_rel = Path(protocol["checkpoint_path"])
        checkpoint_abs = (
            checkpoint_rel if checkpoint_rel.is_absolute() else repo_root / checkpoint_rel
        )
        detector = DeepfakeDetector(model_path=checkpoint_abs)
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
                threshold=agg["decision_threshold"],
                min_face_coverage=agg["min_face_coverage"],
                max_frames=sampling["max_frames"],
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            record = {
                "run_id": run_id,
                "protocol_version": protocol["protocol_version"],
                "protocol_sha256": flat_checksums["protocol_sha256"],
                "checkpoint_sha256": flat_checksums["checkpoint_sha256"],
                "yunet_sha256": flat_checksums["yunet_sha256"],
                "max_frames": sampling["max_frames"],
                "threshold": agg["decision_threshold"],
                "min_face_coverage": agg["min_face_coverage"],
                "video_id": video_id,
                "relative_path": row["relative_path"],
                "sha256": row["sha256"],
                "binary_label": row["binary_label"],
                "label_name": row["label_name"],
                "source_subset": row["source_subset"],
                "manipulation_method": row["manipulation_method"],
                "target_subject_id": row["target_subject_id"],
                "source_subject_id": row["source_subject_id"],
                "target_clip_id": row["target_clip_id"],
                "cluster_id": row["cluster_id"],
                "component_id": row["component_id"],
                "split": row["split"],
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
                "run_id": run_id,
                "protocol_version": protocol["protocol_version"],
                "protocol_sha256": flat_checksums["protocol_sha256"],
                "checkpoint_sha256": flat_checksums["checkpoint_sha256"],
                "yunet_sha256": flat_checksums["yunet_sha256"],
                "max_frames": sampling["max_frames"],
                "threshold": agg["decision_threshold"],
                "min_face_coverage": agg["min_face_coverage"],
                "video_id": video_id,
                "relative_path": row["relative_path"],
                "sha256": row["sha256"],
                "binary_label": row["binary_label"],
                "label_name": row["label_name"],
                "source_subset": row["source_subset"],
                "manipulation_method": row["manipulation_method"],
                "target_subject_id": row["target_subject_id"],
                "source_subject_id": row["source_subject_id"],
                "target_clip_id": row["target_clip_id"],
                "cluster_id": row["cluster_id"],
                "component_id": row["component_id"],
                "split": row["split"],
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

        if index % 25 == 0 or index == len(manifest_rows):
            print(
                f"[{index}/{len(manifest_rows)}] {video_id} -> "
                f"{record.get('verdict') or record.get('error_type')} ({elapsed_ms:.1f} ms)"
            )

    write_deduplicated_cache(cache_path, ordered_records)

    metrics = compute_baseline_metrics(ordered_records)
    per_subset, cm_with_inc = _compute_per_subset_and_cm_with_inconclusive(
        ordered_records, metrics
    )
    bootstrap_cis = compute_component_bootstrap_cis(
        ordered_records,
        n_replicates=bootstrap_replicates,
        seed=protocol["seed"],
    )
    bootstrap_cis["cluster_key"] = protocol["grouping"]["primary_cluster_key"]
    bootstrap_cis["independence_disclaimer"] = (
        "Target-subject clustering ('celeb:idX' for Celeb-real + Celeb-synthesis, 'yt:<stem>' for "
        "YouTube-real) accounts for same-target-celebrity swap dependency, but does NOT guarantee full "
        "statistical independence from shared swapped source identities (source_subject_id) or from "
        "potential celebrity overlap with IMDb-Wiki still portraits in Experiment 9 training."
    )

    ff_immutable_ok = provenance["immutable_ff_c23"]["all_verified"]
    ff_vs_celebdf = build_ff_c23_vs_celebdf_comparison(metrics, ff_metrics_path=ff_metrics_path)
    acceptance = evaluate_celebdf_acceptance_criteria(
        metrics,
        protocol,
        per_subset,
        leakage_violations=0,
        ff_c23_immutable_verified=ff_immutable_ok,
    )

    summary = {
        "run_id": run_id,
        "protocol_version": protocol["protocol_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_classification": "cross_domain_official_celebdf_v2_test_split",
        "checksums": flat_checksums,
        "immutable_ff_c23_verification": provenance["immutable_ff_c23"],
        "overlap_audit": provenance["overlap_audit"],
        "protocol": protocol,
        "cache_path": (
            cache_path.relative_to(repo_root).as_posix()
            if cache_path.is_relative_to(repo_root)
            else str(cache_path)
        ),
        "environment": _build_environment_metadata(detector),
        "metrics": metrics,
        "per_subset": per_subset,
        "confusion_matrix_with_inconclusive": cm_with_inc,
        "bootstrap_cis": bootstrap_cis,
        "ff_c23_vs_celebdf_comparison": ff_vs_celebdf,
        "acceptance_results": acceptance,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_celebdf_predictions_csv(predictions_csv_path, ordered_records)
    _write_celebdf_report_md(report_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3C-2B: One-time frozen cross-domain evaluation on Celeb-DF v2."
    )
    parser.parse_args()

    summary = run_celebdf_test_evaluation()
    c = summary["metrics"]["counts"]
    d = summary["metrics"]["decided_metrics"]
    auc = summary["metrics"]["roc_auc"]["decided_face_score"]
    acc = summary["acceptance_results"]
    print("=" * 60)
    print(f"Run ID: {summary['run_id']}")
    print(f"Completed: {c['videos_completed']}/{c['total_videos_attempted']}")
    print(f"Decided: {c['decided_count']} | Inconclusive: {c['inconclusive_count']}")
    print(f"Decided Balanced Accuracy: {d['balanced_accuracy']}")
    print(f"ROC-AUC (Decided): {auc['roc_auc_fake']}")
    print(f"Mandatory Criteria Passed: {acc['mandatory_functional_passed']}")
    print(f"Transfer Viable Passed: {acc['cross_domain_transfer_viable_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
