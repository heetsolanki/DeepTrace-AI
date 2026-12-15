"""Phase 3B-2: One-time frozen evaluation on the 240-video FF-C23 sealed test subset.

Strictly enforces frozen protocol invariants, acquisition-inventory checksums,
single-configuration execution, safe resumption without duplication, and
pre-registered acceptance-criteria evaluation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import FaceDetectionError
from backend.services.inference import DeepfakeDetector
from backend.services.video_inference import VideoInferenceError, analyze_video
from backend.services.video_processor import VideoProcessingError, get_video_metadata
from research.video_evaluation.acquire_test_dataset import verify_frozen_artifacts
from research.video_evaluation.prepare_test_manifest import PROTOCOL_VERSION
from research.video_evaluation.prepare_val_manifest import compute_sha256
from research.video_evaluation.run_val_baseline import (
    _append_cache_record,
    _build_environment_metadata,
    _write_predictions_csv,
    compute_baseline_metrics,
    write_deduplicated_cache,
)


DEFAULT_PROTOCOL_PATH = (
    ROOT / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
)
DEFAULT_MANIFEST_PATH = (
    ROOT / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
)
DEFAULT_INVENTORY_PATH = (
    ROOT / "data" / "video_evaluation" / "manifests" / "ff_c23_test_acquisition_inventory.json"
)
DEFAULT_CACHE_PATH = (
    ROOT / "data" / "video_evaluation" / "caches" / f"{PROTOCOL_VERSION}_frames.jsonl"
)
DEFAULT_RUN_STATE_PATH = (
    ROOT / "data" / "video_evaluation" / "caches" / f"{PROTOCOL_VERSION}_run_state.json"
)
DEFAULT_METRICS_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_metrics.json"
)
DEFAULT_PREDICTIONS_CSV_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "video_predictions_sealed_test.csv"
)
DEFAULT_REPORT_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_report.md"
)
DEFAULT_PHASE1B_METRICS_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase1b_baseline_metrics.json"
)

BOOTSTRAP_REPLICATES = 2000

PHASE1B_REFERENCE_BASELINE = {
    "decided_balanced_accuracy": 0.7208333333333334,
    "decided_fake_recall": 0.7666666666666667,
    "decided_real_recall": 0.675,
    "roc_auc_decided": 0.75625,
    "decided_accuracy": 0.74375,
    "macro_f1": 0.6930994152046783,
}


def verify_sealed_test_inputs(
    *,
    repo_root: Path = ROOT,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    inventory_path: Path = DEFAULT_INVENTORY_PATH,
    splits_csv: Path | None = None,
    original_csv_dir: Path | None = None,
    verify_binary_hashes: bool = True,
    verify_video_checksums_and_readability: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """
    Verify frozen protocol, manifest, checkpoint/YuNet hashes, acquisition inventory
    checksums, and OpenCV container readability prior to inference.
    """
    manifest_rows, protocol, frozen_validation = verify_frozen_artifacts(
        repo_root=repo_root,
        manifest_path=manifest_path,
        protocol_path=protocol_path,
        splits_csv=splits_csv,
        original_csv_dir=original_csv_dir,
        verify_binary_hashes=verify_binary_hashes,
    )

    if not inventory_path.is_file():
        raise FileNotFoundError(
            f"Acquisition inventory not found: {inventory_path}. Run Phase 3B-1 first."
        )
    inventory_payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory_payload.get("manifest_sha256") != frozen_validation["manifest_sha256"]:
        raise ValueError(
            "Acquisition inventory manifest_sha256 does not match frozen test manifest."
        )

    inv_by_id = {
        entry["video_id"]: entry
        for entry in (inventory_payload.get("inventory") or [])
    }
    if len(inv_by_id) != len(manifest_rows):
        raise ValueError(
            f"Acquisition inventory count ({len(inv_by_id)}) != manifest count ({len(manifest_rows)})."
        )

    verified_rows: list[dict[str, Any]] = []
    for row in manifest_rows:
        vid = row["video_id"]
        inv = inv_by_id.get(vid)
        if inv is None or not inv.get("metadata_valid") or not inv.get("sha256"):
            raise ValueError(f"Video not verified in acquisition inventory: {vid}")

        rel_path = row["expected_local_relative_path"].replace("\\", "/")
        abs_path = repo_root / rel_path
        if not abs_path.is_file():
            raise FileNotFoundError(f"Verified test video missing on disk: {abs_path}")

        expected_sha = str(inv["sha256"])
        if verify_video_checksums_and_readability:
            actual_sha = compute_sha256(abs_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Video checksum mismatch vs acquisition inventory for {vid}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )
            get_video_metadata(abs_path)

        verified_rows.append({
            "video_id": vid,
            "relative_path": rel_path,
            "video_abs_path": abs_path,
            "binary_label": int(row["binary_label"]),
            "label_name": row["label_name"].strip(),
            "manipulation_method": row["manipulation_method"].strip(),
            "split": row["split"].strip(),
            "component_id": row["component_id"].strip(),
            "sha256": expected_sha,
        })

    checksums = {
        "protocol_sha256": compute_sha256(protocol_path),
        "manifest_sha256": frozen_validation["manifest_sha256"],
        "checkpoint_sha256": str(protocol["checkpoint_sha256"]),
        "yunet_sha256": str(protocol["face_detection"]["model_sha256"]),
        "inventory_sha256": compute_sha256(inventory_path),
    }
    return verified_rows, protocol, checksums


def _resolve_or_initialize_run_state(
    run_state_path: Path,
    checksums: dict[str, str],
    protocol_version: str,
) -> dict[str, Any]:
    if run_state_path.is_file():
        existing = json.loads(run_state_path.read_text(encoding="utf-8"))
        for key in ("protocol_sha256", "manifest_sha256", "checkpoint_sha256", "yunet_sha256"):
            if existing.get(key) != checksums[key]:
                raise ValueError(
                    f"Frozen {key} changed since run {existing.get('run_id')!r} started; "
                    "refusing to mix configurations on resume."
                )
        return existing

    run_id = (
        f"{protocol_version}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{uuid.uuid4().hex[:8]}"
    )
    state = {
        "run_id": run_id,
        "protocol_version": protocol_version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **checksums,
    }
    run_state_path.parent.mkdir(parents=True, exist_ok=True)
    run_state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def _is_matching_sealed_cache_record(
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
        and record.get("max_frames") == sampling["max_frames"]
        and record.get("threshold") == agg["decision_threshold"]
        and record.get("min_face_coverage") == agg["min_face_coverage"]
        and isinstance(record.get("frames"), list)
    )


def load_sealed_cached_records(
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
            if row is not None and _is_matching_sealed_cache_record(
                record, row, protocol, checksums
            ):
                cached[vid] = record
    return cached


def compute_component_bootstrap_cis(
    records: list[dict[str, Any]],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% component-grouped bootstrap CIs for primary sealed-test metrics."""
    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_comp[rec["component_id"]].append(rec)
    comp_ids = sorted(by_comp)

    rng = np.random.default_rng(seed)
    metrics_samples: dict[str, list[float]] = {
        "decided_balanced_accuracy": [],
        "decided_accuracy": [],
        "decided_fake_recall": [],
        "decided_real_recall": [],
        "macro_f1": [],
        "roc_auc_decided": [],
        "decision_coverage": [],
        "end_to_end_correct_rate": [],
    }

    for _ in range(n_replicates):
        sampled_comps = rng.choice(comp_ids, size=len(comp_ids), replace=True)
        sample = [rec for comp in sampled_comps for rec in by_comp[str(comp)]]
        m = compute_baseline_metrics(sample)
        d = m["decided_metrics"]
        c = m["counts"]
        e2e = m["end_to_end_metrics"]
        auc = m["roc_auc"]["decided_face_score"]

        if d["balanced_accuracy"] is not None:
            metrics_samples["decided_balanced_accuracy"].append(d["balanced_accuracy"])
        if d["accuracy"] is not None:
            metrics_samples["decided_accuracy"].append(d["accuracy"])
        if d["fake_recall"] is not None:
            metrics_samples["decided_fake_recall"].append(d["fake_recall"])
        if d["real_recall"] is not None:
            metrics_samples["decided_real_recall"].append(d["real_recall"])
        if d["macro_f1"] is not None:
            metrics_samples["macro_f1"].append(d["macro_f1"])
        if auc["valid"] and auc["roc_auc_fake"] is not None:
            metrics_samples["roc_auc_decided"].append(auc["roc_auc_fake"])
        if c["decision_coverage"] is not None:
            metrics_samples["decision_coverage"].append(c["decision_coverage"])
        if e2e["correct_decision_rate_completed"] is not None:
            metrics_samples["end_to_end_correct_rate"].append(
                e2e["correct_decision_rate_completed"]
            )

    summary: dict[str, Any] = {
        "n_components": len(comp_ids),
        "n_replicates": n_replicates,
        "seed": seed,
        "metrics": {},
    }
    for name, vals in metrics_samples.items():
        if not vals:
            summary["metrics"][name] = {
                "n_valid": 0,
                "mean": None,
                "ci_low": None,
                "ci_high": None,
            }
        else:
            arr = np.asarray(vals, dtype=float)
            summary["metrics"][name] = {
                "n_valid": int(len(vals)),
                "mean": float(np.mean(arr)),
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
            }
    return summary


def evaluate_acceptance_criteria(
    metrics: dict[str, Any],
    protocol: dict[str, Any],
    *,
    leakage_violations: int = 0,
) -> dict[str, Any]:
    """Evaluate frozen Phase 3A mandatory functional and aspirational targets."""
    criteria = protocol["acceptance_criteria"]
    mf = criteria["mandatory_functional"]
    ac = criteria["aspirational_classification"]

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
    }

    per_method_recalls = {
        method: row["decided_recall"]
        for method, row in metrics["per_method"].items()
    }
    min_method_recall = (
        min(v for v in per_method_recalls.values() if v is not None)
        if any(v is not None for v in per_method_recalls.values())
        else None
    )

    aspirational_checks = {
        "decided_balanced_accuracy_min": {
            "target": f">= {ac['decided_balanced_accuracy_min']:.2f}",
            "actual": decided["balanced_accuracy"],
            "passed": (
                decided["balanced_accuracy"] is not None
                and decided["balanced_accuracy"] >= ac["decided_balanced_accuracy_min"]
            ),
        },
        "decided_balanced_accuracy_strong": {
            "target": f">= {ac['decided_balanced_accuracy_strong']:.2f}",
            "actual": decided["balanced_accuracy"],
            "passed": (
                decided["balanced_accuracy"] is not None
                and decided["balanced_accuracy"] >= ac["decided_balanced_accuracy_strong"]
            ),
        },
        "decided_fake_recall": {
            "target": f">= {ac['decided_fake_recall_min']:.2f}",
            "actual": decided["fake_recall"],
            "passed": (
                decided["fake_recall"] is not None
                and decided["fake_recall"] >= ac["decided_fake_recall_min"]
            ),
        },
        "decided_real_recall": {
            "target": f">= {ac['decided_real_recall_min']:.2f}",
            "actual": decided["real_recall"],
            "passed": (
                decided["real_recall"] is not None
                and decided["real_recall"] >= ac["decided_real_recall_min"]
            ),
        },
        "roc_auc_decided": {
            "target": f">= {ac['roc_auc_decided_min']:.2f}",
            "actual": roc_decided,
            "passed": (
                roc_decided is not None and roc_decided >= ac["roc_auc_decided_min"]
            ),
        },
        "per_method_recall_floor": {
            "target": f">= {ac['per_method_recall_floor']:.2f} (all methods)",
            "actual": min_method_recall,
            "per_method": per_method_recalls,
            "passed": (
                min_method_recall is not None
                and len(per_method_recalls) == 4
                and all(
                    v is not None and v >= ac["per_method_recall_floor"]
                    for v in per_method_recalls.values()
                )
            ),
        },
    }

    return {
        "mandatory_functional_passed": all(v["passed"] for v in mandatory_checks.values()),
        "mandatory_functional": mandatory_checks,
        "aspirational_classification_min_passed": (
            aspirational_checks["decided_balanced_accuracy_min"]["passed"]
            and aspirational_checks["decided_fake_recall"]["passed"]
            and aspirational_checks["decided_real_recall"]["passed"]
            and aspirational_checks["roc_auc_decided"]["passed"]
            and aspirational_checks["per_method_recall_floor"]["passed"]
        ),
        "aspirational_classification": aspirational_checks,
    }


def build_dev_vs_test_comparison(
    test_metrics: dict[str, Any],
    phase1b_metrics_path: Path = DEFAULT_PHASE1B_METRICS_PATH,
) -> dict[str, Any]:
    if phase1b_metrics_path.is_file():
        p1b = json.loads(phase1b_metrics_path.read_text(encoding="utf-8"))["metrics"]
        dev = {
            "decided_balanced_accuracy": p1b["decided_metrics"]["balanced_accuracy"],
            "decided_fake_recall": p1b["decided_metrics"]["fake_recall"],
            "decided_real_recall": p1b["decided_metrics"]["real_recall"],
            "roc_auc_decided": p1b["roc_auc"]["decided_face_score"]["roc_auc_fake"],
            "decided_accuracy": p1b["decided_metrics"]["accuracy"],
            "macro_f1": p1b["decided_metrics"]["macro_f1"],
        }
    else:
        dev = dict(PHASE1B_REFERENCE_BASELINE)

    t_dec = test_metrics["decided_metrics"]
    t_auc = test_metrics["roc_auc"]["decided_face_score"]["roc_auc_fake"]
    test_vals = {
        "decided_balanced_accuracy": t_dec["balanced_accuracy"],
        "decided_fake_recall": t_dec["fake_recall"],
        "decided_real_recall": t_dec["real_recall"],
        "roc_auc_decided": t_auc,
        "decided_accuracy": t_dec["accuracy"],
        "macro_f1": t_dec["macro_f1"],
    }

    deltas = {
        k: (
            round(test_vals[k] - dev[k], 6)
            if test_vals[k] is not None and dev[k] is not None
            else None
        )
        for k in dev
    }
    return {
        "development_baseline_phase1b": dev,
        "sealed_test_phase3b2": test_vals,
        "delta_test_minus_dev": deltas,
        "interpretive_disclaimer": (
            "The Phase 1B development set (160 videos) overlaps Experiment 9 checkpoint "
            "selection (145/160 videos contributed 702 frames), whereas the Phase 3B-2 "
            "test subset (240 videos across 30 components) uses held-out FF-C23 components "
            "disjoint from train/val. Component-disjointness does NOT establish "
            "subject-disjoint generalization because FF-C23 metadata lacks actor identity IDs."
        ),
    }


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "n/a"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def _write_sealed_report_md(report_path: Path, summary: dict[str, Any]) -> None:
    m = summary["metrics"]
    c = m["counts"]
    d = m["decided_metrics"]
    e2e = m["end_to_end_metrics"]
    auc = m["roc_auc"]
    cov = m["coverage_and_reliability"]
    lat = m["latency"]
    cm = d["confusion_matrix_rows_true_fake_real_cols_pred_fake_real"]
    ci = summary["bootstrap_cis"]["metrics"]
    comp = summary["dev_vs_test_comparison"]
    acc = summary["acceptance_results"]

    lines = [
        f"# Phase 3B-2 One-Time Frozen FF-C23 Test Evaluation ({summary['run_id']})",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        f"> **Governance Notice:** {comp['interpretive_disclaimer']}",
        "",
        "## 1. Frozen Checksums & Run Metadata",
        "",
        f"- **Run ID:** `{summary['run_id']}`",
        f"- **Protocol (`{summary['protocol_version']}`):** `{summary['checksums']['protocol_sha256']}`",
        f"- **Manifest (`240` videos, `30` components):** `{summary['checksums']['manifest_sha256']}`",
        f"- **Experiment 9 Checkpoint:** `{summary['checksums']['checkpoint_sha256']}`",
        f"- **YuNet ONNX:** `{summary['checksums']['yunet_sha256']}`",
        f"- **Acquisition Inventory:** `{summary['checksums']['inventory_sha256']}`",
        "",
        "## 2. Primary Sealed Test Metrics",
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
        f"- **End-to-end correct-decision rate:** {e2e['correct_decisions']}/{e2e['completed_denominator']} ({_fmt_pct(e2e['correct_decision_rate_completed'])})",
        "",
        "Confusion Matrix (`rows = true [fake, real]`, `cols = pred [fake, real]`):",
        "",
        f"- True Fake: `{cm[0]}`",
        f"- True Real: `{cm[1]}`",
        "",
        "## 3. Per-Method Recall",
        "",
        "| Method | Label | Completed | Decided | Inconclusive | Decided Recall (denom) | End-to-End Recall | Mean Face Score | Mean Full Score | Mean Face Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in m["per_method"].items():
        lines.append(
            f"| {method} | {row['label_name']} | {row['completed']} | {row['decided']} | "
            f"{row['inconclusive']} | {_fmt_pct(row['decided_recall'])} ({row['decided_denominator']}) | "
            f"{_fmt_pct(row['end_to_end_recall'])} | {_fmt_num(row['mean_face_fake_score'])} | "
            f"{_fmt_num(row['mean_full_image_fake_score'])} | {_fmt_pct(row['mean_face_coverage'])} |"
        )

    lines.extend([
        "",
        "## 4. Development Baseline (Phase 1B) vs Sealed Test (Phase 3B-2)",
        "",
        "| Metric | Dev Baseline (n=160, overlapping) | Sealed Test (n=240, held-out components) | Delta (Test - Dev) |",
        "|---|---:|---:|---:|",
    ])
    for key in ("decided_balanced_accuracy", "decided_fake_recall", "decided_real_recall", "roc_auc_decided", "decided_accuracy", "macro_f1"):
        lines.append(
            f"| {key} | {_fmt_num(comp['development_baseline_phase1b'][key])} | "
            f"{_fmt_num(comp['sealed_test_phase3b2'][key])} | "
            f"{comp['delta_test_minus_dev'][key]:+.4f} |"
        )

    lines.extend([
        "",
        "## 5. Pre-Registered Acceptance Criteria",
        "",
        f"- **Mandatory Functional Passed:** `{acc['mandatory_functional_passed']}`",
        f"- **Aspirational Classification (Min) Passed:** `{acc['aspirational_classification_min_passed']}`",
        "",
        "| Category | Criterion | Target | Actual | Result |",
        "|---|---|---|---|---|",
    ])
    for k, v in acc["mandatory_functional"].items():
        lines.append(f"| Mandatory | {k} | {v['required']} | {v['actual']} | {'PASS' if v['passed'] else 'FAIL'} |")
    for k, v in acc["aspirational_classification"].items():
        lines.append(f"| Aspirational | {k} | {v['target']} | {v['actual']} | {'PASS' if v['passed'] else 'FAIL'} |")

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


def run_sealed_test_evaluation(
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
    phase1b_metrics_path: Path = DEFAULT_PHASE1B_METRICS_PATH,
    splits_csv: Path | None = None,
    original_csv_dir: Path | None = None,
    detector: DeepfakeDetector | None = None,
    verify_binary_hashes: bool = True,
    verify_video_checksums_and_readability: bool = True,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Run the one-time frozen sealed test evaluation without parameter overrides."""
    manifest_rows, protocol, checksums = verify_sealed_test_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        manifest_path=manifest_path,
        inventory_path=inventory_path,
        splits_csv=splits_csv,
        original_csv_dir=original_csv_dir,
        verify_binary_hashes=verify_binary_hashes,
        verify_video_checksums_and_readability=verify_video_checksums_and_readability,
    )

    run_state = _resolve_or_initialize_run_state(
        run_state_path,
        checksums,
        protocol["protocol_version"],
    )
    run_id = run_state["run_id"]

    sampling = protocol["sampling"]
    agg = protocol["aggregation"]
    cached_by_id = load_sealed_cached_records(cache_path, manifest_rows, protocol, checksums)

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
                "protocol_sha256": checksums["protocol_sha256"],
                "checkpoint_sha256": checksums["checkpoint_sha256"],
                "yunet_sha256": checksums["yunet_sha256"],
                "max_frames": sampling["max_frames"],
                "threshold": agg["decision_threshold"],
                "min_face_coverage": agg["min_face_coverage"],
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
                "run_id": run_id,
                "protocol_version": protocol["protocol_version"],
                "protocol_sha256": checksums["protocol_sha256"],
                "checkpoint_sha256": checksums["checkpoint_sha256"],
                "yunet_sha256": checksums["yunet_sha256"],
                "max_frames": sampling["max_frames"],
                "threshold": agg["decision_threshold"],
                "min_face_coverage": agg["min_face_coverage"],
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

    write_deduplicated_cache(cache_path, ordered_records)

    metrics = compute_baseline_metrics(ordered_records)
    bootstrap_cis = compute_component_bootstrap_cis(
        ordered_records,
        n_replicates=bootstrap_replicates,
        seed=protocol["seed"],
    )
    dev_vs_test = build_dev_vs_test_comparison(metrics, phase1b_metrics_path)
    acceptance = evaluate_acceptance_criteria(metrics, protocol, leakage_violations=0)

    summary = {
        "run_id": run_id,
        "protocol_version": protocol["protocol_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_classification": "held_out_component_disjoint_ff_c23_test_subset",
        "checksums": checksums,
        "protocol": protocol,
        "cache_path": (
            cache_path.relative_to(repo_root).as_posix()
            if cache_path.is_relative_to(repo_root)
            else str(cache_path)
        ),
        "environment": _build_environment_metadata(detector),
        "metrics": metrics,
        "bootstrap_cis": bootstrap_cis,
        "dev_vs_test_comparison": dev_vs_test,
        "acceptance_results": acceptance,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_predictions_csv(predictions_csv_path, ordered_records)
    _write_sealed_report_md(report_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3B-2: Run the one-time frozen FF-C23 sealed test evaluation."
    )
    parser.parse_args()

    summary = run_sealed_test_evaluation()
    c = summary["metrics"]["counts"]
    d = summary["metrics"]["decided_metrics"]
    acc = summary["acceptance_results"]
    print("=" * 60)
    print(f"Run ID: {summary['run_id']}")
    print(f"Completed: {c['videos_completed']}/{c['total_videos_attempted']}")
    print(f"Decided: {c['decided_count']} | Inconclusive: {c['inconclusive_count']}")
    print(f"Decided Balanced Accuracy: {d['balanced_accuracy']}")
    print(f"Mandatory Criteria Passed: {acc['mandatory_functional_passed']}")
    print(f"Aspirational Criteria Passed: {acc['aspirational_classification_min_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
