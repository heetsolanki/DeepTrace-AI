"""Phase 7E: Final Sealed FF-C23 Evaluation and Image Forgetting-Check Runner.

Strict governance:
- Evaluates locked Experiment 12A (Epoch 10) vs Experiment 9 baseline ONCE on
  the 552-video sealed evaluation cohort using production analyze_video() and
  on the 600-image in-corpus forgetting-check cohort using production
  predict_image_views().
- Creates candidate_lock.json BEFORE opening any sealed evaluation video.
- Saves all artifacts under research/experiment12/results/phase7e/.
- Does NOT train, calibrate, tune thresholds, modify production weights, or
  touch historical FF-C23 / Celeb-DF v2 benchmark results.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.inference import (
    DeepfakeDetector,
    EXPERIMENT9_MODEL_PATH,
    _read_rgb_image,
)
from backend.services.video_inference import analyze_video
from research.experiment12.prepare_phase7b_data import (
    PHASE7B_IMMUTABLE_ARTIFACTS,
    verify_immutable_artifacts,
)
from research.video_evaluation.prepare_val_manifest import compute_sha256


EXPECTED_E9_SHA256 = "ad7a3d5644c591b0627c386f6110749db8e9c7f8288796247cc8698307039106"
EXPECTED_E12A_SHA256 = "a6f9a4ca10a23d7a98cc121d5d5d51d16f78269694bae4dfbffa25c46a187383"
EXPECTED_PROTOCOL_V2_SHA256 = "49c6c7b6dc194e6853aaf26618e64ab51a9d816c87c3e6252318f240d9998629"

E12A_CKPT_PATH = ROOT / "data" / "experiment12" / "checkpoints" / "efficientnet_b0_exp12a_selected.pth"
PROTOCOL_V2_PATH = ROOT / "research" / "experiment12" / "configs" / "exp12_prospective_eval_v2.json"
MANIFEST_DIR = ROOT / "research" / "experiment12" / "manifests"
SEALED_MANIFEST_PATH = MANIFEST_DIR / "ff_c23_exp12_sealed_eval.csv"
IMG_REG_MANIFEST_PATH = MANIFEST_DIR / "exp12_image_regression_cohort.csv"
OUT_DIR = ROOT / "research" / "experiment12" / "results" / "phase7e"
CACHE_DIR = ROOT / "data" / "experiment12" / "phase7e_cache"

FAMILIAR_FAKE_METHODS = frozenset({"Deepfakes", "FaceShifter", "FaceSwap"})
UNFAMILIAR_FAKE_METHODS = frozenset({"Face2Face", "NeuralTextures"})
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _compute_f1(tp: int, fp: int, fn: int) -> float:
    den = 2 * tp + fp + fn
    return (2.0 * tp) / den if den > 0 else 0.0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return compute_sha256(path)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return compute_sha256(path)


def verify_phase7e_preflight(repo_root: Path = ROOT) -> dict[str, Any]:
    """Verify branch, protected artifacts, protocol v2, candidate hashes, and cohorts."""
    branch = subprocess.run(
        ["git", "-C", str(repo_root), "branch", "--show-current"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _require(
        branch == "research/final-model-refinement",
        f"Unexpected branch: {branch!r}",
    )

    immutable = verify_immutable_artifacts(
        repo_root=repo_root,
        artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS,
    )

    e9_sha = compute_sha256(repo_root / "models/efficientnet_b0_experiment9_best.pth")
    _require(e9_sha == EXPECTED_E9_SHA256, f"E9 SHA mismatch: {e9_sha}")

    e12a_sha = compute_sha256(repo_root / "data/experiment12/checkpoints/efficientnet_b0_exp12a_selected.pth")
    _require(e12a_sha == EXPECTED_E12A_SHA256, f"E12A SHA mismatch: {e12a_sha}")

    proto_sha = compute_sha256(repo_root / "research/experiment12/configs/exp12_prospective_eval_v2.json")
    _require(proto_sha == EXPECTED_PROTOCOL_V2_SHA256, f"Protocol v2 SHA mismatch: {proto_sha}")

    proto = json.loads((repo_root / "research/experiment12/configs/exp12_prospective_eval_v2.json").read_text(encoding="utf-8"))
    manifest_checks: dict[str, str] = {}
    for key, fname in (
        ("ff_c23_train", "ff_c23_exp12_train.csv"),
        ("ff_c23_val", "ff_c23_exp12_val.csv"),
        ("ff_c23_sealed_eval", "ff_c23_exp12_sealed_eval.csv"),
        ("image_regression", "exp12_image_regression_cohort.csv"),
    ):
        actual = compute_sha256(repo_root / "research/experiment12/manifests" / fname)
        expected = proto["manifest_hashes"][key]
        _require(actual == expected, f"Manifest {key} SHA mismatch: {actual} != {expected}")
        manifest_checks[key] = actual

    sealed_rows = _read_csv(repo_root / "research/experiment12/manifests/ff_c23_exp12_sealed_eval.csv")
    _require(len(sealed_rows) == 552, f"Expected 552 sealed videos, got {len(sealed_rows)}")
    sealed_comps = {r["component_id"] for r in sealed_rows}
    _require(len(sealed_comps) == 46, f"Expected 46 sealed components, got {len(sealed_comps)}")
    train_comps = {r["component_id"] for r in _read_csv(repo_root / "research/experiment12/manifests/ff_c23_exp12_train.csv")}
    val_comps = {r["component_id"] for r in _read_csv(repo_root / "research/experiment12/manifests/ff_c23_exp12_val.csv")}
    leak_count = len(sealed_comps & (train_comps | val_comps))
    _require(leak_count == 0, f"Component leakage detected: {leak_count}")

    missing_sealed = [r["video_id"] for r in sealed_rows if not (repo_root / r["local_relative_path"]).is_file()]
    _require(not missing_sealed, f"Missing sealed videos: {missing_sealed[:5]}")

    img_rows = _read_csv(repo_root / "research/experiment12/manifests/exp12_image_regression_cohort.csv")
    _require(len(img_rows) == 600, f"Expected 600 image cohort rows, got {len(img_rows)}")
    missing_imgs = [r["record_id"] for r in img_rows if not (repo_root / r["local_relative_path"]).is_file()]
    _require(not missing_imgs, f"Missing image cohort files: {missing_imgs[:5]}")

    # Verify historical E7/E8/E9 training manifests do not contain Face2Face or NeuralTextures
    e7_cats = sorted({
        r["category"] for r in _read_csv(repo_root / "data/ff_c23_metadata/experiment7_splits.csv")
    })
    e9_lineage_contains_unfamiliar = any(m in e7_cats for m in UNFAMILIAR_FAKE_METHODS)

    return {
        "git_branch": branch,
        "immutable_artifacts_verified_count": len(immutable),
        "e9_sha256": e9_sha,
        "e12a_sha256": e12a_sha,
        "protocol_v2_sha256": proto_sha,
        "manifest_hashes": manifest_checks,
        "sealed_video_count": len(sealed_rows),
        "sealed_component_count": len(sealed_comps),
        "image_regression_count": len(img_rows),
        "leakage_violations": leak_count,
        "historical_e7_e9_ff_categories": e7_cats,
        "e9_lineage_contains_f2f_or_nt": e9_lineage_contains_unfamiliar,
        "d_drive_free_gb": round(shutil.disk_usage(repo_root).free / (1024**3), 2),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def compute_sealed_video_metrics(
    records: list[dict[str, Any]],
    *,
    subset_name: str = "full_552",
) -> dict[str, Any]:
    """Compute exact coverage-aware and decided-only metrics from raw video outputs."""
    counts_2x3 = {
        "fake": {"POTENTIALLY_MANIPULATED": 0, "LIKELY_AUTHENTIC": 0, "INCONCLUSIVE": 0},
        "real": {"POTENTIALLY_MANIPULATED": 0, "LIKELY_AUTHENTIC": 0, "INCONCLUSIVE": 0},
    }
    by_method: dict[str, Counter[str]] = defaultdict(Counter)
    decided_y_fake: list[int] = []
    decided_scores: list[float] = []
    usable_y_fake: list[int] = []
    usable_scores: list[float] = []
    latencies_ms: list[float] = []
    real_scores: list[float] = []
    fake_scores: list[float] = []

    for r in records:
        true_lbl = int(r["binary_label"])
        lbl_name = r["label_name"]
        method = r["manipulation_method"]
        verdict = r["verdict"]
        score_raw = r["mean_face_fake_score_unrounded"]
        latencies_ms.append(float(r["latency_ms"]))

        counts_2x3[lbl_name][verdict] += 1
        ms = by_method[method]
        ms["total"] += 1
        if verdict == "INCONCLUSIVE":
            ms["inconclusive"] += 1
        else:
            ms["decided"] += 1
            pred_lbl = 0 if verdict == "POTENTIALLY_MANIPULATED" else 1
            if pred_lbl == true_lbl:
                ms["correct"] += 1

        if score_raw is not None:
            s = float(score_raw)
            usable_y_fake.append(1 - true_lbl)
            usable_scores.append(s)
            if lbl_name == "real":
                real_scores.append(s)
            else:
                fake_scores.append(s)
            if verdict != "INCONCLUSIVE":
                decided_y_fake.append(1 - true_lbl)
                decided_scores.append(s)

    tp_fake = counts_2x3["fake"]["POTENTIALLY_MANIPULATED"]
    fn_fake = counts_2x3["fake"]["LIKELY_AUTHENTIC"]
    inc_fake = counts_2x3["fake"]["INCONCLUSIVE"]
    total_fake = tp_fake + fn_fake + inc_fake
    decided_fake = tp_fake + fn_fake

    fp_real = counts_2x3["real"]["POTENTIALLY_MANIPULATED"]
    tn_real = counts_2x3["real"]["LIKELY_AUTHENTIC"]
    inc_real = counts_2x3["real"]["INCONCLUSIVE"]
    total_real = fp_real + tn_real + inc_real
    decided_real = fp_real + tn_real

    total = total_fake + total_real
    decided_total = decided_fake + decided_real
    inc_total = inc_fake + inc_real

    auth_rec_cov = _safe_div(tn_real, total_real)
    fake_rec_cov = _safe_div(tp_fake, total_fake)
    bacc_cov = 0.5 * (auth_rec_cov + fake_rec_cov)

    auth_rec_dec = _safe_div(tn_real, decided_real)
    fake_rec_dec = _safe_div(tp_fake, decided_fake)
    bacc_dec = 0.5 * (auth_rec_dec + fake_rec_dec)

    f1_fake_dec = _compute_f1(tp_fake, fp_real, fn_fake)
    f1_real_dec = _compute_f1(tn_real, fn_fake, fp_real)
    f1_fake_e2e = _compute_f1(tp_fake, fp_real, fn_fake + inc_fake)
    f1_real_e2e = _compute_f1(tn_real, fn_fake, fp_real + inc_real)

    auc_dec = float(roc_auc_score(decided_y_fake, decided_scores)) if len(set(decided_y_fake)) == 2 else None
    auc_usable = float(roc_auc_score(usable_y_fake, usable_scores)) if len(set(usable_y_fake)) == 2 else None

    per_method = {}
    for method in sorted(by_method):
        ms = by_method[method]
        per_method[method] = {
            "correct": int(ms["correct"]),
            "decided": int(ms["decided"]),
            "inconclusive": int(ms["inconclusive"]),
            "total": int(ms["total"]),
            "recall_coverage_aware": _safe_div(ms["correct"], ms["total"]),
            "recall_decided": _safe_div(ms["correct"], ms["decided"]),
        }

    def _dist(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"n": 0, "mean": None, "std": None, "median": None, "p10": None, "p90": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }

    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.asarray([], dtype=np.float64)
    return {
        "subset": subset_name,
        "total_videos": total,
        "completed_videos": len(records),
        "decided_videos": decided_total,
        "inconclusive_videos": inc_total,
        "decision_coverage": _safe_div(decided_total, total),
        "inconclusive_rate": _safe_div(inc_total, total),
        "class_specific_coverage": {
            "real": {"decided": decided_real, "total": total_real, "coverage": _safe_div(decided_real, total_real)},
            "fake": {"decided": decided_fake, "total": total_fake, "coverage": _safe_div(decided_fake, total_fake)},
        },
        "coverage_aware_video_balanced_accuracy": bacc_cov,
        "decided_only_balanced_accuracy": bacc_dec,
        "overall_correct_rate_e2e": _safe_div(tp_fake + tn_real, total),
        "decided_accuracy": _safe_div(tp_fake + tn_real, decided_total),
        "authentic_recall_cov": {"correct": tn_real, "total": total_real, "value": auth_rec_cov},
        "manipulated_recall_cov": {"correct": tp_fake, "total": total_fake, "value": fake_rec_cov},
        "authentic_recall_decided": {"correct": tn_real, "total": decided_real, "value": auth_rec_dec},
        "manipulated_recall_decided": {"correct": tp_fake, "total": decided_fake, "value": fake_rec_dec},
        "false_positive_rate_cov": {"count": fp_real, "total": total_real, "value": _safe_div(fp_real, total_real)},
        "false_negative_rate_cov": {"count": fn_fake, "total": total_fake, "value": _safe_div(fn_fake, total_fake)},
        "macro_f1_decided": 0.5 * (f1_fake_dec + f1_real_dec),
        "macro_f1_end_to_end": 0.5 * (f1_fake_e2e + f1_real_e2e),
        "roc_auc_decided": {"n": len(decided_y_fake), "value": auc_dec},
        "roc_auc_all_usable": {"n": len(usable_y_fake), "value": auc_usable},
        "confusion_matrix_2x2_decided": {
            "labels": ["fake", "real"],
            "rows_true_cols_pred": [[tp_fake, fn_fake], [fp_real, tn_real]],
        },
        "confusion_matrix_2x3_end_to_end": counts_2x3,
        "per_method_recall": per_method,
        "score_distributions": {
            "real": _dist(real_scores),
            "fake": _dist(fake_scores),
        },
        "latency_ms": {
            "mean": float(lat_arr.mean()) if lat_arr.size else 0.0,
            "median": float(np.median(lat_arr)) if lat_arr.size else 0.0,
            "p95": float(np.percentile(lat_arr, 95)) if lat_arr.size else 0.0,
            "max": float(lat_arr.max()) if lat_arr.size else 0.0,
        },
    }


def compute_subgroup_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary full 552-video cohort + secondary familiar/unfamiliar subgroups."""
    fam_rows = [
        r for r in records
        if r["label_name"] == "real" or r["manipulation_method"] in FAMILIAR_FAKE_METHODS
    ]
    unfam_rows = [
        r for r in records
        if r["label_name"] == "real" or r["manipulation_method"] in UNFAMILIAR_FAKE_METHODS
    ]
    return {
        "full_552_primary": compute_sealed_video_metrics(records, subset_name="full_552_primary"),
        "familiar_368_secondary": compute_sealed_video_metrics(fam_rows, subset_name="familiar_368_secondary"),
        "unfamiliar_276_secondary": compute_sealed_video_metrics(unfam_rows, subset_name="unfamiliar_276_secondary"),
    }


def paired_component_bootstrap(
    e9_records: list[dict[str, Any]],
    e12a_records: list[dict[str, Any]],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired component-grouped bootstrap (resampling connected components)."""
    e9_by_id = {r["video_id"]: r for r in e9_records}
    e12_by_id = {r["video_id"]: r for r in e12a_records}
    _require(set(e9_by_id) == set(e12_by_id), "Paired bootstrap requires matching video IDs.")

    by_comp: dict[str, list[str]] = defaultdict(list)
    for vid in sorted(e9_by_id):
        comp = e9_by_id[vid]["component_id"]
        _require(comp == e12_by_id[vid]["component_id"], f"Component mismatch for {vid}")
        by_comp[comp].append(vid)

    comp_ids = sorted(by_comp)
    n_comps = len(comp_ids)
    # Precompute per-component integer tallies for fast exact vectorization
    comp_stats = []
    for cid in comp_ids:
        tr = tf = e9_tn = e9_tp = e12_tn = e12_tp = 0
        for vid in by_comp[cid]:
            r9, r12 = e9_by_id[vid], e12_by_id[vid]
            if r9["label_name"] == "real":
                tr += 1
                e9_tn += int(r9["verdict"] == "LIKELY_AUTHENTIC")
                e12_tn += int(r12["verdict"] == "LIKELY_AUTHENTIC")
            else:
                tf += 1
                e9_tp += int(r9["verdict"] == "POTENTIALLY_MANIPULATED")
                e12_tp += int(r12["verdict"] == "POTENTIALLY_MANIPULATED")
        comp_stats.append((tr, tf, e9_tn, e9_tp, e12_tn, e12_tp))

    mat = np.asarray(comp_stats, dtype=np.float64)
    rng = np.random.default_rng(seed)

    e9_bacc = np.empty(n_replicates)
    e9_real = np.empty(n_replicates)
    e9_fake = np.empty(n_replicates)
    e12_bacc = np.empty(n_replicates)
    e12_real = np.empty(n_replicates)
    e12_fake = np.empty(n_replicates)
    delta_bacc = np.empty(n_replicates)

    for b in range(n_replicates):
        idxs = rng.integers(0, n_comps, size=n_comps)
        sums = mat[idxs].sum(axis=0)
        tr, tf, e9_tn, e9_tp, e12_tn, e12_tp = sums
        r9 = e9_tn / tr
        f9 = e9_tp / tf
        r12 = e12_tn / tr
        f12 = e12_tp / tf
        e9_real[b], e9_fake[b], e9_bacc[b] = r9, f9, 0.5 * (r9 + f9)
        e12_real[b], e12_fake[b], e12_bacc[b] = r12, f12, 0.5 * (r12 + f12)
        delta_bacc[b] = e12_bacc[b] - e9_bacc[b]

    def _ci(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(arr.mean()),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    delta_ci = _ci(delta_bacc)
    return {
        "n_replicates": n_replicates,
        "seed": seed,
        "n_components": n_comps,
        "e9": {
            "balanced_accuracy_cov": _ci(e9_bacc),
            "authentic_recall_cov": _ci(e9_real),
            "manipulated_recall_cov": _ci(e9_fake),
        },
        "e12a": {
            "balanced_accuracy_cov": _ci(e12_bacc),
            "authentic_recall_cov": _ci(e12_real),
            "manipulated_recall_cov": _ci(e12_fake),
        },
        "paired_delta_e12a_minus_e9": {
            "balanced_accuracy_cov": delta_ci,
            "includes_zero": bool(delta_ci["ci95_low"] <= 0.0 <= delta_ci["ci95_high"]),
        },
    }


def compute_image_cohort_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute full-image and face-crop metrics for the 600-image forgetting check."""

    def _binary_bundle(rows: list[dict[str, Any]], score_key: str, pred_key: str) -> dict[str, Any]:
        tp_f = fn_f = fp_r = tn_r = 0
        y_fake: list[int] = []
        scores: list[float] = []
        for r in rows:
            lbl = int(r["binary_label"])
            pred = r[pred_key]
            sc = float(r[score_key])
            y_fake.append(1 - lbl)
            scores.append(sc)
            if lbl == 0:
                if pred == "fake":
                    tp_f += 1
                else:
                    fn_f += 1
            else:
                if pred == "fake":
                    fp_r += 1
                else:
                    tn_r += 1
        real_rec = _safe_div(tn_r, tn_r + fp_r)
        fake_rec = _safe_div(tp_f, tp_f + fn_f)
        auc = float(roc_auc_score(y_fake, scores)) if len(set(y_fake)) == 2 else None
        return {
            "n": len(rows),
            "balanced_accuracy": 0.5 * (real_rec + fake_rec),
            "overall_accuracy": _safe_div(tp_f + tn_r, len(rows)),
            "authentic_recall": {"correct": tn_r, "total": tn_r + fp_r, "value": real_rec},
            "manipulated_recall": {"correct": tp_f, "total": tp_f + fn_f, "value": fake_rec},
            "roc_auc_fake": auc,
            "confusion_matrix_2x2": {"labels": ["fake", "real"], "rows_true_cols_pred": [[tp_f, fn_f], [fp_r, tn_r]]},
        }

    face_rows = [r for r in records if r["face_detected"] is True]
    agree = sum(1 for r in face_rows if r["full_prediction"] == r["face_prediction"])
    disagree = len(face_rows) - agree

    by_source = {}
    for src in sorted({r["source"] for r in records}):
        sub = [r for r in records if r["source"] == src]
        sub_face = [r for r in sub if r["face_detected"] is True]
        full_ok = sum(1 for r in sub if r["full_prediction"] == r["label_name"])
        face_ok = sum(1 for r in sub_face if r["face_prediction"] == r["label_name"])
        by_source[src] = {
            "total": len(sub),
            "label": sub[0]["label_name"],
            "full_correct": full_ok,
            "full_accuracy": _safe_div(full_ok, len(sub)),
            "face_detected": len(sub_face),
            "face_correct": face_ok,
            "face_accuracy_detected": _safe_div(face_ok, len(sub_face)),
        }

    return {
        "classification": "in_corpus_forgetting_check_only",
        "total_images": len(records),
        "face_detection_coverage": {
            "detected": len(face_rows),
            "total": len(records),
            "coverage": _safe_div(len(face_rows), len(records)),
        },
        "full_image": _binary_bundle(records, "full_fake_probability", "full_prediction"),
        "face_crop": _binary_bundle(face_rows, "face_fake_probability", "face_prediction"),
        "full_vs_face_agreement": {
            "comparable_images": len(face_rows),
            "agree": agree,
            "disagree": disagree,
            "disagreement_rate": _safe_div(disagree, len(face_rows)),
        },
        "by_source": by_source,
    }


def evaluate_final_acceptance_gates(
    *,
    e9_subgroups: dict[str, Any],
    e12a_subgroups: dict[str, Any],
    e9_image: dict[str, Any],
    e12a_image: dict[str, Any],
    leakage_violations: int,
) -> dict[str, Any]:
    """Evaluate every frozen protocol v2 gate using exact unrounded metrics."""
    e9_full = e9_subgroups["full_552_primary"]
    e12_full = e12a_subgroups["full_552_primary"]
    e9_fam = e9_subgroups["familiar_368_secondary"]
    e12_fam = e12a_subgroups["familiar_368_secondary"]

    bacc_delta = e12_full["coverage_aware_video_balanced_accuracy"] - e9_full["coverage_aware_video_balanced_accuracy"]
    auth_delta = e12_full["authentic_recall_cov"]["value"] - e9_full["authentic_recall_cov"]["value"]
    fam_fake_delta = e12_fam["manipulated_recall_cov"]["value"] - e9_fam["manipulated_recall_cov"]["value"]
    f2f_rec = e12_full["per_method_recall"]["Face2Face"]["recall_coverage_aware"]
    nt_rec = e12_full["per_method_recall"]["NeuralTextures"]["recall_coverage_aware"]
    img_full_delta = e12a_image["full_image"]["balanced_accuracy"] - e9_image["full_image"]["balanced_accuracy"]

    def _gate(name: str, req: str, e9_val: float | None, e12_val: float, passed: bool, margin: float) -> dict[str, Any]:
        return {
            "gate": name,
            "required": req,
            "e9_result": e9_val,
            "e12a_result": e12_val,
            "passed": bool(passed),
            "margin": float(margin),
        }

    video_gates = [
        _gate("zero_leakage_violations", "== 0", None, float(leakage_violations), leakage_violations == 0, float(0 - leakage_violations)),
        _gate("evaluation_completion_rate", "== 1.0", e9_full["completed_videos"] / e9_full["total_videos"], e12_full["completed_videos"] / e12_full["total_videos"], e12_full["completed_videos"] == e12_full["total_videos"], (e12_full["completed_videos"] / e12_full["total_videos"]) - 1.0),
        _gate("overall_decision_coverage", ">= 0.90", e9_full["decision_coverage"], e12_full["decision_coverage"], e12_full["decision_coverage"] >= 0.90, e12_full["decision_coverage"] - 0.90),
        _gate("bacc_cov_delta_vs_e9", ">= +0.05", e9_full["coverage_aware_video_balanced_accuracy"], bacc_delta, bacc_delta >= 0.05, bacc_delta - 0.05),
        _gate("authentic_recall_cov", ">= 0.70", e9_full["authentic_recall_cov"]["value"], e12_full["authentic_recall_cov"]["value"], e12_full["authentic_recall_cov"]["value"] >= 0.70, e12_full["authentic_recall_cov"]["value"] - 0.70),
        _gate("authentic_recall_no_regression_vs_e9", ">= 0.00 delta", e9_full["authentic_recall_cov"]["value"], auth_delta, auth_delta >= 0.0, auth_delta),
        _gate("familiar_manipulated_recall_max_drop_3pp", ">= -0.03 delta", e9_fam["manipulated_recall_cov"]["value"], fam_fake_delta, fam_fake_delta >= -0.03, fam_fake_delta - (-0.03)),
        _gate("face2face_recall_cov", ">= 0.55", e9_full["per_method_recall"]["Face2Face"]["recall_coverage_aware"], f2f_rec, f2f_rec >= 0.55, f2f_rec - 0.55),
        _gate("neuraltextures_recall_cov", ">= 0.55", e9_full["per_method_recall"]["NeuralTextures"]["recall_coverage_aware"], nt_rec, nt_rec >= 0.55, nt_rec - 0.55),
        _gate("mean_inference_latency_ms", "<= 3000.0", e9_full["latency_ms"]["mean"], e12_full["latency_ms"]["mean"], e12_full["latency_ms"]["mean"] <= 3000.0, 3000.0 - e12_full["latency_ms"]["mean"]),
        _gate("p95_inference_latency_ms", "<= 6500.0", e9_full["latency_ms"]["p95"], e12_full["latency_ms"]["p95"], e12_full["latency_ms"]["p95"] <= 6500.0, 6500.0 - e12_full["latency_ms"]["p95"]),
    ]
    image_gate = _gate(
        "image_full_view_bacc_max_regression_1_5pp",
        ">= -0.015 delta",
        e9_image["full_image"]["balanced_accuracy"],
        img_full_delta,
        img_full_delta >= -0.015,
        img_full_delta - (-0.015),
    )

    video_all_passed = all(g["passed"] for g in video_gates)
    image_passed = image_gate["passed"]
    if video_all_passed and image_passed:
        scenario = "Scenario A"
        recommendation = (
            "All video gates and the image regression gate passed. A shared E12A checkpoint "
            "is eligible for consideration, subject to manual review of image recall, face-crop "
            "diagnostics, and the limited in-corpus independence of the 600-image check."
        )
    elif video_all_passed and not image_passed:
        scenario = "Scenario B"
        recommendation = (
            "All video gates passed, but full-image balanced accuracy regressed >1.5 pp on the "
            "in-corpus forgetting check. Recommend separate checkpoints: Experiment 9 for image "
            "detection and Experiment 12A for video detection."
        )
    else:
        scenario = "Scenario C"
        recommendation = (
            "One or more mandatory video acceptance gates failed. Retain Experiment 9 as the "
            "production model and archive Experiment 12A as a research candidate."
        )

    return {
        "video_gates": video_gates,
        "video_all_passed": video_all_passed,
        "failed_video_gates": [g["gate"] for g in video_gates if not g["passed"]],
        "image_shared_checkpoint_gate": image_gate,
        "image_gate_passed": image_passed,
        "scenario": scenario,
        "recommendation": recommendation,
    }


def _evaluate_video_cohort(
    model_tag: str,
    detector: DeepfakeDetector,
    sealed_rows: list[dict[str, str]],
    *,
    cache_jsonl: Path,
    frame_jsonl: Path,
) -> list[dict[str, Any]]:
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    if cache_jsonl.is_file():
        for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["video_id"]] = rec

    ordered = sorted(sealed_rows, key=lambda r: r["video_id"])
    # Warm up once on the first video (outside measured timings) if starting fresh
    if not completed:
        _ = analyze_video(ROOT / ordered[0]["local_relative_path"], detector)

    with cache_jsonl.open("a", encoding="utf-8") as vc, frame_jsonl.open("a", encoding="utf-8") as fc:
        for idx, row in enumerate(ordered, start=1):
            vid = row["video_id"]
            if vid in completed:
                continue
            abs_path = ROOT / row["local_relative_path"]
            t0 = time.perf_counter()
            res = analyze_video(abs_path, detector)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            usable_face_probs = [
                float(f["face_fake_probability"])
                for f in res["frames"]
                if f.get("usable_face_prediction") and f.get("face_fake_probability") is not None
            ]
            unrounded_face_mean = (sum(usable_face_probs) / len(usable_face_probs)) if usable_face_probs else None
            full_probs = [
                float(f["fake_probability"])
                for f in res["frames"]
                if f.get("fake_probability") is not None
            ]
            unrounded_full_mean = (sum(full_probs) / len(full_probs)) if full_probs else None

            rec = {
                "model": model_tag,
                "video_id": vid,
                "source_video_id": row["source_video_id"],
                "component_id": row["component_id"],
                "manipulation_method": row["manipulation_method"],
                "is_unfamiliar_method": row["is_unfamiliar_method"],
                "binary_label": int(row["binary_label"]),
                "label_name": row["label_name"],
                "status": res["status"],
                "verdict": res["verdict"],
                "reason": res["reason"],
                "frames_analyzed": res["frame_statistics"]["frames_analyzed"],
                "faces_detected": res["frame_statistics"]["faces_detected"],
                "usable_face_predictions": res["frame_statistics"]["usable_face_predictions"],
                "face_coverage": res["frame_statistics"]["face_coverage"],
                "mean_face_fake_score_rounded": res["scores"]["mean_face_fake_score"],
                "mean_face_fake_score_unrounded": unrounded_face_mean,
                "mean_full_image_fake_score_diag": unrounded_full_mean,
                "warning_codes": res["warning_codes"],
                "latency_ms": round(latency_ms, 3),
            }
            vc.write(json.dumps(rec) + "\n")
            vc.flush()
            fc.write(json.dumps({
                "model": model_tag,
                "video_id": vid,
                "frames": [
                    {
                        "frame_index": f["frame_index"],
                        "timestamp_seconds": f["timestamp_seconds"],
                        "full_fake_prob": f["fake_probability"],
                        "face_detection_status": f["face_detection_status"],
                        "face_analysis_status": f["face_analysis_status"],
                        "usable_face_prediction": f["usable_face_prediction"],
                        "face_fake_prob": f["face_fake_probability"],
                    }
                    for f in res["frames"]
                ],
            }) + "\n")
            fc.flush()
            completed[vid] = rec
            if idx % 100 == 0 or idx == len(ordered):
                print(f"  [{model_tag}] {idx}/{len(ordered)} videos completed")

    return [completed[r["video_id"]] for r in ordered]


def _evaluate_image_cohort(
    model_tag: str,
    detector: DeepfakeDetector,
    img_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    ordered = sorted(img_rows, key=lambda r: r["record_id"])
    results: list[dict[str, Any]] = []
    for row in ordered:
        rgb = _read_rgb_image(ROOT / row["local_relative_path"])
        res = detector.predict_image_views(rgb)
        full = res["full_image"]
        face = res["face_analysis"]
        results.append({
            "model": model_tag,
            "record_id": row["record_id"],
            "source": row["source"],
            "generator": row["generator"],
            "binary_label": int(row["binary_label"]),
            "label_name": row["label_name"],
            "full_prediction": full["prediction"],
            "full_fake_probability": float(full["fake_probability"]),
            "face_detected": face["face_detected"],
            "face_status": face["status"],
            "face_prediction": face["prediction"] or "",
            "face_fake_probability": "" if face["fake_probability"] is None else float(face["fake_probability"]),
            "agreement": res["agreement"],
        })
    return results


def _generate_plots(
    e9_records: list[dict[str, Any]],
    e12a_records: list[dict[str, Any]],
    e9_metrics: dict[str, Any],
    e12a_metrics: dict[str, Any],
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC curves
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for label, recs, color in (("Experiment 9", e9_records, "tab:gray"), ("Experiment 12A", e12a_records, "teal")):
        y_fake = [1 - int(r["binary_label"]) for r in recs if r["mean_face_fake_score_unrounded"] is not None]
        scores = [float(r["mean_face_fake_score_unrounded"]) for r in recs if r["mean_face_fake_score_unrounded"] is not None]
        fpr, tpr, _ = roc_curve(y_fake, scores)
        auc = roc_auc_score(y_fake, scores)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="lightgray")
    ax.set_xlabel("False Positive Rate (Real Flagged Fake)")
    ax.set_ylabel("True Positive Rate (Fake Recall)")
    ax.set_title("Sealed FF-C23 Evaluation (552 Videos) — ROC Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "roc_curves_sealed.png", dpi=150)
    plt.close(fig)

    # 2. Score distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, title, recs in ((axes[0], "Experiment 9", e9_records), (axes[1], "Experiment 12A", e12a_records)):
        real_s = [float(r["mean_face_fake_score_unrounded"]) for r in recs if r["label_name"] == "real" and r["mean_face_fake_score_unrounded"] is not None]
        fake_s = [float(r["mean_face_fake_score_unrounded"]) for r in recs if r["label_name"] == "fake" and r["mean_face_fake_score_unrounded"] is not None]
        bins = np.linspace(0, 1, 21)
        ax.hist(real_s, bins=bins, alpha=0.6, label="Real (n=92)", color="tab:green")
        ax.hist(fake_s, bins=bins, alpha=0.5, label="Fake (n=460)", color="tab:red")
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Threshold 0.50")
        ax.set_title(f"{title} — Mean Face Fake Score")
        ax.set_xlabel("Mean Face Fake Score")
        ax.legend()
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Video Count")
    plt.tight_layout()
    fig.savefig(plots_dir / "score_distributions_sealed.png", dpi=150)
    plt.close(fig)

    # 3. Per-method recall bar comparison
    methods = ["original", "Deepfakes", "FaceShifter", "FaceSwap", "Face2Face", "NeuralTextures"]
    x = np.arange(len(methods))
    w = 0.36
    e9_vals = [e9_metrics["per_method_recall"][m]["recall_coverage_aware"] * 100 for m in methods]
    e12_vals = [e12a_metrics["per_method_recall"][m]["recall_coverage_aware"] * 100 for m in methods]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, e9_vals, width=w, label="Experiment 9", color="tab:gray")
    ax.bar(x + w / 2, e12_vals, width=w, label="Experiment 12A", color="teal")
    ax.axhline(70.0, color="tab:green", linestyle=":", label="Real Gate (70%)")
    ax.axhline(55.0, color="tab:orange", linestyle="--", label="F2F/NT Gate (55%)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Coverage-Aware Recall (%)")
    ax.set_title("Sealed FF-C23 Evaluation — Per-Method Recall (92 Videos Each)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(plots_dir / "per_method_recall_sealed.png", dpi=150)
    plt.close(fig)


def main() -> int:
    t_total = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Preflight & Candidate Lock BEFORE opening any sealed evaluation video
    preflight = verify_phase7e_preflight(ROOT)
    lock_record = {
        "phase": "Phase 7E",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "EfficientNet-B0",
        "candidate_experiment": "12A",
        "candidate_epoch": 10,
        "candidate_checkpoint": E12A_CKPT_PATH.relative_to(ROOT).as_posix(),
        "candidate_sha256": preflight["e12a_sha256"],
        "baseline_experiment": "9",
        "baseline_checkpoint": EXPERIMENT9_MODEL_PATH.relative_to(ROOT).as_posix(),
        "baseline_sha256": preflight["e9_sha256"],
        "protocol_v2_sha256": preflight["protocol_v2_sha256"],
        "manifest_hashes": preflight["manifest_hashes"],
        "selection_rationale": (
            "Experiment 12A Epoch 10 satisfied all 7 frozen development acceptance gates on exp12_val "
            "(+6.52 pp coverage-aware BAcc, +4.35 pp real recall, +8.70 pp fake recall, +0.0929 ROC-AUC) "
            "and is locked as the sole final candidate for Phase 7E."
        ),
        "historical_lineage_check": {
            "e7_e9_ff_categories": preflight["historical_e7_e9_ff_categories"],
            "e9_lineage_contains_f2f_or_nt": preflight["e9_lineage_contains_f2f_or_nt"],
        },
        "inference_configuration": {
            "face_detector": "yunet",
            "max_frames": 16,
            "max_duration_seconds": 60.0,
            "aggregation": "mean_face_fake_score",
            "decision_threshold": 0.50,
            "min_face_coverage": 0.25,
            "probability_type": "uncalibrated_softmax",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": preflight["cuda_available"],
            "gpu_name": preflight["gpu_name"],
        },
    }
    _write_json(OUT_DIR / "candidate_lock.json", lock_record)
    print("Candidate lock written BEFORE opening sealed evaluation cohort.")

    sealed_rows = _read_csv(SEALED_MANIFEST_PATH)
    img_rows = _read_csv(IMG_REG_MANIFEST_PATH)

    # 2. Evaluate Experiment 9 baseline
    print("Loading Experiment 9 detector...")
    t_e9 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    det_e9 = DeepfakeDetector(EXPERIMENT9_MODEL_PATH)
    print("Evaluating Experiment 9 on 552 sealed FF-C23 videos (raw video end-to-end)...")
    e9_vid_recs = _evaluate_video_cohort(
        "experiment9",
        det_e9,
        sealed_rows,
        cache_jsonl=CACHE_DIR / "e9_sealed_videos.jsonl",
        frame_jsonl=CACHE_DIR / "e9_sealed_frames.jsonl",
    )
    print("Evaluating Experiment 9 on 600-image forgetting-check cohort...")
    e9_img_recs = _evaluate_image_cohort("experiment9", det_e9, img_rows)
    e9_runtime_sec = round(time.perf_counter() - t_e9, 2)
    e9_peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    e9_peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    del det_e9
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Evaluate Experiment 12A candidate
    print("Loading Experiment 12A detector...")
    t_e12 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    det_e12 = DeepfakeDetector(E12A_CKPT_PATH)
    det_e12.model_name = "experiment12a"
    print("Evaluating Experiment 12A on 552 sealed FF-C23 videos (raw video end-to-end)...")
    e12a_vid_recs = _evaluate_video_cohort(
        "experiment12a",
        det_e12,
        sealed_rows,
        cache_jsonl=CACHE_DIR / "e12a_sealed_videos.jsonl",
        frame_jsonl=CACHE_DIR / "e12a_sealed_frames.jsonl",
    )
    print("Evaluating Experiment 12A on 600-image forgetting-check cohort...")
    e12a_img_recs = _evaluate_image_cohort("experiment12a", det_e12, img_rows)
    e12a_runtime_sec = round(time.perf_counter() - t_e12, 2)
    e12a_peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    e12a_peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    del det_e12

    # 4. Compute metrics, paired bootstrap, gates, and plots
    e9_subgroups = compute_subgroup_metrics(e9_vid_recs)
    e12a_subgroups = compute_subgroup_metrics(e12a_vid_recs)
    bootstrap = paired_component_bootstrap(e9_vid_recs, e12a_vid_recs)
    e9_image = compute_image_cohort_metrics(e9_img_recs)
    e12a_image = compute_image_cohort_metrics(e12a_img_recs)

    gates = evaluate_final_acceptance_gates(
        e9_subgroups=e9_subgroups,
        e12a_subgroups=e12a_subgroups,
        e9_image=e9_image,
        e12a_image=e12a_image,
        leakage_violations=preflight["leakage_violations"],
    )

    _write_csv(OUT_DIR / "e9_sealed_video_predictions.csv", list(e9_vid_recs[0].keys()), e9_vid_recs)
    _write_csv(OUT_DIR / "e12a_sealed_video_predictions.csv", list(e12a_vid_recs[0].keys()), e12a_vid_recs)
    _write_csv(OUT_DIR / "e9_image_forgetting_predictions.csv", list(e9_img_recs[0].keys()), e9_img_recs)
    _write_csv(OUT_DIR / "e12a_image_forgetting_predictions.csv", list(e12a_img_recs[0].keys()), e12a_img_recs)

    _write_json(OUT_DIR / "final_video_metrics.json", {"e9": e9_subgroups, "e12a": e12a_subgroups})
    _write_json(OUT_DIR / "paired_bootstrap_results.json", bootstrap)
    _write_json(OUT_DIR / "image_forgetting_check_results.json", {"e9": e9_image, "e12a": e12a_image})
    _write_json(OUT_DIR / "acceptance_gate_report.json", gates)
    _write_json(
        OUT_DIR / "confusion_matrices.json",
        {
            "e9_full_552_2x2": e9_subgroups["full_552_primary"]["confusion_matrix_2x2_decided"],
            "e9_full_552_2x3": e9_subgroups["full_552_primary"]["confusion_matrix_2x3_end_to_end"],
            "e12a_full_552_2x2": e12a_subgroups["full_552_primary"]["confusion_matrix_2x2_decided"],
            "e12a_full_552_2x3": e12a_subgroups["full_552_primary"]["confusion_matrix_2x3_end_to_end"],
            "e9_image_full_2x2": e9_image["full_image"]["confusion_matrix_2x2"],
            "e12a_image_full_2x2": e12a_image["full_image"]["confusion_matrix_2x2"],
        },
    )

    _generate_plots(
        e9_vid_recs,
        e12a_vid_recs,
        e9_subgroups["full_552_primary"],
        e12a_subgroups["full_552_primary"],
        OUT_DIR / "plots",
    )

    # Re-verify protected artifacts remain unchanged
    verify_immutable_artifacts(repo_root=ROOT, artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS)

    summary = {
        "phase": "Phase 7E",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.perf_counter() - t_total, 2),
        "runtime_and_memory": {
            "e9_seconds": e9_runtime_sec,
            "e9_peak_allocated_mb": e9_peak_alloc_mb,
            "e9_peak_reserved_mb": e9_peak_res_mb,
            "e12a_seconds": e12a_runtime_sec,
            "e12a_peak_allocated_mb": e12a_peak_alloc_mb,
            "e12a_peak_reserved_mb": e12a_peak_res_mb,
        },
        "scenario": gates["scenario"],
        "recommendation": gates["recommendation"],
        "video_all_passed": gates["video_all_passed"],
        "failed_video_gates": gates["failed_video_gates"],
        "image_gate_passed": gates["image_gate_passed"],
    }
    _write_json(OUT_DIR / "phase7e_summary.json", summary)

    print("=" * 60)
    print(f"Scenario: {gates['scenario']} | Video gates passed: {gates['video_all_passed']} | Image gate passed: {gates['image_gate_passed']}")
    print(f"Failed video gates: {gates['failed_video_gates']}")
    print(f"Total runtime: {summary['total_runtime_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
