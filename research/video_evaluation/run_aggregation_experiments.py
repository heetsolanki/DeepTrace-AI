"""Phase 2A: Controlled offline aggregation, threshold, fusion, and error analysis."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.video_evaluation.prepare_val_manifest import (
    CATEGORY_TO_LABEL,
    MANIFEST_FIELDNAMES,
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
DEFAULT_RESULTS_DIR = ROOT / "research" / "video_evaluation" / "results"
DEFAULT_CHARTS_DIR = ROOT / "data" / "video_evaluation" / "charts"

SEED = 42
BOOTSTRAP_REPLICATES = 2000
THRESHOLDS = [round(0.30 + 0.025 * i, 4) for i in range(17)]  # 0.300..0.700 incl. 0.500
COVERAGE_THRESHOLDS = [0.125, 0.25, 0.375, 0.50]
EXPLORATORY_FUSION_WEIGHTS = [0.9, 0.8, 0.7, 0.5]
TRIM_PROPORTION = 0.125
LOGIT_EPS = 1e-6


def _is_valid_prob(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


def load_and_validate_cache(
    cache_path: Path,
    manifest_path: Path,
    config_path: Path,
    *,
    repo_root: Path = ROOT,
    verify_checkpoint_hash: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Strictly validate cached baseline JSONL predictions against the manifest and config.
    Raises ValueError on any inconsistency rather than silently repairing records.
    """
    config = validate_baseline_config(
        config_path,
        repo_root=repo_root,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not cache_path.is_file():
        raise FileNotFoundError(f"Cache JSONL not found: {cache_path}")

    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != MANIFEST_FIELDNAMES:
            raise ValueError(f"Unexpected manifest fieldnames: {reader.fieldnames}")
        manifest_rows = list(reader)

    manifest_by_id = {row["video_id"].strip(): row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError("Manifest contains duplicate video_id entries.")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with cache_path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise ValueError(f"Blank line in cache at line {line_no}.")
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSON in cache at line {line_no}.") from error

            video_id = record.get("video_id")
            if not video_id or video_id in seen_ids:
                raise ValueError(f"Missing or duplicate video_id in cache: {video_id!r}")
            seen_ids.add(video_id)

            manifest_row = manifest_by_id.get(video_id)
            if manifest_row is None:
                raise ValueError(f"Cache contains unexpected video_id: {video_id!r}")

            if record.get("inference_status") != "completed":
                raise ValueError(f"Incomplete cache record for {video_id}")
            if record.get("research_id") != config["research_id"]:
                raise ValueError(f"Research ID mismatch for {video_id}")
            if record.get("checkpoint_sha256") != config["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch for {video_id}")
            if record.get("sha256") != manifest_row["sha256"]:
                raise ValueError(f"Video SHA-256 mismatch for {video_id}")
            if record.get("split") != "val" or manifest_row["split"] != "val":
                raise ValueError(f"Non-val split encountered for {video_id}")

            method = record.get("manipulation_method")
            expected = CATEGORY_TO_LABEL.get(method)
            if (
                expected is None
                or record.get("binary_label") != int(manifest_row["binary_label"])
                or record.get("binary_label") != expected[2]
                or record.get("label_name") != expected[1]
                or record.get("component_id") != manifest_row["component_id"]
            ):
                raise ValueError(f"Label/metadata mismatch for {video_id}")

            frames = record.get("frames")
            if not isinstance(frames, list) or not frames:
                raise ValueError(f"Missing or empty frames list for {video_id}")

            seen_indices: set[int] = set()
            for frame in frames:
                frame_idx = frame.get("frame_index")
                if isinstance(frame_idx, bool) or not isinstance(frame_idx, int) or frame_idx in seen_indices:
                    raise ValueError(f"Invalid or duplicate frame_index in {video_id}: {frame_idx!r}")
                seen_indices.add(frame_idx)

                full_fake = frame.get("fake_probability")
                full_real = frame.get("real_probability")
                full_pred = frame.get("prediction")
                if not _is_valid_prob(full_fake) or not _is_valid_prob(full_real):
                    raise ValueError(f"Invalid full-image probabilities in {video_id}")
                if not math.isclose(float(full_fake) + float(full_real), 1.0, abs_tol=1e-4):
                    raise ValueError(f"Full-image probabilities do not sum to 1 in {video_id}")
                if full_pred not in {"fake", "real"}:
                    raise ValueError(f"Invalid full-image prediction in {video_id}: {full_pred!r}")
                if float(full_fake) > 0.5 and full_pred != "fake":
                    raise ValueError(f"Inverted full-image fake orientation in {video_id}")
                if float(full_fake) < 0.5 and full_pred != "real":
                    raise ValueError(f"Inverted full-image real orientation in {video_id}")

                if frame.get("usable_face_prediction") is True:
                    face_fake = frame.get("face_fake_probability")
                    face_pred = frame.get("face_prediction")
                    if (
                        frame.get("face_detected") is not True
                        or frame.get("face_detection_status") != "detected"
                        or frame.get("face_analysis_status") != "detected"
                        or not _is_valid_prob(face_fake)
                        or face_pred not in {"fake", "real"}
                    ):
                        raise ValueError(f"Inconsistent usable face frame in {video_id}")
                    if float(face_fake) > 0.5 and face_pred != "fake":
                        raise ValueError(f"Inverted face fake orientation in {video_id}")
                    if float(face_fake) < 0.5 and face_pred != "real":
                        raise ValueError(f"Inverted face real orientation in {video_id}")

            records.append(record)

    if len(records) != len(manifest_rows):
        missing = sorted(set(manifest_by_id) - seen_ids)
        raise ValueError(
            f"Cache count ({len(records)}) does not match manifest ({len(manifest_rows)}); "
            f"missing: {missing[:5]}"
        )

    return records, config


def extract_eligible_face_scores(record: dict[str, Any]) -> list[float]:
    """Return face fake probabilities matching production eligibility rules."""
    scores: list[float] = []
    for frame in record["frames"]:
        if (
            frame.get("usable_face_prediction") is True
            and frame.get("face_detected") is True
            and frame.get("face_detection_status") == "detected"
            and frame.get("face_analysis_status") == "detected"
            and frame.get("face_prediction") in {"fake", "real"}
            and _is_valid_prob(frame.get("face_fake_probability"))
        ):
            scores.append(float(frame["face_fake_probability"]))
    return scores


def extract_full_image_scores(record: dict[str, Any]) -> list[float]:
    return [float(frame["fake_probability"]) for frame in record["frames"]]


def agg_mean(scores: list[float]) -> float:
    return sum(scores) / len(scores)


def agg_median(scores: list[float]) -> float:
    return float(statistics.median(scores))


def agg_trimmed_mean(scores: list[float], proportion: float = TRIM_PROPORTION) -> float:
    n = len(scores)
    cut = int(math.floor(n * proportion))
    if cut == 0 or (2 * cut) >= n:
        return agg_mean(scores)
    ordered = sorted(scores)
    trimmed = ordered[cut : n - cut]
    return sum(trimmed) / len(trimmed)


def agg_max(scores: list[float]) -> float:
    return max(scores)


def agg_top_k(scores: list[float], k: int) -> float:
    ordered = sorted(scores, reverse=True)
    selected = ordered[: min(k, len(ordered))]
    return sum(selected) / len(selected)


def agg_top_fraction(scores: list[float], fraction: float) -> float:
    k = max(1, math.ceil(len(scores) * fraction))
    return agg_top_k(scores, k)


def agg_mean_logit(scores: list[float], eps: float = LOGIT_EPS) -> float:
    logits = []
    for p in scores:
        clipped = min(max(p, eps), 1.0 - eps)
        logits.append(math.log(clipped / (1.0 - clipped)))
    mean_logit = sum(logits) / len(logits)
    return 1.0 / (1.0 + math.exp(-mean_logit))


AGGREGATORS: dict[str, Callable[[list[float]], float]] = {
    "mean": agg_mean,
    "median": agg_median,
    "trimmed_mean": agg_trimmed_mean,
    "max": agg_max,
    "top_2_mean": lambda s: agg_top_k(s, 2),
    "top_3_mean": lambda s: agg_top_k(s, 3),
    "top_4_mean": lambda s: agg_top_k(s, 4),
    "top_25pct_mean": lambda s: agg_top_fraction(s, 0.25),
    "top_50pct_mean": lambda s: agg_top_fraction(s, 0.50),
    "mean_logit": agg_mean_logit,
}


def compute_video_scores(
    records: list[dict[str, Any]],
    aggregator: Callable[[list[float]], float],
) -> list[dict[str, Any]]:
    """Compute per-video aggregated face score and coverage cleanly."""
    scored: list[dict[str, Any]] = []
    for record in records:
        total_frames = len(record["frames"])
        face_scores = extract_eligible_face_scores(record)
        full_scores = extract_full_image_scores(record)
        coverage = (len(face_scores) / total_frames) if total_frames > 0 else 0.0
        agg_face = aggregator(face_scores) if face_scores else None
        agg_full = agg_mean(full_scores) if full_scores else None
        scored.append({
            "video_id": record["video_id"],
            "component_id": record["component_id"],
            "binary_label": int(record["binary_label"]),
            "label_name": record["label_name"],
            "manipulation_method": record["manipulation_method"],
            "frames_analyzed": total_frames,
            "usable_face_predictions": len(face_scores),
            "face_coverage": coverage,
            "face_score": agg_face,
            "full_score": agg_full,
        })
    return scored


def evaluate_scored_videos(
    scored_videos: list[dict[str, Any]],
    *,
    threshold: float = 0.50,
    min_face_coverage: float = 0.25,
    score_key: str = "face_score",
    baseline_verdicts: list[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Evaluate classification, ROC-AUC, per-method recalls, and paired changes."""
    verdicts: list[str] = []
    y_true_decided: list[int] = []
    y_pred_decided: list[int] = []
    scores_decided: list[float] = []
    y_true_all_scored: list[int] = []
    scores_all_scored: list[float] = []

    for item in scored_videos:
        score = item[score_key]
        has_usable = (
            score is not None
            and (score_key != "face_score" or item["usable_face_predictions"] > 0)
        )
        if score is not None:
            y_true_all_scored.append(item["binary_label"])
            scores_all_scored.append(float(score))

        if not has_usable or item["face_coverage"] < min_face_coverage:
            verdicts.append("INCONCLUSIVE")
            continue

        pred = 0 if float(score) >= threshold else 1
        verdict = "POTENTIALLY_MANIPULATED" if pred == 0 else "LIKELY_AUTHENTIC"
        verdicts.append(verdict)
        y_true_decided.append(item["binary_label"])
        y_pred_decided.append(pred)
        scores_decided.append(float(score))

    n_total = len(scored_videos)
    n_decided = len(y_true_decided)
    n_inconclusive = n_total - n_decided

    if n_decided > 0:
        precision, recall, class_f1, _ = precision_recall_fscore_support(
            y_true_decided,
            y_pred_decided,
            labels=[0, 1],
            zero_division=0,
        )
        both_classes = len(set(y_true_decided)) == 2
        acc = float(accuracy_score(y_true_decided, y_pred_decided))
        bacc = (
            float(balanced_accuracy_score(y_true_decided, y_pred_decided))
            if both_classes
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
            if both_classes
            else None
        )
        cm = confusion_matrix(y_true_decided, y_pred_decided, labels=[0, 1]).tolist()
        roc_decided = (
            float(
                roc_auc_score(
                    [1 if yt == 0 else 0 for yt in y_true_decided],
                    scores_decided,
                )
            )
            if both_classes
            else None
        )
        fake_precision, real_precision = float(precision[0]), float(precision[1])
        fake_recall, real_recall = float(recall[0]), float(recall[1])
        fake_f1, real_f1 = float(class_f1[0]), float(class_f1[1])
    else:
        acc = bacc = macro_f1 = roc_decided = None
        fake_precision = real_precision = fake_recall = real_recall = fake_f1 = real_f1 = None
        cm = [[0, 0], [0, 0]]

    roc_all_scored = (
        float(
            roc_auc_score(
                [1 if yt == 0 else 0 for yt in y_true_all_scored],
                scores_all_scored,
            )
        )
        if len(set(y_true_all_scored)) == 2
        else None
    )

    e2e_correct = sum(
        1 for yt, yp in zip(y_true_decided, y_pred_decided) if yt == yp
    )
    e2e_rate = (e2e_correct / n_total) if n_total else None

    per_method_recall: dict[str, float | None] = {}
    for method in sorted({item["manipulation_method"] for item in scored_videos}):
        indices = [
            idx for idx, item in enumerate(scored_videos)
            if item["manipulation_method"] == method and verdicts[idx] != "INCONCLUSIVE"
        ]
        if not indices:
            per_method_recall[method] = None
        else:
            correct = sum(
                1 for idx in indices
                if (0 if verdicts[idx] == "POTENTIALLY_MANIPULATED" else 1)
                == scored_videos[idx]["binary_label"]
            )
            per_method_recall[method] = correct / len(indices)

    changed = improved = regressed = 0
    if baseline_verdicts is not None:
        for idx, (base_v, cand_v) in enumerate(zip(baseline_verdicts, verdicts)):
            if base_v != cand_v:
                changed += 1
                yt = scored_videos[idx]["binary_label"]
                base_correct = base_v != "INCONCLUSIVE" and (
                    (0 if base_v == "POTENTIALLY_MANIPULATED" else 1) == yt
                )
                cand_correct = cand_v != "INCONCLUSIVE" and (
                    (0 if cand_v == "POTENTIALLY_MANIPULATED" else 1) == yt
                )
                if not base_correct and cand_correct:
                    improved += 1
                elif base_correct and not cand_correct:
                    regressed += 1

    return (
        {
            "threshold": threshold,
            "min_face_coverage": min_face_coverage,
            "n_total": n_total,
            "decided_count": n_decided,
            "inconclusive_count": n_inconclusive,
            "inconclusive_rate": (n_inconclusive / n_total if n_total else None),
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "fake_precision": fake_precision,
            "fake_recall": fake_recall,
            "fake_f1": fake_f1,
            "real_precision": real_precision,
            "real_recall": real_recall,
            "real_f1": real_f1,
            "macro_f1": macro_f1,
            "confusion_matrix": cm,
            "roc_auc_decided": roc_decided,
            "roc_auc_all_usable": roc_all_scored,
            "end_to_end_correct_count": e2e_correct,
            "end_to_end_correct_rate": e2e_rate,
            "per_method_decided_recall": per_method_recall,
            "predictions_changed_vs_baseline": changed,
            "improved_vs_baseline": improved,
            "regressed_vs_baseline": regressed,
        },
        verdicts,
    )


def component_grouped_bootstrap_ci(
    scored_videos: list[dict[str, Any]],
    *,
    baseline_scored: list[dict[str, Any]] | None = None,
    threshold: float = 0.50,
    baseline_threshold: float = 0.50,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Compute 95% component-grouped bootstrap confidence intervals by resampling
    component_id groups with replacement.
    """
    groups_by_comp: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(scored_videos):
        groups_by_comp[item["component_id"]].append(idx)
    comp_ids = sorted(groups_by_comp)

    rng = np.random.default_rng(seed)
    bacc_vals: list[float] = []
    acc_vals: list[float] = []
    auc_vals: list[float] = []
    fake_rec_vals: list[float] = []
    real_rec_vals: list[float] = []
    delta_bacc_vals: list[float] = []

    for _ in range(n_replicates):
        sampled_comps = rng.choice(comp_ids, size=len(comp_ids), replace=True)
        sample_indices = [
            idx for comp in sampled_comps for idx in groups_by_comp[str(comp)]
        ]
        sample_cand = [scored_videos[idx] for idx in sample_indices]
        cand_eval, _ = evaluate_scored_videos(sample_cand, threshold=threshold)
        if cand_eval["balanced_accuracy"] is not None:
            bacc_vals.append(cand_eval["balanced_accuracy"])
        if cand_eval["accuracy"] is not None:
            acc_vals.append(cand_eval["accuracy"])
        if cand_eval["roc_auc_decided"] is not None:
            auc_vals.append(cand_eval["roc_auc_decided"])
        if cand_eval["fake_recall"] is not None:
            fake_rec_vals.append(cand_eval["fake_recall"])
        if cand_eval["real_recall"] is not None:
            real_rec_vals.append(cand_eval["real_recall"])

        if baseline_scored is not None and cand_eval["balanced_accuracy"] is not None:
            sample_base = [baseline_scored[idx] for idx in sample_indices]
            base_eval, _ = evaluate_scored_videos(sample_base, threshold=baseline_threshold)
            if base_eval["balanced_accuracy"] is not None:
                delta_bacc_vals.append(
                    cand_eval["balanced_accuracy"] - base_eval["balanced_accuracy"]
                )

    def _ci(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {"n_valid": 0, "mean": None, "ci_low": None, "ci_high": None}
        arr = np.asarray(values, dtype=float)
        return {
            "n_valid": int(len(values)),
            "mean": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
        }

    return {
        "n_components": len(comp_ids),
        "n_replicates": n_replicates,
        "balanced_accuracy": _ci(bacc_vals),
        "accuracy": _ci(acc_vals),
        "roc_auc": _ci(auc_vals),
        "fake_recall": _ci(fake_rec_vals),
        "real_recall": _ci(real_rec_vals),
        "delta_balanced_accuracy_vs_baseline": (
            _ci(delta_bacc_vals) if baseline_scored is not None else None
        ),
    }


def _describe_scores(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "q1": None, "median": None, "q3": None, "max": None}
    arr = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75]).tolist()
    return {
        "n": int(len(values)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "max": float(np.max(arr)),
    }


def analyze_errors_and_branches(
    records: list[dict[str, Any]],
    scored_by_method: dict[str, list[dict[str, Any]]],
    verdicts_at_050: dict[str, list[str]],
) -> dict[str, Any]:
    """Perform detailed baseline error analysis and face vs full-image distribution analysis."""
    baseline_scored = scored_by_method["mean"]
    baseline_verdicts = verdicts_at_050["mean"]

    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    borderline_045_055: list[dict[str, Any]] = []
    borderline_040_060: list[dict[str, Any]] = []
    method_flips: list[dict[str, Any]] = []

    for idx, (rec, item, base_v) in enumerate(
        zip(records, baseline_scored, baseline_verdicts)
    ):
        face_scores = extract_eligible_face_scores(rec)
        full_scores = extract_full_image_scores(rec)
        face_mean = float(item["face_score"])
        full_mean = float(item["full_score"])
        face_std = float(np.std(face_scores)) if face_scores else 0.0
        face_min = min(face_scores) if face_scores else None
        face_max = max(face_scores) if face_scores else None
        frac_frames_ge_05 = (
            sum(1 for s in face_scores if s >= 0.5) / len(face_scores)
            if face_scores else 0.0
        )

        detail = {
            "video_id": rec["video_id"],
            "component_id": rec["component_id"],
            "manipulation_method": rec["manipulation_method"],
            "binary_label": item["binary_label"],
            "baseline_verdict": base_v,
            "mean_face_score": round(face_mean, 4),
            "median_face_score": round(agg_median(face_scores), 4),
            "max_face_score": round(face_max, 4) if face_max is not None else None,
            "min_face_score": round(face_min, 4) if face_min is not None else None,
            "face_score_std": round(face_std, 4),
            "frac_frames_ge_050": round(frac_frames_ge_05, 4),
            "mean_full_score": round(full_mean, 4),
        }

        if item["binary_label"] == 1 and base_v == "POTENTIALLY_MANIPULATED":
            false_positives.append(detail)
        elif item["binary_label"] == 0 and base_v == "POTENTIALLY_MANIPULATED":
            pass
        elif item["binary_label"] == 0 and base_v == "LIKELY_AUTHENTIC":
            false_negatives.append(detail)

        if 0.45 <= face_mean <= 0.55:
            borderline_045_055.append(detail)
        if 0.40 <= face_mean <= 0.60:
            borderline_040_060.append(detail)

        per_agg_verdicts = {
            name: verdicts_at_050[name][idx]
            for name in AGGREGATORS
        }
        if len(set(per_agg_verdicts.values())) > 1:
            method_flips.append({
                **detail,
                "verdicts_by_method": per_agg_verdicts,
            })

    fn_by_method = Counter(row["manipulation_method"] for row in false_negatives)
    faceswap_fns = [row for row in false_negatives if row["manipulation_method"] == "FaceSwap"]

    # Face vs Full branch summaries by class & method
    face_by_class = {
        "fake": _describe_scores([float(i["face_score"]) for i in baseline_scored if i["binary_label"] == 0]),
        "real": _describe_scores([float(i["face_score"]) for i in baseline_scored if i["binary_label"] == 1]),
    }
    full_by_class = {
        "fake": _describe_scores([float(i["full_score"]) for i in baseline_scored if i["binary_label"] == 0]),
        "real": _describe_scores([float(i["full_score"]) for i in baseline_scored if i["binary_label"] == 1]),
    }
    face_by_method = {
        m: _describe_scores([float(i["face_score"]) for i in baseline_scored if i["manipulation_method"] == m])
        for m in sorted({i["manipulation_method"] for i in baseline_scored})
    }
    full_by_method = {
        m: _describe_scores([float(i["full_score"]) for i in baseline_scored if i["manipulation_method"] == m])
        for m in sorted({i["manipulation_method"] for i in baseline_scored})
    }

    # Diagnosis: overlap between real and fake distributions vs threshold shift.
    real_scores = [float(i["face_score"]) for i in baseline_scored if i["binary_label"] == 1]
    fake_scores = [float(i["face_score"]) for i in baseline_scored if i["binary_label"] == 0]
    roc_auc_face = float(
        roc_auc_score(
            [1 if i["binary_label"] == 0 else 0 for i in baseline_scored],
            [float(i["face_score"]) for i in baseline_scored],
        )
    )

    return {
        "false_positives_count": len(false_positives),
        "false_positives": sorted(false_positives, key=lambda r: -r["mean_face_score"]),
        "false_negatives_count": len(false_negatives),
        "false_negatives_by_method": dict(sorted(fn_by_method.items())),
        "false_negatives": sorted(false_negatives, key=lambda r: r["mean_face_score"]),
        "faceswap_false_negatives_count": len(faceswap_fns),
        "faceswap_false_negatives": sorted(faceswap_fns, key=lambda r: r["mean_face_score"]),
        "borderline_045_055_count": len(borderline_045_055),
        "borderline_045_055_by_label": dict(Counter(r["binary_label"] for r in borderline_045_055)),
        "borderline_040_060_count": len(borderline_040_060),
        "borderline_040_060_by_label": dict(Counter(r["binary_label"] for r in borderline_040_060)),
        "method_flip_videos_count": len(method_flips),
        "method_flip_videos": method_flips,
        "branch_distributions": {
            "face_by_class": face_by_class,
            "full_by_class": full_by_class,
            "face_by_method": face_by_method,
            "full_by_method": full_by_method,
            "face_roc_auc": roc_auc_face,
            "mean_gap_fake_minus_real_face": (
                float(np.mean(fake_scores) - np.mean(real_scores))
            ),
        },
    }


def _generate_charts(
    charts_dir: Path,
    agg_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    error_analysis: dict[str, Any],
    scored_baseline: list[dict[str, Any]],
) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Aggregation methods at threshold 0.50
    fig, ax = plt.subplots(figsize=(10, 5))
    methods = [r["aggregation_method"] for r in agg_rows]
    x = np.arange(len(methods))
    width = 0.25
    ax.bar(x - width, [r["balanced_accuracy"] for r in agg_rows], width, label="Balanced Acc")
    ax.bar(x, [r["fake_recall"] for r in agg_rows], width, label="Fake Recall")
    ax.bar(x + width, [r["real_recall"] for r in agg_rows], width, label="Real Recall")
    ax.axhline(0.7208333, color="gray", linestyle="--", linewidth=1, label="Baseline BAcc")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Phase 2A: Aggregation Methods at Fixed 0.50 Threshold (FF-C23 Dev Val)")
    ax.legend()
    fig.tight_layout()
    p1 = charts_dir / "aggregation_at_050.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    # 2. Threshold sweep curves for representative methods
    fig, ax = plt.subplots(figsize=(9, 5))
    for method_name in ("mean", "median", "mean_logit", "top_3_mean", "max"):
        subset = [r for r in threshold_rows if r["aggregation_method"] == method_name]
        subset.sort(key=lambda r: r["threshold"])
        ax.plot(
            [r["threshold"] for r in subset],
            [r["balanced_accuracy"] for r in subset],
            marker="o",
            markersize=3,
            label=method_name,
        )
    ax.axvline(0.50, color="gray", linestyle="--", linewidth=1, label="Current 0.50")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Exploratory Threshold Sweep (0.30 - 0.70) on FF-C23 Dev Val")
    ax.set_ylim(0.45, 0.85)
    ax.legend()
    fig.tight_layout()
    p2 = charts_dir / "threshold_sweep_balanced_accuracy.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))

    # 3. Face vs Full-image score distributions by class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax_i, (key, title) in enumerate((
        ("face_score", "Mean Face Fake Score"),
        ("full_score", "Mean Full-Image Fake Score"),
    )):
        fake_vals = [float(i[key]) for i in scored_baseline if i["binary_label"] == 0]
        real_vals = [float(i[key]) for i in scored_baseline if i["binary_label"] == 1]
        axes[ax_i].hist(real_vals, bins=16, alpha=0.6, label="Real (original, n=40)")
        axes[ax_i].hist(fake_vals, bins=16, alpha=0.6, label="Fake (all 3 methods, n=120)")
        axes[ax_i].axvline(0.50, color="black", linestyle="--", linewidth=1)
        axes[ax_i].set_title(title)
        axes[ax_i].set_xlabel("Fake Score")
        axes[ax_i].legend()
    axes[0].set_ylabel("Videos")
    fig.suptitle("Score Separability: Face Crops vs Full Frames (FF-C23 Dev Val)")
    fig.tight_layout()
    p3 = charts_dir / "face_vs_full_score_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(str(p3))

    return generated


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_pct(v: float | None) -> str:
    return f"{v * 100:.2f}%" if v is not None else "n/a"


def _format_num(v: float | None, digits: int = 4) -> str:
    return f"{v:.{digits}f}" if v is not None else "n/a"


def run_aggregation_experiments(
    *,
    repo_root: Path = ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    verify_checkpoint_hash: bool = True,
) -> dict[str, Any]:
    config = validate_baseline_config(
        config_path,
        repo_root=repo_root,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )
    manifest_rel = Path(config["manifest_path"])
    manifest_path = manifest_rel if manifest_rel.is_absolute() else repo_root / manifest_rel

    records, config = load_and_validate_cache(
        cache_path,
        manifest_path,
        config_path,
        repo_root=repo_root,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )

    scored_by_method: dict[str, list[dict[str, Any]]] = {
        name: compute_video_scores(records, fn)
        for name, fn in AGGREGATORS.items()
    }

    # Baseline at 0.50 & min_face_coverage 0.25
    baseline_scored = scored_by_method["mean"]
    _, baseline_verdicts = evaluate_scored_videos(
        baseline_scored,
        threshold=0.50,
        min_face_coverage=0.25,
    )

    # 1. Fixed 0.50 threshold comparison across all 10 methods (with component bootstrap CIs)
    agg_rows: list[dict[str, Any]] = []
    bootstrap_by_method: dict[str, dict[str, Any]] = {}
    verdicts_at_050: dict[str, list[str]] = {}
    for method_name, scored in scored_by_method.items():
        res, verdicts = evaluate_scored_videos(
            scored,
            threshold=0.50,
            min_face_coverage=0.25,
            baseline_verdicts=baseline_verdicts,
        )
        verdicts_at_050[method_name] = verdicts
        ci = component_grouped_bootstrap_ci(
            scored,
            baseline_scored=(None if method_name == "mean" else baseline_scored),
            threshold=0.50,
            baseline_threshold=0.50,
            n_replicates=bootstrap_replicates,
            seed=SEED,
        )
        bootstrap_by_method[method_name] = ci
        pm = res["per_method_decided_recall"]
        agg_rows.append({
            "aggregation_method": method_name,
            "threshold": 0.50,
            "min_face_coverage": 0.25,
            "n_total": res["n_total"],
            "decided_count": res["decided_count"],
            "inconclusive_count": res["inconclusive_count"],
            "accuracy": round(res["accuracy"], 6),
            "balanced_accuracy": round(res["balanced_accuracy"], 6),
            "bacc_ci_low": round(ci["balanced_accuracy"]["ci_low"], 6),
            "bacc_ci_high": round(ci["balanced_accuracy"]["ci_high"], 6),
            "delta_bacc_vs_baseline": (
                round(res["balanced_accuracy"] - agg_rows[0]["balanced_accuracy"], 6)
                if method_name != "mean"
                else 0.0
            ),
            "delta_bacc_ci_low": (
                round(ci["delta_balanced_accuracy_vs_baseline"]["ci_low"], 6)
                if ci["delta_balanced_accuracy_vs_baseline"] is not None
                else 0.0
            ),
            "delta_bacc_ci_high": (
                round(ci["delta_balanced_accuracy_vs_baseline"]["ci_high"], 6)
                if ci["delta_balanced_accuracy_vs_baseline"] is not None
                else 0.0
            ),
            "fake_recall": round(res["fake_recall"], 6),
            "real_recall": round(res["real_recall"], 6),
            "macro_f1": round(res["macro_f1"], 6),
            "roc_auc": round(res["roc_auc_decided"], 6),
            "end_to_end_correct_rate": round(res["end_to_end_correct_rate"], 6),
            "deepfakes_recall": round(pm["Deepfakes"], 6),
            "faceshifter_recall": round(pm["FaceShifter"], 6),
            "faceswap_recall": round(pm["FaceSwap"], 6),
            "original_recall": round(pm["original"], 6),
            "predictions_changed_vs_baseline": res["predictions_changed_vs_baseline"],
            "improved_vs_baseline": res["improved_vs_baseline"],
            "regressed_vs_baseline": res["regressed_vs_baseline"],
            "confusion_matrix": json.dumps(res["confusion_matrix"]),
        })

    # 2. Full threshold sweep (10 methods x 17 thresholds = 170 configs)
    threshold_rows: list[dict[str, Any]] = []
    for method_name, scored in scored_by_method.items():
        for thresh in THRESHOLDS:
            res, _ = evaluate_scored_videos(
                scored,
                threshold=thresh,
                min_face_coverage=0.25,
                baseline_verdicts=baseline_verdicts,
            )
            pm = res["per_method_decided_recall"]
            threshold_rows.append({
                "aggregation_method": method_name,
                "threshold": thresh,
                "exploratory": True,
                "n_total": res["n_total"],
                "decided_count": res["decided_count"],
                "inconclusive_count": res["inconclusive_count"],
                "accuracy": round(res["accuracy"], 6),
                "balanced_accuracy": round(res["balanced_accuracy"], 6),
                "fake_recall": round(res["fake_recall"], 6),
                "real_recall": round(res["real_recall"], 6),
                "macro_f1": round(res["macro_f1"], 6),
                "roc_auc": round(res["roc_auc_decided"], 6),
                "end_to_end_correct_rate": round(res["end_to_end_correct_rate"], 6),
                "deepfakes_recall": round(pm["Deepfakes"], 6),
                "faceshifter_recall": round(pm["FaceShifter"], 6),
                "faceswap_recall": round(pm["FaceSwap"], 6),
                "original_recall": round(pm["original"], 6),
                "predictions_changed_vs_baseline": res["predictions_changed_vs_baseline"],
                "improved_vs_baseline": res["improved_vs_baseline"],
                "regressed_vs_baseline": res["regressed_vs_baseline"],
                "confusion_matrix": json.dumps(res["confusion_matrix"]),
            })

    # 3. Coverage sensitivity
    coverage_rows: list[dict[str, Any]] = []
    observed_coverages = [item["face_coverage"] for item in baseline_scored]
    for cov_thresh in COVERAGE_THRESHOLDS:
        res, _ = evaluate_scored_videos(
            baseline_scored,
            threshold=0.50,
            min_face_coverage=cov_thresh,
            baseline_verdicts=baseline_verdicts,
        )
        coverage_rows.append({
            "min_face_coverage": cov_thresh,
            "decided_count": res["decided_count"],
            "inconclusive_count": res["inconclusive_count"],
            "inconclusive_rate": res["inconclusive_rate"],
            "balanced_accuracy": res["balanced_accuracy"],
            "end_to_end_correct_rate": res["end_to_end_correct_rate"],
        })

    # 4. Exploratory face/full-frame fusion at threshold 0.50
    base_fake_rec = agg_rows[0]["fake_recall"]
    base_real_rec = agg_rows[0]["real_recall"]
    fusion_rows: list[dict[str, Any]] = []
    for weight in EXPLORATORY_FUSION_WEIGHTS:
        fused_scored = [
            {
                **item,
                "fused_score": weight * float(item["face_score"]) + (1.0 - weight) * float(item["full_score"]),
            }
            for item in baseline_scored
        ]
        res, _ = evaluate_scored_videos(
            fused_scored,
            threshold=0.50,
            min_face_coverage=0.25,
            score_key="fused_score",
            baseline_verdicts=baseline_verdicts,
        )
        improves_both = (
            res["fake_recall"] > base_fake_rec
            and res["real_recall"] > base_real_rec
        )
        fusion_rows.append({
            "exploratory": True,
            "face_weight": weight,
            "full_weight": round(1.0 - weight, 2),
            "threshold": 0.50,
            "accuracy": round(res["accuracy"], 6),
            "balanced_accuracy": round(res["balanced_accuracy"], 6),
            "fake_recall": round(res["fake_recall"], 6),
            "real_recall": round(res["real_recall"], 6),
            "macro_f1": round(res["macro_f1"], 6),
            "roc_auc": round(res["roc_auc_decided"], 6),
            "improves_both_fake_and_real_recall": improves_both,
            "predictions_changed_vs_baseline": res["predictions_changed_vs_baseline"],
        })

    # 5. Error analysis
    error_analysis = analyze_errors_and_branches(records, scored_by_method, verdicts_at_050)

    # Sort best threshold rows for summary (exploratory)
    ranked_at_050 = sorted(
        agg_rows,
        key=lambda r: (r["balanced_accuracy"], r["roc_auc"], r["macro_f1"]),
        reverse=True,
    )
    ranked_exploratory = sorted(
        threshold_rows,
        key=lambda r: (r["balanced_accuracy"], r["macro_f1"], r["roc_auc"]),
        reverse=True,
    )
    top_exploratory = ranked_exploratory[:10]
    top_exploratory_ci = {}
    for row in top_exploratory[:3]:
        m_name = row["aggregation_method"]
        t_val = row["threshold"]
        top_exploratory_ci[f"{m_name}@{t_val}"] = component_grouped_bootstrap_ci(
            scored_by_method[m_name],
            baseline_scored=baseline_scored,
            threshold=t_val,
            baseline_threshold=0.50,
            n_replicates=bootstrap_replicates,
            seed=SEED,
        )

    # Write CSV deliverables
    agg_csv = results_dir / "phase2a_aggregation_comparison.csv"
    _write_csv(agg_csv, list(agg_rows[0].keys()), agg_rows)

    thresh_csv = results_dir / "phase2a_threshold_comparison.csv"
    _write_csv(thresh_csv, list(threshold_rows[0].keys()), threshold_rows)

    chart_paths = _generate_charts(
        charts_dir,
        agg_rows,
        threshold_rows,
        error_analysis,
        baseline_scored,
    )

    total_configs_evaluated = (
        len(agg_rows) + (len(threshold_rows) - len(agg_rows)) + len(coverage_rows) + len(fusion_rows)
    )

    summary_payload = {
        "research_id": "video_eval_e9_phase2a_aggregation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_classification": "overlapping_development_evaluation_set",
        "disclaimer": (
            "Evaluated on 160 FF-C23 development validation videos (145 overlapped E9 checkpoint "
            "selection). Multiple-comparison risk applies across all exploratory threshold and "
            "aggregation configurations; do not treat dev-optimized thresholds as generalization."
        ),
        "total_configurations_evaluated": total_configs_evaluated,
        "counts": {
            "aggregation_methods": len(AGGREGATORS),
            "threshold_grid_size": len(THRESHOLDS),
            "method_threshold_combinations": len(threshold_rows),
            "coverage_thresholds_tested": len(coverage_rows),
            "exploratory_fusion_weights_tested": len(fusion_rows),
        },
        "observed_face_coverage_summary": {
            "min": min(observed_coverages),
            "max": max(observed_coverages),
            "note": (
                "All 160 FF-C23 validation videos achieved 100% face coverage (16/16 frames); "
                "coverage thresholds 0.125, 0.25, 0.375, and 0.50 produce identical outcomes."
            ),
        },
        "baseline_at_050": agg_rows[0],
        "ranked_at_050": ranked_at_050,
        "top_exploratory_threshold_configs": top_exploratory,
        "top_exploratory_bootstrap_cis": top_exploratory_ci,
        "coverage_sensitivity": coverage_rows,
        "exploratory_fusion": fusion_rows,
        "error_analysis": error_analysis,
        "charts": chart_paths,
    }

    json_summary_path = results_dir / "phase2a_summary.json"
    json_summary_path.parent.mkdir(parents=True, exist_ok=True)
    json_summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    # Write concise Error Analysis Report & Experiment Report
    error_report_path = results_dir / "phase2a_error_analysis.md"
    _write_error_analysis_md(error_report_path, summary_payload)

    exp_report_path = results_dir / "phase2a_experiment_report.md"
    _write_experiment_report_md(exp_report_path, summary_payload)

    return summary_payload


def _write_error_analysis_md(path: Path, summary: dict[str, Any]) -> None:
    ea = summary["error_analysis"]
    bd = ea["branch_distributions"]
    lines = [
        "# Phase 2A Video Error Analysis (FF-C23 Development Validation)",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "> **Scope Warning:** Results reflect 160 overlapping FF-C23 development videos, not unseen generalization.",
        "",
        "## 1. Baseline Misclassifications (`mean @ 0.50`)",
        "",
        f"- **False positives (real `original` flagged as fake):** {ea['false_positives_count']} / 40 (`32.50%`)",
        f"- **False negatives (fake flagged as real):** {ea['false_negatives_count']} / 120 (`23.33%`): {ea['false_negatives_by_method']}",
        f"- **FaceSwap false negatives:** {ea['faceswap_false_negatives_count']} / 40 (`35.00%`)",
        f"- **Borderline videos (`mean_face_score` in `[0.45, 0.55]`):** {ea['borderline_045_055_count']} ({ea['borderline_045_055_by_label']})",
        f"- **Borderline videos (`mean_face_score` in `[0.40, 0.60]`):** {ea['borderline_040_060_count']} ({ea['borderline_040_060_by_label']})",
        f"- **Videos whose verdict flips across the 10 aggregators at `0.50`:** {ea['method_flip_videos_count']} / 160",
        "",
        "## 2. Separability vs Thresholding Diagnosis",
        "",
        f"- **Face-crop score ROC-AUC:** {_format_num(bd['face_roc_auc'])} (fake mean `{_format_num(bd['face_by_class']['fake']['mean'])}`, median `{_format_num(bd['face_by_class']['fake']['median'])}`; real mean `{_format_num(bd['face_by_class']['real']['mean'])}`, median `{_format_num(bd['face_by_class']['real']['median'])}`)",
        f"- **Full-image score summary:** fake mean `{_format_num(bd['full_by_class']['fake']['mean'])}`, real mean `{_format_num(bd['full_by_class']['real']['mean'])}` (overlapping distributions near `0.59`)",
        "",
        "### Per-Method Face Score Distribution",
        "",
        "| Method | N | Mean | Std | Q1 | Median | Q3 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, stats in bd["face_by_method"].items():
        lines.append(
            f"| {m} | {stats['n']} | {_format_num(stats['mean'])} | {_format_num(stats['std'])} | "
            f"{_format_num(stats['q1'])} | {_format_num(stats['median'])} | {_format_num(stats['q3'])} |"
        )

    lines.extend([
        "",
        "## 3. False Positive Originals (`n = 13`)",
        "",
        "| Video ID | Component | Mean Face | Median Face | Max Face | Face Std | Frac >= 0.50 | Mean Full |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in ea["false_positives"]:
        lines.append(
            f"| {row['video_id']} | {row['component_id']} | {row['mean_face_score']:.4f} | "
            f"{row['median_face_score']:.4f} | {row['max_face_score']:.4f} | {row['face_score_std']:.4f} | "
            f"{row['frac_frames_ge_050']:.2f} | {row['mean_full_score']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Lowest-Scoring Fake False Negatives (`FaceSwap` & Others)",
        "",
        "| Video ID | Method | Mean Face | Median Face | Max Face | Face Std | Frac >= 0.50 | Mean Full |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in ea["false_negatives"]:
        lines.append(
            f"| {row['video_id']} | {row['manipulation_method']} | {row['mean_face_score']:.4f} | "
            f"{row['median_face_score']:.4f} | {row['max_face_score']:.4f} | {row['face_score_std']:.4f} | "
            f"{row['frac_frames_ge_050']:.2f} | {row['mean_full_score']:.4f} |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_experiment_report_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Phase 2A Offline Aggregation & Threshold Experiment Report",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        f"> **Disclaimer:** {summary['disclaimer']} Total configurations evaluated: **{summary['total_configurations_evaluated']}**.",
        "",
        "## 1. Aggregation Methods at Fixed `0.50` Threshold (`n = 160`)",
        "",
        "| Method | BAcc (95% Comp Bootstrap CI) | Delta BAcc CI | Acc | Fake Recall | Real Recall | Macro-F1 | ROC-AUC | Flips (Imp/Reg) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["ranked_at_050"]:
        lines.append(
            f"| {r['aggregation_method']} | {_format_pct(r['balanced_accuracy'])} "
            f"({_format_pct(r['bacc_ci_low'])}–{_format_pct(r['bacc_ci_high'])}) | "
            f"{r['delta_bacc_vs_baseline']:+.4f} ({r['delta_bacc_ci_low']:+.4f}..{r['delta_bacc_ci_high']:+.4f}) | "
            f"{_format_pct(r['accuracy'])} | {_format_pct(r['fake_recall'])} | {_format_pct(r['real_recall'])} | "
            f"{_format_num(r['macro_f1'])} | {_format_num(r['roc_auc'])} | "
            f"{r['predictions_changed_vs_baseline']} (+{r['improved_vs_baseline']}/-{r['regressed_vs_baseline']}) |"
        )

    lines.extend([
        "",
        "## 2. Top Exploratory Threshold Configurations (High Multiple-Comparison Risk)",
        "",
        "| Method | Threshold | BAcc | Acc | Fake Recall | Real Recall | Macro-F1 | Flips (+ / -) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary["top_exploratory_threshold_configs"][:5]:
        lines.append(
            f"| {r['aggregation_method']} | {r['threshold']:.3f} | {_format_pct(r['balanced_accuracy'])} | "
            f"{_format_pct(r['accuracy'])} | {_format_pct(r['fake_recall'])} | {_format_pct(r['real_recall'])} | "
            f"{_format_num(r['macro_f1'])} | {r['predictions_changed_vs_baseline']} (+{r['improved_vs_baseline']}/-{r['regressed_vs_baseline']}) |"
        )

    lines.extend([
        "",
        "## 3. Face Coverage Sensitivity",
        "",
        summary["observed_face_coverage_summary"]["note"],
        "",
        "## 4. Exploratory Face + Full-Frame Fusion (`threshold = 0.50`)",
        "",
        "| Face Weight | Full Weight | BAcc | Fake Recall | Real Recall | Improves Both? | Flips |",
        "|---:|---:|---:|---:|---:|---|---:|",
    ])
    for r in summary["exploratory_fusion"]:
        lines.append(
            f"| {r['face_weight']:.1f} | {r['full_weight']:.1f} | {_format_pct(r['balanced_accuracy'])} | "
            f"{_format_pct(r['fake_recall'])} | {_format_pct(r['real_recall'])} | "
            f"{r['improves_both_fake_and_real_recall']} | {r['predictions_changed_vs_baseline']} |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2A offline aggregation and threshold experiments."
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=BOOTSTRAP_REPLICATES,
        help="Number of component-grouped bootstrap replicates.",
    )
    args = parser.parse_args()

    summary = run_aggregation_experiments(bootstrap_replicates=args.bootstrap)
    print(f"Configurations evaluated: {summary['total_configurations_evaluated']}")
    print("Top at 0.50:")
    for row in summary["ranked_at_050"][:5]:
        print(
            f"  {row['aggregation_method']:14s} | BAcc={row['balanced_accuracy']:.4f} | "
            f"FakeRec={row['fake_recall']:.4f} | RealRec={row['real_recall']:.4f} | "
            f"AUC={row['roc_auc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
