"""Phase 7D: Experiment 12A Controlled Fine-Tuning Runner.

Strict governance:
- Trains ONLY on verified exp12_train FF++ face crops (20,441) + approved
  legacy_train multigenerator replay crops (11,885).
- Selects checkpoints and applies early stopping EXCLUSIVELY on exp12_val
  (368 videos / 5,880 unaugmented production-compatible face crops).
- Computes legacy_valid (1,589 crops) metrics strictly AFTER candidate selection
  as an isolated diagnostic.
- NEVER accesses exp12_sealed_eval (552 videos), Face2Face, NeuralTextures,
  historical FF-C23/Celeb-DF test benchmarks, celeb_dev_monitor, or the
  600-image forgetting-check cohort.
- Saves binary model checkpoints under gitignored data/experiment12/checkpoints/.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.inference import CLASS_TO_IDX, EXPERIMENT9_MODEL_PATH
from research.experiment12.exp12_data import (
    Exp12CropRecord,
    Exp12CyclicEpochSampler,
    Exp12FaceCropsDataset,
    build_exp12a_model_and_optimizer,
    freeze_feature_batchnorm_stats,
    load_verified_exp12_inputs,
    require,
)
from research.experiment12.prepare_phase7b_data import (
    PHASE7B_IMMUTABLE_ARTIFACTS,
    verify_immutable_artifacts,
)
from research.video_evaluation.prepare_val_manifest import compute_sha256


DECISION_THRESHOLD = 0.50
MIN_FACE_COVERAGE = 0.25
GATE_MIN_BACC_DELTA_VS_E9 = 0.05
GATE_MIN_VAL_AUTH_RECALL = 0.72
GATE_MAX_AUTH_RECALL_DROP_VS_E9 = 0.0
GATE_MAX_FAKE_RECALL_DROP_VS_E9 = 0.03
GATE_MIN_DECISION_COVERAGE = 0.90

OUT_DIR = ROOT / "research" / "experiment12" / "results" / "exp12a"
CKPT_DIR = ROOT / "data" / "experiment12" / "checkpoints"
CFG_PATH = ROOT / "research" / "experiment12" / "configs" / "exp12a_train_config.json"
PROTO_V2_PATH = ROOT / "research" / "experiment12" / "configs" / "exp12_prospective_eval_v2.json"
REPORT_7C_PATH = ROOT / "research" / "experiment12" / "results" / "phase7c_preprocessing_and_infra_report.json"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _compute_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp) / denom if denom > 0 else 0.0


def compute_video_metrics(
    videos: dict[str, dict[str, str]],
    records: list[Exp12CropRecord],
    fake_scores: list[float],
    *,
    threshold: float = DECISION_THRESHOLD,
    min_face_coverage: float = MIN_FACE_COVERAGE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Aggregate frame-level face fake scores using production rules and report
    both coverage-aware (primary) and decided-only (secondary) metrics.
    """
    require(len(records) == len(fake_scores), "Score count mismatch with crop records.")
    scores_by_video: dict[str, list[float]] = defaultdict(list)
    for rec, score in zip(records, fake_scores, strict=True):
        require(
            math.isfinite(score) and 0.0 <= score <= 1.0,
            f"Invalid fake score {score!r} for {rec.video_id}",
        )
        scores_by_video[rec.video_id].append(float(score))

    # Counts for 2x3 matrix: true_label in {0: fake, 1: real}
    counts_2x3 = {
        "fake": {"POTENTIALLY_MANIPULATED": 0, "LIKELY_AUTHENTIC": 0, "INCONCLUSIVE": 0},
        "real": {"POTENTIALLY_MANIPULATED": 0, "LIKELY_AUTHENTIC": 0, "INCONCLUSIVE": 0},
    }
    method_stats: dict[str, Counter[str]] = defaultdict(Counter)
    decided_labels: list[int] = []
    decided_fake_scores: list[float] = []
    usable_labels: list[int] = []
    usable_fake_scores: list[float] = []
    video_rows: list[dict[str, Any]] = []

    for vid in sorted(videos):
        v = videos[vid]
        true_lbl = int(v["binary_label"])
        lbl_name = v["label_name"]
        method = v["manipulation_method"]
        decoded = int(v["frames_decoded"])
        faces = scores_by_video.get(vid, [])
        coverage = _safe_div(len(faces), decoded)
        mean_fake = (sum(faces) / len(faces)) if faces else None

        if faces:
            usable_labels.append(true_lbl)
            usable_fake_scores.append(mean_fake)

        if not faces or coverage < min_face_coverage:
            verdict = "INCONCLUSIVE"
            reason = "no_usable_face_predictions" if not faces else "insufficient_face_coverage"
            pred_lbl: int | None = None
            correct = False
        else:
            reason = "threshold_decision"
            if mean_fake >= threshold:
                verdict = "POTENTIALLY_MANIPULATED"
                pred_lbl = 0
            else:
                verdict = "LIKELY_AUTHENTIC"
                pred_lbl = 1
            correct = pred_lbl == true_lbl
            decided_labels.append(true_lbl)
            decided_fake_scores.append(mean_fake)

        counts_2x3[lbl_name][verdict] += 1
        ms = method_stats[method]
        ms["total"] += 1
        if verdict == "INCONCLUSIVE":
            ms["inconclusive"] += 1
        else:
            ms["decided"] += 1
            if correct:
                ms["correct"] += 1

        video_rows.append(
            {
                "video_id": vid,
                "component_id": v["component_id"],
                "manipulation_method": method,
                "binary_label": true_lbl,
                "label_name": lbl_name,
                "frames_decoded": decoded,
                "usable_face_frames": len(faces),
                "face_coverage": round(coverage, 6),
                "mean_face_fake_score": "" if mean_fake is None else round(mean_fake, 6),
                "verdict": verdict,
                "verdict_reason": reason,
                "predicted_label": "" if pred_lbl is None else pred_lbl,
                "correct": correct,
            }
        )

    total_videos = len(videos)
    tp_fake = counts_2x3["fake"]["POTENTIALLY_MANIPULATED"]
    fn_fake_as_real = counts_2x3["fake"]["LIKELY_AUTHENTIC"]
    inc_fake = counts_2x3["fake"]["INCONCLUSIVE"]
    total_fake = tp_fake + fn_fake_as_real + inc_fake
    decided_fake = tp_fake + fn_fake_as_real

    fp_real_as_fake = counts_2x3["real"]["POTENTIALLY_MANIPULATED"]
    tn_real = counts_2x3["real"]["LIKELY_AUTHENTIC"]
    inc_real = counts_2x3["real"]["INCONCLUSIVE"]
    total_real = fp_real_as_fake + tn_real + inc_real
    decided_real = fp_real_as_fake + tn_real

    decided_total = decided_fake + decided_real
    inconclusive_total = inc_fake + inc_real

    auth_recall_cov = _safe_div(tn_real, total_real)
    fake_recall_cov = _safe_div(tp_fake, total_fake)
    bacc_cov = 0.5 * (auth_recall_cov + fake_recall_cov)

    auth_recall_dec = _safe_div(tn_real, decided_real)
    fake_recall_dec = _safe_div(tp_fake, decided_fake)
    bacc_dec = 0.5 * (auth_recall_dec + fake_recall_dec)

    # F1 decided and end-to-end (inconclusive counted as FN for true class)
    f1_fake_dec = _compute_f1(tp_fake, fp_real_as_fake, fn_fake_as_real)
    f1_real_dec = _compute_f1(tn_real, fn_fake_as_real, fp_real_as_fake)
    macro_f1_dec = 0.5 * (f1_fake_dec + f1_real_dec)

    f1_fake_e2e = _compute_f1(tp_fake, fp_real_as_fake, fn_fake_as_real + inc_fake)
    f1_real_e2e = _compute_f1(tn_real, fn_fake_as_real, fp_real_as_fake + inc_real)
    macro_f1_e2e = 0.5 * (f1_fake_e2e + f1_real_e2e)

    def _safe_auc(lbls: list[int], scores: list[float]) -> float | None:
        if len(set(lbls)) < 2:
            return None
        y_true_fake = [1 - y for y in lbls]
        return float(roc_auc_score(y_true_fake, scores))

    per_method_recall = {}
    for method in sorted(method_stats):
        ms = method_stats[method]
        per_method_recall[method] = {
            "correct": int(ms["correct"]),
            "decided": int(ms["decided"]),
            "inconclusive": int(ms["inconclusive"]),
            "total": int(ms["total"]),
            "recall_coverage_aware": _safe_div(ms["correct"], ms["total"]),
            "recall_decided": _safe_div(ms["correct"], ms["decided"]),
        }

    metrics = {
        "total_videos": total_videos,
        "completed_videos": len(video_rows),
        "decided_videos": decided_total,
        "inconclusive_videos": inconclusive_total,
        "decision_coverage": _safe_div(decided_total, total_videos),
        "inconclusive_rate": _safe_div(inconclusive_total, total_videos),
        "class_specific_coverage": {
            "real": _safe_div(decided_real, total_real),
            "fake": _safe_div(decided_fake, total_fake),
        },
        "coverage_aware_video_balanced_accuracy": bacc_cov,
        "decided_only_balanced_accuracy": bacc_dec,
        "end_to_end_correct_rate": _safe_div(tp_fake + tn_real, total_videos),
        "decided_accuracy": _safe_div(tp_fake + tn_real, decided_total),
        "authentic_recall_cov": auth_recall_cov,
        "manipulated_recall_cov": fake_recall_cov,
        "authentic_recall_decided": auth_recall_dec,
        "manipulated_recall_decided": fake_recall_dec,
        "false_positive_rate_cov": _safe_div(fp_real_as_fake, total_real),
        "false_positive_rate_decided": _safe_div(fp_real_as_fake, decided_real),
        "macro_f1_decided": macro_f1_dec,
        "macro_f1_end_to_end": macro_f1_e2e,
        "roc_auc_decided": _safe_auc(decided_labels, decided_fake_scores),
        "roc_auc_all_usable": _safe_auc(usable_labels, usable_fake_scores),
        "confusion_matrix_2x2_decided": {
            "labels": ["fake", "real"],
            "rows_true_cols_pred": [
                [tp_fake, fn_fake_as_real],
                [fp_real_as_fake, tn_real],
            ],
        },
        "confusion_matrix_2x3_end_to_end": counts_2x3,
        "per_method_recall": per_method_recall,
    }
    return metrics, video_rows


def evaluate_development_gates(
    candidate: dict[str, Any],
    e9_baseline: dict[str, Any],
    *,
    leakage_violations: int = 0,
) -> dict[str, Any]:
    """Check Experiment 12A frozen development acceptance gates."""
    bacc_delta = (
        candidate["coverage_aware_video_balanced_accuracy"]
        - e9_baseline["coverage_aware_video_balanced_accuracy"]
    )
    auth_delta = candidate["authentic_recall_cov"] - e9_baseline["authentic_recall_cov"]
    fake_delta = candidate["manipulated_recall_cov"] - e9_baseline["manipulated_recall_cov"]

    gates = {
        "zero_leakage_violations": leakage_violations == 0,
        "complete_validation_processing": candidate["completed_videos"] == candidate["total_videos"],
        "decision_coverage_ge_90pct": candidate["decision_coverage"] >= GATE_MIN_DECISION_COVERAGE,
        "bacc_cov_delta_vs_e9_ge_5pp": bacc_delta >= GATE_MIN_BACC_DELTA_VS_E9,
        "authentic_recall_cov_ge_72pct": candidate["authentic_recall_cov"] >= GATE_MIN_VAL_AUTH_RECALL,
        "authentic_recall_no_regression_vs_e9": auth_delta >= -GATE_MAX_AUTH_RECALL_DROP_VS_E9,
        "manipulated_recall_max_drop_3pp_vs_e9": fake_delta >= -GATE_MAX_FAKE_RECALL_DROP_VS_E9,
    }
    failed = [name for name, passed in gates.items() if not passed]
    return {
        "eligible": len(failed) == 0,
        "gates": gates,
        "failed_gates": failed,
        "deltas_vs_e9": {
            "coverage_aware_balanced_accuracy_delta": round(bacc_delta, 6),
            "authentic_recall_cov_delta": round(auth_delta, 6),
            "manipulated_recall_cov_delta": round(fake_delta, 6),
        },
    }


def selection_rank_key(epoch: int, metrics: dict[str, Any]) -> tuple[float, float, int]:
    """Deterministic rank: highest coverage-aware BAcc, highest ROC-AUC, earliest epoch."""
    auc = metrics["roc_auc_decided"]
    return (
        float(metrics["coverage_aware_video_balanced_accuracy"]),
        float(auc) if auc is not None else -1.0,
        -int(epoch),
    )


def update_early_stopping(
    epoch: int,
    bacc_cov: float,
    best_bacc_cov: float,
    best_es_epoch: int,
    epochs_without_improve: int,
    *,
    patience: int = 3,
    min_delta: float = 1e-12,
) -> tuple[float, int, int, bool]:
    """Track early stopping strictly on development coverage-aware balanced accuracy."""
    if bacc_cov > best_bacc_cov + min_delta:
        return bacc_cov, epoch, 0, False
    new_wait = epochs_without_improve + 1
    return best_bacc_cov, best_es_epoch, new_wait, (new_wait >= patience)


@torch.inference_mode()
def predict_fake_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> list[float]:
    model.eval()
    scores: list[float] = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits.float(), dim=1)[:, CLASS_TO_IDX["fake"]].cpu().tolist()
        scores.extend(float(p) for p in probs)
    require(
        all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in scores),
        "Non-finite or out-of-range validation fake probability.",
    )
    return scores


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
) -> dict[str, float]:
    model.train()
    freeze_feature_batchnorm_stats(model)

    loss_sum = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        require(bool(torch.isfinite(loss).item()), f"Non-finite training loss: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_n = int(y.size(0))
        loss_sum += float(loss.item()) * batch_n
        preds = logits.detach().argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += batch_n

    return {
        "train_loss": loss_sum / total,
        "train_frame_accuracy": correct / total,
        "train_samples": total,
    }


def _save_training_curves(
    history: list[dict[str, Any]],
    e9_baseline: dict[str, Any],
    out_path: Path,
) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="Train Loss")
    axes[0].set_title("Training Loss (Label Smoothing 0.05)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        epochs,
        [r["val_bacc_cov"] for r in history],
        marker="o",
        label="E12A Val BAcc (cov)",
    )
    axes[1].axhline(
        e9_baseline["coverage_aware_video_balanced_accuracy"],
        color="gray",
        linestyle="--",
        label="E9 Dev Baseline",
    )
    axes[1].axhline(
        e9_baseline["coverage_aware_video_balanced_accuracy"] + GATE_MIN_BACC_DELTA_VS_E9,
        color="green",
        linestyle=":",
        label="+5 pp Target",
    )
    axes[1].set_title("Dev Video Balanced Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, [r["val_auth_recall_cov"] for r in history], marker="o", label="Real Recall")
    axes[2].plot(epochs, [r["val_fake_recall_cov"] for r in history], marker="s", label="Fake Recall")
    axes[2].plot(epochs, [r["val_roc_auc_decided"] for r in history], marker="^", label="ROC-AUC")
    axes[2].axhline(GATE_MIN_VAL_AUTH_RECALL, color="tab:blue", linestyle=":", alpha=0.7, label="Real Gate 0.72")
    axes[2].set_title("Dev Recalls & ROC-AUC")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_exp12a_training() -> dict[str, Any]:
    t_total_start = time.perf_counter()

    # 1. Strict preflight verification
    immutable_before = verify_immutable_artifacts(
        repo_root=ROOT,
        artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS,
    )
    rep7c = json.loads(REPORT_7C_PATH.read_text(encoding="utf-8"))
    cfg_sha = compute_sha256(CFG_PATH)
    require(
        cfg_sha == rep7c["configs_written"]["exp12a_train_config"]["sha256"],
        "exp12a_train_config.json checksum mismatch!",
    )
    proto_v2_sha = compute_sha256(PROTO_V2_PATH)
    require(
        proto_v2_sha == rep7c["configs_written"]["exp12_prospective_eval_v2"]["sha256"],
        "exp12_prospective_eval_v2.json checksum mismatch!",
    )
    require(
        not (ROOT / "data" / "experiment12" / "crops" / "exp12_sealed_eval").exists(),
        "Sealed evaluation crop directory must not exist!",
    )

    config = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    batch_size = int(config["batch_size"])
    max_epochs = int(config["max_epochs"])
    patience = int(config["early_stopping_patience"])
    use_amp = bool(config["mixed_precision"]) and torch.cuda.is_available()

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load verified train & val inputs ONLY
    records, videos, data_audit = load_verified_exp12_inputs(
        repo_root=ROOT,
        include_legacy_train=True,
        verify_file_hashes=True,
    )
    require(len(records["ff_train"]) == 20441, f"Unexpected ff_train count: {len(records['ff_train'])}")
    require(len(records["ff_val"]) == 5880, f"Unexpected ff_val count: {len(records['ff_val'])}")
    require(len(videos["ff_val"]) == 368, f"Unexpected ff_val videos: {len(videos['ff_val'])}")
    require(len(records["legacy_train"]) == 11885, f"Unexpected legacy_train count: {len(records['legacy_train'])}")

    train_pool = records["ff_train"] + records["legacy_train"]
    train_dataset = Exp12FaceCropsDataset(train_pool, augment=True, seed=seed)
    val_dataset = Exp12FaceCropsDataset(records["ff_val"], augment=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Verify cyclic sampler proportions & configure model/optimizer
    ep_cfg = config["epoch_sampling"]
    sampler = Exp12CyclicEpochSampler(
        train_pool,
        seed=seed,
        ff_per_class=int(ep_cfg["ff_real_draws_per_epoch"]),
        legacy_per_class=int(ep_cfg["legacy_real_draws_per_epoch"]),
    )
    model, optimizer, scheduler, criterion = build_exp12a_model_and_optimizer(
        checkpoint_path=EXPERIMENT9_MODEL_PATH,
        device=device,
        config=config,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Verify parameter counts & BN freezing
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    bn_in_eval = all(
        not m.training for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)
    )
    require(bn_in_eval, "Feature BatchNorm layers must stay in eval() mode.")

    # Save exact config copy + provenance before first optimizer step
    _write_json(
        OUT_DIR / "exp12a_config_used.json",
        {
            "config_sha256": cfg_sha,
            "protocol_v2_sha256": proto_v2_sha,
            "config": config,
            "sampler_type": "Exp12CyclicEpochSampler",
            "sampler_fix_note": (
                "Replaced independent per-epoch reshuffling with persistent shuffled video, "
                "per-video frame, and legacy source queues to guarantee 100% unique manipulated-"
                "video coverage every ~1.48 epochs and avoid cross-epoch frame repetition."
            ),
            "early_stopping_rule": (
                "Stop after 3 consecutive epochs without strict improvement (>1e-12) in "
                "coverage_aware_video_balanced_accuracy on exp12_val."
            ),
            "checkpoint_selection_rule": (
                "Filter epochs meeting all 7 frozen dev gates; rank by highest "
                "coverage_aware_video_balanced_accuracy, then highest roc_auc_decided, "
                "then earliest epoch. Retain best diagnostic checkpoint separately if ineligible."
            ),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "amp_enabled": use_amp,
                "trainable_params": trainable_params,
                "frozen_params": frozen_params,
            },
        },
    )

    # 4. Establish Experiment 9 development baseline on all 368 exp12_val videos
    print("Evaluating Experiment 9 development baseline on exp12_val (368 videos)...")
    t_base = time.perf_counter()
    e9_scores = predict_fake_scores(model, val_loader, device)
    e9_metrics, e9_vid_rows = compute_video_metrics(videos["ff_val"], records["ff_val"], e9_scores)
    e9_eval_sec = round(time.perf_counter() - t_base, 2)
    e9_payload = {
        "model": "experiment9",
        "checkpoint_sha256": compute_sha256(EXPERIMENT9_MODEL_PATH),
        "split": "exp12_val",
        "evaluation_note": "Development baseline only; not an independent final test result.",
        "eval_seconds": e9_eval_sec,
        "metrics": e9_metrics,
    }
    _write_json(OUT_DIR / "e9_dev_baseline.json", e9_payload)
    _write_csv(OUT_DIR / "e9_dev_predictions.csv", list(e9_vid_rows[0].keys()), e9_vid_rows)
    print(
        f"  [E9 Baseline] bacc_cov={e9_metrics['coverage_aware_video_balanced_accuracy']:.4f} "
        f"real={e9_metrics['authentic_recall_cov']:.4f} fake={e9_metrics['manipulated_recall_cov']:.4f} "
        f"auc={e9_metrics['roc_auc_decided']:.4f} cov={e9_metrics['decision_coverage']:.4f} "
        f"({e9_eval_sec:.1f}s)"
    )

    # 5. Execute single Experiment 12A training run
    history_rows: list[dict[str, Any]] = []
    exposure_ledger_path = OUT_DIR / "sample_exposure_ledger.jsonl"
    exposure_summaries: list[dict[str, Any]] = []

    best_eligible_state: dict[str, torch.Tensor] | None = None
    best_eligible_epoch: int | None = None
    best_eligible_rank: tuple[float, float, int] | None = None
    best_eligible_metrics: dict[str, Any] | None = None
    best_eligible_gates: dict[str, Any] | None = None
    best_eligible_vid_rows: list[dict[str, Any]] | None = None

    best_diag_state: dict[str, torch.Tensor] | None = None
    best_diag_epoch: int | None = None
    best_diag_rank: tuple[float, float, int] | None = None
    best_diag_metrics: dict[str, Any] | None = None
    best_diag_gates: dict[str, Any] | None = None
    best_diag_vid_rows: list[dict[str, Any]] | None = None

    best_es_bacc = -1.0
    best_es_epoch = 0
    epochs_without_improve = 0
    stopped_early_epoch: int | None = None

    with exposure_ledger_path.open("w", encoding="utf-8") as ledger_handle:
        for epoch in range(1, max_epochs + 1):
            t_ep = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            epoch_indices, ep_cov = sampler.sample_epoch(epoch - 1)
            require(len(epoch_indices) == 2592, f"Unexpected epoch size: {len(epoch_indices)}")
            require(ep_cov["repeated_samples_in_epoch"] == 0, "Unexpected intra-epoch repeated sample!")
            require(
                ep_cov["unique_ff_real_videos_in_epoch"] == 426,
                f"Expected all 426 FF real videos in epoch {epoch}, got {ep_cov['unique_ff_real_videos_in_epoch']}",
            )
            require(
                ep_cov["domain_label_counts"] == {"ff_video:0": 864, "ff_video:1": 864, "legacy_image:0": 432, "legacy_image:1": 432},
                f"Unexpected domain/label balance: {ep_cov['domain_label_counts']}",
            )

            # Log actual sampled frame/crop IDs for reproducibility
            sampled_ids = [
                f"{train_pool[i].domain}:{train_pool[i].video_id or train_pool[i].source}:{train_pool[i].frame_index if train_pool[i].frame_index is not None else train_pool[i].sha256[:12]}"
                for i in epoch_indices
            ]
            ledger_handle.write(
                json.dumps({"epoch": epoch, "sampled_ids": sampled_ids}) + "\n"
            )
            exposure_summaries.append({**ep_cov, "epoch": epoch})

            train_loader = DataLoader(
                Subset(train_dataset, epoch_indices),
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
            )
            feat_lr = float(optimizer.param_groups[0]["lr"])
            cls_lr = float(optimizer.param_groups[1]["lr"])

            train_stats = train_one_epoch(
                model, train_loader, optimizer, scaler, criterion, device, use_amp=use_amp
            )
            scheduler.step()

            # Verify BN running stats remained frozen during epoch
            require(
                all(not m.training for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)),
                "Feature BatchNorm unexpectedly entered train() mode!",
            )

            val_scores = predict_fake_scores(model, val_loader, device)
            val_metrics, val_vid_rows = compute_video_metrics(
                videos["ff_val"], records["ff_val"], val_scores
            )
            gate_eval = evaluate_development_gates(
                val_metrics,
                e9_metrics,
                leakage_violations=data_audit["component_overlap_train_val"]
                + data_audit["component_overlap_with_sealed_eval"],
            )

            peak_alloc_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            )
            peak_res_mb = (
                torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
            )
            ep_sec = time.perf_counter() - t_ep

            rank = selection_rank_key(epoch, val_metrics)
            if best_diag_rank is None or rank > best_diag_rank:
                best_diag_rank = rank
                best_diag_epoch = epoch
                best_diag_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_diag_metrics = val_metrics
                best_diag_gates = gate_eval
                best_diag_vid_rows = val_vid_rows

            if gate_eval["eligible"] and (best_eligible_rank is None or rank > best_eligible_rank):
                best_eligible_rank = rank
                best_eligible_epoch = epoch
                best_eligible_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eligible_metrics = val_metrics
                best_eligible_gates = gate_eval
                best_eligible_vid_rows = val_vid_rows

            best_es_bacc, best_es_epoch, epochs_without_improve, should_stop = update_early_stopping(
                epoch,
                val_metrics["coverage_aware_video_balanced_accuracy"],
                best_es_bacc,
                best_es_epoch,
                epochs_without_improve,
                patience=patience,
            )

            row = {
                "epoch": epoch,
                "train_loss": round(train_stats["train_loss"], 6),
                "train_frame_accuracy": round(train_stats["train_frame_accuracy"], 6),
                "val_bacc_cov": round(val_metrics["coverage_aware_video_balanced_accuracy"], 6),
                "val_bacc_decided": round(val_metrics["decided_only_balanced_accuracy"], 6),
                "val_auth_recall_cov": round(val_metrics["authentic_recall_cov"], 6),
                "val_fake_recall_cov": round(val_metrics["manipulated_recall_cov"], 6),
                "val_fpr_cov": round(val_metrics["false_positive_rate_cov"], 6),
                "val_macro_f1_decided": round(val_metrics["macro_f1_decided"], 6),
                "val_roc_auc_decided": round(val_metrics["roc_auc_decided"] or 0.0, 6),
                "val_decision_coverage": round(val_metrics["decision_coverage"], 6),
                "eligible": gate_eval["eligible"],
                "failed_gates": ";".join(gate_eval["failed_gates"]),
                "feature_lr": feat_lr,
                "classifier_lr": cls_lr,
                "epoch_seconds": round(ep_sec, 2),
                "peak_allocated_mb": round(peak_alloc_mb, 2),
                "peak_reserved_mb": round(peak_res_mb, 2),
                "cum_unique_ff_real_videos": ep_cov["cumulative_unique_ff_real_videos"],
                "cum_unique_ff_fake_videos": ep_cov["cumulative_unique_ff_fake_videos"],
                "cum_unique_ff_frames": ep_cov["cumulative_unique_ff_frames"],
                "early_stop_wait": epochs_without_improve,
            }
            history_rows.append(row)
            print(
                f"  [Epoch {epoch:02d}/{max_epochs}] loss={row['train_loss']:.4f} "
                f"tr_acc={row['train_frame_accuracy']:.4f} bacc_cov={row['val_bacc_cov']:.4f} "
                f"real={row['val_auth_recall_cov']:.4f} fake={row['val_fake_recall_cov']:.4f} "
                f"auc={row['val_roc_auc_decided']:.4f} elig={row['eligible']} "
                f"mem={row['peak_allocated_mb']:.0f}MB ({row['epoch_seconds']:.1f}s)"
            )
            if should_stop:
                stopped_early_epoch = epoch
                print(f"  Early stopping triggered at epoch {epoch} (best ES epoch {best_es_epoch}, patience {patience}).")
                break

    # 6. Select final checkpoint (eligible preferred; else best diagnostic)
    is_eligible = best_eligible_state is not None
    sel_state = best_eligible_state if is_eligible else best_diag_state
    sel_epoch = best_eligible_epoch if is_eligible else best_diag_epoch
    sel_metrics = best_eligible_metrics if is_eligible else best_diag_metrics
    sel_gates = best_eligible_gates if is_eligible else best_diag_gates
    sel_vid_rows = best_eligible_vid_rows if is_eligible else best_diag_vid_rows
    require(sel_state is not None and sel_epoch is not None and sel_metrics is not None, "No checkpoint produced!")

    ckpt_name = (
        "efficientnet_b0_exp12a_selected.pth"
        if is_eligible
        else "efficientnet_b0_exp12a_diagnostic.pth"
    )
    ckpt_path = CKPT_DIR / ckpt_name
    torch.save(
        {
            "epoch": sel_epoch,
            "eligible": is_eligible,
            "class_to_idx": CLASS_TO_IDX,
            "architecture": "EfficientNet-B0",
            "parent_sha256": compute_sha256(EXPERIMENT9_MODEL_PATH),
            "config_sha256": cfg_sha,
            "protocol_v2_sha256": proto_v2_sha,
            "seed": seed,
            "validation_metrics": sel_metrics,
            "gate_evaluation": sel_gates,
            "model_state_dict": sel_state,
        },
        ckpt_path,
    )
    ckpt_sha = compute_sha256(ckpt_path)

    # 7. Isolated post-selection diagnostic on legacy_valid (1,589 crops) ONLY AFTER selection
    print("Running post-selection diagnostic on legacy_valid (1,589 crops)...")
    model.load_state_dict(sel_state, strict=True)
    leg_val_loader = DataLoader(
        Exp12FaceCropsDataset(records["legacy_valid"], augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    leg_scores = predict_fake_scores(model, leg_val_loader, device)
    leg_labels = [r.label for r in records["legacy_valid"]]
    leg_preds = [0 if s >= DECISION_THRESHOLD else 1 for s in leg_scores]
    tp_f = sum(1 for y, p in zip(leg_labels, leg_preds) if y == 0 and p == 0)
    fn_f = sum(1 for y, p in zip(leg_labels, leg_preds) if y == 0 and p == 1)
    fp_r = sum(1 for y, p in zip(leg_labels, leg_preds) if y == 1 and p == 0)
    tn_r = sum(1 for y, p in zip(leg_labels, leg_preds) if y == 1 and p == 1)
    leg_real_rec = _safe_div(tn_r, tn_r + fp_r)
    leg_fake_rec = _safe_div(tp_f, tp_f + fn_f)
    leg_diag = {
        "note": "Computed strictly AFTER candidate selection; did NOT influence epoch selection or early stopping.",
        "selected_epoch": sel_epoch,
        "crops_evaluated": len(leg_labels),
        "balanced_accuracy": 0.5 * (leg_real_rec + leg_fake_rec),
        "fake_recall": leg_fake_rec,
        "real_recall": leg_real_rec,
        "roc_auc_fake": float(roc_auc_score([1 - y for y in leg_labels], leg_scores)),
        "confusion_matrix_2x2": {"labels": ["fake", "real"], "rows_true_cols_pred": [[tp_f, fn_f], [fp_r, tn_r]]},
    }

    # 8. Persist all research artifacts & re-verify immutable artifacts
    _write_csv(OUT_DIR / "training_history.csv", list(history_rows[0].keys()), history_rows)
    _write_json(OUT_DIR / "training_history.json", history_rows)
    _write_json(OUT_DIR / "sampler_coverage_summary.json", exposure_summaries)
    _write_json(OUT_DIR / "selected_validation_metrics.json", sel_metrics)
    _write_csv(OUT_DIR / "selected_dev_predictions.csv", list(sel_vid_rows[0].keys()), sel_vid_rows)
    _write_json(
        OUT_DIR / "confusion_matrices.json",
        {
            "e9_baseline_2x2_decided": e9_metrics["confusion_matrix_2x2_decided"],
            "e9_baseline_2x3_end_to_end": e9_metrics["confusion_matrix_2x3_end_to_end"],
            "exp12a_selected_2x2_decided": sel_metrics["confusion_matrix_2x2_decided"],
            "exp12a_selected_2x3_end_to_end": sel_metrics["confusion_matrix_2x3_end_to_end"],
        },
    )
    _write_json(OUT_DIR / "legacy_valid_post_selection_diagnostic.json", leg_diag)
    _write_json(
        OUT_DIR / "checkpoint_provenance.json",
        {
            "checkpoint_path": ckpt_path.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": ckpt_sha,
            "gitignored": True,
            "selected_epoch": sel_epoch,
            "eligible": is_eligible,
            "stopped_early_epoch": stopped_early_epoch,
            "best_early_stopping_epoch": best_es_epoch,
            "best_early_stopping_bacc_cov": best_es_bacc,
            "gate_evaluation": sel_gates,
        },
    )
    _save_training_curves(history_rows, e9_metrics, OUT_DIR / "training_curves.png")

    verify_immutable_artifacts(repo_root=ROOT, artifact_hashes=PHASE7B_IMMUTABLE_ARTIFACTS)
    require(compute_sha256(PROTO_V2_PATH) == proto_v2_sha, "Protocol v2 hash changed!")

    summary = {
        "phase": "Phase 7D",
        "experiment": "12A",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.perf_counter() - t_total_start, 2),
        "epochs_completed": len(history_rows),
        "stopped_early_epoch": stopped_early_epoch,
        "selected_epoch": sel_epoch,
        "eligible": is_eligible,
        "checkpoint_path": ckpt_path.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": cfg_sha,
        "protocol_v2_sha256": proto_v2_sha,
        "e9_dev_baseline": e9_metrics,
        "exp12a_selected_metrics": sel_metrics,
        "gate_evaluation": sel_gates,
        "legacy_valid_post_selection_diagnostic": leg_diag,
        "peak_allocated_mb_max": max(r["peak_allocated_mb"] for r in history_rows),
        "peak_reserved_mb_max": max(r["peak_reserved_mb"] for r in history_rows),
        "final_sampler_coverage": exposure_summaries[-1],
        "immutable_artifacts_verified_count": len(immutable_before),
    }
    _write_json(OUT_DIR / "exp12a_summary.json", summary)
    return summary


def main() -> int:
    summary = run_exp12a_training()
    print("=" * 60)
    print(f"Exp 12A completed in {summary['total_runtime_seconds']:.1f}s ({summary['epochs_completed']} epochs)")
    print(f"Selected epoch: {summary['selected_epoch']} | Eligible: {summary['eligible']}")
    print(f"Checkpoint SHA-256: {summary['checkpoint_sha256']}")
    print(f"Failed gates: {summary['gate_evaluation']['failed_gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
