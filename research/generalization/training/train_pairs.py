"""Train Experiment 15 on matched pairs.

    python -m research.generalization.training.train_pairs --preflight
    python -m research.generalization.training.train_pairs --all
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from research.generalization.training.logo_data import (
    CLASS_TO_IDX, GEN, REPO_ROOT, ProtocolError, read_json, seeded_generator,
    sha256_file, write_json, write_rows,
)
from research.generalization.training.metrics import auc
from research.generalization.training.pair_data import (
    PAIRS, VARIANTS, ScoredImages, TrainingPairs, load_exp15, load_pairs,
    pair_path, view_for,
)
from research.generalization.training.train_logo import (
    REPEAT_TOLERANCE, build_model, environment, git, imagenet_weights,
    rate_factor, seed_everything, set_training_mode,
)

CODE_FILES = ("logo_data.py", "metrics.py", "train_logo.py", "pair_data.py", "train_pairs.py")
GUARDED = (
    "research/generalization/training", "research/generalization/pairs",
    "research/generalization/tools", "research/generalization/configs",
    "research/generalization/manifests", "backend/services",
)


def code_hash(root):
    return {name: sha256_file(Path(root) / GEN / "training" / name) for name in CODE_FILES}


def require_committed_code(root):
    changed = git(root, "status", "--porcelain", "--", *GUARDED)
    if changed:
        raise ProtocolError(f"Commit these files first:\n{changed}")
    return git(root, "rev-parse", "HEAD")


def require_pair_check(root):
    path = Path(root) / GEN / "results" / "exp15" / "pair_check.json"
    if not path.is_file():
        raise ProtocolError("Run check_pairs before training.")
    report = read_json(path)
    if report["index_sha256"] != sha256_file(Path(root) / PAIRS / "index.csv"):
        raise ProtocolError("The pair check belongs to a different set of pairs.")
    if not report["passed"]:
        raise ProtocolError("The pair check failed. Review it before any training.")
    return report["index_sha256"]


@torch.inference_mode()
def score_files(models, paths, view, device, stress_name="none", hashes=None, batch=32):
    """Average fake-minus-real logit per file, for each model in `models`."""
    for model in models.values():
        model.eval()
    collected = {name: [] for name in models}
    dataset = ScoredImages(paths, view, stress_name, hashes)
    for crops in DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0):
        count = crops.shape[1]
        flat = crops.flatten(0, 1).to(device)
        for name, model in models.items():
            logits = model(flat).float()
            margin = (logits[:, 0] - logits[:, 1]).reshape(-1, count).mean(dim=1)
            collected[name].append(margin.double().cpu())
    result = {name: torch.cat(values).numpy() for name, values in collected.items()}
    if any(not np.isfinite(values).all() for values in result.values()):
        raise RuntimeError("A model produced a non-finite score.")
    return result


def validation_loss(fake, real):
    """Cross-entropy of the two-class logits, written with the logit margin."""
    return float((np.logaddexp(0, -fake).mean() + np.logaddexp(0, real).mean()) / 2)


def train_one(root, config, variant, seed, imagenet_state, device, epochs=None, log=print,
              dataset=TrainingPairs, val_views=None):
    """`val_views` lists the views used to choose the epoch; their scores are averaged."""
    val_views = val_views or [view_for(variant)]
    total_epochs = epochs or config["epochs"]
    train_rows, val_rows = load_pairs(root, "train"), load_pairs(root, "val")
    if {r["sha256"] for r in train_rows} & {r["sha256"] for r in val_rows}:
        raise ProtocolError("Training and validation share a photo.")
    seed_everything(seed)
    model, groups = build_model(config, imagenet_state)
    model.to(device)
    options = config["optimizer"]
    optimizer = torch.optim.AdamW(
        groups, weight_decay=options["weight_decay"], betas=tuple(options["betas"]),
    )
    loader = DataLoader(
        dataset(root, train_rows, variant, config["augmentation"]),
        batch_size=config["pairs_per_batch"], shuffle=True,
        generator=seeded_generator(seed), num_workers=0,
    )
    steps, schedule = len(loader), config["schedule"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: rate_factor(
        step, schedule["warmup_epochs"] * steps, total_epochs * steps,
        schedule["final_lr_fraction"],
    ))
    use_amp = config["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    trainable = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_paths = [pair_path(root, kind, r["sha256"]) for kind in ("fake", "real") for r in val_rows]

    history, best = [], None
    for epoch in range(1, total_epochs + 1):
        started = time.perf_counter()
        set_training_mode(model)
        loss_sum = correct = seen = 0
        for real, fake in loader:
            images = torch.cat([real, fake]).to(device)
            labels = torch.cat([
                torch.full((len(real),), CLASS_TO_IDX["real"]),
                torch.full((len(fake),), CLASS_TO_IDX["fake"]),
            ]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss became non-finite in epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, config["gradient_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            seen += len(labels)
        by_view = [score_files({"m": model}, val_paths, view, device)["m"] for view in val_views]
        margins = np.concatenate(by_view)
        halves = [(m[:len(val_rows)], m[len(val_rows):]) for m in by_view]
        entry = {
            "epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
            "val_pair_auc": float(np.mean([auc(fake, real) for fake, real in halves])),
            "val_loss": float(np.mean([validation_loss(fake, real) for fake, real in halves])),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(entry)
        log(
            f"{variant} seed {seed} epoch {epoch}/{total_epochs}  loss {entry['train_loss']:.4f}  "
            f"train acc {entry['train_accuracy']:.3f}  pair AUC {entry['val_pair_auc']:.4f}  "
            f"val loss {entry['val_loss']:.4f}  {entry['seconds']}s"
        )
        # Best AUC to four decimals; equal AUCs are decided by validation loss.
        key = (round(entry["val_pair_auc"], 4), -entry["val_loss"])
        if best is None or key > best["key"]:
            best = {
                "key": key, "epoch": epoch, "margins": margins,
                "val_pair_auc": entry["val_pair_auc"],
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else 0.0
    return best, history, round(peak, 1)


def paths_for(root, variant, seed):
    name = f"{variant}_seed_{seed}"
    return (
        Path(root) / GEN / "results" / "exp15" / name,
        Path(root) / "data" / "generalization" / "checkpoints" / "exp15" / f"{name}.pth",
    )


def is_complete(folder):
    return (folder / "run_complete.json").is_file()


def run_and_save(root, config, config_sha, variant, seed, imagenet, device, commit, env, pairs_sha,
                 log=print):
    folder, checkpoint = paths_for(root, variant, seed)
    if folder.exists() or checkpoint.exists():
        raise FileExistsError(
            f"{folder.name} did not finish earlier. Use --restart-incomplete to set it aside."
        )
    folder.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    write_json(folder / "run_info.json", {
        "experiment": "15", "variant": variant, "seed": seed, "git_commit": commit,
        "started_utc": started.isoformat(), "config": config, "config_sha256": config_sha,
        "pairs_index_sha256": pairs_sha, "initial_weights": imagenet[1],
        "code_sha256": code_hash(root), "environment": env,
    })
    best, history, peak = train_one(root, config, variant, seed, imagenet[0], device, log=log)
    torch.save({
        "model_state_dict": best["state"], "class_to_idx": CLASS_TO_IDX,
        "experiment": "15", "variant": variant, "seed": seed, "epoch": best["epoch"],
        "val_pair_auc": best["val_pair_auc"], "config_sha256": config_sha,
        "pairs_index_sha256": pairs_sha, "purpose": "research model; not for production",
    }, checkpoint)
    write_rows(folder / "history.csv", history)
    write_json(folder / "run_complete.json", {
        "selected_epoch": best["epoch"], "val_pair_auc": best["val_pair_auc"],
        "checkpoint_sha256": sha256_file(checkpoint), "peak_gpu_mb": peak,
        "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
    })


def set_aside(root, variant, seed):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for path in paths_for(root, variant, seed):
        if path.exists():
            path.rename(path.with_name(f"{path.name}.incomplete_{stamp}"))


def preflight(root, config, config_sha, imagenet, device, pairs_sha, log=print):
    seed, results = config["seeds"][0], {}
    for variant in VARIANTS:
        runs = [train_one(root, config, variant, seed, imagenet[0], device, 1, log) for _ in range(2)]
        results[variant] = {
            "largest_repeat_score_difference":
                float(np.abs(runs[0][0]["margins"] - runs[1][0]["margins"]).max()),
            "seconds_per_epoch": max(r[1][0]["seconds"] for r in runs),
            "peak_gpu_mb": max(r[2] for r in runs),
        }
    hours = sum(r["seconds_per_epoch"] for r in results.values()) * config["epochs"] * len(config["seeds"]) / 3600
    report = {
        "passed": all(r["largest_repeat_score_difference"] <= REPEAT_TOLERANCE for r in results.values()),
        "variants": results, "estimated_hours_for_all_runs": round(hours, 2),
        "config_sha256": config_sha, "code_sha256": code_hash(root),
        "pairs_index_sha256": pairs_sha, "initial_weights": imagenet[1], "device": str(device),
    }
    folder = Path(root) / GEN / "results" / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"exp15_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", report)
    return report


def require_preflight(root, config_sha, pairs_sha):
    folder = Path(root) / GEN / "results" / "preflight"
    for path in sorted(folder.glob("exp15_*.json"), reverse=True):
        report = read_json(path)
        if (report["passed"] and report["config_sha256"] == config_sha
                and report["code_sha256"] == code_hash(root)
                and report["pairs_index_sha256"] == pairs_sha):
            return path.name
    raise ProtocolError("No passing preflight for this code, configuration and pairs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--all", action="store_true")
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    root = REPO_ROOT
    config, config_sha = load_exp15(root)
    pairs_sha = require_pair_check(root)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check the PyTorch environment.")
    device, imagenet = torch.device("cuda"), imagenet_weights()
    if args.preflight:
        report = preflight(root, config, config_sha, imagenet, device, pairs_sha)
        for variant, result in report["variants"].items():
            print(f"{variant}: repeat difference {result['largest_repeat_score_difference']:.2e}, "
                  f"peak GPU memory {result['peak_gpu_mb']} MB")
        print(f"Estimated time for all runs: {report['estimated_hours_for_all_runs']} hours")
        print("PREFLIGHT PASSED" if report["passed"] else "PREFLIGHT FAILED")
        sys.exit(0 if report["passed"] else 1)
    commit = require_committed_code(root)
    print("Preflight:", require_preflight(root, config_sha, pairs_sha))
    env = environment(device)
    for seed in config["seeds"]:
        for variant in VARIANTS:
            folder, _ = paths_for(root, variant, seed)
            if is_complete(folder):
                print(f"{folder.name}: already complete")
                continue
            if args.restart_incomplete:
                set_aside(root, variant, seed)
            run_and_save(root, config, config_sha, variant, seed, imagenet, device, commit, env, pairs_sha)
    print("Experiment 15: all runs are complete.")


if __name__ == "__main__":
    main()
