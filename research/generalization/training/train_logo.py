"""Train the leave-one-generator-out models for one approved experiment.

From the repository root:

    python -m research.generalization.training.train_logo --experiment 13 --preflight
    python -m research.generalization.training.train_logo --experiment 13 --all

`--preflight` trains one fold for one epoch, twice, and checks that both runs
agree. `--all` trains every fold and seed, skipping runs that are complete.
This script never scores the hidden generator.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import math
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from research.generalization.training.logo_data import (
    CLASS_TO_IDX, GEN, REPO_ROOT, LogoImages, ProtocolError, fold_rows,
    load_protocol, read_json, seeded_generator, sha256_file, train_transform,
    verify_cache, write_json, write_rows,
)
from research.generalization.training.metrics import auc

CODE = GEN / "training"
TRAINING_FILES = ("logo_data.py", "metrics.py", "train_logo.py")
GUARDED = (
    "research/generalization/training", "research/generalization/tools",
    "research/generalization/configs", "research/generalization/manifests",
    "backend/services",
)
REPEAT_TOLERANCE = 1e-4


def load_config(root, experiment):
    path = Path(root) / GEN / "configs" / f"exp{experiment}.json"
    if not path.is_file():
        raise ProtocolError(f"Experiment {experiment} has no approved configuration.")
    config = read_json(path)
    if config.get("status") != "approved" or config["experiment"] != str(experiment):
        raise ProtocolError(f"Experiment {experiment} is not approved.")
    if config["class_to_idx"] != CLASS_TO_IDX:
        raise ProtocolError("The class mapping must stay fake = 0, real = 1.")
    return config, sha256_file(path)


def code_hash(root):
    return {name: sha256_file(Path(root) / CODE / name) for name in TRAINING_FILES}


def git(root, *args):
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()


def require_committed_code(root):
    changed = git(root, "status", "--porcelain", "--", *GUARDED)
    if changed:
        raise ProtocolError(
            "Commit these files before training, so that the run can be "
            f"reproduced:\n{changed}"
        )
    return git(root, "rev-parse", "HEAD")


def imagenet_weights():
    """Find the ImageNet file locally. Nothing is downloaded."""
    name = models.EfficientNet_B0_Weights.DEFAULT.url.rsplit("/", 1)[1]
    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    if not path.is_file():
        raise FileNotFoundError(
            f"ImageNet weights are not on this computer: {path}\n"
            "See RUN_EXPERIMENT_13.md for the one-line download."
        )
    digest = sha256_file(path)
    if not digest.startswith(name.rsplit("-", 1)[1].split(".")[0]):
        raise ProtocolError(f"The ImageNet weight file is damaged: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state, {"file": name, "sha256": digest}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def build_model(config, imagenet_state):
    """EfficientNet-B0 with a new two-class head, compatible with the backend."""
    model = models.efficientnet_b0(weights=None)
    model.load_state_dict(imagenet_state, strict=True)
    model.classifier[0].p = config["dropout"]
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_TO_IDX))
    rates = dict(config["learning_rates"])
    groups = []
    for index, block in enumerate(model.features):
        rate = rates.pop(f"features.{index}", None)
        if (rate is None) != (f"features.{index}" in config["frozen"]):
            raise ProtocolError(f"features.{index} must be either frozen or trained.")
        for parameter in block.parameters():
            parameter.requires_grad = rate is not None
        if rate is not None:
            groups.append({"params": list(block.parameters()), "lr": rate})
    groups.append({"params": list(model.classifier.parameters()), "lr": rates.pop("classifier")})
    if rates:
        raise ProtocolError(f"Unknown layers in the configuration: {sorted(rates)}")
    return model, groups


def rate_factor(step, warmup_steps, total_steps, final):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def set_training_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


@torch.inference_mode()
def score(model, dataset, device, batch_size=64):
    """Fake-minus-real logit for each image, in dataset order."""
    model.eval()
    margins = []
    for images, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        logits = model(images.to(device)).float()
        margins.append((logits[:, 0] - logits[:, 1]).cpu())
    values = torch.cat(margins).double().numpy()
    if not np.isfinite(values).all():
        raise RuntimeError("The model produced a non-finite score.")
    return values


def known_generator_auc(rows, margins):
    """Average ROC-AUC over the generators present, each against all reals."""
    generators = np.array([row["generator"] for row in rows])
    real = margins[generators == "camera"]
    per = {
        str(name): auc(margins[generators == name], real)
        for name in sorted(set(generators) - {"camera"})
    }
    return float(np.mean(list(per.values()))), per


def train_one(root, config, protocol, rows, fold, seed, imagenet_state,
              device, epochs=None, log=print):
    """Train one fold. Returns the best state, history and validation scores."""
    total_epochs = epochs or config["epochs"]
    train_rows, val_rows = fold_rows(protocol, rows, fold)
    view = config["train_view"]
    verify_cache(root, view, train_rows + val_rows)

    seed_everything(seed)
    model, groups = build_model(config, imagenet_state)
    model.to(device)
    options = config["optimizer"]
    optimizer = torch.optim.AdamW(
        groups, weight_decay=options["weight_decay"], betas=tuple(options["betas"]),
    )
    loader = DataLoader(
        LogoImages(root, train_rows, view, train_transform(config["augmentation"])),
        batch_size=config["batch_size"], shuffle=True,
        generator=seeded_generator(seed), num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation = LogoImages(root, val_rows, view)
    steps = len(loader)
    schedule = config["schedule"]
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

    history, best = [], None
    for epoch in range(1, total_epochs + 1):
        started = time.perf_counter()
        set_training_mode(model)
        loss_sum = correct = seen = 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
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
        margins = score(model, validation, device)
        mean_auc, per = known_generator_auc(val_rows, margins)
        entry = {
            "epoch": epoch, "train_loss": loss_sum / seen,
            "train_accuracy": correct / seen, "val_known_auc": mean_auc,
            **{f"val_auc_{name}": value for name, value in per.items()},
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(entry)
        log(
            f"fold {fold} seed {seed} epoch {epoch}/{total_epochs}  "
            f"loss {entry['train_loss']:.4f}  train acc {entry['train_accuracy']:.3f}  "
            f"known-generator AUC {mean_auc:.4f}  {entry['seconds']}s"
        )
        if best is None or mean_auc > best["val_known_auc"]:
            best = {
                "epoch": epoch, "val_known_auc": mean_auc, "margins": margins,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else 0.0
    return best, history, val_rows, round(peak, 1)


def environment(device):
    packages = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    info = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "packages": packages,
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    return info


def run_name(fold, seed):
    return f"fold_{fold}_seed_{seed}"


def paths_for(root, experiment, fold, seed):
    name = run_name(fold, seed)
    return (
        Path(root) / GEN / "results" / f"exp{experiment}" / name,
        Path(root) / "data" / "generalization" / "checkpoints" / f"exp{experiment}" / f"{name}.pth",
    )


def is_complete(folder):
    return (folder / "run_complete.json").is_file()


def run_and_save(root, experiment, config, config_sha, protocol, rows, fold, seed,
                 imagenet, device, commit, env):
    folder, checkpoint = paths_for(root, experiment, fold, seed)
    if folder.exists() or checkpoint.exists():
        raise FileExistsError(
            f"{folder.name} was started before but did not finish. "
            "Nothing is overwritten; use --restart-incomplete to set it aside."
        )
    folder.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    write_json(folder / "run_info.json", {
        "experiment": experiment, "fold": fold, "seed": seed,
        "hidden_generator": protocol["folds"][fold],
        "started_utc": started.isoformat(), "git_commit": commit,
        "config": config, "config_sha256": config_sha,
        "manifest_sha256": protocol["manifest_sha256"],
        "initial_weights": imagenet[1], "code_sha256": code_hash(root),
        "environment": env,
    })
    best, history, val_rows, peak = train_one(
        root, config, protocol, rows, fold, seed, imagenet[0], device,
    )
    torch.save({
        "model_state_dict": best["state"], "class_to_idx": CLASS_TO_IDX,
        "experiment": str(experiment), "fold": fold, "seed": seed,
        "hidden_generator": protocol["folds"][fold], "epoch": best["epoch"],
        "val_known_auc": best["val_known_auc"],
        "manifest_sha256": protocol["manifest_sha256"],
        "config_sha256": config_sha, "train_view": config["train_view"],
        "purpose": "research fold model; not for production",
    }, checkpoint)
    write_rows(folder / "history.csv", history)
    write_rows(folder / "validation_scores.csv", [
        {"image_id": row["image_id"], "fake_margin": repr(float(value))}
        for row, value in zip(val_rows, best["margins"])
    ])
    write_json(folder / "run_complete.json", {
        "selected_epoch": best["epoch"], "val_known_auc": best["val_known_auc"],
        "checkpoint_sha256": sha256_file(checkpoint), "peak_gpu_mb": peak,
        "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
    })


def set_aside(root, experiment, fold, seed):
    folder, checkpoint = paths_for(root, experiment, fold, seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for path in (folder, checkpoint):
        if path.exists():
            path.rename(path.with_name(f"{path.name}.incomplete_{stamp}"))


def preflight(root, experiment, config, config_sha, protocol, rows, imagenet, device):
    fold, seed = config["folds"][0], config["seeds"][0]
    results = [
        train_one(root, config, protocol, rows, fold, seed, imagenet[0], device, epochs=1)
        for _ in range(2)
    ]
    difference = float(np.abs(results[0][0]["margins"] - results[1][0]["margins"]).max())
    seconds = max(result[1][0]["seconds"] for result in results)
    runs = len(config["folds"]) * len(config["seeds"])
    report = {
        "experiment": experiment, "passed": difference <= REPEAT_TOLERANCE,
        "largest_repeat_score_difference": difference, "tolerance": REPEAT_TOLERANCE,
        "seconds_per_epoch": seconds, "peak_gpu_mb": max(r[3] for r in results),
        "estimated_hours_for_all_runs": round(seconds * config["epochs"] * runs / 3600, 2),
        "config_sha256": config_sha, "code_sha256": code_hash(root),
        "initial_weights": imagenet[1], "device": str(device),
    }
    folder = Path(root) / GEN / "results" / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    write_json(folder / f"exp{experiment}_{stamp}.json", report)
    return report


def require_preflight(root, experiment, config_sha, weights_sha):
    folder = Path(root) / GEN / "results" / "preflight"
    current = code_hash(root)
    for path in sorted(folder.glob(f"exp{experiment}_*.json"), reverse=True):
        report = read_json(path)
        if (
            report["passed"] and report["config_sha256"] == config_sha
            and report["code_sha256"] == current
            and report["initial_weights"]["sha256"] == weights_sha
        ):
            return path.name
    raise ProtocolError("No passing preflight for this code and configuration. Run --preflight.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", required=True, choices=["13", "14"])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--all", action="store_true")
    parser.add_argument("--restart-incomplete", action="store_true",
                        help="rename unfinished runs and train them again")
    args = parser.parse_args()

    root = REPO_ROOT
    config, config_sha = load_config(root, args.experiment)
    protocol, rows = load_protocol(root)
    if config["manifest_sha256"] != protocol["manifest_sha256"]:
        raise ProtocolError("The configuration and protocol use different manifests.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check the PyTorch environment.")
    device = torch.device("cuda")
    imagenet = imagenet_weights()

    if args.preflight:
        report = preflight(
            root, args.experiment, config, config_sha, protocol, rows, imagenet, device,
        )
        print(f"Largest score difference between repeats: {report['largest_repeat_score_difference']:.2e}")
        print(f"Peak GPU memory: {report['peak_gpu_mb']} MB")
        print(f"Estimated time for all runs: {report['estimated_hours_for_all_runs']} hours")
        print("PREFLIGHT PASSED" if report["passed"] else "PREFLIGHT FAILED")
        sys.exit(0 if report["passed"] else 1)

    commit = require_committed_code(root)
    print("Preflight:", require_preflight(root, args.experiment, config_sha, imagenet[1]["sha256"]))
    env = environment(device)
    for seed in config["seeds"]:
        for fold in config["folds"]:
            folder, checkpoint = paths_for(root, args.experiment, fold, seed)
            if is_complete(folder):
                print(f"{folder.name}: already complete")
                continue
            if args.restart_incomplete:
                set_aside(root, args.experiment, fold, seed)
            run_and_save(
                root, args.experiment, config, config_sha, protocol, rows, fold, seed,
                imagenet, device, commit, env,
            )
    print(f"Experiment {args.experiment}: all runs are complete.")


if __name__ == "__main__":
    main()
