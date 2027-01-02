"""Experiment 16: matched pairs whose two images are processed together.

    python -m research.generalization.training.robust --preflight
    python -m research.generalization.training.robust --train
    python -m research.generalization.training.robust --score

Both images in a pair get the same random shrinking, blur and compression, so
a smooth or resized image is equally likely to be real or fake.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torchvision import models, transforms
from torchvision.transforms import functional as F

from research.generalization.training.logo_data import (
    CLASS_TO_IDX, GEN, REPO_ROOT, ProtocolError, load_protocol, read_json,
    read_rows, sha256_file, write_json, write_rows,
)
from research.generalization.training.metrics import full_metrics, threshold_at_fpr, auc
from research.generalization.training.pair_data import (
    SIDE, TrainingPairs, crop_view, load_exp15, pair_path, pair_sources, to_tensor,
)
from research.generalization.training.score_pairs import load_variant
from research.generalization.training.train_logo import (
    REPEAT_TOLERANCE, environment, imagenet_weights, seed_everything,
)
from research.generalization.training.train_pairs import (
    CODE_FILES, is_complete, require_committed_code, require_pair_check,
    score_files, train_one,
)

CODE = CODE_FILES + ("robust.py",)
REALS = ("ffhq", "wiki")
FAKES = ("sd15", "sdxl_kaggle")
STRESSES = ("none", "jpeg75", "half")


# ------------------------------------------------------------- shared change

def draw_processing(settings):
    """One set of random choices, used for both images in a pair."""
    def chance(name):
        return torch.rand(1).item() < settings[name]

    def between(name):
        low, high = settings[name]
        return low + (high - low) * torch.rand(1).item()

    return {
        "scale": between("scale_range") if chance("scale_probability") else None,
        "blur": between("blur_range") if chance("blur_probability") else None,
        "format": "WEBP" if torch.rand(1).item() < settings["webp_share"] else "JPEG",
        "quality": int(round(between("quality_range"))) if chance("compression_probability") else None,
    }


def process(image, choice):
    """Shrink, blur, then compress. WebP stands in for video compression."""
    if choice["scale"] is not None:
        side = max(1, round(image.width * choice["scale"]))
        image = image.resize((side, side), Image.Resampling.BILINEAR)
        if side < SIDE:
            image = image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    if choice["blur"] is not None:
        image = image.filter(ImageFilter.GaussianBlur(choice["blur"]))
    if choice["quality"] is not None:
        buffer = io.BytesIO()
        image.save(buffer, choice["format"], quality=choice["quality"])
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")
    return image


class ProcessedPairs(TrainingPairs):
    def __init__(self, root, rows, variant, augmentation):
        super().__init__(root, rows, "15B", augmentation)
        self.settings = augmentation["pair_processing"]

    def __getitem__(self, index):
        row, images = self.rows[index], []
        choice = draw_processing(self.settings)
        for kind in ("real", "fake"):
            with Image.open(pair_path(self.root, kind, row["sha256"])) as image:
                images.append(process(image.convert("RGB"), choice))
        top, left, height, width = transforms.RandomCrop.get_params(images[0], (SIDE, SIDE))
        images = [F.crop(image, top, left, height, width) for image in images]
        if torch.rand(1).item() < self.flip:
            images = [F.hflip(image) for image in images]
        order, *factors = transforms.ColorJitter.get_params(*self.jitter)
        changes = (F.adjust_brightness, F.adjust_contrast, F.adjust_saturation)
        for step in order.tolist():
            if step < 3:
                images = [changes[step](image, factors[step]) for image in images]
        return to_tensor(images[0]), to_tensor(images[1])


def processed_view(image):
    """A fixed example of processing, used only to choose the epoch."""
    return crop_view(process(image.convert("RGB"), {
        "scale": 0.7, "blur": None, "format": "WEBP", "quality": 50}))


VAL_VIEWS = [crop_view, processed_view]


# ------------------------------------------------------------------ set-up

def load_config(root):
    path = Path(root) / GEN / "configs" / "exp16.json"
    config = read_json(path)
    if config.get("status") != "approved":
        raise ProtocolError("Experiment 16 is not approved.")
    return config, sha256_file(path)


def code_hash(root):
    return {name: sha256_file(Path(root) / GEN / "training" / name) for name in CODE}


def results(root):
    return Path(root) / GEN / "results" / "exp16"


def paths_for(root, seed):
    return (
        results(root) / f"seed_{seed}",
        Path(root) / "data" / "generalization" / "checkpoints" / "exp16" / f"seed_{seed}.pth",
    )


def fit(root, config, seed, state, device, epochs=None, log=print):
    return train_one(root, config, "16", seed, state, device, epochs, log,
                     dataset=ProcessedPairs, val_views=VAL_VIEWS)


def latest_preflight(root, config_sha, pairs_sha):
    for path in sorted((results(root) / "preflight").glob("*.json"), reverse=True):
        report = read_json(path)
        if (report["passed"] and report["config_sha256"] == config_sha
                and report["pairs_index_sha256"] == pairs_sha
                and report["code_sha256"] == code_hash(root)):
            return path.name
    return None


def preflight(root, config, config_sha, imagenet, device, pairs_sha, log=print):
    runs = [fit(root, config, config["seeds"][0], imagenet[0], device, 1, log) for _ in range(2)]
    difference = float(np.abs(runs[0][0]["margins"] - runs[1][0]["margins"]).max())
    seconds = max(run[1][0]["seconds"] for run in runs)
    report = {
        "passed": difference <= REPEAT_TOLERANCE, "largest_repeat_score_difference": difference,
        "seconds_per_epoch": seconds, "peak_gpu_mb": max(run[2] for run in runs),
        "estimated_minutes": round(seconds * config["epochs"] * len(config["seeds"]) / 60, 1),
        "config_sha256": config_sha, "code_sha256": code_hash(root),
        "pairs_index_sha256": pairs_sha, "initial_weights": imagenet[1],
    }
    folder = results(root) / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", report)
    return report


def train_seed(root, config, config_sha, seed, imagenet, device, commit, env, pairs_sha, log=print):
    folder, checkpoint = paths_for(root, seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for path in (folder, checkpoint):  # an interrupted run is kept under another name
        if path.exists():
            path.rename(path.with_name(f"{path.name}.incomplete_{stamp}"))
    folder.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    write_json(folder / "run_info.json", {
        "experiment": "16", "seed": seed, "git_commit": commit, "started_utc": started.isoformat(),
        "config": config, "config_sha256": config_sha, "pairs_index_sha256": pairs_sha,
        "initial_weights": imagenet[1], "code_sha256": code_hash(root), "environment": env,
    })
    best, history, peak = fit(root, config, seed, imagenet[0], device, log=log)
    torch.save({
        "model_state_dict": best["state"], "class_to_idx": CLASS_TO_IDX, "experiment": "16",
        "seed": seed, "epoch": best["epoch"], "val_pair_auc": best["val_pair_auc"],
        "config_sha256": config_sha, "purpose": "research model; not for production",
    }, checkpoint)
    write_rows(folder / "history.csv", history)
    write_json(folder / "run_complete.json", {
        "selected_epoch": best["epoch"], "val_pair_auc": best["val_pair_auc"],
        "checkpoint_sha256": sha256_file(checkpoint), "peak_gpu_mb": peak,
        "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
    })


def load_model(root, seed, config_sha):
    folder, path = paths_for(root, seed)
    if sha256_file(path) != read_json(folder / "run_complete.json")["checkpoint_sha256"]:
        raise ProtocolError(f"Checkpoint changed after training: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["class_to_idx"], saved["seed"], saved["config_sha256"]) != (CLASS_TO_IDX, seed, config_sha):
        raise ProtocolError(f"{path.name} does not match this experiment.")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_TO_IDX))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model


# ----------------------------------------------------------------- scoring

def measure(scores, thresholds, source):
    """Averages over seeds. `scores` maps (seed, stress) to one value per image."""
    seeds = sorted(thresholds)
    real = np.isin(source, REALS)

    def mean(function):
        return float(np.mean([function(seed) for seed in seeds]))

    result = {"auc": {stress: {
        fake: mean(lambda s: auc(scores[s, stress][source == fake], scores[s, stress][real]))
        for fake in FAKES} for stress in STRESSES}}
    result["clean_auc"] = float(np.mean(list(result["auc"]["none"].values())))
    result["frames_kept"] = mean(lambda s: (scores[s, "none"][source == "video_frame"] < thresholds[s]).mean())
    result["photos_kept"] = mean(lambda s: (scores[s, "none"][real] < thresholds[s]).mean())
    result["sd15_auc_against_frames"] = mean(
        lambda s: auc(scores[s, "none"][source == "sd15"], scores[s, "none"][source == "video_frame"]))
    result["caught"] = {fake: mean(lambda s: (scores[s, "none"][source == fake] >= thresholds[s]).mean())
                        for fake in FAKES}
    result["metrics_by_seed"] = {str(s): {
        fake: full_metrics(scores[s, "none"][source == fake], scores[s, "none"][real], thresholds[s])
        for fake in FAKES} for s in seeds}
    return result


def apply_limits(limits, before, after):
    jpeg = float(np.mean([after["auc"]["none"][f] - after["auc"]["jpeg75"][f] for f in FAKES]))
    checks = {
        "authentic_video_frames_kept": after["frames_kept"] >= limits["min_video_frames_kept"],
        "ordinary_photos_kept": after["photos_kept"] >= limits["min_photos_kept"],
        "works_on_half_size_sd15": after["auc"]["half"]["sd15"] >= limits["min_half_size_sd15_auc"],
        "clean_detection_kept": after["clean_auc"] >= before["clean_auc"] - limits["max_clean_auc_drop"],
        "survives_jpeg_compression": jpeg <= limits["max_auc_drop_jpeg75"],
    }
    return {"checks": {k: bool(v) for k, v in checks.items()}, "jpeg_drop": jpeg,
            "experiment_16_succeeds": bool(all(checks.values()))}


def score(root, device, log=print):
    root = Path(root)
    config, config_sha = load_config(root)
    if (results(root) / "summary.json").exists():
        raise FileExistsError("Experiment 16 has already been scored.")
    if not all(is_complete(paths_for(root, seed)[0]) for seed in config["seeds"]):
        raise ProtocolError("Training is not complete.")
    manifest = root / GEN / "manifests" / "eval_manifest_v3.csv"
    if sha256_file(manifest) != config["eval_manifest_sha256"]:
        raise ProtocolError("The version 3 evaluation list does not match the configuration.")
    rows = read_rows(manifest)
    _, first = load_protocol(root)
    val = pair_sources(first, "val")
    earlier, earlier_sha = load_exp15(root)
    seed_everything(0)
    groups = {
        "15B": {s: load_variant(root, "15B", s, earlier_sha).to(device) for s in earlier["seeds"]},
        "16": {s: load_model(root, s, config_sha).to(device) for s in config["seeds"]},
    }
    paths, hashes = [root / r["path"] for r in rows], [r["sha256"] for r in rows]
    source = np.array([r["source"] for r in rows])
    table, measured = [], {}
    for name, members in groups.items():
        on_val = score_files(members, [root / r["path"] for r in val], crop_view, device,
                             hashes=[r["sha256"] for r in val])
        thresholds = {s: threshold_at_fpr(v) for s, v in on_val.items()}
        scores = {}
        for stress in STRESSES:
            for s, values in score_files(members, paths, crop_view, device, stress, hashes).items():
                scores[s, stress] = values
                table += [{"model": name, "seed": s, "stress": stress, "image_id": r["image_id"],
                           "fake_margin": repr(float(v))} for r, v in zip(rows, values)]
            log(f"Scored {name} ({stress})", flush=True)
        measured[name] = measure(scores, thresholds, source)
        measured[name]["thresholds"] = {str(s): t for s, t in thresholds.items()}
    verdict = apply_limits(config["success_limits"], measured["15B"], measured["16"])
    write_rows(results(root) / "scores.csv", table)
    summary = {"verdict": verdict, "results": measured, "config_sha256": config_sha,
               "eval_manifest_sha256": config["eval_manifest_sha256"],
               "scores_sha256": sha256_file(results(root) / "scores.csv")}
    write_json(results(root) / "summary.json", summary)
    return summary


def show(summary):
    before, after = summary["results"]["15B"], summary["results"]["16"]
    lines = [
        ("SD1.5 ROC-AUC", lambda r: r["auc"]["none"]["sd15"]),
        ("SDXL ROC-AUC", lambda r: r["auc"]["none"]["sdxl_kaggle"]),
        ("SD1.5 ROC-AUC, half size", lambda r: r["auc"]["half"]["sd15"]),
        ("SD1.5 caught", lambda r: r["caught"]["sd15"]),
        ("SDXL caught", lambda r: r["caught"]["sdxl_kaggle"]),
        ("Ordinary photos kept", lambda r: r["photos_kept"]),
        ("Authentic video frames kept", lambda r: r["frames_kept"]),
    ]
    print(f"\n{'':<30}{'15B':>8}{'16':>8}")
    for name, value in lines:
        print(f"{name:<30}{value(before):>8.3f}{value(after):>8.3f}")
    print()
    for name, passed in summary["verdict"]["checks"].items():
        print("PASS" if passed else "FAIL", name)
    print("Experiment 16 succeeds:", summary["verdict"]["experiment_16_succeeds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("preflight", "train", "score"):
        action.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    root = REPO_ROOT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check the PyTorch environment.")
    device = torch.device("cuda")
    if args.score:
        require_committed_code(root)
        show(score(root, device))
        return
    config, config_sha = load_config(root)
    pairs_sha, imagenet = require_pair_check(root), imagenet_weights()
    if args.preflight:
        if latest_preflight(root, config_sha, pairs_sha):
            print("PREFLIGHT PASSED (earlier result still valid)")
            return
        report = preflight(root, config, config_sha, imagenet, device, pairs_sha)
        print(f"Repeat difference {report['largest_repeat_score_difference']:.2e}, "
              f"peak GPU memory {report['peak_gpu_mb']} MB, "
              f"estimated training time {report['estimated_minutes']} minutes")
        print("PREFLIGHT PASSED" if report["passed"] else "PREFLIGHT FAILED")
        sys.exit(0 if report["passed"] else 1)
    commit = require_committed_code(root)
    if not latest_preflight(root, config_sha, pairs_sha):
        raise ProtocolError("Run --preflight first.")
    env = environment(device)
    for seed in config["seeds"]:
        if is_complete(paths_for(root, seed)[0]):
            print(f"seed {seed}: already complete")
        else:
            train_seed(root, config, config_sha, seed, imagenet, device, commit, env, pairs_sha)
    print("Experiment 16: all runs are complete.")


if __name__ == "__main__":
    main()
