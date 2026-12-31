"""Score every completed fold model, including its hidden generator.

    python -m research.generalization.training.score_logo --experiment 13

Runs only when all folds and seeds are complete. Thresholds come from the
validation images, never from the evaluation images.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from research.generalization.training.logo_data import (
    CACHED_VIEWS, CLASS_TO_IDX, GEN, REPO_ROOT, LogoImages, ProtocolError,
    fold_rows, load_protocol, read_json, sha256_file, verify_cache, write_json,
    write_rows,
)
from research.generalization.training.metrics import auc, full_metrics, threshold_at_fpr
from research.generalization.training.train_logo import (
    is_complete, load_config, paths_for, require_committed_code, run_name, score,
    seed_everything,
)

VIEWS = ("eq224", "raw", "eq_strict")
PRIMARY = "eq224"


def load_checkpoint(path, folder, protocol, config_sha, fold, seed):
    expected = read_json(folder / "run_complete.json")["checkpoint_sha256"]
    if sha256_file(path) != expected:
        raise ProtocolError(f"Checkpoint changed after training: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    wanted = {
        "class_to_idx": CLASS_TO_IDX, "fold": fold, "seed": seed,
        "hidden_generator": protocol["folds"][fold],
        "manifest_sha256": protocol["manifest_sha256"], "config_sha256": config_sha,
    }
    for key, value in wanted.items():
        if saved[key] != value:
            raise ProtocolError(f"{path.name}: unexpected {key}")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_TO_IDX))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model


def summarise_run(protocol, fold, eval_rows, margins, threshold):
    """Metrics for one model. `margins` maps view to scores in eval_rows order."""
    hidden = protocol["folds"][fold]
    source = np.array([row["source"] for row in eval_rows])
    partition = np.array([row["partition"] for row in eval_rows])
    evaluation = partition == "eval"
    real = evaluation & np.isin(source, protocol["real_sources"])
    generators = list(protocol["folds"].values())
    result = {"fold": fold, "hidden_generator": hidden, "threshold": threshold, "views": {}}
    for view, values in margins.items():
        by_generator = {
            name: full_metrics(values[evaluation & (source == name)], values[real], threshold)
            for name in generators
        }
        known = [by_generator[name]["roc_auc"] for name in generators if name != hidden]
        result["views"][view] = {
            "hidden_auc": by_generator[hidden]["roc_auc"],
            "known_auc": float(np.mean(known)),
            "generalisation_gap": float(np.mean(known)) - by_generator[hidden]["roc_auc"],
            "by_generator": by_generator,
            "specificity_by_real_source": {
                name: float((values[evaluation & (source == name)] < threshold).mean())
                for name in protocol["real_sources"]
            },
            "ff_original_specificity": float((values[source == "ff_original"] < threshold).mean()),
            "same_generator_new_source_auc": {
                name: auc(values[source == name], values[real])
                for name, folds in protocol["diagnostics"]["same_generator_new_source"].items()
                if fold in folds
            },
            "hidden_generator_new_source_auc": {
                name: auc(values[source == name], values[real])
                for name, folds in protocol["diagnostics"]["same_generator_new_source"].items()
                if fold not in folds
            },
        }
    floor = protocol["single_statistic_floor_auc"][hidden]
    result["single_statistic_floor"] = floor
    result["beats_single_statistic"] = result["views"][PRIMARY]["hidden_auc"] > floor
    return result


def summarise_experiment(experiment, runs):
    summary = {"experiment": experiment, "runs": len(runs), "views": {}}
    folds = sorted({run["fold"] for run in runs})
    for view in VIEWS:
        per_fold = {}
        for fold in folds:
            selected = [run for run in runs if run["fold"] == fold]
            hidden = [run["views"][view]["hidden_auc"] for run in selected]
            hidden_name = selected[0]["hidden_generator"]
            per_fold[fold] = {
                "hidden_generator": hidden_name,
                "hidden_auc_mean": float(np.mean(hidden)),
                "hidden_auc_by_seed": hidden,
                "known_auc_mean": float(np.mean([r["views"][view]["known_auc"] for r in selected])),
                "hidden_recall_mean": float(np.mean([
                    r["views"][view]["by_generator"][hidden_name]["recall"] for r in selected
                ])),
                "specificity_mean": float(np.mean([
                    r["views"][view]["by_generator"][hidden_name]["specificity"] for r in selected
                ])),
                "ff_original_specificity_mean": float(np.mean([
                    r["views"][view]["ff_original_specificity"] for r in selected
                ])),
                "single_statistic_floor": selected[0]["single_statistic_floor"],
            }
        summary["views"][view] = {
            "macro_hidden_auc": float(np.mean([f["hidden_auc_mean"] for f in per_fold.values()])),
            "macro_known_auc": float(np.mean([f["known_auc_mean"] for f in per_fold.values()])),
            "folds": per_fold,
        }
    return summary


def score_experiment(root, experiment, device, log=print):
    root = Path(root)
    config, config_sha = load_config(root, experiment)
    protocol, rows = load_protocol(root)
    jobs = [(fold, seed) for seed in config["seeds"] for fold in config["folds"]]
    unfinished = [
        run_name(fold, seed) for fold, seed in jobs
        if not is_complete(paths_for(root, experiment, fold, seed)[0])
    ]
    if unfinished:
        raise ProtocolError(f"Training is not complete: {', '.join(unfinished)}")
    output = root / GEN / "results" / f"exp{experiment}"
    if (output / "summary.json").exists():
        raise FileExistsError("This experiment has already been scored.")

    eval_rows = [row for row in rows if row["partition"] in {"eval", "diagnostic"}]
    for view in CACHED_VIEWS:
        verify_cache(root, view, eval_rows)
    seed_everything(0)
    runs, table = [], []
    for fold, seed in jobs:
        folder, checkpoint = paths_for(root, experiment, fold, seed)
        model = load_checkpoint(checkpoint, folder, protocol, config_sha, fold, seed).to(device)
        _, val_rows = fold_rows(protocol, rows, fold)
        validation = score(model, LogoImages(root, val_rows, PRIMARY), device)
        is_real = np.array([row["label"] == "real" for row in val_rows])
        threshold = threshold_at_fpr(validation[is_real])
        margins = {view: score(model, LogoImages(root, eval_rows, view), device) for view in VIEWS}
        run = summarise_run(protocol, fold, eval_rows, margins, threshold)
        run["seed"] = seed
        runs.append(run)
        table.extend({
            "fold": fold, "seed": seed, "image_id": row["image_id"],
            **{view: repr(float(margins[view][i])) for view in VIEWS},
        } for i, row in enumerate(eval_rows))
        log(f"Scored {run_name(fold, seed)}")
    write_rows(output / "scores.csv", table)
    write_json(output / "run_metrics.json", runs)
    summary = summarise_experiment(experiment, runs)
    summary["scores_sha256"] = sha256_file(output / "scores.csv")
    summary["config_sha256"] = config_sha
    summary["manifest_sha256"] = protocol["manifest_sha256"]
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", required=True, choices=["13", "14"])
    args = parser.parse_args()
    require_committed_code(REPO_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = score_experiment(REPO_ROOT, args.experiment, device)
    view = summary["views"][PRIMARY]
    print(f"\nExperiment {args.experiment}, equalised view")
    print(f"{'Hidden':<10}{'Hidden AUC':>12}{'Known AUC':>12}{'To beat':>10}")
    for fold in view["folds"].values():
        print(
            f"{fold['hidden_generator']:<10}{fold['hidden_auc_mean']:>12.3f}"
            f"{fold['known_auc_mean']:>12.3f}{fold['single_statistic_floor']:>10.3f}"
        )
    print(f"{'Average':<10}{view['macro_hidden_auc']:>12.3f}{view['macro_known_auc']:>12.3f}")


if __name__ == "__main__":
    main()
