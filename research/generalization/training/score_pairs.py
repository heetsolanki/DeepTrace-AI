"""Score Experiment 15 and its control on the version 2 images, once.

    python -m research.generalization.training.score_pairs

The control is Experiment 13: for each generator, the models that hid it.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from research.generalization.training.compare_logo import cluster_weights
from research.generalization.training.logo_data import (
    CLASS_TO_IDX, GEN, REPO_ROOT, ProtocolError, load_protocol, read_json,
    sha256_file, write_json, write_rows,
)
from research.generalization.training.metrics import (
    auc, full_metrics, threshold_at_fpr, weighted_auc,
)
from research.generalization.training.pair_data import (
    VARIANTS, load_eval_rows, load_exp15, pair_sources, view_for, whole_view,
)
from research.generalization.training.score_logo import load_checkpoint as load_fold_model
from research.generalization.training.train_logo import (
    load_config, paths_for as fold_paths, seed_everything,
)
from research.generalization.training.train_pairs import (
    is_complete, paths_for, require_committed_code, score_files,
)

MAIN = "15B"
TARGETS = ("sd15", "sdxl")
GENERATORS = ("sd15", "sdxl", "stylegan")
REALS = ("ffhq", "wiki")
STRESSES = ("none", "jpeg75", "half")


def load_variant(root, variant, seed, config_sha):
    folder, path = paths_for(root, variant, seed)
    if sha256_file(path) != read_json(folder / "run_complete.json")["checkpoint_sha256"]:
        raise ProtocolError(f"Checkpoint changed after training: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    wanted = {"class_to_idx": CLASS_TO_IDX, "variant": variant, "seed": seed, "config_sha256": config_sha}
    for key, value in wanted.items():
        if saved[key] != value:
            raise ProtocolError(f"{path.name}: unexpected {key}")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_TO_IDX))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model


def mean_auc(scores, source, generator):
    real = np.isin(source, REALS)
    return float(np.mean([auc(s[source == generator], s[real]) for s in scores.values()]))


def gain_interval(rows, control, candidate, seeds, replicates, seed, batch=250):
    """95% interval for the average gain on the target generators."""
    rng = np.random.default_rng(seed)
    source = np.array([row["source"] for row in rows])
    real = np.isin(source, REALS)
    gains = []
    for start in range(0, replicates, batch):
        size = min(batch, replicates - start)
        weights = cluster_weights(rows, size, rng)
        drawn = rng.integers(0, len(seeds), size=(size, len(seeds)))
        total = np.zeros(size)
        for generator in TARGETS:
            keep = real | (source == generator)
            fake = source[keep] == generator
            per_seed = np.stack([
                weighted_auc(candidate[s][keep], fake, weights[:, keep])
                - weighted_auc(control[generator][s][keep], fake, weights[:, keep])
                for s in seeds
            ], axis=1)
            total += np.take_along_axis(per_seed, drawn, axis=1).mean(axis=1)
        gains.append(total / len(TARGETS))
    low, high = np.percentile(np.concatenate(gains), [2.5, 97.5])
    return [float(low), float(high)]


def apply_limits(limits, control, candidate, floors, interval, specificity, jpeg_drop):
    gain = float(np.mean([candidate[g] - control[g] for g in TARGETS]))
    checks = {
        "gain_large_enough_and_interval_excludes_zero":
            gain >= limits["min_gain_over_exp13_mean_sd15_sdxl"] and interval[0] > 0,
        "each_generator_beats_control_and_best_statistic": all(
            candidate[g] > control[g] and candidate[g] > floors[g] for g in TARGETS
        ),
        "authentic_frames_kept": specificity >= limits["min_ff_original_specificity"],
        "survives_jpeg_compression": jpeg_drop <= limits["max_auc_drop_jpeg75"],
    }
    return {
        "gain": gain, "interval_95": interval, "ff_original_specificity": specificity,
        "auc_drop_after_jpeg75": jpeg_drop,
        "checks": {name: bool(value) for name, value in checks.items()},
        "experiment_15_succeeds": bool(all(checks.values())),
    }


def score_all(root, device, log=print):
    root = Path(root)
    config, config_sha = load_exp15(root)
    protocol, first_rows = load_protocol(root)
    eval_rows = load_eval_rows(root, config)
    floors = read_json(root / GEN / "manifests" / "eval_manifest_v2.report.json")["single_statistic_floor"]
    floors = {name: value["auc"] for name, value in floors.items()}
    output = root / GEN / "results" / "exp15"
    if (output / "summary.json").exists():
        raise FileExistsError("Experiment 15 has already been scored.")
    seeds = config["seeds"]
    unfinished = [
        f"{v}_seed_{s}" for v in VARIANTS for s in seeds if not is_complete(paths_for(root, v, s)[0])
    ]
    if unfinished:
        raise ProtocolError(f"Training is not complete: {', '.join(unfinished)}")
    seed_everything(0)

    fold_of = {generator: fold for fold, generator in protocol["folds"].items()}
    _, control_sha = load_config(root, "13")
    groups = {variant: {
        (variant, s): load_variant(root, variant, s, config_sha).to(device) for s in seeds
    } for variant in VARIANTS}
    groups["13"] = {}
    for generator in GENERATORS:
        for s in seeds:
            folder, path = fold_paths(root, "13", fold_of[generator], s)
            groups["13"][generator, s] = load_fold_model(
                path, folder, protocol, control_sha, fold_of[generator], s).to(device)

    paths = [root / row["path"] for row in eval_rows]
    hashes = [row["sha256"] for row in eval_rows]
    val = pair_sources(first_rows, "val")
    val_paths, val_hashes = [root / r["path"] for r in val], [r["sha256"] for r in val]
    scores, thresholds = {}, {}
    for group, members in groups.items():
        view = whole_view if group == "13" else view_for(group)
        on_val = score_files(members, val_paths, view, device, hashes=val_hashes)
        thresholds.update({key: threshold_at_fpr(v) for key, v in on_val.items()})
        for name in STRESSES:
            result = score_files(members, paths, view, device, name, hashes)
            scores.update({(key, name): value for key, value in result.items()})
            log(f"Scored {group} ({name})")

    source = np.array([row["source"] for row in eval_rows])
    real = np.isin(source, REALS)

    def column(group_keys, stress_name="none"):
        return {key[1]: scores[key, stress_name] for key in group_keys}

    results = {}
    for variant in VARIANTS:
        keys = [(variant, s) for s in seeds]
        results[variant] = {
            "auc": {name: {g: mean_auc(column(keys, name), source, g) for g in GENERATORS}
                    for name in STRESSES},
            "easy_source_auc_not_evidence": {
                g: mean_auc(column(keys), source, g) for g in ("sd15_kaggle", "sdxl_kaggle")
            },
            "ff_original_specificity": float(np.mean([
                (scores[key, "none"][source == "ff_original"] < thresholds[key]).mean() for key in keys
            ])),
            "metrics_by_seed": {str(key[1]): {
                g: full_metrics(scores[key, "none"][source == g], scores[key, "none"][real], thresholds[key])
                for g in GENERATORS
            } for key in keys},
        }
    control = {g: {s: scores[(g, s), "none"] for s in seeds} for g in GENERATORS}
    results["13"] = {"auc": {name: {
        g: mean_auc({s: scores[(g, s), name] for s in seeds}, source, g) for g in GENERATORS
    } for name in STRESSES}, "metrics_by_seed": {str(s): {
        g: full_metrics(control[g][s][source == g], control[g][s][real], thresholds[g, s])
        for g in GENERATORS
    } for s in seeds}}

    evaluation = [i for i, row in enumerate(eval_rows) if row["partition"] == "eval2"]
    rows = [eval_rows[i] for i in evaluation]
    interval = gain_interval(
        rows, {g: {s: v[evaluation] for s, v in control[g].items()} for g in TARGETS},
        {s: scores[(MAIN, s), "none"][evaluation] for s in seeds}, seeds,
        config["bootstrap"]["replicates"], config["bootstrap"]["seed"],
    )
    chosen = results[MAIN]["auc"]
    verdict = apply_limits(
        config["success_limits"], results["13"]["auc"]["none"], chosen["none"], floors, interval,
        results[MAIN]["ff_original_specificity"],
        float(np.mean([chosen["none"][g] - chosen["jpeg75"][g] for g in TARGETS])),
    )
    write_rows(output / "scores.csv", [
        {"model": "_".join(map(str, key)) if key[0] in VARIANTS else f"13_hid_{key[0]}_{key[1]}",
         "stress": name, "image_id": row["image_id"], "fake_margin": repr(float(value))}
        for (key, name), values in scores.items() for row, value in zip(eval_rows, values)
    ])
    summary = {
        "verdict": verdict, "single_statistic_floor": floors, "results": results,
        "eval_manifest_sha256": config["eval_manifest_sha256"], "config_sha256": config_sha,
        "scores_sha256": sha256_file(output / "scores.csv"),
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    require_committed_code(REPO_ROOT)
    summary = score_all(REPO_ROOT, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"\n{'ROC-AUC':<10}{'To beat':>9}{'Exp 13':>9}{'15A':>9}{'15B':>9}")
    for g in GENERATORS:
        row = [summary["single_statistic_floor"][g]] + [
            summary["results"][name]["auc"]["none"][g] for name in ("13", "15A", "15B")]
        print(f"{g:<10}" + "".join(f"{value:>9.3f}" for value in row))
    verdict = summary["verdict"]
    low, high = verdict["interval_95"]
    print(f"\n15B gain on SD1.5 and SDXL: {verdict['gain']:+.3f} ({low:+.3f} to {high:+.3f})")
    for name, passed in verdict["checks"].items():
        print("PASS" if passed else "FAIL", name)
    print("Experiment 15 succeeds:", verdict["experiment_15_succeeds"])


if __name__ == "__main__":
    main()
