"""Apply the locked success limits to Experiment 14 against Experiment 13.

    python -m research.generalization.training.compare_logo

Written before any result existed. It needs both experiments to be scored.
"""

from pathlib import Path

import numpy as np

from research.generalization.training.logo_data import (
    GEN, REPO_ROOT, ProtocolError, load_protocol, read_json, read_rows,
    sha256_file, write_json,
)
from research.generalization.training.metrics import weighted_auc


def load_scores(root, experiment, rows, view):
    """Scores as {(fold, seed): array in the order of rows}."""
    folder = Path(root) / GEN / "results" / f"exp{experiment}"
    path = folder / "scores.csv"
    if sha256_file(path) != read_json(folder / "summary.json")["scores_sha256"]:
        raise ProtocolError(f"Scores changed after scoring: {path}")
    position = {row["image_id"]: index for index, row in enumerate(rows)}
    result = {}
    for line in read_rows(path):
        if line["image_id"] in position:
            key = (line["fold"], int(line["seed"]))
            result.setdefault(key, np.full(len(rows), np.nan))[
                position[line["image_id"]]] = float(line[view])
    if any(np.isnan(values).any() for values in result.values()):
        raise ProtocolError("Some evaluation images have no score.")
    return result


def cluster_weights(rows, replicates, rng):
    """Resample groups within strata. A Wiki person and their SD1.5 image share
    a group, so they are always drawn together."""
    members = {}
    for index, row in enumerate(rows):
        members.setdefault(row["group_id"], []).append(index)
    strata = {}
    for group, indexes in members.items():
        key = tuple(sorted({rows[i]["source"] for i in indexes}))
        strata.setdefault(key, []).append(group)
    weights = np.zeros((replicates, len(rows)))
    for groups in strata.values():
        size = len(groups)
        counts = rng.multinomial(size, np.full(size, 1 / size), size=replicates)
        for column, group in enumerate(groups):
            weights[:, members[group]] = counts[:, [column]]
    return weights


def paired_interval(protocol, rows, control, candidate, replicates, seed, batch=500):
    rng = np.random.default_rng(seed)
    source = np.array([row["source"] for row in rows])
    real = np.isin(source, protocol["real_sources"])
    folds = protocol["folds"]
    seeds = sorted({key[1] for key in control})
    differences = []
    for start in range(0, replicates, batch):
        size = min(batch, replicates - start)
        weights = cluster_weights(rows, size, rng)
        drawn = rng.integers(0, len(seeds), size=(size, len(seeds)))
        total = np.zeros(size)
        for fold, hidden in folds.items():
            keep = real | (source == hidden)
            fake = source[keep] == hidden
            per_seed = np.stack([
                weighted_auc(candidate[fold, s][keep], fake, weights[:, keep])
                - weighted_auc(control[fold, s][keep], fake, weights[:, keep])
                for s in seeds
            ], axis=1)
            total += np.take_along_axis(per_seed, drawn, axis=1).mean(axis=1)
        differences.append(total / len(folds))
    low, high = np.percentile(np.concatenate(differences), [2.5, 97.5])
    return float(low), float(high)


def apply_limits(limits, control, candidate, interval):
    primary, strict = "eq224", "eq_strict"
    a, b = control["views"][primary], candidate["views"][primary]
    gain = b["macro_hidden_auc"] - a["macro_hidden_auc"]
    fold_change = {
        fold["hidden_generator"]: fold["hidden_auc_mean"] - a["folds"][key]["hidden_auc_mean"]
        for key, fold in b["folds"].items()
    }
    known_change = b["macro_known_auc"] - a["macro_known_auc"]
    strict_gain = (
        candidate["views"][strict]["macro_hidden_auc"]
        - control["views"][strict]["macro_hidden_auc"]
    )
    frames = [
        np.mean([f["ff_original_specificity_mean"] for f in view["folds"].values()])
        for view in (a, b)
    ]
    checks = {
        "gain_large_enough_and_interval_excludes_zero":
            gain >= limits["min_macro_hidden_auc_gain"] and interval[0] > 0,
        "no_hidden_generator_falls_too_far":
            min(fold_change.values()) >= -limits["max_single_fold_drop"],
        "known_generators_kept": known_change >= -limits["max_known_auc_drop"],
        "gain_in_strict_view": strict_gain > 0,
        "authentic_frames_kept":
            frames[1] - frames[0] >= -limits["max_ff_original_specificity_drop"],
    }
    return {
        "macro_hidden_auc_gain": gain, "interval_95": list(interval),
        "change_by_hidden_generator": fold_change,
        "known_auc_change": known_change, "strict_view_gain": strict_gain,
        "ff_original_specificity_change": float(frames[1] - frames[0]),
        "checks": {name: bool(passed) for name, passed in checks.items()},
        "experiment_14_succeeds": bool(all(checks.values())),
    }


def compare(root):
    root = Path(root)
    protocol, rows = load_protocol(root)
    limits = protocol["success_limits"]
    evaluation = [row for row in rows if row["partition"] == "eval"]
    summaries = [read_json(root / GEN / "results" / f"exp{e}" / "summary.json") for e in ("13", "14")]
    if any(s["manifest_sha256"] != protocol["manifest_sha256"] for s in summaries):
        raise ProtocolError("The experiments were scored on a different manifest.")
    scores = [load_scores(root, e, evaluation, "eq224") for e in ("13", "14")]
    if scores[0].keys() != scores[1].keys():
        raise ProtocolError("The experiments do not have the same folds and seeds.")
    interval = paired_interval(
        protocol, evaluation, *scores, protocol["bootstrap"]["replicates"],
        protocol["bootstrap"]["seed"],
    )
    result = apply_limits(limits, *summaries, interval)
    write_json(root / GEN / "results" / "comparison_13_14.json", result)
    return result


def main():
    result = compare(REPO_ROOT)
    low, high = result["interval_95"]
    print(f"Hidden-generator AUC gain: {result['macro_hidden_auc_gain']:+.3f} ({low:+.3f} to {high:+.3f})")
    for name, passed in result["checks"].items():
        print("PASS" if passed else "FAIL", name)
    print("Experiment 14 succeeds:", result["experiment_14_succeeds"])


if __name__ == "__main__":
    main()
