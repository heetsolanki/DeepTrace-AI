"""Exploratory breakdown of the Experiment 13 and 14 scores. Trains nothing.

Written after the results were seen. The locked comparison is compare_logo.py.

    python research/generalization/tools/analyse_13_14.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

GEN = Path(__file__).resolve().parents[1]
FOLDS = {"A": "stylegan", "B": "sd15", "C": "sd21", "D": "sdxl"}
FAKES = ("stylegan", "sd15", "sd21", "sdxl", "sd15_kaggle", "sdxl_kaggle")


def auc(fake, real):
    ranks = pd.Series(np.r_[fake, real]).rank().to_numpy()
    n = len(fake)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(real)))


def main():
    sources = pd.read_csv(GEN / "manifests" / "logo_manifest_v1.csv").set_index("image_id").source
    report = {}
    for experiment in ("13", "14"):
        scores = pd.read_csv(GEN / "results" / f"exp{experiment}" / "scores.csv")
        scores = scores.join(sources, on="image_id")
        for fold, hidden in FOLDS.items():
            runs = [run for _, run in scores[scores.fold == fold].groupby("seed")]
            pick = lambda run, name: run.loc[run.source == name, "eq224"].to_numpy()
            report[f"exp{experiment}_fold_{fold}"] = {
                "hidden_generator": hidden,
                "auc_by_fake_source": {
                    fake: {
                        label: round(float(np.mean([
                            auc(pick(run, fake), np.concatenate([pick(run, r) for r in reals]))
                            for run in runs
                        ])), 4)
                        for label, reals in (
                            ("vs_all_real", ("ffhq", "wiki")),
                            ("vs_ffhq", ("ffhq",)), ("vs_wiki", ("wiki",)),
                        )
                    } for fake in FAKES
                },
                "median_score": {
                    name: round(float(np.mean([np.median(pick(run, name)) for run in runs])), 2)
                    for name in FAKES + ("ffhq", "wiki", "ff_original")
                },
            }
    path = GEN / "results" / "analysis_13_14.json"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
