"""Measure how well non-forensic image properties predict the label.

No model is trained. Two checks are run on the frozen LOGO manifest:
1. A file-header lookup (format, size, JPEG table) taken from the training
   partition and applied to the evaluation partition.
2. The ROC-AUC of single image statistics, before and after equalisation.
An AUC far from 0.5 marks a cue that a detector could use as a shortcut.
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from logo_common import (
    GENERATORS, MANIFEST_DIR, RESULTS_DIR, ROOT, equalise, read_csv, sha256_file,
)

REALS = ("ffhq", "wiki")
VIEWS = ("raw", "eq224", "eq_strict")


def auc(fake, real):
    values = np.concatenate([fake, real])
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(1, len(values) + 1)
    _, inverse = np.unique(values, return_inverse=True)
    ranks = (np.bincount(inverse, ranks) / np.bincount(inverse))[inverse]
    n = len(fake)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(real)))


def statistics(image, nbytes, native):
    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32) / 255
    grey = rgb.mean(axis=2)
    power = np.abs(np.fft.fftshift(np.fft.fft2(grey - grey.mean()))) ** 2
    y, x = np.indices(grey.shape) - 112
    radius = np.sqrt(x ** 2 + y ** 2)
    steps = np.abs(np.diff(grey, axis=1)).mean(axis=0)
    edges = np.arange(7, 223, 8)
    return {
        "aspect_ratio": native[0] / native[1],
        "native_pixels": float(native[0] * native[1]),
        "bytes_per_pixel": nbytes / (native[0] * native[1]),
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "saturation": float((rgb.max(axis=2) - rgb.min(axis=2)).mean()),
        "high_frequency": float(power[radius > 80].sum() / power.sum()),
        "blockiness": float(steps[edges].mean() / (np.delete(steps, edges).mean() + 1e-8)),
    }


def measure(row):
    with Image.open(ROOT / row["path"]) as source:
        image = source.convert("RGB")
    result = {"raw": statistics(image, int(row["bytes"]), image.size)}
    for view, bottleneck in (("eq224", None), ("eq_strict", 160)):
        equal, nbytes = equalise(image, bottleneck=bottleneck)
        result[view] = statistics(equal, nbytes, equal.size)
    return result


def header(row):
    return (row["format"], row["width"], row["height"], row["qsum"])


def header_lookup(rows):
    results = {}
    for hidden in GENERATORS:
        votes = defaultdict(Counter)
        for row in rows:
            if row["partition"] == "train" and row["source"] != hidden:
                votes[header(row)][row["label"]] += 1
        recall = {}
        for source in GENERATORS + REALS:
            sample = [r for r in rows if r["partition"] == "eval" and r["source"] == source]
            hits = 0
            for row in sample:
                seen = votes.get(header(row))
                guess = seen.most_common(1)[0][0] if seen else "real"
                hits += guess == row["label"]
            recall[source] = round(hits / len(sample), 4)
        results[f"hidden_{hidden}"] = recall
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(RESULTS_DIR / "shortcut_diagnostics_v1.json"))
    args = parser.parse_args()
    manifest = MANIFEST_DIR / "logo_manifest_v1.csv"
    rows = read_csv(manifest.relative_to(ROOT))
    sample = [r for r in rows if r["partition"] in {"eval", "diagnostic"}]
    with ThreadPoolExecutor(4) as pool:
        measured = list(pool.map(measure, sample))

    table = {}
    names = list(measured[0]["raw"])
    fakes = [s for s in dict.fromkeys(r["source"] for r in sample) if s not in REALS + ("ff_original",)]
    for view in VIEWS:
        table[view] = {}
        for name in names:
            real = np.array([m[view][name] for r, m in zip(sample, measured) if r["source"] in REALS])
            table[view][name] = {
                source: round(auc(np.array([
                    m[view][name] for r, m in zip(sample, measured) if r["source"] == source
                ]), real), 3)
                for source in fakes
            }
    report = {
        "manifest_sha256": sha256_file(manifest),
        "note": "AUC of fake versus pooled FFHQ and Wiki; 0.5 means no cue.",
        "header_lookup_accuracy_by_source": header_lookup(rows),
        "single_statistic_auc": table,
    }
    with open(args.output, "w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
