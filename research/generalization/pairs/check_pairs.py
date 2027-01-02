"""Look for simple shortcuts inside the pairs. Trains nothing.

    python -m research.generalization.pairs.check_pairs

Training cannot start unless every statistic stays within the allowed range.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from research.generalization.training.logo_data import (
    GEN, REPO_ROOT, sha256_file, write_json,
)
from research.generalization.training.pair_data import (
    PAIRS, SIDE, load_exp15, load_pairs, pair_path,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from shortcut_diagnostics import auc, statistics  # noqa: E402

IGNORED = {"aspect_ratio", "native_pixels"}  # identical within a pair by design


def measure(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    left = (image.width - SIDE) // 2
    crop = image.crop((left, left, left + SIDE, left + SIDE))
    size = Path(path).stat().st_size
    views = {"whole": statistics(image, size, image.size)}
    views["crop"] = statistics(crop, size, image.size)
    views["crop"].pop("bytes_per_pixel")
    return {
        f"{view}/{name}": value for view, values in views.items()
        for name, value in values.items() if name not in IGNORED
    }


def check(root):
    root = Path(root)
    config, config_sha = load_exp15(root)
    low, high = config["pairs"]["single_statistic_auc_allowed"]
    rows = load_pairs(root, "train") + load_pairs(root, "val")
    values = {
        kind: [measure(pair_path(root, kind, row["sha256"])) for row in rows]
        for kind in ("fake", "real")
    }
    table = {
        name: round(auc(*(np.array([v[name] for v in values[kind]]) for kind in ("fake", "real"))), 4)
        for name in values["real"][0]
    }
    outside = {name: value for name, value in table.items() if not low <= value <= high}
    report = {
        "passed": not outside, "allowed": [low, high], "pairs": len(rows),
        "auc_fake_versus_real": table, "outside_range": outside,
        "config_sha256": config_sha,
        "index_sha256": sha256_file(root / PAIRS / "index.csv"),
    }
    folder = root / GEN / "results" / "exp15"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "pair_check.json", report)
    return report


def main():
    report = check(REPO_ROOT)
    for name, value in report["auc_fake_versus_real"].items():
        print(f"{'  ok ' if name not in report['outside_range'] else 'HIGH '} {name:<28}{value:.3f}")
    print("PAIR CHECK PASSED" if report["passed"] else "PAIR CHECK FAILED: stop and review")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
