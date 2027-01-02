"""Build the version 2 evaluation list. Selects files; trains nothing.

Every image is new to this project, except the SDXL images, which come from
the version 1 training partition and are new to every model that hid SDXL.

    python research/generalization/tools/build_manifest_v2.py --cache C:/temp/logo.jsonl
"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from build_logo_manifests import NearIndex, opened_test_images, person, scan
from logo_common import (
    DFF, MANIFEST_DIR, ROOT, RVF, WIKI, equalise, list_images, read_csv,
    sha256_file, write_csv,
)
from shortcut_diagnostics import auc, statistics

SEED = 20270201
SIZES = {"ffhq": 600, "wiki": 600, "sd15": 1100, "stylegan": 1100}
REALS = ("ffhq", "wiki")
GENERATORS = ("sd15", "sdxl", "stylegan")


def ordered(name, values):
    return sorted(values, key=lambda v: hashlib.sha256(f"{SEED}|{name}|{v}".encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, help="scan cache, outside the repo")
    args = parser.parse_args()
    output = MANIFEST_DIR / "eval_manifest_v2.csv"
    report_path = MANIFEST_DIR / "eval_manifest_v2.report.json"
    if report_path.exists():
        raise FileExistsError(f"{output} is frozen and is not replaced.")

    first = read_csv("research/generalization/manifests/logo_manifest_v1.csv")
    opened = opened_test_images()
    closed = set(opened) | {row["path"] for row in first}
    people = {person(p) for p in closed if p.startswith((WIKI, DFF))}
    fresh = ordered("dff", [p[len(WIKI) + 1:] for p in list_images(WIKI) if person(p) not in people])
    candidates = {
        "wiki": [f"{WIKI}/{key}" for key in fresh[:1000]],
        "sd15": [f"{DFF}/{key}" for key in fresh[1000:2700]],
        "ffhq": ordered("ffhq", [p for p in list_images(f"{RVF}/valid/real") if p not in closed])[:800],
        "stylegan": ordered("stylegan", [p for p in list_images(f"{RVF}/valid/fake") if p not in closed])[:1500],
    }
    needed = sorted(set(opened) | {p for paths in candidates.values() for p in paths})
    cache = scan(needed, args.cache)

    index, hashes = NearIndex(), set()
    for path in opened:
        if "phash" in cache[path]:
            index.add(cache[path]["phash"], "opened")
            hashes.add(cache[path]["sha256"])
    for row in first:
        index.add(row["phash"], "version1")
        hashes.add(row["sha256"])

    rejected, chosen = Counter(), []
    for source, size in SIZES.items():
        taken = 0
        for path in candidates[source]:
            if taken == size:
                break
            row = cache[path]
            if "phash" not in row or row["format"] not in {"JPEG", "PNG", "WEBP"}:
                reason = "unreadable_or_container"
            elif row["monochrome"]:
                reason = "monochrome"
            elif min(row["width"], row["height"]) < 224:
                reason = "too_small"
            elif row["sha256"] in hashes:
                reason = "exact_duplicate"
            else:
                near = index.hit(row["phash"])
                reason = f"near_{near}" if near else None
            if reason:
                rejected[f"{source}/{reason}"] += 1
                continue
            taken += 1
            index.add(row["phash"], "selected")
            hashes.add(row["sha256"])
            real = source in REALS
            chosen.append({
                "image_id": f"{source}_{row['sha256'][:12]}", "path": path,
                "sha256": row["sha256"], "label": "real" if real else "fake",
                "binary_label": int(real), "source": source,
                "generator": "camera" if real else source, "partition": "eval2",
                "group_id": f"person_{person(path)}" if source in {"wiki", "sd15"} else row["sha256"][:16],
                "width": row["width"], "height": row["height"], "bytes": row["bytes"],
            })
        if taken != size:
            raise RuntimeError(f"{source}: only {taken} eligible images")
    keep = ("image_id", "path", "sha256", "label", "binary_label", "source",
            "generator", "group_id", "width", "height", "bytes")
    for row in first:
        partition = (
            "eval2" if row["source"] == "sdxl" and row["partition"] == "train"
            else "diagnostic" if row["partition"] == "diagnostic" else None
        )
        if partition:
            chosen.append({**{key: row[key] for key in keep}, "partition": partition})
    chosen.sort(key=lambda r: (r["partition"], r["source"], r["image_id"]))
    if output.exists():  # an interrupted build: it must match exactly
        if read_csv(output.relative_to(ROOT)) != [{k: str(v) for k, v in r.items()} for r in chosen]:
            raise RuntimeError(f"{output} differs from this build.")
    else:
        write_csv(output, chosen, list(chosen[0]))

    # Best single statistic for each generator, in the equalised view.
    def measure(row):
        with Image.open(ROOT / row["path"]) as image:
            equal, size = equalise(image)
        return row["source"], statistics(equal, size, equal.size)

    measured = {}
    with ThreadPoolExecutor(4) as pool:
        for source, values in pool.map(measure, [r for r in chosen if r["partition"] == "eval2"]):
            measured.setdefault(source, []).append(values)
    real = measured["ffhq"] + measured["wiki"]
    floors = {}
    for source in GENERATORS:
        values = {
            name: auc(np.array([m[name] for m in measured[source]]), np.array([m[name] for m in real]))
            for name in real[0]
        }
        name = max(values, key=lambda key: abs(values[key] - 0.5))
        floors[source] = {"statistic": name, "auc": round(max(values[name], 1 - values[name]), 4)}
    report = {
        "seed": SEED, "images": len(chosen),
        "counts": dict(Counter(f"{r['partition']}/{r['source']}" for r in chosen)),
        "rejected": dict(sorted(rejected.items())), "single_statistic_floor": floors,
        "manifest_sha256": sha256_file(output),
    }
    with report_path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
