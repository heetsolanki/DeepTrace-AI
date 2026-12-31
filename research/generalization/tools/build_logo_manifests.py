"""Build the frozen LOGO image manifest. Selects files; trains nothing.

Order is decided by SHA-256 of "<seed>|<path or identity>", so it does not
depend on a random-number library version. Every image already opened as test
data is excluded, together with its near-duplicates.

    python research/generalization/tools/build_logo_manifests.py --cache C:/temp/logo.jsonl

The scan can be stopped and restarted; finished files stay in the cache.
"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from logo_common import (
    DFF, KAGGLE, MANIFEST_DIR, PHASH_LIMIT, RVF, SDXL, WIKI, describe,
    list_images, load_cache, posix, read_csv, sha256_file, write_csv,
)

SEED = 20270101
SIZES = {
    "stylegan": {"train": 1100, "val": 100, "eval": 300},
    "sd15": {"train": 1100, "val": 100, "eval": 300},
    "sd21": {"train": 1100, "val": 100, "eval": 300},
    "sdxl": {"train": 1100, "val": 100, "eval": 300},
    "ffhq": {"train": 1650, "val": 150, "eval": 600},
    "wiki": {"train": 1650, "val": 150, "eval": 600},
    "sd15_kaggle": {"diagnostic": 300},
    "sdxl_kaggle": {"diagnostic": 300},
    "ff_original": {"diagnostic": 200},
}
GENERATOR = {
    "stylegan": "stylegan", "sd15": "sd15", "sd21": "sd21", "sdxl": "sdxl",
    "sd15_kaggle": "sd15", "sdxl_kaggle": "sdxl",
}
ORIGIN = {
    "stylegan": "real_vs_fake", "ffhq": "real_vs_fake",
    "sd15": "deepfakeface", "wiki": "deepfakeface",
    "sd21": "tobecwb_kaggle", "sd15_kaggle": "tobecwb_kaggle",
    "sdxl_kaggle": "tobecwb_kaggle", "sdxl": "8clabs_hf",
    "ff_original": "ff_c23",
}
MIN_SIDE = 224
OVERSAMPLE = 1.3


def rank(name, value):
    return hashlib.sha256(f"{SEED}|{name}|{value}".encode()).hexdigest()


def ordered(name, values):
    return sorted(values, key=lambda value: rank(name, value))


def person(path):
    return Path(path).stem.split("_", 1)[0].casefold()


def opened_test_images():
    """Every still image that has ever been scored as test data."""
    opened = {}

    def add(paths, reason):
        for path in paths:
            opened.setdefault(posix(path), reason)

    add(list_images(f"{RVF}/test"), "real_vs_fake_test")
    for row in read_csv("data/finetuning/manifest.csv"):
        if row["split"] == "test":
            add([row["original_path"]], "finetuning_test")
    for row in read_csv("data/multigenerator/manifest.csv"):
        if row["split"] == "test":
            add([row["original_path"]], "multigenerator_test")
    for row in read_csv("research/experiment9_holdout_manifest.csv"):
        add([row["real_path"], row["fake_path"]], "experiment9_holdout")
    for row in read_csv(
        "research/experiment12/manifests/exp12_image_regression_cohort.csv"
    ):
        add([row["local_relative_path"]], "experiment12_image_cohort")
    for folder in ("independent_benchmark", "external_test", "inference_tests"):
        add(list_images(f"data/{folder}"), folder)
    return opened


def ff_originals():
    """One frame per authentic video from the historical FF training split."""
    first = {}
    for row in read_csv("data/ff_c23_metadata/experiment7_faces.csv"):
        if row["split"] == "train" and row["category"] == "original":
            path = posix(row["original_frame"])
            first.setdefault(row["source_video"], path)
            first[row["source_video"]] = min(first[row["source_video"]], path)
    return list(first.values())


def candidate_lists(opened):
    opened_people = {
        person(path) for path in opened
        if path.startswith((WIKI, DFF))
    }
    keys = [
        path[len(WIKI) + 1:] for path in list_images(WIKI)
        if person(path) not in opened_people
    ]
    keys = ordered("dff", keys)
    # Disjoint people per partition; a real photo and the image generated from
    # that person's prompt always stay in the same partition.
    cuts, start, people = {}, 0, SIZES["wiki"]
    for part in ("eval", "val", "train"):
        count = int(people[part] * OVERSAMPLE) + 20
        cuts[part] = keys[start:start + count]
        start += count

    def fresh(folder):
        return [p for p in list_images(folder) if p not in opened]

    result = {
        "wiki": {part: [f"{WIKI}/{k}" for k in v] for part, v in cuts.items()},
        "sd15": {part: [f"{DFF}/{k}" for k in v] for part, v in cuts.items()},
    }
    for source, label in (("stylegan", "fake"), ("ffhq", "real")):
        valid = ordered(source, fresh(f"{RVF}/valid/{label}"))
        train = ordered(source, fresh(f"{RVF}/train/{label}"))
        result[source] = {
            "eval": valid[:900], "val": valid[900:1200], "train": train[:2400],
        }
    for source, folder in (("sd21", f"{KAGGLE}/768"), ("sdxl", SDXL)):
        pool = ordered(source, fresh(folder))
        result[source] = {"eval": pool, "val": pool, "train": pool}
    for source, folder in (
        ("sd15_kaggle", f"{KAGGLE}/512"), ("sdxl_kaggle", f"{KAGGLE}/1024"),
    ):
        result[source] = {"diagnostic": ordered(source, fresh(folder))[:420]}
    result["ff_original"] = {"diagnostic": ordered("ff", ff_originals())}
    return result


def scan(paths, cache_path):
    cache = load_cache(cache_path)
    todo = [path for path in paths if path not in cache]
    print(f"Files to scan: {len(todo)} (cached: {len(paths) - len(todo)})", flush=True)
    with Path(cache_path).open("a", encoding="utf-8") as file:
        with ThreadPoolExecutor(8) as pool:
            for start in range(0, len(todo), 200):
                for row in pool.map(describe, todo[start:start + 200]):
                    cache[row["path"]] = row
                    file.write(json.dumps(row) + "\n")
                file.flush()
    return cache


class NearIndex:
    def __init__(self):
        self.values, self.names = [], []

    def add(self, phash, name):
        self.values.append(int(phash, 16))
        self.names.append(name)
        self.array = None

    def hit(self, phash):
        if not self.values:
            return None
        if self.array is None or len(self.array) != len(self.values):
            self.array = np.array(self.values, dtype=np.uint64)
        delta = np.bitwise_xor(self.array, np.uint64(int(phash, 16)))
        bits = np.unpackbits(delta.view(np.uint8)).reshape(-1, 64).sum(axis=1)
        nearest = int(bits.argmin())
        return self.names[nearest] if bits[nearest] <= PHASH_LIMIT else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, help="scan cache, outside the repo")
    args = parser.parse_args()
    output = MANIFEST_DIR / "logo_manifest_v1.csv"
    if output.exists():
        raise FileExistsError(f"{output} exists; frozen manifests are not replaced.")

    opened = opened_test_images()
    candidates = candidate_lists(opened)
    needed = set(opened)
    for parts in candidates.values():
        for paths in parts.values():
            needed.update(paths)
    cache = scan(sorted(needed), args.cache)

    index, hashes = NearIndex(), {}
    for path in opened:
        row = cache[path]
        if "phash" in row:
            index.add(row["phash"], f"opened:{opened[path]}")
            hashes[row["sha256"]] = "opened"

    rejected, chosen, used = Counter(), [], set()
    # Evaluation images are picked first, then validation, then training, so
    # any near-duplicate conflict removes the training copy.
    for part in ("eval", "diagnostic", "val", "train"):
        for source, sizes in SIZES.items():
            if part not in sizes:
                continue
            taken = []
            for path in candidates[source][part]:
                if len(taken) == sizes[part]:
                    break
                if path in used:
                    continue
                row = cache[path]
                reason = None
                if "phash" not in row:
                    reason = "unreadable"
                elif row["format"] not in {"JPEG", "PNG", "WEBP"}:
                    reason = "container"
                elif row["monochrome"]:
                    reason = "monochrome"
                elif min(row["width"], row["height"]) < MIN_SIDE:
                    reason = "too_small"
                elif row["sha256"] in hashes:
                    reason = "exact_duplicate"
                else:
                    near = index.hit(row["phash"])
                    if near:
                        reason = (
                            "near_opened_test" if near.startswith("opened")
                            else "near_selected"
                        )
                if reason:
                    rejected[(source, part, reason)] += 1
                    used.add(path)
                    continue
                used.add(path)
                taken.append(row)
                index.add(row["phash"], f"{source}:{part}")
                hashes[row["sha256"]] = source
            if len(taken) != sizes[part]:
                raise RuntimeError(f"{source}/{part}: only {len(taken)} eligible")
            for row in taken:
                fake = source in GENERATOR
                chosen.append({
                    "image_id": f"{source}_{row['sha256'][:12]}",
                    "path": row["path"], "sha256": row["sha256"],
                    "label": "fake" if fake else "real",
                    "binary_label": 0 if fake else 1,
                    "source": source, "generator": GENERATOR.get(source, "camera"),
                    "origin": ORIGIN[source], "partition": part,
                    "group_id": (
                        f"person_{person(row['path'])}"
                        if source in {"wiki", "sd15"} else row["sha256"][:16]
                    ),
                    "format": row["format"], "width": row["width"],
                    "height": row["height"], "qsum": row["qsum"],
                    "bytes": row["bytes"], "phash": row["phash"],
                })

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    chosen.sort(key=lambda r: (r["partition"], r["source"], r["image_id"]))
    write_csv(output, chosen, list(chosen[0]))
    opened_path = MANIFEST_DIR / "opened_test_images_v1.csv"
    write_csv(
        opened_path,
        [{"path": p, "reason": r, "sha256": cache[p].get("sha256", "")}
         for p, r in sorted(opened.items())],
        ["path", "reason", "sha256"],
    )
    report = {
        "seed": SEED, "sizes": SIZES, "phash_limit": PHASH_LIMIT,
        "min_side": MIN_SIDE, "images": len(chosen),
        "opened_test_images_excluded": len(opened),
        "rejected": {"/".join(k): v for k, v in sorted(rejected.items())},
        "manifest_sha256": sha256_file(output),
        "opened_list_sha256": sha256_file(opened_path),
    }
    (MANIFEST_DIR / "logo_manifest_v1.report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
