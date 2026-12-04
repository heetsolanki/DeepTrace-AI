
from pathlib import Path
from collections import defaultdict
import random

import pandas as pd

ROOT = Path("data/ff_c23_metadata")
OUTPUT = Path("data/ff_c23_metadata/experiment7_splits.csv")
SEED = 42

def load_csv(name):
    matches = list(ROOT.rglob(f"{name}.csv"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {name}.csv, found {len(matches)}"
        )
    return pd.read_csv(matches[0])

original = load_csv("original")
deepfakes = load_csv("Deepfakes")

parent = {
    Path(path).stem: Path(path).stem
    for path in original["File Path"]
}

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for path in deepfakes["File Path"]:
    a, b = Path(path).stem.split("_")
    union(a, b)

groups = defaultdict(list)

for video_id in parent:
    groups[find(video_id)].append(video_id)

components = [
    tuple(sorted(ids))
    for ids in groups.values()
]

components.sort()

assert len(components) == 500
assert all(len(group) == 2 for group in components)

rng = random.Random(SEED)
rng.shuffle(components)

component_split = {}

for index, group in enumerate(components):
    if index < 350:
        split = "train"
    elif index < 425:
        split = "val"
    else:
        split = "test"

    component_split[group] = split

id_to_group = {
    video_id: group
    for group in components
    for video_id in group
}

rows = []

categories = [
    "original",
    "Deepfakes",
    "FaceSwap",
    "FaceShifter",
]

for category in categories:
    df = load_csv(category)

    for _, record in df.iterrows():
        path = record["File Path"]
        stem = Path(path).stem

        if category == "original":
            video_ids = [stem]
        else:
            video_ids = stem.split("_")

        groups_for_video = {
            id_to_group[video_id]
            for video_id in video_ids
        }

        if len(groups_for_video) != 1:
            raise RuntimeError(
                f"Cross-group manipulation: {path}"
            )

        group = next(iter(groups_for_video))

        rows.append({
            "file_path": path,
            "category": category,
            "label": record["Label"],
            "split": component_split[group],
            "component_id": "_".join(group),
            "frame_count": record["Frame Count"],
            "file_size_mb": record["File Size(MB)"],
        })

manifest = pd.DataFrame(rows)
manifest.to_csv(OUTPUT, index=False)

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("FF-C23 Split Manifest")
print("=" * 60)

print("\nSaved:", OUTPUT)
print("Total records:", len(manifest))

print("\nVideos per split and category:")
print(
    pd.crosstab(
        manifest["split"],
        manifest["category"]
    ).to_string()
)

print("\nUnique components per split:")
print(
    manifest.groupby("split")["component_id"]
    .nunique()
    .to_string()
)

split_groups = {
    split: set(
        manifest.loc[
            manifest["split"] == split,
            "component_id"
        ]
    )
    for split in ["train", "val", "test"]
}

assert not (split_groups["train"] & split_groups["val"])
assert not (split_groups["train"] & split_groups["test"])
assert not (split_groups["val"] & split_groups["test"])

assert len(manifest) == 4000

print("\nPASS: No component overlap between splits.")
print("PASS: All 4,000 video records accounted for.")
