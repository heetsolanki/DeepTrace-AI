
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd

ROOT = Path("data/ff_c23_metadata")

def load_csv(name):
    matches = list(ROOT.rglob(f"{name}.csv"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {name}.csv, found {len(matches)}"
        )
    return pd.read_csv(matches[0])

original = load_csv("original")
deepfakes = load_csv("Deepfakes")

original_ids = {
    Path(p).stem
    for p in original["File Path"]
}

parent = {video_id: video_id for video_id in original_ids}

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

pairs = []

for path in deepfakes["File Path"]:
    a, b = Path(path).stem.split("_")
    union(a, b)
    pairs.append((a, b))

components = defaultdict(set)

for video_id in original_ids:
    components[find(video_id)].add(video_id)

component_sizes = sorted(
    (len(ids) for ids in components.values()),
    reverse=True
)

pair_counts = Counter()

for a, b in pairs:
    pair_counts[find(a)] += 1

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("Source-Video Connectivity Analysis")
print("=" * 60)

print("\nOriginal videos:", len(original_ids))
print("Manipulation pairs:", len(pairs))
print("Connected components:", len(components))

print("\nLargest component sizes:")
print(component_sizes[:20])

print("\nLargest component pair counts:")
print(sorted(pair_counts.values(), reverse=True)[:20])

print("\nIsolated original videos:")
print(sum(size == 1 for size in component_sizes))

print("\nComponent size distribution:")
for size, count in sorted(
    Counter(component_sizes).items()
):
    print(f"  {size} original IDs: {count} components")

largest = component_sizes[0]
print(
    "\nPercentage in largest component:",
    f"{100 * largest / len(original_ids):.2f}%"
)

print("\nAnalysis complete.")
