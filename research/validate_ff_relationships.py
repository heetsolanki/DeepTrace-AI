
from pathlib import Path
from collections import Counter
import re

import pandas as pd

ROOT = Path("data/ff_c23_metadata")
CATEGORIES = ["Deepfakes", "FaceSwap", "FaceShifter"]

def find_csv(name):
    matches = list(ROOT.rglob(f"{name}.csv"))
    if not matches:
        raise FileNotFoundError(f"{name}.csv not found")
    return matches[0]

original = pd.read_csv(find_csv("original"))

original_ids = {
    Path(p).stem
    for p in original["File Path"]
}

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("FF-C23 Source Relationship Validation")
print("=" * 60)

print("\nOriginal videos:", len(original_ids))

category_pairs = {}

for category in CATEGORIES:
    df = pd.read_csv(find_csv(category))

    pairs = []
    invalid = []
    missing_originals = []

    for path in df["File Path"]:
        stem = Path(path).stem

        match = re.fullmatch(
            r"(\d{3})_(\d{3})",
            stem
        )

        if not match:
            invalid.append(path)
            continue

        source_id, target_id = match.groups()

        pairs.append((source_id, target_id))

        for video_id in (source_id, target_id):
            if video_id not in original_ids:
                missing_originals.append(video_id)

    category_pairs[category] = set(pairs)

    print(f"\n{category}")
    print("Videos:", len(df))
    print("Valid filename patterns:", len(pairs))
    print("Invalid filename patterns:", len(invalid))
    print("Missing original references:", len(missing_originals))
    print("Unique pairs:", len(set(pairs)))

    if invalid:
        print("Invalid examples:", invalid[:5])

    if missing_originals:
        print(
            "Missing references:",
            sorted(set(missing_originals))[:10]
        )

print("\nPair overlap across categories:")

for i, first in enumerate(CATEGORIES):
    for second in CATEGORIES[i + 1:]:
        overlap = (
            category_pairs[first]
            & category_pairs[second]
        )

        print(
            f"{first} vs {second}:",
            len(overlap),
            "shared pairs"
        )

print("\nValidation complete.")
