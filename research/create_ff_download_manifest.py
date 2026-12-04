
from pathlib import Path
import random
import pandas as pd

SOURCE = Path("data/ff_c23_metadata/experiment7_splits.csv")
OUTPUT = Path("data/ff_c23_metadata/experiment7_download_manifest.csv")

SEED = 42
TRAIN_COMPONENTS = 100
VAL_COMPONENTS = 20

df = pd.read_csv(SOURCE)

required = {
    "file_path", "category", "label",
    "split", "component_id", "file_size_mb"
}
assert required.issubset(df.columns)

rng = random.Random(SEED)
selected_components = {}

for split, count in [
    ("train", TRAIN_COMPONENTS),
    ("val", VAL_COMPONENTS),
]:
    components = sorted(
        df.loc[df["split"] == split, "component_id"].unique()
    )

    if len(components) < count:
        raise RuntimeError(
            f"Not enough components in {split}"
        )

    selected_components[split] = set(
        rng.sample(components, count)
    )

selected = df[
    (
        (df["split"] == "train")
        & df["component_id"].isin(
            selected_components["train"]
        )
    )
    |
    (
        (df["split"] == "val")
        & df["component_id"].isin(
            selected_components["val"]
        )
    )
].copy()

selected = selected.sort_values(
    ["split", "component_id", "category", "file_path"]
).reset_index(drop=True)

assert len(selected) == 960
assert not (selected["split"] == "test").any()
assert selected["file_path"].is_unique

selected["kaggle_path"] = (
    "FaceForensics++_C23/" + selected["file_path"]
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
selected.to_csv(OUTPUT, index=False)

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("FF-C23 Download Manifest")
print("=" * 60)

print("\nSaved:", OUTPUT)

print("\nVideos selected:")
print(
    pd.crosstab(
        selected["split"],
        selected["category"]
    ).to_string()
)

print("\nEstimated download size:")
print(
    f"{selected['file_size_mb'].sum() / 1024:.2f} GB"
)

print("\nComponents:")
print(
    selected.groupby("split")["component_id"]
    .nunique()
    .to_string()
)

print("\nPASS: No test videos selected.")
print("PASS: 960 videos selected.")
