
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "Sowaiba01/Deepfake"
REVISION = "d8b189507fc026b3e0c794a06c318cb13d0c8743"

manifest_path = (
    ROOT / "data/independent_benchmark/manifest.csv"
)

metadata_path = hf_hub_download(
    repo_id=DATASET_ID,
    repo_type="dataset",
    filename="metadata.csv",
    revision=REVISION,
)

manifest = pd.read_csv(manifest_path)
metadata = pd.read_csv(metadata_path)

fake_paths = set(metadata["fake_file"].dropna())
real_paths = set(metadata["real_file"].dropna())

print("=" * 60)
print("DEEPTRACE AI - DEEPGUARD PAIR VALIDATION")
print("=" * 60)

print("Metadata pairs:", len(metadata))

for label, known_paths in [
    ("fake", fake_paths),
    ("real", real_paths),
]:
    subset = manifest[manifest["label"] == label]

    matched = subset["source_path"].isin(known_paths)

    print(f"\n{label.upper()}:")
    print("Selected:", len(subset))
    print("Found in metadata:", int(matched.sum()))
    print("Missing metadata:", int((~matched).sum()))

    if (~matched).any():
        print("Unmatched paths:")
        print(
            subset.loc[
                ~matched, "source_path"
            ].to_string(index=False)
        )

selected_fake = set(
    manifest.loc[
        manifest["label"] == "fake",
        "source_path",
    ]
)

selected_real = set(
    manifest.loc[
        manifest["label"] == "real",
        "source_path",
    ]
)

complete_pairs = metadata[
    metadata["fake_file"].isin(selected_fake)
    & metadata["real_file"].isin(selected_real)
]

print("\nComplete real/fake pairs selected:",
      len(complete_pairs))

print("\nUnique source identities:",
      metadata["source_identity"].nunique())

print("Unique target faces:",
      metadata["target_face"].nunique())

print("\nValidation complete.")
