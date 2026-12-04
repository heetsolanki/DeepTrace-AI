
from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path
import pandas as pd

DATASET_ID = "Sowaiba01/Deepfake"

api = HfApi()

revision = api.repo_info(
    repo_id=DATASET_ID,
    repo_type="dataset"
).sha

files = api.list_repo_files(
    repo_id=DATASET_ID,
    repo_type="dataset",
    revision=revision
)

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("DeepGuard Dataset Validation")
print("=" * 60)

print("\nDataset revision:", revision)

# Read dataset documentation
readme_path = hf_hub_download(
    repo_id=DATASET_ID,
    repo_type="dataset",
    filename="README.md",
    revision=revision
)

print("\nDATASET README:")
print(Path(readme_path).read_text(
    encoding="utf-8"
)[:12000])

# Find CSV metadata files
csv_files = [
    file for file in files
    if file.lower().endswith(".csv")
]

print("\nCSV files:", csv_files)

for filename in csv_files:
    path = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename=filename,
        revision=revision
    )

    df = pd.read_csv(path)

    print(f"\nMetadata file: {filename}")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

print("\nInspection complete.")
