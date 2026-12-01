
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import csv

DATASET_ID = "8clabs/sdxl-faces"
OUTPUT = Path("data/raw/sdxl_faces")

IMAGE_DIR = OUTPUT / "images"
MANIFEST = OUTPUT / "manifest.csv"

if IMAGE_DIR.exists() and any(IMAGE_DIR.iterdir()):
    raise RuntimeError(
        "SDXL images already exist. "
        "Remove or move the directory before reimporting."
    )

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading SDXL Faces from Hugging Face...")

dataset = load_dataset(DATASET_ID, split="train")

print("Dataset rows:", len(dataset))
print("Available columns:", dataset.column_names)

if "image" not in dataset.column_names:
    raise ValueError(
        f"Expected image column. Found: {dataset.column_names}"
    )

records = []

for index, sample in enumerate(dataset):
    image = sample["image"]

    if not isinstance(image, Image.Image):
        raise TypeError(
            f"Unexpected image type at row {index}: {type(image)}"
        )

    filename = f"sdxl_{index:05d}.png"
    destination = IMAGE_DIR / filename

    image.convert("RGB").save(destination)

    records.append({
        "filename": filename,
        "generator": "SDXL",
        "source": DATASET_ID,
        "label": "fake"
    })

    if (index + 1) % 200 == 0:
        print(f"Imported {index + 1}/{len(dataset)} images")

with MANIFEST.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["filename", "generator", "source", "label"]
    )
    writer.writeheader()
    writer.writerows(records)

print("\nSDXL IMPORT COMPLETE")
print("=" * 40)
print("Total images:", len(records))
print("Saved to:", IMAGE_DIR)
print("Manifest:", MANIFEST)
