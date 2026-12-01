
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageStat
import csv
import random
import statistics

SEED = 42
SAMPLE_PER_SOURCE = 200

MANIFEST = Path("data/multigenerator/manifest.csv")
OUTPUT = Path("research/dataset_bias_audit.csv")

random.seed(SEED)

with MANIFEST.open(
    newline="", encoding="utf-8"
) as file:
    rows = list(csv.DictReader(file))

train_rows = [
    row for row in rows
    if row["split"] == "train"
]

groups = defaultdict(list)

for row in train_rows:
    groups[row["source"]].append(row)

results = []

print("DEEPTRACE AI - DATASET BIAS AUDIT")
print("=" * 65)

for source, images in sorted(groups.items()):

    selected = random.sample(
        images,
        min(SAMPLE_PER_SOURCE, len(images))
    )

    dimensions = Counter()
    formats = Counter()
    aspect_ratios = []
    brightness_values = []
    failed = 0

    for row in selected:
        path = Path(row["output_path"])

        try:
            with Image.open(path) as image:
                width, height = image.size

                dimensions[(width, height)] += 1
                formats[image.format or "UNKNOWN"] += 1
                aspect_ratios.append(width / height)

                # Measure average grayscale brightness
                # on a small thumbnail.
                gray = image.convert("L")
                gray.thumbnail((128, 128))

                brightness = ImageStat.Stat(gray).mean[0]
                brightness_values.append(brightness)

        except Exception as error:
            print(f"FAILED: {path} | {error}")
            failed += 1

    if not brightness_values:
        raise RuntimeError(
            f"No valid images for source: {source}"
        )

    result = {
        "source": source,
        "label": selected[0]["label"],
        "sampled": len(selected),
        "failed": failed,
        "common_dimensions": str(
            dimensions.most_common(3)
        ),
        "formats": str(dict(formats)),
        "mean_aspect_ratio": round(
            statistics.mean(aspect_ratios), 3
        ),
        "mean_brightness": round(
            statistics.mean(brightness_values), 2
        ),
        "brightness_std": round(
            statistics.pstdev(brightness_values), 2
        )
    }

    results.append(result)

    print(f"\nSOURCE: {source}")
    print("Label:", result["label"])
    print("Sampled:", result["sampled"])
    print("Dimensions:", result["common_dimensions"])
    print("Formats:", result["formats"])
    print("Mean aspect ratio:", result["mean_aspect_ratio"])
    print("Mean brightness:", result["mean_brightness"])
    print("Brightness std:", result["brightness_std"])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nAUDIT COMPLETE")
print("Saved to:", OUTPUT)
