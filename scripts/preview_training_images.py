
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import random
import math

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "Finetuning - Real": ROOT / "data/finetuning/train/real",
    "Finetuning - Fake": ROOT / "data/finetuning/train/fake",
    "FF-C23 - Original": ROOT / "data/ff_c23_faces/train/original",
    "FF-C23 - Deepfakes": ROOT / "data/ff_c23_faces/train/Deepfakes",
}

OUTPUT = ROOT / "data/training_preview.jpg"

THUMB_SIZE = (200, 200)
SAMPLES_PER_DATASET = 4
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}

random.seed(42)

rows = []
for label, folder in DATASETS.items():
    files = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED
    ] if folder.exists() else []

    selected = random.sample(
        files, min(SAMPLES_PER_DATASET, len(files))
    )

    rows.append((label, selected))

cell_width = 220
cell_height = 250
label_width = 170

canvas = Image.new(
    "RGB",
    (label_width + cell_width * SAMPLES_PER_DATASET,
     cell_height * len(rows)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for row_index, (label, files) in enumerate(rows):
    y = row_index * cell_height

    draw.text((10, y + 20), label, fill="black")

    for col_index, path in enumerate(files):
        try:
            with Image.open(path) as img:
                thumb = ImageOps.contain(
                    img.convert("RGB"), THUMB_SIZE
                )

            x = label_width + col_index * cell_width
            canvas.paste(thumb, (x, y + 10))

            draw.text(
                (x, y + 215),
                path.name[:25],
                fill="black"
            )

        except Exception as error:
            print(f"Skipped {path}: {error}")

canvas.save(OUTPUT, quality=90)
print(f"Preview saved to: {OUTPUT}")
