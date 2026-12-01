
from pathlib import Path
from collections import Counter

ROOT = Path(
    "data/raw/kaggle_stable_diffusion/"
    "stable-diffusion-face-dataset"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

print("DEEPTRACE AI - KAGGLE DATASET INSPECTION")
print("=" * 60)

if not ROOT.exists():
    raise FileNotFoundError(ROOT)

print("\nDATASET README")
print("-" * 60)

readme = ROOT / "README.md"

if readme.exists():
    print(readme.read_text(encoding="utf-8", errors="replace")[:12000])
else:
    print("README not found")

print("\nFOLDER STRUCTURE AND IMAGE COUNTS")
print("-" * 60)

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir():
        continue

    images = [
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    ]

    print(f"\n{folder.name}: {len(images)} images")

    for subfolder in sorted(folder.iterdir()):
        if not subfolder.is_dir():
            continue

        count = sum(
            1 for path in subfolder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        )

        print(f"  {subfolder.name}: {count}")

print("\nDUPLICATE FILENAMES")
print("-" * 60)

all_images = [
    path for path in ROOT.rglob("*")
    if path.is_file()
    and path.suffix.lower() in EXTENSIONS
]

filename_counts = Counter(
    path.name.lower() for path in all_images
)

duplicates = {
    name: count
    for name, count in filename_counts.items()
    if count > 1
}

print("Total images:", len(all_images))
print("Unique filenames:", len(filename_counts))
print("Repeated filenames:", len(duplicates))

print("\nSample repeated filenames:")
for name, count in list(duplicates.items())[:15]:
    print(f"  {name}: {count} copies")

print("\nINSPECTION COMPLETE")
