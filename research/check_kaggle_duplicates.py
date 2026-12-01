
from pathlib import Path
from PIL import Image
import hashlib
from collections import defaultdict

ROOT = Path(
    "data/raw/kaggle_stable_diffusion/"
    "stable-diffusion-face-dataset"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    path for path in ROOT.rglob("*")
    if path.is_file()
    and path.suffix.lower() in EXTENSIONS
]

print("DEEPTRACE AI - DUPLICATE ANALYSIS")
print("=" * 55)
print("Total images:", len(images))

hash_groups = defaultdict(list)
filename_groups = defaultdict(list)

for path in images:
    filename_groups[path.name.lower()].append(path)

    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((64, 64))

        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        hash_groups[digest].append(path)

exact_duplicates = [
    paths for paths in hash_groups.values()
    if len(paths) > 1
]

repeated_names = [
    paths for paths in filename_groups.values()
    if len(paths) > 1
]

print("\nIdentical resized pixel hashes:")
print(len(exact_duplicates))

print("\nRepeated filename groups:")
print(len(repeated_names))

print("\nSample repeated filename comparisons:")

for group in repeated_names[:10]:
    print("\nFilename:", group[0].name)

    for path in group:
        with Image.open(path) as image:
            print(
                f"  {path.relative_to(ROOT)} "
                f"| size={image.size}"
            )

print("\nANALYSIS COMPLETE")
