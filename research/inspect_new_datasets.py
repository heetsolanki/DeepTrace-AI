
from pathlib import Path
from collections import Counter
from PIL import Image

ROOTS = {
    "Hugging Face SDXL": Path("data/raw/sdxl_faces"),
    "Kaggle Stable Diffusion": Path(
        "data/raw/kaggle_stable_diffusion"
    )
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

for name, root in ROOTS.items():
    print("\n" + "=" * 55)
    print(name)
    print("Path:", root)

    if not root.exists():
        print("Directory not found")
        continue

    images = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    print("Total images:", len(images))

    formats = Counter(
        path.suffix.lower() for path in images
    )

    print("Formats:", dict(formats))

    print("\nTop-level contents:")
    for item in sorted(root.iterdir())[:20]:
        print(" ", item.name)

    print("\nSample image details:")

    for path in images[:10]:
        try:
            with Image.open(path) as image:
                print(
                    f"  {path.relative_to(root)} "
                    f"| {image.size} | {image.mode}"
                )
        except Exception as error:
            print("  Error:", path, error)

    print("\nOther metadata files:")

    metadata = [
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".csv", ".json", ".txt", ".parquet", ".md"
        }
    ]

    for path in metadata[:20]:
        print(" ", path.relative_to(root))

print("\nInspection completed.")
