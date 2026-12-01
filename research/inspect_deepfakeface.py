
from pathlib import Path
from collections import Counter

DATASET_PATH = Path("data/raw/deepfakeface")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def inspect_dataset():
    if not DATASET_PATH.exists():
        print(f"Dataset folder not found: {DATASET_PATH}")
        return

    print("\nDEEPTRACE AI - DATASET INSPECTION")
    print("=" * 50)

    for folder in sorted(DATASET_PATH.iterdir()):
        if not folder.is_dir():
            continue

        print(f"\nFolder: {folder.name}")

        images = [
            path for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"Total images: {len(images)}")

        extensions = Counter(
            path.suffix.lower() for path in images
        )
        print(f"Image formats: {dict(extensions)}")

        print("Sample image paths:")
        for image in images[:3]:
            print(f"  {image.relative_to(DATASET_PATH)}")

    print("\nInspection completed.")

if __name__ == "__main__":
    inspect_dataset()
