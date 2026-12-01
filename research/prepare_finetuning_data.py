
from pathlib import Path
from collections import defaultdict
import csv
import random
import shutil

SEED = 42
random.seed(SEED)

ROOT = Path("data/raw")
ORIGINAL = ROOT / "real_vs_fake" / "real-vs-fake"
DFF = ROOT / "deepfakeface"

OUTPUT = Path("data/finetuning")
MANIFEST = OUTPUT / "manifest.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def collect_images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

def sample_images(folder, count):
    images = collect_images(folder)
    if len(images) < count:
        raise ValueError(
            f"Need {count} images, found {len(images)} in {folder}"
        )
    return random.sample(images, count)

def copy_images(images, split, label, source, records):
    destination = OUTPUT / split / label
    destination.mkdir(parents=True, exist_ok=True)

    for index, image in enumerate(images):
        filename = f"{source}_{index:06d}{image.suffix.lower()}"
        target = destination / filename
        shutil.copy2(image, target)

        records.append({
            "split": split,
            "label": label,
            "source": source,
            "original_path": str(image),
            "output_path": str(target)
        })

def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. "
            "Move or rename it before running this script."
        )

    records = []

    # Original dataset: training samples only
    original_real = sample_images(
        ORIGINAL / "train" / "real", 2000
    )
    original_fake = sample_images(
        ORIGINAL / "train" / "fake", 2000
    )

    # DeepFakeFace: match real/fake files by relative path
    wiki_root = DFF / "wiki" / "wiki"
    fake_root = DFF / "text2img" / "text2img"

    wiki_files = {
        str(p.relative_to(wiki_root)): p
        for p in collect_images(wiki_root)
    }

    fake_files = {
        str(p.relative_to(fake_root)): p
        for p in collect_images(fake_root)
    }

    paired_keys = sorted(set(wiki_files) & set(fake_files))
    print("Matched DFF pairs:", len(paired_keys))

    if len(paired_keys) < 5000:
        raise ValueError("Not enough matched DFF pairs.")

    random.shuffle(paired_keys)

    train_keys = paired_keys[:3000]
    valid_keys = paired_keys[3000:4000]
    test_keys = paired_keys[4000:5000]

    # Original training images
    copy_images(
        original_real, "train", "real", "original_real", records
    )
    copy_images(
        original_fake, "train", "fake", "original_fake", records
    )

    # DFF splits
    for split, keys in [
        ("train", train_keys),
        ("valid", valid_keys),
        ("test", test_keys)
    ]:
        copy_images(
            [wiki_files[k] for k in keys],
            split, "real", "dff_wiki", records
        )
        copy_images(
            [fake_files[k] for k in keys],
            split, "fake", "dff_text2img", records
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split", "label", "source",
                "original_path", "output_path"
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nDATASET PREPARATION COMPLETE")
    print("=" * 45)

    for split in ["train", "valid", "test"]:
        for label in ["real", "fake"]:
            count = sum(
                1 for r in records
                if r["split"] == split and r["label"] == label
            )
            print(f"{split}/{label}: {count}")

    print("\nTotal images:", len(records))
    print("Manifest:", MANIFEST)

if __name__ == "__main__":
    main()
