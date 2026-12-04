
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

DATASET_ID = "Sowaiba01/Deepfake"
SEED = 42
SAMPLES_PER_CLASS = 150

OUTPUT_DIR = Path("data/independent_benchmark")
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"

api = HfApi()

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 5")
print("Independent Benchmark Preparation")
print("=" * 60)

repo_info = api.repo_info(
    repo_id=DATASET_ID,
    repo_type="dataset",
)

revision = repo_info.sha

print("Dataset:", DATASET_ID)
print("Revision:", revision)

files = api.list_repo_files(
    repo_id=DATASET_ID,
    repo_type="dataset",
    revision=revision,
)

rng = random.Random(SEED)
selected = []

for label in ("real", "fake"):
    candidates = sorted(
        path
        for path in files
        if path.startswith(f"{label}/")
        and Path(path).suffix.lower()
        in {".jpg", ".jpeg", ".png", ".webp"}
    )

    if len(candidates) < SAMPLES_PER_CLASS:
        raise RuntimeError(
            f"Not enough {label} images: {len(candidates)}"
        )

    sample = rng.sample(candidates, SAMPLES_PER_CLASS)

    print(f"\n{label.upper()}:")
    print("Available:", len(candidates))
    print("Selected:", len(sample))

    for path in sample:
        selected.append((label, path))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = []
seen_hashes = {}

for index, (label, source_path) in enumerate(selected, 1):
    destination_dir = OUTPUT_DIR / label
    destination_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(source_path).name
    destination = destination_dir / filename

    cached_path = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename=source_path,
        revision=revision,
    )

    with Image.open(cached_path) as image:
        image = ImageOps.exif_transpose(image)
        image.load()
        width, height = image.size

    content = Path(cached_path).read_bytes()
    sha256 = hashlib.sha256(content).hexdigest()

    if sha256 in seen_hashes:
        raise RuntimeError(
            "Duplicate image detected:\n"
            f"First: {seen_hashes[sha256]}\n"
            f"Second: {source_path}"
        )

    seen_hashes[sha256] = source_path

    if destination.exists():
        existing_hash = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        if existing_hash != sha256:
            raise RuntimeError(
                f"Existing file differs: {destination}"
            )
    else:
        destination.write_bytes(content)

    manifest.append({
        "dataset": DATASET_ID,
        "revision": revision,
        "source_path": source_path,
        "local_path": destination.as_posix(),
        "label": label,
        "sha256": sha256,
        "width": width,
        "height": height,
        "seed": SEED,
    })

    if index % 25 == 0 or index == len(selected):
        print(f"Downloaded/verified: {index}/{len(selected)}")

fieldnames = [
    "dataset",
    "revision",
    "source_path",
    "local_path",
    "label",
    "sha256",
    "width",
    "height",
    "seed",
]

with MANIFEST_PATH.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(manifest)

counts = Counter(row["label"] for row in manifest)

print("\n" + "=" * 60)
print("BENCHMARK PREPARATION COMPLETE")
print("=" * 60)
print("Real images:", counts["real"])
print("Fake images:", counts["fake"])
print("Total:", len(manifest))
print("Unique file hashes:", len(seen_hashes))
print("Manifest:", MANIFEST_PATH)
print("Dataset revision:", revision)
