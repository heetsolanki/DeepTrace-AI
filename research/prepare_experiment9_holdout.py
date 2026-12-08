import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DFF_ROOT = ROOT / "data" / "raw" / "deepfakeface"
REAL_ROOT = DFF_ROOT / "wiki" / "wiki"
FAKE_ROOT = DFF_ROOT / "text2img" / "text2img"
MULTIGENERATOR_MANIFEST = ROOT / "data" / "multigenerator" / "manifest.csv"
FINETUNING_MANIFEST = ROOT / "data" / "finetuning" / "manifest.csv"
FF_MANIFEST = ROOT / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
OUTPUT = ROOT / "research" / "experiment9_holdout_manifest.csv"

PAIR_COUNT = 1000
SEED = 9001
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def image_map(folder):
    return {
        path.relative_to(folder).as_posix().casefold(): path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    }


def absolute_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def pair_key(path, source_root):
    try:
        return path.resolve().relative_to(source_root.resolve()).as_posix().casefold()
    except ValueError:
        return None


def identity_id(key):
    return Path(key).stem.split("_", maxsplit=1)[0].casefold()


def read_used_keys():
    used = set()

    for manifest_path in (MULTIGENERATOR_MANIFEST, FINETUNING_MANIFEST):
        with manifest_path.open(
            newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                path = absolute_path(row["original_path"])
                key = pair_key(path, REAL_ROOT)
                if key is None:
                    key = pair_key(path, FAKE_ROOT)
                if key is not None:
                    used.add(key)

    return used


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_paths():
    paths = set()

    with MULTIGENERATOR_MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            if row["split"] not in {"train", "valid"}:
                continue
            path = absolute_path(row["output_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.add(path.resolve())

    with FF_MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            if (
                row["split"] not in {"train", "val"}
                or int(row["crop_width"]) < 96
                or int(row["crop_height"]) < 96
                or int(row["face_count"]) != 1
            ):
                continue
            path = absolute_path(row["image_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.add(path.resolve())
            frame_path = absolute_path(row["original_frame"])
            if not frame_path.is_file():
                raise FileNotFoundError(frame_path)
            paths.add(frame_path.resolve())

    return paths


def perceptual_hash(path):
    with Image.open(path) as source:
        image = np.asarray(
            source.convert("L").resize(
                (32, 32), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )

    low_frequencies = cv2.dct(image)[:8, :8]
    median = np.median(low_frequencies[1:, :])
    value = 0
    for bit in (low_frequencies > median).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def is_near_duplicate(candidate_hash, known_hashes):
    return any(
        (candidate_hash ^ known_hash).bit_count() <= 5
        for known_hash in known_hashes
    )


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists; refusing to replace the holdout."
        )

    real_images = image_map(REAL_ROOT)
    fake_images = image_map(FAKE_ROOT)
    matched_keys = sorted(real_images.keys() & fake_images.keys())
    if not matched_keys:
        raise RuntimeError("No matched DeepFakeFace image pairs found.")

    identity_counts = Counter(identity_id(key) for key in matched_keys)
    if max(identity_counts.values()) != 1:
        raise RuntimeError(
            "The filename identity key is not unique; "
            "a stronger identity grouping is required."
        )

    used_keys = read_used_keys()
    used_identities = {identity_id(key) for key in used_keys}
    candidates = [
        key for key in matched_keys
        if key not in used_keys
        and identity_id(key) not in used_identities
    ]
    if len(candidates) < PAIR_COUNT:
        raise RuntimeError(
            f"Need {PAIR_COUNT} unused paired identities, "
            f"found {len(candidates)}."
        )

    known_paths = training_paths()
    known_hashes = set()
    known_phashes = []
    for path in known_paths:
        known_hashes.add(sha256(path))
        known_phashes.append(perceptual_hash(path))

    rng = random.Random(SEED)
    rng.shuffle(candidates)

    selected = []
    selected_hashes = set()
    selected_phashes = []
    for key in candidates:
        real_path = real_images[key]
        fake_path = fake_images[key]
        real_hash = sha256(real_path)
        fake_hash = sha256(fake_path)
        real_phash = perceptual_hash(real_path)
        fake_phash = perceptual_hash(fake_path)

        if (
            real_hash in known_hashes
            or fake_hash in known_hashes
            or real_hash in selected_hashes
            or fake_hash in selected_hashes
            or real_hash == fake_hash
            or is_near_duplicate(real_phash, known_phashes)
            or is_near_duplicate(fake_phash, known_phashes)
            or is_near_duplicate(real_phash, selected_phashes)
            or is_near_duplicate(fake_phash, selected_phashes)
        ):
            continue

        selected.append((key, real_path, fake_path, real_hash, fake_hash))
        selected_hashes.update((real_hash, fake_hash))
        selected_phashes.extend((real_phash, fake_phash))
        if len(selected) == PAIR_COUNT:
            break

    if len(selected) != PAIR_COUNT:
        raise RuntimeError(
            f"Only selected {len(selected)} exact-hash-disjoint pairs."
        )

    fieldnames = [
        "pair_key",
        "identity_id",
        "real_path",
        "fake_path",
        "real_sha256",
        "fake_sha256",
        "seed",
    ]
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for key, real_path, fake_path, real_hash, fake_hash in selected:
            writer.writerow({
                "pair_key": key,
                "identity_id": identity_id(key),
                "real_path": real_path.relative_to(ROOT).as_posix(),
                "fake_path": fake_path.relative_to(ROOT).as_posix(),
                "real_sha256": real_hash,
                "fake_sha256": fake_hash,
                "seed": SEED,
            })

    print("Matched DFF pairs:", len(matched_keys))
    print("Previously used pair identities:", len(used_identities))
    print("Unused pair identities:", len(candidates))
    print("Final test pairs:", len(selected))
    print("Final test images:", len(selected) * 2)
    print("Exact or pHash (<=5) overlaps with E9 train/validation inputs: 0")
    print("Holdout manifest:", OUTPUT)


if __name__ == "__main__":
    main()
