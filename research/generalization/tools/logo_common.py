"""Shared helpers for the leave-one-generator-out (LOGO) evaluation data.

Read-only with respect to datasets, models and production code.
"""

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
GEN_DIR = ROOT / "research" / "generalization"
MANIFEST_DIR = GEN_DIR / "manifests"
RESULTS_DIR = GEN_DIR / "results"

RVF = "data/raw/real_vs_fake/real-vs-fake"
WIKI = "data/raw/deepfakeface/wiki/wiki"
DFF = "data/raw/deepfakeface/text2img/text2img"
KAGGLE = "data/raw/kaggle_stable_diffusion/stable-diffusion-face-dataset"
SDXL = "data/raw/sdxl_faces/images"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
GENERATORS = ("stylegan", "sd15", "sd21", "sdxl")
PHASH_LIMIT = 5


def posix(value):
    return str(value).replace("\\", "/")


def list_images(folder):
    found, pending = [], [folder]
    while pending:
        current = pending.pop()
        with os.scandir(ROOT / current) as entries:
            for entry in entries:
                child = f"{current}/{entry.name}"
                if entry.is_dir():
                    pending.append(child)
                elif Path(entry.name).suffix.lower() in EXTENSIONS:
                    found.append(child)
    return sorted(found)


def read_csv(path):
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def perceptual_hash(image):
    """Same 64-bit DCT hash as research/prepare_experiment9_holdout.py."""
    grey = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    low = cv2.dct(grey)[:8, :8]
    value = 0
    for bit in (low > np.median(low[1:, :])).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def is_monochrome(image):
    small = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.int16)
    return bool((small.max(axis=2) - small.min(axis=2)).mean() < 3.0)


def describe(relative):
    """File and pixel facts used for eligibility, duplicates and audits."""
    path = ROOT / relative
    record = {"path": relative}
    try:
        data = path.read_bytes()
        record["sha256"] = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as image:
            tables = getattr(image, "quantization", None)
            record.update(
                format=image.format,
                width=image.width,
                height=image.height,
                qsum=int(sum(tables[0])) if tables else -1,
                bytes=len(data),
                monochrome=is_monochrome(image),
                phash=f"{perceptual_hash(image):016x}",
            )
    except (OSError, ValueError) as error:
        record["error"] = str(error)[:120]
    return record


def equalise(image, side=224, quality=90, bottleneck=None):
    """Remove file-level cues: centre square, one size, one JPEG encoding."""
    image = image.convert("RGB")
    edge = min(image.size)
    left, top = (image.width - edge) // 2, (image.height - edge) // 2
    image = image.crop((left, top, left + edge, top + edge))
    if bottleneck:
        image = image.resize((bottleneck, bottleneck), Image.Resampling.LANCZOS)
    image = image.resize((side, side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB"), buffer.getbuffer().nbytes


def load_cache(path):
    cache = {}
    if Path(path).exists():
        with Path(path).open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[row["path"]] = row
    return cache
