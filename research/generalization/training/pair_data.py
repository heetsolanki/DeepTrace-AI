"""Images for Experiment 15: matched pairs, scoring views and stress tests."""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as F

from research.generalization.training.logo_data import (
    GEN, MEAN, STD, ProtocolError, equalised_jpeg, read_json, read_rows,
    sha256_bytes, sha256_file,
)

PAIRS = Path("data/generalization/pairs_v1")
SIDE = 224
VARIANTS = ("15A", "15B")


# ---------------------------------------------------------------- protocol

def load_exp15(root):
    root = Path(root)
    path = root / GEN / "configs" / "exp15.json"
    if not path.is_file():
        raise ProtocolError("Experiment 15 has no approved configuration.")
    config = read_json(path)
    if config.get("status") != "approved":
        raise ProtocolError("Experiment 15 is not approved.")
    return config, sha256_file(path)


def load_eval_rows(root, config):
    path = Path(root) / GEN / "manifests" / "eval_manifest_v2.csv"
    if sha256_file(path) != config["eval_manifest_sha256"]:
        raise ProtocolError("The version 2 evaluation list does not match the configuration.")
    return read_rows(path)


def pair_sources(rows, partition):
    """Real photos used to make pairs. Generator images are never used."""
    chosen = [r for r in rows if r["partition"] == partition and r["source"] in {"ffhq", "wiki"}]
    if partition not in {"train", "val"} or any(r["label"] != "real" for r in chosen):
        raise ProtocolError("Pairs may use only real training and validation photos.")
    return chosen


# ------------------------------------------------------------ making pairs

def centre_square(image):
    image = image.convert("RGB")
    edge = min(image.size)
    left, top = (image.width - edge) // 2, (image.height - edge) // 2
    return image.crop((left, top, left + edge, top + edge))


def pair_recipe(row, seed):
    """Base size and JPEG quality for a photo, fixed by its hash and the seed."""
    digest = hashlib.sha256(f"{seed}|{row['sha256']}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    edge = min(int(row["width"]), int(row["height"]))
    limit = 248 if row["source"] == "ffhq" else 512
    largest = min(limit, int(edge * 0.97)) // 8 * 8
    sizes = np.arange(SIDE, max(largest, SIDE) + 1, 8)
    return int(rng.choice(sizes)), int(rng.integers(75, 96))


def base_image(image, size):
    """Resample the photo so that its old JPEG grid no longer lines up."""
    square = centre_square(image)
    if size > square.width * 0.97:  # very small photos: trim, then enlarge slightly
        trim = max(1, int(square.width * 0.04))
        square = square.crop((trim, trim, square.width - trim, square.height - trim))
    return square.resize((size, size), Image.Resampling.LANCZOS)


def encode(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=2)
    return buffer.getvalue()


def pair_path(root, kind, digest):
    return Path(root) / PAIRS / kind / f"{digest}.jpg"


def load_pairs(root, partition, verify=True):
    path = Path(root) / PAIRS / "index.csv"
    if not path.is_file():
        raise FileNotFoundError("The pairs have not been made yet. Run make_pairs first.")
    rows = [r for r in read_rows(path) if r["partition"] == partition]
    if verify:
        for row in rows:
            for kind in ("real", "fake"):
                file = pair_path(root, kind, row["sha256"])
                if not file.is_file() or sha256_file(file) != row[f"{kind}_sha256"]:
                    raise ProtocolError(f"A pair image changed or is missing: {file}")
    return rows


# ------------------------------------------------------------------- views

def to_tensor(image):
    return F.normalize(F.to_tensor(image), MEAN, STD)


def open_jpeg(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def whole_view(image):
    """15A and the Experiment 13 control: the whole image at 224 pixels."""
    return to_tensor(open_jpeg(equalised_jpeg(image)))[None]


def crop_view(image):
    """15B: five 224-pixel crops at full resolution (corners and centre)."""
    square = centre_square(image)
    if square.width < SIDE:
        square = square.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    square = open_jpeg(encode(square, 90))
    return torch.stack([to_tensor(crop) for crop in F.five_crop(square, [SIDE, SIDE])])


def view_for(variant):
    return {"15A": whole_view, "15B": crop_view}[variant]


def stress(image, name):
    square = centre_square(image)
    if name == "none":
        return square
    if name == "jpeg75":
        return open_jpeg(encode(square, 75))
    if name == "half":
        side = max(1, square.width // 2)
        return square.resize((side, side), Image.Resampling.LANCZOS)
    raise ValueError(name)


# ---------------------------------------------------------------- datasets

class TrainingPairs(Dataset):
    """Returns the real and the copied image with identical random changes."""

    def __init__(self, root, rows, variant, augmentation):
        self.root, self.rows, self.variant = Path(root), rows, variant
        self.flip = augmentation["horizontal_flip"]
        jitter = transforms.ColorJitter(**augmentation["color_jitter"])
        self.jitter = (jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images = []
        for kind in ("real", "fake"):
            with Image.open(pair_path(self.root, kind, row["sha256"])) as image:
                images.append(image.convert("RGB"))
        if self.variant == "15A":
            images = [open_jpeg(equalised_jpeg(image)) for image in images]
        else:
            top, left, height, width = transforms.RandomCrop.get_params(images[0], (SIDE, SIDE))
            images = [F.crop(image, top, left, height, width) for image in images]
        if torch.rand(1).item() < self.flip:
            images = [F.hflip(image) for image in images]
        order, *factors = transforms.ColorJitter.get_params(*self.jitter)
        changes = (F.adjust_brightness, F.adjust_contrast, F.adjust_saturation)
        for step in order.tolist():
            if step < 3:
                images = [changes[step](image, factors[step]) for image in images]
        return to_tensor(images[0]), to_tensor(images[1])


class ScoredImages(Dataset):
    """Files prepared with one scoring view. Each item is crops x 3 x 224 x 224."""

    def __init__(self, paths, view, stress_name="none", hashes=None):
        self.paths, self.view = list(paths), view
        self.stress_name, self.hashes = stress_name, hashes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        data = Path(self.paths[index]).read_bytes()
        if self.hashes is not None and sha256_bytes(data) != self.hashes[index]:
            raise ProtocolError(f"Image differs from the manifest: {self.paths[index]}")
        with Image.open(io.BytesIO(data)) as image:
            upright = ImageOps.exif_transpose(image)  # phone photos may be stored sideways
            return self.view(stress(upright, self.stress_name))
