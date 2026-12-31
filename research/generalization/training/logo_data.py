"""Data access and leakage guards for the leave-one-generator-out runs."""

import csv
import hashlib
import io
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[3]
GEN = Path("research/generalization")
CACHE = Path("data/generalization/cache")
CLASS_TO_IDX = {"fake": 0, "real": 1}
CACHED_VIEWS = {"eq224": None, "eq_strict": 160}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ProtocolError(RuntimeError):
    """A frozen rule of the evaluation protocol would be broken."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Create a JSON file. Existing files are never replaced."""
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_protocol(root):
    """Return the approved protocol and the manifest it pins."""
    root = Path(root)
    protocol = read_json(root / GEN / "configs" / "logo_protocol_v1.json")
    if protocol.get("status") != "approved":
        raise ProtocolError("The evaluation protocol is not approved.")
    manifest = root / protocol["manifest"]
    if sha256_file(manifest) != protocol["manifest_sha256"]:
        raise ProtocolError(f"Manifest hash does not match the protocol: {manifest}")
    rows = read_rows(manifest)
    for row in rows:
        if CLASS_TO_IDX[row["label"]] != int(row["binary_label"]):
            raise ProtocolError(f"Wrong class mapping for {row['image_id']}")
    return protocol, rows


def fold_rows(protocol, rows, fold):
    """Training and validation rows for a fold, without its hidden generator."""
    hidden = protocol["folds"][fold]
    train = [r for r in rows if r["partition"] == "train" and r["generator"] != hidden]
    val = [r for r in rows if r["partition"] == "val" and r["generator"] != hidden]
    assert_fold_is_clean(protocol, train, val, fold)
    return train, val


def assert_fold_is_clean(protocol, train, val, fold):
    hidden = protocol["folds"][fold]
    known = {g for g in protocol["folds"].values() if g != hidden}
    for name, part in (("train", train), ("val", val)):
        if any(r["generator"] == hidden for r in part):
            raise ProtocolError(f"Hidden generator {hidden} reached {name}.")
        if any(r["partition"] != name for r in part):
            raise ProtocolError(f"Images from another partition reached {name}.")
        if {r["generator"] for r in part} != known | {"camera"}:
            raise ProtocolError(f"Unexpected sources in {name} for fold {fold}.")
        fakes = sum(r["label"] == "fake" for r in part)
        if fakes * 2 != len(part):
            raise ProtocolError(f"{name} is not balanced for fold {fold}.")
    for key in ("sha256", "group_id"):
        if {r[key] for r in train} & {r[key] for r in val}:
            raise ProtocolError(f"Train and validation share a {key}.")


def equalised_jpeg(image, bottleneck=None, side=224, quality=90):
    """JPEG bytes for the equalised view (same steps as tools/logo_common.py)."""
    image = image.convert("RGB")
    edge = min(image.size)
    left, top = (image.width - edge) // 2, (image.height - edge) // 2
    image = image.crop((left, top, left + edge, top + edge))
    if bottleneck:
        image = image.resize((bottleneck, bottleneck), Image.Resampling.LANCZOS)
    image = image.resize((side, side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=2)
    return buffer.getvalue()


def cache_file(root, view, row):
    return Path(root) / CACHE / view / f"{row['sha256']}.jpg"


def load_cache_index(root, view):
    path = Path(root) / CACHE / view / "index.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Cache is missing: {path}. Run prepare_cache first.")
    return {row["sha256"]: row["cached_sha256"] for row in read_rows(path)}


def verify_cache(root, view, rows):
    index = load_cache_index(root, view)
    for row in rows:
        path = cache_file(root, view, row)
        if index.get(row["sha256"]) != sha256_file(path):
            raise ProtocolError(f"Cached image changed or is missing: {path}")


TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_transform(augmentation):
    return transforms.Compose([
        transforms.RandomHorizontalFlip(augmentation["horizontal_flip"]),
        transforms.ColorJitter(**augmentation["color_jitter"]),
        TO_TENSOR,
    ])


class LogoImages(Dataset):
    """Images in one view. `raw` uses the production preprocessing unchanged."""

    def __init__(self, root, rows, view, transform=None):
        self.root, self.rows, self.view = Path(root), rows, view
        self.transform = transform or TO_TENSOR

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        label = int(row["binary_label"])
        if self.view == "raw":
            from backend.services.preprocessor import preprocess_image

            with Image.open(self.root / row["path"]) as image:
                return preprocess_image(image), label
        with Image.open(cache_file(self.root, self.view, row)) as image:
            return self.transform(image.convert("RGB")), label


def seeded_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
