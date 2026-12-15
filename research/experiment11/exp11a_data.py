"""Verified, face-only inputs and video-aware sampling for Experiment 11A."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random

from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from backend.services.preprocessor import preprocess_image
from research.experiment4_transforms import RandomJPEGCompression
from research.experiment11 import prepare_exp11_data as prep

ROOT = prep.ROOT
TRAIN_SHA = "b2a857b7f9e8264d5f030f35f658e2f330041f57617a10f87cbeaa25d5c96ad6"
EXPECTED_MANIFESTS = {
    "ff_c23_train_videos", "ff_c23_val_videos", "ff_c23_train_frames",
    "ff_c23_val_frames", "celeb_monitor_videos", "celeb_monitor_frames",
    "multigenerator_crop_refs",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, digest):
    require(prep.compute_sha256(path) == digest, f"SHA-256 mismatch for {path}")
    return path


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class Crop:
    path: Path
    label: int
    source: str
    video: str = ""


def load_inputs(root=ROOT):
    report = json.loads((root / "research/experiment11/results/phase4b1_data_prep_report.json").read_bytes())
    protected = prep.verify_immutable_artifacts(root)
    entries = report["manifests"]
    require(report["ready_for_experiment_11a_training"] and set(entries) == EXPECTED_MANIFESTS,
            "Missing Phase 4B-1A readiness or manifests")
    require(entries["ff_c23_train_frames"]["sha256"] == TRAIN_SHA, "Unexpected training manifest")
    tables = {}
    for name, entry in entries.items():
        tables[name] = read_csv(verified(root / entry["path"], entry["sha256"]))
        require(len(tables[name]) == entry["rows"], f"Row count mismatch in {name}")

    original = {r["file_path"]: r for r in read_csv(root / protected["ff_c23_splits_csv"]["path"])}
    sealed_components = {r["component_id"] for r in original.values() if r["split"] != "train"}
    official = read_csv(root / protected["celebdf_test_manifest"]["path"])
    official_ids = {r[k] for r in official for k in ("target_subject_id", "source_subject_id") if r[k]}
    official_videos = {r["video_id"] for r in official}
    crops, videos, components, file_hashes, crop_hashes = {}, {}, {}, {}, {}
    counts = {}
    for domain, prefix, split, n_videos, n_samples, n_crops in [
        ("ff_train", "ff_c23_train", "exp11_train", 640, 12, 7667),
        ("ff_val", "ff_c23_val", "exp11_val", 160, 16, 2560),
        ("monitor", "celeb_monitor", "celeb_dev_monitor", 75, 16, 1200),
    ]:
        vs = tables[prefix + "_videos"]
        fs = tables[prefix + "_frames"]
        videos[domain] = {r["video_id"]: r for r in vs}
        require(len(videos[domain]) == len(vs) == n_videos, f"Invalid {domain} video inventory")
        require(len(fs) == n_videos * n_samples, f"Invalid {domain} sample count")
        file_hashes[domain] = set()
        components[domain] = set()
        for r in vs:
            vid = r["video_id"]
            verified(root / r["relative_path"], r["source_sha256"])
            file_hashes[domain].add(r["source_sha256"])
            if domain == "monitor":
                require(vid not in official_videos and r["eligible_for_training"] == "False"
                        and r["eligible_for_primary_selection"] == "False", f"Monitor isolation: {vid}")
                identities = {r["target_subject_id"], r["source_subject_id"]} - {""}
                require(identities <= prep.CELEB_DISJOINT_IDS and not identities & official_ids, vid)
                label_name = {"Celeb-real": "real", "Celeb-synthesis": "fake"}[r["source_subset"]]
            else:
                src = original[vid]
                require(r["split"] == split and src["split"] == "train"
                        and src["component_id"] == r["component_id"]
                        and src["category"] == r["manipulation_method"]
                        and r["component_id"] not in sealed_components, f"Split or source mismatch: {vid}")
                components[domain].add(r["component_id"])
                label_name = src["label"].lower()
            require(r["label_name"] == label_name and int(r["binary_label"]) == prep.EXPECTED_CLASS_TO_IDX[label_name], vid)

        crops[domain], crop_hashes[domain] = [], set()
        seen, per_video, detected = set(), Counter(), Counter()
        for f in fs:
            vid = f["video_id"]
            v = videos[domain][vid]
            key = (vid, int(f["frame_index"]))
            require(key not in seen and f["split"] == split and f["relative_video_path"] == v["relative_path"]
                    and f["label_name"] == v["label_name"] and f["binary_label"] == v["binary_label"], str(key))
            seen.add(key)
            per_video[vid] += 1
            method = v.get("manipulation_method") or v["source_subset"]
            require(f["manipulation_method"] == method, vid)
            if domain != "monitor":
                require(f["component_id"] == v["component_id"], vid)
            if f["crop_status"] == "no_face":
                require(not f["crop_relative_path"] and not f["crop_sha256"], str(key))
                continue
            require(f["crop_status"] == "detected", str(key))
            path = verified(root / f["crop_relative_path"], f["crop_sha256"])
            crops[domain].append(Crop(path, int(v["binary_label"]), method, vid))
            crop_hashes[domain].add(f["crop_sha256"])
            detected[vid] += 1
        require(all(per_video[v] == int(r["frames_decoded"]) == n_samples
                    and detected[v] == int(r["faces_detected"]) for v, r in videos[domain].items()), domain)
        require(len(crops[domain]) == n_crops, f"Invalid {domain} crop count")
        counts[domain] = dict(videos=n_videos, decoded=len(fs), crops=n_crops)
    require(len(components["ff_train"]) == 80 and len(components["ff_val"]) == 20
            and not components["ff_train"] & components["ff_val"], "FF component isolation failed")

    for domain in ("legacy_train", "legacy_valid"):
        crops[domain], crop_hashes[domain], file_hashes[domain] = [], set(), set()
    for r in tables["multigenerator_crop_refs"]:
        verified(root / r["image_relative_path"], r["image_sha256"])
        domain = r["effective_split"]
        require(int(r["binary_label"]) == prep.EXPECTED_CLASS_TO_IDX[r["label"]], r["record_id"])
        if r["excluded_overlap_or_duplicate"] == "True":
            require(domain == "excluded", r["record_id"])
            continue
        require(domain == {"train": "legacy_train", "valid": "legacy_valid"}[r["split"]], r["record_id"])
        file_hashes[domain].add(r["image_sha256"])
        if r["crop_status"] == "no_face":
            continue
        require(r["crop_status"] in {"detected_e9_cache", "detected_runtime_recovery"}, r["record_id"])
        path = verified(root / r["crop_relative_path"], r["crop_sha256"])
        crop_hashes[domain].add(r["crop_sha256"])
        crops[domain].append(Crop(path, int(r["binary_label"]), r["source"]))
    for domain, expected in (("legacy_train", 11885), ("legacy_valid", 1589)):
        require(len(crops[domain]) == expected, f"Invalid {domain} crop count")
        counts[domain] = dict(crops=expected)
    for hashes in (file_hashes, crop_hashes):
        training = hashes["ff_train"] | hashes["legacy_train"]
        validation = hashes["ff_val"] | hashes["legacy_valid"]
        require(not training & validation and not (training | validation) & hashes["monitor"],
                "Overlapping train, validation or monitor content")
    parent_rows = read_csv(root / "data/ff_c23_metadata/experiment7_faces.csv")
    parent_videos = {r["source_video"] for r in parent_rows if r["split"] == "train"
                     and int(r["face_count"]) == 1 and min(int(r["crop_width"]), int(r["crop_height"])) >= 96}
    audit = dict(counts=counts, ff_train_components=80, ff_val_components=20,
                 adaptation_component_overlap=0, cross_partition_content_overlap=0,
                 parent_training_eligible_ff_val_videos=len(parent_videos & videos["ff_val"].keys()),
                 manifest_sha256={k: e["sha256"] for k, e in entries.items()}, protected=protected)
    return crops, videos, audit


AUGMENTATION = {
    "jpeg": {"probability": 0.35, "quality_inclusive": [65, 95]},
    "bilinear_down_then_up": {"probability": 0.35, "scale_uniform": [0.60, 0.95]},
    "gaussian_blur": {"probability": 0.15, "radius_uniform": [0.2, 0.8]},
    "horizontal_flip": {"probability": 0.5},
    "color_jitter": {"probability": 0.5, "brightness": 0.05, "contrast": 0.05, "saturation": 0.03},
}


class FaceAugmentation:
    def __init__(self):
        self.jpeg = RandomJPEGCompression(AUGMENTATION["jpeg"]["probability"])
        self.jitter = transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.03)

    def __call__(self, image):
        image = self.jpeg(image)
        if random.random() < 0.35:
            size = image.size
            scale = random.uniform(0.60, 0.95)
            small = tuple(max(1, round(d * scale)) for d in size)
            image = image.resize(small, Image.Resampling.BILINEAR).resize(size, Image.Resampling.BILINEAR)
        if random.random() < 0.15:
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        if random.random() < 0.5:
            image = self.jitter(image)
        return image


class FaceCrops(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = FaceAugmentation() if augment else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(r.path) as img:
            image = img.convert("RGB")
        if self.augment:
            image = self.augment(image)
        return preprocess_image(image), r.label


def epoch_indices(records, epoch, per_cell=480):
    """Cycle through equally weighted videos before using another of their frames."""
    rng = random.Random(42 + epoch)
    groups = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records):
        groups[bool(r.video), r.label][r.video or str(i)].append(i)
    indices = []
    for domain in (True, False):
        for label in (0, 1):
            pools = groups[domain, label]
            require(sum(map(len, pools.values())) >= per_cell, "Insufficient training examples")
            for pool in pools.values():
                rng.shuffle(pool)
            selected = 0
            while selected < per_cell:
                keys = [k for k, pool in pools.items() if pool]
                rng.shuffle(keys)
                keys = keys[:per_cell - selected]
                indices.extend(pools[k].pop() for k in keys)
                selected += len(keys)
    rng.shuffle(indices)
    return indices
