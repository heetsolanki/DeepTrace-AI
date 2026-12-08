import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import extract_face


SEED = 42
EPOCHS = 6
BATCH_SIZE = 16
PAIR_BATCH_SIZE = 8
PAIR_WEIGHT = 0.1
PAIR_MARGIN = 0.5
MIN_FACE_SIZE = 96
CACHE_VERSION = "yunet-score070-nms030-largest-tight-v1"

OLD_DATA = ROOT / "data" / "multigenerator"
FF_MANIFEST = ROOT / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
START_MODEL = ROOT / "models" / "efficientnet_b0_experiment8_best.pth"
BEST_MODEL = ROOT / "models" / "efficientnet_b0_experiment9_best.pth"
HISTORY = ROOT / "research" / "experiment9_history.csv"
CROP_CACHE = ROOT / "data" / "experiment9_crop_cache"

CLASS_TO_IDX = {"fake": 0, "real": 1}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.05,
        contrast=0.05,
        saturation=0.03,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

VALID_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def resolved_key(path):
    return str(Path(path).resolve()).casefold()


def absolute_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_old_records(split):
    folder = "train" if split == "train" else "valid"
    dataset = datasets.ImageFolder(OLD_DATA / folder)
    if dataset.class_to_idx != CLASS_TO_IDX:
        raise ValueError(f"Unexpected class mapping: {dataset.class_to_idx}")

    with (OLD_DATA / "manifest.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        manifest = list(csv.DictReader(file))

    source_lookup = {
        resolved_key(row["output_path"]): row["source"]
        for row in manifest
        if row["split"] == folder
    }

    records = []
    for path, label in dataset.samples:
        source = source_lookup.get(resolved_key(path))
        if source is None:
            raise RuntimeError(f"Missing source metadata for {path}")
        records.append({
            "full_path": Path(path),
            "label": int(label),
            "source": f"old_{source}",
        })
    return records


def read_ff_records(split):
    split_name = "train" if split == "train" else "val"
    records = []
    with FF_MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            if (
                row["split"] != split_name
                or int(row["crop_width"]) < MIN_FACE_SIZE
                or int(row["crop_height"]) < MIN_FACE_SIZE
                or int(row["face_count"]) != 1
            ):
                continue
            records.append({
                "full_path": absolute_path(row["original_frame"]),
                "stored_crop_path": absolute_path(row["image_path"]),
                "label": 1 if row["label"].upper() == "REAL" else 0,
                "source": f"ff_{row['category']}",
                "category": row["category"],
                "source_video": row["source_video"],
                "component_id": row["component_id"],
                "frame_position": int(row["frame_position"]),
            })
    return records


def remove_validation_content_overlap(train_records, valid_records):
    train_hashes = {sha256(row["full_path"]) for row in train_records}
    seen_valid = set()
    clean_records = []
    removed = 0
    for row in valid_records:
        content_hash = sha256(row["full_path"])
        if content_hash in train_hashes or content_hash in seen_valid:
            removed += 1
            continue
        seen_valid.add(content_hash)
        clean_records.append(row)
    print("Exact-content validation records excluded:", removed)
    return clean_records


def cache_path_for(path):
    path = Path(path).resolve()
    stat = path.stat()
    cache_key = (
        f"{CACHE_VERSION}|{path}|{stat.st_size}|{stat.st_mtime_ns}"
    )
    return CROP_CACHE / f"{hashlib.sha256(cache_key.encode()).hexdigest()}.png"


def prepare_crop_cache(records):
    unique_paths = {}
    for row in records:
        path = Path(row["full_path"])
        unique_paths.setdefault(
            resolved_key(path),
            (path, row["source"]),
        )

    CROP_CACHE.mkdir(parents=True, exist_ok=True)
    crop_paths = {}
    detected_by_source = Counter()
    total_by_source = Counter()
    missing_by_source = Counter()
    unreadable_by_source = Counter()
    unreadable_examples = []

    for index, (key, (path, source)) in enumerate(
        unique_paths.items(), start=1
    ):
        cache_path = cache_path_for(path)
        total_by_source[source] += 1

        if not cache_path.exists():
            try:
                face = extract_face(path)
            except ValueError as error:
                if not str(error).startswith("Could not read image:"):
                    raise
                face = None
                unreadable_by_source[source] += 1
                if len(unreadable_examples) < 10:
                    unreadable_examples.append(str(path))
            if face is not None:
                face.save(cache_path, format="PNG")

        if cache_path.exists():
            crop_paths[key] = cache_path
            detected_by_source[source] += 1
        else:
            crop_paths[key] = None
            missing_by_source[source] += 1

        if index % 250 == 0 or index == len(unique_paths):
            print(f"Cached current YuNet crops: {index}/{len(unique_paths)}")

    for source in sorted(total_by_source):
        total = total_by_source[source]
        detected = detected_by_source[source]
        print(
            f"YuNet crop coverage {source}: "
            f"{detected}/{total} ({detected / total:.2%})"
        )
    if unreadable_examples:
        print(
            "YuNet could not decode these inputs; their full-image "
            "view remains active and their crop view is omitted:"
        )
        for path in unreadable_examples:
            print(" ", path)
        if sum(unreadable_by_source.values()) > len(unreadable_examples):
            print(
                "Additional YuNet decode failures:",
                sum(unreadable_by_source.values()) - len(unreadable_examples),
            )
    return crop_paths, missing_by_source


def attach_crop_paths(records, crop_paths):
    attached = []
    for row in records:
        result = dict(row)
        result["crop_path"] = crop_paths[resolved_key(row["full_path"])]
        attached.append(result)
    return attached


def build_training_pairs(ff_records, crop_paths):
    originals = {}
    manipulated = []
    for row in ff_records:
        video_id = Path(row["source_video"]).stem
        if row["category"] == "original":
            source_id = video_id
            originals[
                (source_id, row["component_id"], row["frame_position"])
            ] = row
        else:
            source_id = video_id.split("_")[0]
            manipulated.append((source_id, row))

    pairs = []
    missing_crop_pairs = 0
    for source_id, fake_row in manipulated:
        key = (source_id, fake_row["component_id"], fake_row["frame_position"])
        real_row = originals.get(key)
        if real_row is None:
            continue

        fake_crop = crop_paths.get(resolved_key(fake_row["full_path"]))
        real_crop = crop_paths.get(resolved_key(real_row["full_path"]))
        if fake_crop is None or real_crop is None:
            missing_crop_pairs += 1
            continue
        pairs.append({
            "fake_crop_path": fake_crop,
            "real_crop_path": real_crop,
            "category": fake_row["category"],
        })

    if not pairs:
        raise RuntimeError("No current-YuNet matched training pairs found.")
    print("Current-YuNet matched training pairs:", len(pairs))
    print("Pairs excluded due to crop misses:", missing_crop_pairs)
    return pairs


class DualViewDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(row["full_path"]) as image:
            full_view = self.transform(image.convert("RGB"))

        crop_available = row["crop_path"] is not None
        if crop_available:
            with Image.open(row["crop_path"]) as image:
                crop_view = self.transform(image.convert("RGB"))
        else:
            crop_view = full_view

        return (
            full_view,
            crop_view,
            row["label"],
            crop_available,
        )


class PairCropDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        row = self.pairs[index]
        with Image.open(row["fake_crop_path"]) as image:
            fake_view = VALID_TRANSFORM(image.convert("RGB"))
        with Image.open(row["real_crop_path"]) as image:
            real_view = VALID_TRANSFORM(image.convert("RGB"))
        return fake_view, real_view


def metric_bundle(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }


def domain_metric(labels, predictions, sources, prefix):
    indices = [
        index for index, source in enumerate(sources)
        if source.startswith(prefix)
    ]
    if not indices:
        raise RuntimeError(f"No validation records for {prefix}")
    return metric_bundle(
        [labels[index] for index in indices],
        [predictions[index] for index in indices],
    )


def evaluate(model, loader, valid_records):
    model.eval()
    full_labels = []
    full_predictions = []
    full_sources = []
    crop_labels = []
    crop_predictions = []
    crop_sources = []

    with torch.inference_mode():
        offset = 0
        for full_views, crop_views, labels, crop_mask in loader:
            batch_records = valid_records[
                offset:offset + len(labels)
            ]
            offset += len(labels)
            labels_list = labels.tolist()

            full_views = full_views.to(DEVICE)
            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                full_logits = model(full_views)
            full_labels.extend(labels_list)
            full_predictions.extend(
                full_logits.argmax(dim=1).cpu().tolist()
            )
            full_sources.extend(
                row["source"] for row in batch_records
            )

            mask = crop_mask.bool()
            if mask.any():
                crop_views = crop_views[mask].to(DEVICE)
                with torch.autocast(
                    device_type=DEVICE.type,
                    enabled=(DEVICE.type == "cuda"),
                ):
                    crop_logits = model(crop_views)
                selected = mask.nonzero(as_tuple=True)[0].tolist()
                crop_labels.extend(labels[mask].tolist())
                crop_predictions.extend(
                    crop_logits.argmax(dim=1).cpu().tolist()
                )
                crop_sources.extend(
                    batch_records[index]["source"]
                    for index in selected
                )

    if offset != len(valid_records):
        raise RuntimeError("Validation loader and records are misaligned.")

    metrics = {
        "full": metric_bundle(full_labels, full_predictions),
        "crop": metric_bundle(crop_labels, crop_predictions),
        "full_old": domain_metric(
            full_labels, full_predictions, full_sources, "old_"
        ),
        "full_ff": domain_metric(
            full_labels, full_predictions, full_sources, "ff_"
        ),
        "crop_old": domain_metric(
            crop_labels, crop_predictions, crop_sources, "old_"
        ),
        "crop_ff": domain_metric(
            crop_labels, crop_predictions, crop_sources, "ff_"
        ),
        "crop_coverage": len(crop_labels) / len(full_labels),
    }
    return metrics


def main():
    if BEST_MODEL.exists() or HISTORY.exists():
        raise FileExistsError(
            "Experiment 9 output already exists; refusing to overwrite it."
        )

    print("DEEPTRACE AI - EXPERIMENT 9: DUAL-VIEW TRAINING")
    print("Device:", DEVICE)
    print("Starting checkpoint:", START_MODEL)
    print("Saving checkpoint:", BEST_MODEL)
    print("Input views: full image/frame and current YuNet crop")

    train_old = read_old_records("train")
    valid_old = read_old_records("valid")
    train_ff = read_ff_records("train")
    valid_ff = read_ff_records("val")
    train_records = train_old + train_ff
    valid_records = remove_validation_content_overlap(
        train_records,
        valid_old + valid_ff,
    )

    train_crop_paths, train_misses = prepare_crop_cache(train_records)
    valid_crop_paths, valid_misses = prepare_crop_cache(valid_records)
    crop_paths = {**train_crop_paths, **valid_crop_paths}
    train_records = attach_crop_paths(train_records, crop_paths)
    valid_records = attach_crop_paths(valid_records, crop_paths)

    print("Training records:", len(train_records))
    print("Validation records:", len(valid_records))
    print("Training crop misses by source:", dict(train_misses))
    print("Validation crop misses by source:", dict(valid_misses))

    train_dataset = DualViewDataset(train_records, TRAIN_TRANSFORM)
    valid_dataset = DualViewDataset(valid_records, VALID_TRANSFORM)

    source_counts = Counter(
        (row["label"], row["source"]) for row in train_records
    )
    class_sources = defaultdict(set)
    for label, source in source_counts:
        class_sources[label].add(source)
    sample_weights = [
        1.0
        / len(class_sources[row["label"]])
        / source_counts[(row["label"], row["source"])]
        for row in train_records
    ]
    train_sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(train_records),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    pairs = build_training_pairs(train_ff, crop_paths)
    pair_counts = Counter(row["category"] for row in pairs)
    pair_weights = [
        1.0 / pair_counts[row["category"]]
        for row in pairs
    ]
    pair_sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(pair_weights),
        num_samples=len(pairs),
        replacement=True,
    )
    pair_loader = DataLoader(
        PairCropDataset(pairs),
        batch_size=PAIR_BATCH_SIZE,
        sampler=pair_sampler,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    checkpoint = torch.load(
        START_MODEL,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("class_to_idx") != CLASS_TO_IDX:
        raise ValueError(
            f"Unexpected checkpoint class mapping: "
            f"{checkpoint.get('class_to_idx')}"
        )

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASS_TO_IDX),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW([
        {
            "params": [
                parameter
                for parameter in model.features.parameters()
                if parameter.requires_grad
            ],
            "lr": 2e-6,
        },
        {
            "params": model.classifier.parameters(),
            "lr": 2e-5,
        },
    ])
    classification_loss = nn.CrossEntropyLoss()
    ranking_loss = nn.MarginRankingLoss(margin=PAIR_MARGIN)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda"),
    )

    BEST_MODEL.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        total_loss = 0.0
        total_class_loss = 0.0
        total_pair_loss = 0.0
        total_correct = 0
        total_view_count = 0
        pair_iterator = iter(pair_loader)

        for full_views, crop_views, labels, crop_mask in train_loader:
            full_views = full_views.to(DEVICE)
            crop_views = crop_views.to(DEVICE)
            labels = labels.to(DEVICE)
            crop_mask = crop_mask.bool()

            try:
                fake_pairs, real_pairs = next(pair_iterator)
            except StopIteration:
                pair_iterator = iter(pair_loader)
                fake_pairs, real_pairs = next(pair_iterator)
            fake_pairs = fake_pairs.to(DEVICE)
            real_pairs = real_pairs.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                full_outputs = model(full_views)
                loss_full = classification_loss(full_outputs, labels)
                total_correct += (
                    full_outputs.argmax(dim=1) == labels
                ).sum().item()
                total_view_count += labels.numel()

                if crop_mask.any():
                    crop_outputs = model(crop_views[crop_mask])
                    crop_labels = labels[crop_mask]
                    loss_crop = classification_loss(
                        crop_outputs, crop_labels
                    )
                    classification = 0.5 * (loss_full + loss_crop)
                    total_correct += (
                        crop_outputs.argmax(dim=1) == crop_labels
                    ).sum().item()
                    total_view_count += crop_labels.numel()
                else:
                    classification = loss_full

                fake_outputs = model(fake_pairs)
                real_outputs = model(real_pairs)
                fake_scores = fake_outputs[:, 0] - fake_outputs[:, 1]
                real_scores = real_outputs[:, 0] - real_outputs[:, 1]
                targets = torch.ones_like(fake_scores)
                pair_loss = ranking_loss(
                    fake_scores.float(),
                    real_scores.float(),
                    targets.float(),
                )
                loss = classification + PAIR_WEIGHT * pair_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_class_loss += classification.item() * batch_size
            total_pair_loss += pair_loss.item() * batch_size

        train_loss = total_loss / len(train_records)
        train_class_loss = total_class_loss / len(train_records)
        train_pair_loss = total_pair_loss / len(train_records)
        train_accuracy = total_correct / total_view_count

        validation = evaluate(model, valid_loader, valid_records)
        old_full_floor = validation["full_old"]["balanced_accuracy"]
        selection_score = (
            min(
                validation["full_ff"]["balanced_accuracy"],
                validation["crop_ff"]["balanced_accuracy"],
            )
            if old_full_floor >= 0.85
            else -1.0
        )

        print(f"\nEPOCH {epoch + 1}/{EPOCHS}")
        print(
            f"Train loss={train_loss:.4f} "
            f"classification={train_class_loss:.4f} "
            f"pairwise={train_pair_loss:.4f} "
            f"dual-view accuracy={train_accuracy:.2%}"
        )
        print(
            "Full validation: "
            f"BAcc={validation['full']['balanced_accuracy']:.2%}, "
            f"old={validation['full_old']['balanced_accuracy']:.2%}, "
            f"FF-C23={validation['full_ff']['balanced_accuracy']:.2%}"
        )
        print(
            "YuNet-crop validation: "
            f"coverage={validation['crop_coverage']:.2%}, "
            f"BAcc={validation['crop']['balanced_accuracy']:.2%}, "
            f"old={validation['crop_old']['balanced_accuracy']:.2%}, "
            f"FF-C23={validation['crop_ff']['balanced_accuracy']:.2%}"
        )
        print(
            "Selection score (worst FF-C23 view, "
            f"old full-image floor={old_full_floor:.2%}): "
            f"{selection_score:.4f}"
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "classification_loss": train_class_loss,
            "pairwise_loss": train_pair_loss,
            "train_dual_view_accuracy": train_accuracy,
            "valid_full_accuracy": validation["full"]["accuracy"],
            "valid_full_balanced_accuracy": (
                validation["full"]["balanced_accuracy"]
            ),
            "valid_full_macro_f1": validation["full"]["macro_f1"],
            "valid_full_ff_balanced_accuracy": (
                validation["full_ff"]["balanced_accuracy"]
            ),
            "valid_full_old_balanced_accuracy": (
                validation["full_old"]["balanced_accuracy"]
            ),
            "valid_crop_accuracy": validation["crop"]["accuracy"],
            "valid_crop_balanced_accuracy": (
                validation["crop"]["balanced_accuracy"]
            ),
            "valid_crop_macro_f1": validation["crop"]["macro_f1"],
            "valid_crop_ff_balanced_accuracy": (
                validation["crop_ff"]["balanced_accuracy"]
            ),
            "valid_crop_old_balanced_accuracy": (
                validation["crop_old"]["balanced_accuracy"]
            ),
            "valid_crop_coverage": validation["crop_coverage"],
            "selection_score": selection_score,
        }
        history.append(row)
        with HISTORY.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        if selection_score > best_score:
            best_score = selection_score
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_to_idx": CLASS_TO_IDX,
                "epoch": epoch + 1,
                "parent_checkpoint": str(START_MODEL.relative_to(ROOT)),
                "parent_checkpoint_sha256": sha256(START_MODEL),
                "view_strategy": "full_image_and_current_yunet_crop",
                "crop_cache_version": CACHE_VERSION,
                "seed": SEED,
                "selection_score": float(selection_score),
                "validation_metrics": {
                    key: value
                    for key, value in row.items()
                    if key.startswith("valid_")
                },
            }, BEST_MODEL)
            print("Best Experiment 9 checkpoint saved.")

    if best_score < 0:
        raise RuntimeError(
            "No checkpoint was selected: the old-domain BAcc floor "
            "was not met for both views."
        )
    print("\nExperiment 9 training complete.")
    print("Best selection score:", round(best_score, 4))
    print("Checkpoint:", BEST_MODEL)
    print("History:", HISTORY)


if __name__ == "__main__":
    main()
