
from pathlib import Path
from collections import defaultdict
import csv
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 12
PATIENCE = 3
MIN_FACE_SIZE = 96

OLD_DATA = Path("data/multigenerator")
FF_MANIFEST = Path("data/ff_c23_metadata/experiment7_faces.csv")

START_MODEL = Path(
    "models/efficientnet_b0_multigenerator_best.pth"
)
BEST_MODEL = Path(
    "models/efficientnet_b0_experiment7_best.pth"
)
HISTORY = Path("research/experiment7_history.csv")

CLASS_TO_IDX = {"fake": 0, "real": 1}
FF_CATEGORIES = [
    "original",
    "Deepfakes",
    "FaceSwap",
    "FaceShifter",
]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)

# ------------------------------------------------------------
# 1. IMAGE TRANSFORMS
# ------------------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08,
        saturation=0.05,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

valid_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

# ------------------------------------------------------------
# 2. BUILD MIXED-SOURCE RECORDS
# ------------------------------------------------------------

def load_old_records(split):
    folder = "train" if split == "train" else "valid"

    dataset = datasets.ImageFolder(
        OLD_DATA / folder
    )

    assert dataset.class_to_idx == CLASS_TO_IDX

    with (OLD_DATA / "manifest.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        manifest = list(csv.DictReader(file))

    source_lookup = {
        str(Path(row["output_path"]).resolve()):
            row["source"]
        for row in manifest
        if row["split"] == folder
    }

    records = []

    for path, label in dataset.samples:
        key = str(Path(path).resolve())

        if key not in source_lookup:
            raise RuntimeError(
                f"Missing source in old manifest: {path}"
            )

        records.append({
            "path": path,
            "label": label,
            "source": "old_" + source_lookup[key],
            "dataset": "old",
            "video": "",
        })

    return records


def load_ff_records(split):
    df = pd.read_csv(FF_MANIFEST)

    df = df[df["split"] == split].copy()

    # Conservative quality filtering.
    df = df[
        (df["crop_width"] >= MIN_FACE_SIZE)
        & (df["crop_height"] >= MIN_FACE_SIZE)
        & (df["face_count"] == 1)
    ]

    records = []

    for row in df.itertuples(index=False):
        label_name = str(row.label).strip().upper()

        if label_name not in ("REAL", "FAKE"):
            raise ValueError(
                f"Unexpected FF label: {row.label}"
            )

        label = 1 if label_name == "REAL" else 0

        records.append({
            "path": str(row.image_path),
            "label": label,
            "source": "ff_" + str(row.category),
            "dataset": "ff",
            "video": str(row.source_video),
        })

    return records


train_records = (
    load_old_records("train")
    + load_ff_records("train")
)

valid_records = (
    load_old_records("valid")
    + load_ff_records("val")
)

# Prevent identical file paths in train and validation.
train_paths = {
    str(Path(r["path"]).resolve())
    for r in train_records
}
valid_paths = {
    str(Path(r["path"]).resolve())
    for r in valid_records
}

assert not train_paths.intersection(valid_paths)

# Check FF video-level separation.
train_videos = {
    r["video"] for r in train_records
    if r["dataset"] == "ff"
}
valid_videos = {
    r["video"] for r in valid_records
    if r["dataset"] == "ff"
}

assert not train_videos.intersection(valid_videos)

for record in train_records + valid_records:
    if not Path(record["path"]).is_file():
        raise FileNotFoundError(record["path"])

print("\nTraining images:", len(train_records))
print("Validation images:", len(valid_records))

def show_sources(records, title):
    counts = defaultdict(int)

    for record in records:
        counts[record["source"]] += 1

    print(f"\n{title}")
    for source, count in sorted(counts.items()):
        print(f"  {source}: {count}")

show_sources(train_records, "Training sources")
show_sources(valid_records, "Validation sources")

# ------------------------------------------------------------
# 3. DATASET
# ------------------------------------------------------------

class MixedDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, record["label"]


train_dataset = MixedDataset(
    train_records, train_transform
)
valid_dataset = MixedDataset(
    valid_records, valid_transform
)

# ------------------------------------------------------------
# 4. BALANCED SAMPLING
# ------------------------------------------------------------

# First balance real/fake classes.
# Then balance sources within each class.
#
# This prevents large synthetic-image sources or the three
# FF manipulation categories from dominating every epoch.

source_counts = defaultdict(int)
class_sources = defaultdict(set)

for record in train_records:
    key = (record["label"], record["source"])
    source_counts[key] += 1
    class_sources[record["label"]].add(record["source"])

weights = []

for record in train_records:
    label = record["label"]
    source = record["source"]

    weight = (
        1.0
        / len(class_sources[label])
        / source_counts[(label, source)]
    )

    weights.append(weight)

sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(weights),
    num_samples=len(train_records),
    replacement=True,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)

# ------------------------------------------------------------
# 5. LOAD EXPERIMENT 3 MODEL
# ------------------------------------------------------------

model = models.efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, 2)

checkpoint = torch.load(
    START_MODEL,
    map_location="cpu",
    weights_only=True,
)

assert checkpoint["class_to_idx"] == CLASS_TO_IDX

model.load_state_dict(
    checkpoint["model_state_dict"]
)

for parameter in model.features.parameters():
    parameter.requires_grad = False

for block in list(model.features.children())[-2:]:
    for parameter in block.parameters():
        parameter.requires_grad = True

model = model.to(DEVICE)

optimizer = torch.optim.AdamW([
    {
        "params": [
            p for p in model.features.parameters()
            if p.requires_grad
        ],
        "lr": 3e-6,
    },
    {
        "params": model.classifier.parameters(),
        "lr": 3e-5,
    },
])

criterion = nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1,
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda"),
)

# ------------------------------------------------------------
# 6. TRAINING
# ------------------------------------------------------------

best_score = -1.0
no_improvement = 0
history = []

BEST_MODEL.parent.mkdir(
    parents=True, exist_ok=True
)

print("\nStarting checkpoint:", START_MODEL)
print("Saving best model to:", BEST_MODEL)

for epoch in range(EPOCHS):
    model.train()

    # Preserve pretrained BatchNorm running statistics.
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(
            DEVICE, non_blocking=True
        )
        labels = labels.to(
            DEVICE, non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda"),
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += (
            loss.item() * images.size(0)
        )
        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        total += images.size(0)

    train_loss = total_loss / total
    train_accuracy = correct / total

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for images, labels in valid_loader:
            images = images.to(
                DEVICE, non_blocking=True
            )

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(
                predictions.cpu().tolist()
            )

    valid_accuracy = accuracy_score(
        y_true, y_pred
    )
    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    # Each source contains one ground-truth class.
    # Therefore source accuracy equals that class's recall.
    source_results = defaultdict(
        lambda: {"correct": 0, "total": 0}
    )

    for actual, predicted, record in zip(
        y_true, y_pred, valid_records
    ):
        source = record["source"]
        source_results[source]["total"] += 1

        if actual == predicted:
            source_results[source]["correct"] += 1

    source_recalls = {
        source: values["correct"] / values["total"]
        for source, values in source_results.items()
    }

    # Equal contribution from each validation source.
    selection_score = sum(
        source_recalls.values()
    ) / len(source_recalls)

    scheduler.step(selection_score)

    print(f"\n{'=' * 55}")
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print(f"{'=' * 55}")
    print(f"Train loss: {train_loss:.4f}")
    print(f"Train accuracy: {train_accuracy:.2%}")
    print(f"Valid accuracy: {valid_accuracy:.2%}")
    print(
        f"Balanced accuracy: {balanced_accuracy:.2%}"
    )
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    print("\nSource-specific recall:")
    for source, score in sorted(
        source_recalls.items()
    ):
        print(f"  {source}: {score:.2%}")

    print(
        f"\nSelection score: {selection_score:.4f}"
    )

    row = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "valid_accuracy": valid_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "selection_score": selection_score,
    }

    for source, score in source_recalls.items():
        row[f"recall_{source}"] = score

    history.append(row)

    fieldnames = list(dict.fromkeys(
        key
        for item in history
        for key in item.keys()
    ))

    with HISTORY.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(history)

    if selection_score > best_score:
        best_score = selection_score
        no_improvement = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": CLASS_TO_IDX,
            "epoch": epoch + 1,
            "validation_accuracy": valid_accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "selection_score": selection_score,
            "source_recalls": source_recalls,
        }, BEST_MODEL)

        print("Best Experiment 7 model saved!")
    else:
        no_improvement += 1

    if no_improvement >= PATIENCE:
        print("Early stopping triggered.")
        break

print("\nEXPERIMENT 7 TRAINING COMPLETE")
print("Best score:", round(best_score, 4))
print("Checkpoint:", BEST_MODEL)
print("History:", HISTORY)
