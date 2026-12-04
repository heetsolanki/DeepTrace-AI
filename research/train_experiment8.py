
from pathlib import Path
from collections import defaultdict
import csv
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 6
BATCH_SIZE = 16
PAIR_BATCH_SIZE = 8
PAIR_WEIGHT = 0.1
PAIR_MARGIN = 0.5
MIN_FACE_SIZE = 96

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OLD_DATA = Path("data/multigenerator")
FF_MANIFEST = Path(
    "data/ff_c23_metadata/experiment7_faces.csv"
)

START_MODEL = Path(
    "models/efficientnet_b0_experiment7_best.pth"
)

BEST_MODEL = Path(
    "models/efficientnet_b0_experiment8_best.pth"
)

HISTORY = Path("research/experiment8_history.csv")

CLASS_TO_IDX = {"fake": 0, "real": 1}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

print("DEEPTRACE AI - EXPERIMENT 8")
print("Hybrid Classification + Pairwise Ranking")
print("Device:", DEVICE)

# ============================================================
# 2. TRANSFORMS
# ============================================================

# Mild augmentation for ordinary classification.
train_transform = transforms.Compose([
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

# Deterministic transform for matched pairs.
# Avoid independent random augmentations that could
# introduce artificial differences between pair members.
pair_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

valid_transform = pair_transform

# ============================================================
# 3. LOAD DATA
# ============================================================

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

    lookup = {
        str(Path(row["output_path"]).resolve()):
            row["source"]
        for row in manifest
        if row["split"] == folder
    }

    records = []

    for path, label in dataset.samples:
        source = lookup.get(
            str(Path(path).resolve())
        )

        if source is None:
            raise RuntimeError(
                f"Missing source for {path}"
            )

        records.append({
            "path": path,
            "label": label,
            "source": "old_" + source,
        })

    return records


def load_ff_dataframe(split):
    df = pd.read_csv(FF_MANIFEST)

    df = df[
        (df["split"] == split)
        & (df["crop_width"] >= MIN_FACE_SIZE)
        & (df["crop_height"] >= MIN_FACE_SIZE)
        & (df["face_count"] == 1)
    ].copy()

    return df


def load_ff_records(split):
    df = load_ff_dataframe(split)
    records = []

    for row in df.itertuples(index=False):
        label = (
            1 if str(row.label).upper() == "REAL"
            else 0
        )

        records.append({
            "path": str(row.image_path),
            "label": label,
            "source": "ff_" + str(row.category),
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

train_paths = {
    str(Path(r["path"]).resolve())
    for r in train_records
}

valid_paths = {
    str(Path(r["path"]).resolve())
    for r in valid_records
}

assert not train_paths.intersection(valid_paths)

print("\nTraining images:", len(train_records))
print("Validation images:", len(valid_records))

# ============================================================
# 4. CLASSIFICATION DATASET
# ============================================================

class ClassificationDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = self.transform(
                image.convert("RGB")
            )

        return image, record["label"]


train_dataset = ClassificationDataset(
    train_records, train_transform
)

valid_dataset = ClassificationDataset(
    valid_records, valid_transform
)

# Balance classes and sources.
source_counts = defaultdict(int)
class_sources = defaultdict(set)

for record in train_records:
    key = (record["label"], record["source"])
    source_counts[key] += 1
    class_sources[record["label"]].add(
        record["source"]
    )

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

# ============================================================
# 5. BUILD MATCHED TRAINING PAIRS
# ============================================================

ff_train = load_ff_dataframe("train")

ff_train["video_id"] = ff_train[
    "source_video"
].apply(
    lambda value: Path(str(value)).stem
)

originals = ff_train[
    ff_train["category"] == "original"
].copy()

originals["source_id"] = originals["video_id"]

manipulated = ff_train[
    ff_train["category"] != "original"
].copy()

manipulated["source_id"] = manipulated[
    "video_id"
].apply(
    lambda value: value.split("_")[0]
)

pairs = manipulated.merge(
    originals[
        [
            "source_id",
            "component_id",
            "frame_position",
            "image_path",
        ]
    ],
    on=[
        "source_id",
        "component_id",
        "frame_position",
    ],
    how="inner",
    suffixes=("_fake", "_real"),
    validate="many_to_one",
)

if pairs.empty:
    raise RuntimeError(
        "No matched training pairs found."
    )

print("Matched training pairs:", len(pairs))

print("\nPairs by manipulation method:")
print(pairs["category"].value_counts().to_string())

# ============================================================
# 6. PAIRWISE DATASET
# ============================================================

class PairDataset(Dataset):
    def __init__(self, dataframe):
        self.records = dataframe.to_dict("records")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]

        with Image.open(
            row["image_path_fake"]
        ) as image:
            fake_image = pair_transform(
                image.convert("RGB")
            )

        with Image.open(
            row["image_path_real"]
        ) as image:
            real_image = pair_transform(
                image.convert("RGB")
            )

        return fake_image, real_image


pair_dataset = PairDataset(pairs)

# Equalize sampling across manipulation categories.
pair_counts = pairs["category"].value_counts()

pair_weights = [
    1.0 / pair_counts[category]
    for category in pairs["category"]
]

pair_sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(pair_weights),
    num_samples=len(pairs),
    replacement=True,
)

pair_loader = DataLoader(
    pair_dataset,
    batch_size=PAIR_BATCH_SIZE,
    sampler=pair_sampler,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)

# ============================================================
# 7. LOAD EXPERIMENT 7 CHECKPOINT
# ============================================================

# Only load checkpoints created and trusted by you.
checkpoint = torch.load(
    START_MODEL,
    map_location="cpu",
    weights_only=False,
)

assert checkpoint["class_to_idx"] == CLASS_TO_IDX

model = models.efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(
    in_features, 2
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

# Freeze earlier feature blocks.
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Fine-tune last two feature blocks.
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
        "lr": 2e-6,
    },
    {
        "params": model.classifier.parameters(),
        "lr": 2e-5,
    },
])

classification_loss = nn.CrossEntropyLoss()

ranking_loss = nn.MarginRankingLoss(
    margin=PAIR_MARGIN
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda"),
)

# ============================================================
# 8. TRAINING
# ============================================================

BEST_MODEL.parent.mkdir(
    parents=True, exist_ok=True
)

HISTORY.parent.mkdir(
    parents=True, exist_ok=True
)

best_score = -1.0
history = []

print("\nStarting checkpoint:", START_MODEL)
print("Saving best checkpoint:", BEST_MODEL)

for epoch in range(EPOCHS):
    model.train()

    # Keep pretrained BatchNorm statistics fixed.
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    total_loss = 0.0
    total_class_loss = 0.0
    total_pair_loss = 0.0
    total_correct = 0
    total_images = 0

    pair_iterator = iter(pair_loader)

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        try:
            fake_pairs, real_pairs = next(
                pair_iterator
            )
        except StopIteration:
            pair_iterator = iter(pair_loader)
            fake_pairs, real_pairs = next(
                pair_iterator
            )

        fake_pairs = fake_pairs.to(DEVICE)
        real_pairs = real_pairs.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda"),
        ):
            # Classification branch.
            outputs = model(images)

            loss_cls = classification_loss(
                outputs, labels
            )

            # Pairwise branch.
            fake_outputs = model(fake_pairs)
            real_outputs = model(real_pairs)

            # Fake evidence: logit(fake) - logit(real).
            # This is more appropriate than comparing
            # thresholded predictions.
            fake_scores = (
                fake_outputs[:, 0]
                - fake_outputs[:, 1]
            )

            real_scores = (
                real_outputs[:, 0]
                - real_outputs[:, 1]
            )

            targets = torch.ones_like(
                fake_scores
            )

            loss_pair = ranking_loss(
                fake_scores.float(),
                real_scores.float(),
                targets.float(),
            )

            loss = (
                loss_cls
                + PAIR_WEIGHT * loss_pair
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_class_loss += (
            loss_cls.item() * batch_size
        )
        total_pair_loss += (
            loss_pair.item() * batch_size
        )

        total_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total_images += batch_size

    train_loss = total_loss / total_images
    train_cls_loss = (
        total_class_loss / total_images
    )
    train_pair_loss = (
        total_pair_loss / total_images
    )
    train_accuracy = (
        total_correct / total_images
    )

    # ========================================================
    # 9. VALIDATION
    # ========================================================

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for images, labels in valid_loader:
            images = images.to(DEVICE)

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

    valid_balanced = balanced_accuracy_score(
        y_true, y_pred
    )

    valid_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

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

    # Separate FF-C23 validation metrics.
    ff_indices = [
        i for i, record in enumerate(valid_records)
        if record["source"].startswith("ff_")
    ]

    ff_true = np.asarray(y_true)[ff_indices]
    ff_pred = np.asarray(y_pred)[ff_indices]

    ff_balanced = balanced_accuracy_score(
        ff_true, ff_pred
    )

    ff_fake_mask = ff_true == 0
    ff_real_mask = ff_true == 1

    ff_fake_recall = np.mean(
        ff_pred[ff_fake_mask] == 0
    )

    ff_real_recall = np.mean(
        ff_pred[ff_real_mask] == 1
    )

    # Preserve performance on the old dataset.
    old_indices = [
        i for i, record in enumerate(valid_records)
        if record["source"].startswith("old_")
    ]

    old_true = np.asarray(y_true)[old_indices]
    old_pred = np.asarray(y_pred)[old_indices]

    old_balanced = balanced_accuracy_score(
        old_true, old_pred
    )

    # Checkpoint selection:
    # Prioritize FF-C23 balanced accuracy,
    # but require reasonable old-domain performance.
    selection_score = (
        ff_balanced
        if old_balanced >= 0.85
        else -1.0
    )

    print("\n" + "=" * 60)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 60)

    print(f"Train loss: {train_loss:.4f}")
    print(f"Classification loss: {train_cls_loss:.4f}")
    print(f"Pairwise loss: {train_pair_loss:.4f}")
    print(f"Train accuracy: {train_accuracy:.2%}")

    print(f"\nOverall validation: {valid_accuracy:.2%}")
    print(f"Overall balanced accuracy: {valid_balanced:.2%}")
    print(f"Overall macro F1: {valid_f1:.4f}")

    print("\nFF-C23:")
    print(f"  Balanced accuracy: {ff_balanced:.2%}")
    print(f"  Fake recall: {ff_fake_recall:.2%}")
    print(f"  Genuine recall: {ff_real_recall:.2%}")

    print("\nMulti-generator:")
    print(f"  Balanced accuracy: {old_balanced:.2%}")

    print("\nSource-specific recall:")
    for source, recall in sorted(
        source_recalls.items()
    ):
        print(f"  {source}: {recall:.2%}")

    print(f"\nSelection score: {selection_score:.4f}")

    row = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "classification_loss": train_cls_loss,
        "pairwise_loss": train_pair_loss,
        "train_accuracy": train_accuracy,
        "valid_accuracy": valid_accuracy,
        "valid_balanced_accuracy": valid_balanced,
        "valid_macro_f1": valid_f1,
        "ff_balanced_accuracy": ff_balanced,
        "ff_fake_recall": ff_fake_recall,
        "ff_real_recall": ff_real_recall,
        "old_balanced_accuracy": old_balanced,
        "selection_score": selection_score,
    }

    for source, recall in source_recalls.items():
        row[f"recall_{source}"] = recall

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

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": CLASS_TO_IDX,
            "epoch": epoch + 1,
            "ff_balanced_accuracy": float(ff_balanced),
            "ff_fake_recall": float(ff_fake_recall),
            "ff_real_recall": float(ff_real_recall),
            "old_balanced_accuracy": float(old_balanced),
            "selection_score": float(selection_score),
        }, BEST_MODEL)

        print("Best Experiment 8 model saved!")

print("\nEXPERIMENT 8 TRAINING COMPLETE")
print("Best score:", round(best_score, 4))
print("Checkpoint:", BEST_MODEL)
print("History:", HISTORY)
