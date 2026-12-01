
from pathlib import Path
from collections import defaultdict
import csv
import random

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, f1_score, recall_score

SEED = 42
BATCH_SIZE = 16
EPOCHS = 8
PATIENCE = 3

DATA = Path("data/multigenerator")
START_MODEL = Path("models/efficientnet_b0_full_best.pth")
BEST_MODEL = Path("models/efficientnet_b0_multigenerator_best.pth")
HISTORY = Path("research/multigenerator_history.csv")

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

valid_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(
    DATA / "train", transform=train_transform
)

valid_dataset = datasets.ImageFolder(
    DATA / "valid", transform=valid_transform
)

assert train_dataset.class_to_idx == {
    "fake": 0, "real": 1
}
assert valid_dataset.class_to_idx == train_dataset.class_to_idx

# Map validation filenames to their original source.
with (DATA / "manifest.csv").open(
    newline="", encoding="utf-8"
) as file:
    manifest = list(csv.DictReader(file))

source_lookup = {
    str(Path(row["output_path"]).resolve()): row["source"]
    for row in manifest
    if row["split"] == "valid"
}

valid_sources = []

for path, _ in valid_dataset.samples:
    key = str(Path(path).resolve())

    if key not in source_lookup:
        raise RuntimeError(
            f"Validation source missing: {path}"
        )

    valid_sources.append(source_lookup[key])

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

model = models.efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, 2)

checkpoint = torch.load(
    START_MODEL,
    map_location="cpu",
    weights_only=True
)

assert checkpoint["class_to_idx"] == train_dataset.class_to_idx

model.load_state_dict(checkpoint["model_state_dict"])

# Fine-tune the last two feature blocks.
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
        "lr": 3e-6
    },
    {
        "params": model.classifier.parameters(),
        "lr": 3e-5
    }
])

criterion = nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)

best_score = -1.0
no_improvement = 0
history = []

BEST_MODEL.parent.mkdir(parents=True, exist_ok=True)

print("Training images:", len(train_dataset))
print("Validation images:", len(valid_dataset))
print("Validation sources:", sorted(set(valid_sources)))
print("Starting checkpoint:", START_MODEL)

for epoch in range(EPOCHS):
    model.train()

    # Keep pretrained BatchNorm statistics fixed.
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    total_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda")
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        train_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        train_total += images.size(0)

    train_accuracy = train_correct / train_total
    train_loss = total_loss / train_total

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for images, labels in valid_loader:
            images = images.to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())

    valid_accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    # Compute recall separately for every source.
    source_results = defaultdict(
        lambda: {"correct": 0, "total": 0}
    )

    for actual, predicted, source in zip(
        y_true, y_pred, valid_sources
    ):
        source_results[source]["total"] += 1

        if actual == predicted:
            source_results[source]["correct"] += 1

    source_recalls = {
        source: values["correct"] / values["total"]
        for source, values in source_results.items()
    }

    # Every source contributes equally to model selection,
    # regardless of the number of validation images.
    selection_score = (
        sum(source_recalls.values()) / len(source_recalls)
    )

    scheduler.step(selection_score)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2%}")
    print(f"Valid Accuracy: {valid_accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nSource-specific recall:")

    for source, score in sorted(source_recalls.items()):
        print(f"  {source}: {score:.2%}")

    print(f"\nSelection Score: {selection_score:.4f}")

    row = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "valid_accuracy": valid_accuracy,
        "macro_f1": macro_f1,
        "selection_score": selection_score
    }

    for source, score in source_recalls.items():
        row[f"recall_{source}"] = score

    history.append(row)

    with HISTORY.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    if selection_score > best_score:
        best_score = selection_score
        no_improvement = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_dataset.class_to_idx,
            "epoch": epoch + 1,
            "validation_accuracy": valid_accuracy,
            "macro_f1": macro_f1,
            "selection_score": selection_score,
            "source_recalls": source_recalls
        }, BEST_MODEL)

        print("Best multi-generator model saved!")
    else:
        no_improvement += 1

    if no_improvement >= PATIENCE:
        print("Early stopping triggered.")
        break

print("\nMULTI-GENERATOR TRAINING COMPLETE")
print("Best selection score:", round(best_score, 4))
print("Checkpoint:", BEST_MODEL)
print("History:", HISTORY)
