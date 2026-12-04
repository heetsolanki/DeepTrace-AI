
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from experiment4_transforms import valid_transform


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT / "data/independent_benchmark/manifest.csv"
)

OUTPUT_DIR = ROOT / "research/benchmark_results"

BATCH_SIZE = 32

CLASS_TO_IDX = {
    "fake": 0,
    "real": 1,
}

MODELS = {
    "experiment3": {
        "checkpoint": (
            ROOT / "models/efficientnet_b0_multigenerator_best.pth"
        ),
        "preprocessing": "standard",
    },
    "experiment4": {
        "checkpoint": (
            ROOT / "models/efficientnet_b0_experiment4_best.pth"
        ),
        "preprocessing": "bias_aware",
    },
}


standard_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class BenchmarkDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = ROOT / record["local_path"]

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image = self.transform(image)

        label = CLASS_TO_IDX[record["label"]]

        return image, label


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    with MANIFEST_PATH.open(
        newline="", encoding="utf-8"
    ) as file:
        records = list(csv.DictReader(file))

    if len(records) != 300:
        raise RuntimeError(
            f"Expected 300 images, found {len(records)}"
        )

    labels = [record["label"] for record in records]

    if labels.count("real") != 150:
        raise RuntimeError("Expected 150 real images")

    if labels.count("fake") != 150:
        raise RuntimeError("Expected 150 fake images")

    print("Verifying benchmark file hashes...")

    seen = set()

    for record in records:
        path = ROOT / record["local_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if digest != record["sha256"]:
            raise RuntimeError(
                f"Hash mismatch: {path}"
            )

        if digest in seen:
            raise RuntimeError(
                f"Duplicate image: {path}"
            )

        seen.add(digest)

    print("Manifest verification passed.")

    return records


def load_model(checkpoint_path, device):
    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features, 2
    )

    # Only load checkpoints created locally and trusted.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model


def evaluate_model(name, config, records, device):
    print("\n" + "=" * 60)
    print("Evaluating:", name)
    print("=" * 60)

    if config["preprocessing"] == "bias_aware":
        transform = valid_transform
    else:
        transform = standard_transform

    dataset = BenchmarkDataset(records, transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = load_model(
        config["checkpoint"], device
    )

    true_labels = []
    predictions = []
    fake_probabilities = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            if device.type == "cuda":
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    logits = model(images)
            else:
                logits = model(images)

            probabilities = torch.softmax(
                logits.float(), dim=1
            )

            predicted = probabilities.argmax(dim=1)

            true_labels.extend(labels.tolist())
            predictions.extend(
                predicted.cpu().tolist()
            )
            fake_probabilities.extend(
                probabilities[:, 0].cpu().tolist()
            )

    accuracy = accuracy_score(
        true_labels, predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predictions,
            labels=[0, 1],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=[0, 1],
    )

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Fake precision: {precision[0] * 100:.2f}%")
    print(f"Fake recall: {recall[0] * 100:.2f}%")
    print(f"Fake F1: {f1[0] * 100:.2f}%")
    print(f"Real recall: {recall[1] * 100:.2f}%")

    print("\nConfusion matrix:")
    print(matrix)
    print("Rows: actual [fake, real]")
    print("Cols: predicted [fake, real]")

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    prediction_path = (
        OUTPUT_DIR / f"{name}_predictions.csv"
    )

    with prediction_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "local_path",
            "actual_label",
            "predicted_label",
            "fake_probability",
        ])

        for record, prediction, probability in zip(
            records,
            predictions,
            fake_probabilities,
        ):
            predicted_label = (
                "fake" if prediction == 0 else "real"
            )

            writer.writerow([
                record["local_path"],
                record["label"],
                predicted_label,
                f"{probability:.6f}",
            ])

    return {
        "model": name,
        "accuracy": accuracy,
        "fake_precision": precision[0],
        "fake_recall": recall[0],
        "fake_f1": f1[0],
        "real_recall": recall[1],
        "tn_or_fake_correct": int(matrix[0, 0]),
        "fake_missed": int(matrix[0, 1]),
        "real_flagged": int(matrix[1, 0]),
        "real_correct": int(matrix[1, 1]),
    }


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("DEEPTRACE AI - EXPERIMENT 5")
    print("Independent Benchmark Evaluation")
    print("=" * 60)

    print("Device:", device)

    records = load_manifest()

    results = []

    for name, config in MODELS.items():
        result = evaluate_model(
            name, config, records, device
        )

        results.append(result)

    summary_path = (
        OUTPUT_DIR / "benchmark_summary.csv"
    )

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("EXPERIMENT 5 COMPLETE")
    print("=" * 60)

    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
