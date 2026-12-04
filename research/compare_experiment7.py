
from pathlib import Path
from collections import defaultdict
import csv

import pandas as pd
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32

CHECKPOINTS = {
    "Experiment 3": Path(
        "models/efficientnet_b0_multigenerator_best.pth"
    ),
    "Experiment 7": Path(
        "models/efficientnet_b0_experiment7_best.pth"
    ),
    "Experiment 8": Path(
        "models/efficientnet_b0_experiment8_best.pth"
    ),
    "Experiment 8.2": Path(
        "models/efficientnet_b0_experiment8_ablation_best.pth"
    ),
}

OLD_DATA = Path("data/multigenerator")
FF_MANIFEST = Path(
    "data/ff_c23_metadata/experiment7_faces.csv"
)

CLASS_TO_IDX = {"fake": 0, "real": 1}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


class ImageRecordsDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = transform(image.convert("RGB"))

        return image, record["label"]


def load_ff_records():
    df = pd.read_csv(FF_MANIFEST)

    df = df[
        (df["split"] == "val")
        & (df["crop_width"] >= 96)
        & (df["crop_height"] >= 96)
        & (df["face_count"] == 1)
    ].copy()

    records = []

    for row in df.itertuples(index=False):
        label = 1 if str(row.label).upper() == "REAL" else 0

        records.append({
            "path": str(row.image_path),
            "label": label,
            "source": str(row.category),
            "video": str(row.source_video),
        })

    return records


def load_old_records():
    dataset = datasets.ImageFolder(
        OLD_DATA / "valid"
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
        if row["split"] == "valid"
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
            "source": source,
            "video": "",
        })

    return records


def load_model(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["class_to_idx"] == CLASS_TO_IDX

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    return model


def predict(model, records):
    loader = DataLoader(
        ImageRecordsDataset(records),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    probabilities = []
    labels = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(DEVICE)

            logits = model(images)

            # Class index 0 represents FAKE.
            fake_probs = torch.softmax(
                logits, dim=1
            )[:, 0]

            probabilities.extend(
                fake_probs.cpu().numpy().tolist()
            )
            labels.extend(targets.tolist())

    return np.asarray(labels), np.asarray(probabilities)


def calculate_metrics(y_true, fake_probs, threshold=0.5):
    predictions = np.where(
        fake_probs >= threshold, 0, 1
    )

    accuracy = accuracy_score(
        y_true, predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true, predictions
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0,
    )

    # Matrix order: FAKE (0), REAL (1).
    matrix = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    )

    fake_correct = matrix[0, 0]
    fake_missed = matrix[0, 1]
    real_false_positive = matrix[1, 0]
    real_correct = matrix[1, 1]

    fake_recall = (
        fake_correct / (fake_correct + fake_missed)
        if fake_correct + fake_missed else 0
    )

    real_recall = (
        real_correct / (real_correct + real_false_positive)
        if real_correct + real_false_positive else 0
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "fake_recall": fake_recall,
        "real_recall": real_recall,
        "real_false_positive_rate": 1 - real_recall,
    }


def report_sources(records, y_true, fake_probs):
    sources = sorted(set(r["source"] for r in records))

    for source in sources:
        indices = [
            i for i, record in enumerate(records)
            if record["source"] == source
        ]

        actual = y_true[indices]
        probabilities = fake_probs[indices]

        predictions = np.where(
            probabilities >= 0.5, 0, 1
        )

        correct = np.mean(predictions == actual)

        print(
            f"  {source:<20} "
            f"{len(indices):>4} images "
            f"recall={correct:.2%}"
        )


def report_video_metrics(records, fake_probs):
    videos = defaultdict(list)

    for record, probability in zip(
        records, fake_probs
    ):
        videos[record["video"]].append(
            (record["label"], float(probability))
        )

    y_true = []
    video_probs = []

    for video, values in videos.items():
        labels = {label for label, _ in values}

        if len(labels) != 1:
            raise RuntimeError(
                f"Inconsistent video labels: {video}"
            )

        y_true.append(next(iter(labels)))
        video_probs.append(
            np.mean([p for _, p in values])
        )

    metrics = calculate_metrics(
        np.asarray(y_true),
        np.asarray(video_probs)
    )

    print("\nVideo-level FF-C23 metrics:")
    print("Videos:", len(videos))
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.2%}"
    )
    print(
        f"Fake recall: {metrics['fake_recall']:.2%}"
    )
    print(
        f"Real recall: {metrics['real_recall']:.2%}"
    )
    print(
        f"Real false-positive rate: "
        f"{metrics['real_false_positive_rate']:.2%}"
    )


def main():
    print("DEEPTRACE AI - EXPERIMENT 3 VS 7")
    print("Device:", DEVICE)

    datasets_to_evaluate = {
        "FF-C23 validation": load_ff_records(),
        "Multi-generator validation": load_old_records(),
    }

    for dataset_name, records in datasets_to_evaluate.items():
        print("\n" + "=" * 60)
        print("DATASET:", dataset_name)
        print("Images:", len(records))

        for model_name, checkpoint_path in CHECKPOINTS.items():
            print("\nMODEL:", model_name)

            model = load_model(checkpoint_path)

            y_true, fake_probs = predict(
                model, records
            )

            metrics = calculate_metrics(
                y_true, fake_probs
            )

            print(
                f"Accuracy: "
                f"{metrics['accuracy']:.2%}"
            )
            print(
                f"Balanced accuracy: "
                f"{metrics['balanced_accuracy']:.2%}"
            )
            print(
                f"Macro F1: "
                f"{metrics['macro_f1']:.4f}"
            )
            print(
                f"Fake recall: "
                f"{metrics['fake_recall']:.2%}"
            )
            print(
                f"Real recall: "
                f"{metrics['real_recall']:.2%}"
            )

            print("\nSource-specific recall:")
            report_sources(
                records, y_true, fake_probs
            )

            if dataset_name == "FF-C23 validation":
                report_video_metrics(
                    records, fake_probs
                )

            del model

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
