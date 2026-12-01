
from pathlib import Path
import csv

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET_PATH = Path("data/external_test")
OUTPUT_PATH = Path("research/external_comparison.csv")

CHECKPOINTS = {
    "Original": Path("models/efficientnet_b0_full_best.pth"),
    "Generalized": Path("models/efficientnet_b0_generalized_best.pth")
}

CLASS_TO_IDX = {"fake": 0, "real": 1}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["class_to_idx"] != CLASS_TO_IDX:
        raise ValueError(
            f"Class mapping mismatch in {checkpoint_path}"
        )

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model


def collect_images():
    samples = []

    for label in ["real", "fake"]:
        folder = DATASET_PATH / label

        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                samples.append((path, label))

    if not samples:
        raise ValueError("No images found in external test folders.")

    return samples


def evaluate_model(model, samples, model_name):
    records = []
    y_true = []
    y_pred = []

    for path, actual_label in samples:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                tensor = transform(image).unsqueeze(0).to(DEVICE)

        except (UnidentifiedImageError, OSError) as error:
            print(f"Skipping unreadable image: {path} ({error})")
            continue

        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        fake_probability = probabilities[CLASS_TO_IDX["fake"]].item()
        real_probability = probabilities[CLASS_TO_IDX["real"]].item()

        predicted_label = (
            "fake" if fake_probability > real_probability else "real"
        )

        y_true.append(CLASS_TO_IDX[actual_label])
        y_pred.append(CLASS_TO_IDX[predicted_label])

        records.append({
            "model": model_name,
            "filename": str(path),
            "actual": actual_label,
            "predicted": predicted_label,
            "correct": predicted_label == actual_label,
            "fake_probability": round(fake_probability * 100, 2),
            "real_probability": round(real_probability * 100, 2)
        })

    return records, y_true, y_pred


def main():
    samples = collect_images()

    print("\nDEEPTRACE AI - EXTERNAL MODEL COMPARISON")
    print("=" * 55)
    print("Device:", DEVICE)
    print("Total images:", len(samples))

    all_records = []

    for model_name, checkpoint_path in CHECKPOINTS.items():
        print(f"\nEvaluating: {model_name}")

        model = load_model(checkpoint_path)

        records, y_true, y_pred = evaluate_model(
            model, samples, model_name
        )

        all_records.extend(records)

        print("Images evaluated:", len(y_true))
        print(f"Accuracy: {accuracy_score(y_true, y_pred):.2%}")

        print("\nClassification Report:")
        print(classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["fake", "real"],
            zero_division=0
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ))

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "filename",
                "actual",
                "predicted",
                "correct",
                "fake_probability",
                "real_probability"
            ]
        )
        writer.writeheader()
        writer.writerows(all_records)

    print("\nComparison saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
