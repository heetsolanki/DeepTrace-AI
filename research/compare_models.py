
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32

CHECKPOINTS = {
    "Original": Path("models/efficientnet_b0_full_best.pth"),
    "Generalized": Path("models/efficientnet_b0_generalized_best.pth"),
}

DATASETS = {
    "Original StyleGAN": Path(
        "data/raw/real_vs_fake/real-vs-fake/test"
    ),
    "DeepFakeFace": Path("data/finetuning/test"),
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def load_model(checkpoint_path, class_mapping):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["class_to_idx"] != class_mapping:
        raise ValueError(
            f"Class mapping mismatch: {checkpoint_path}"
        )

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return model


def evaluate(model, loader):
    true_labels = []
    predicted_labels = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            true_labels.extend(labels.tolist())
            predicted_labels.extend(
                predictions.cpu().tolist()
            )

    accuracy = accuracy_score(
        true_labels, predicted_labels
    )

    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1, true_labels, predicted_labels


def main():
    print("DEEPTRACE AI - MODEL COMPARISON")
    print("=" * 55)
    print("Evaluation device:", DEVICE)

    for dataset_name, dataset_path in DATASETS.items():
        dataset = datasets.ImageFolder(
            dataset_path,
            transform=transform
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(DEVICE.type == "cuda")
        )

        print(f"\nDATASET: {dataset_name}")
        print("Images:", len(dataset))
        print("Class mapping:", dataset.class_to_idx)

        for model_name, checkpoint_path in CHECKPOINTS.items():
            model = load_model(
                checkpoint_path,
                dataset.class_to_idx
            )

            accuracy, macro_f1, y_true, y_pred = evaluate(
                model, loader
            )

            print(f"\nModel: {model_name}")
            print(f"Accuracy: {accuracy:.2%}")
            print(f"Macro F1: {macro_f1:.4f}")

            print("\nClassification Report:")
            print(classification_report(
                y_true,
                y_pred,
                target_names=dataset.classes,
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


if __name__ == "__main__":
    main()
