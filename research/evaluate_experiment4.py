
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from experiment4_transforms import valid_transform as exp4_transform

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODELS = {
    "Original": Path(
        "models/efficientnet_b0_full_best.pth"
    ),
    "Generalized": Path(
        "models/efficientnet_b0_generalized_best.pth"
    ),
    "Multi-generator": Path(
        "models/efficientnet_b0_multigenerator_best.pth"
    ),
    "Experiment 4": Path(
        "models/efficientnet_b0_experiment4_best.pth"
    )
}

TESTS = {
    "StyleGAN": Path(
        "data/raw/real_vs_fake/real-vs-fake/test"
    ),
    "DeepFakeFace": Path(
        "data/finetuning/test"
    ),
    "New SD2.1 + SDXL": Path(
        "data/multigenerator/test"
    ),
    "External portraits": Path(
        "data/external_test"
    ),
}

original_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = models.efficientnet_b0(weights=None)

    features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(features, 2)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    assert checkpoint["class_to_idx"] == {
        "fake": 0,
        "real": 1,
    }

    model.to(DEVICE)
    model.eval()

    return model


def evaluate(model, dataset):
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    actual = []
    predicted = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(
                predictions.cpu().tolist()
            )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    )

    fake_total = cm[0].sum()
    real_total = cm[1].sum()

    fake_recall = (
        cm[0, 0] / fake_total
        if fake_total else None
    )

    real_recall = (
        cm[1, 1] / real_total
        if real_total else None
    )

    return {
        "accuracy": accuracy_score(
            actual, predicted
        ),
        "macro_f1": (
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
            if fake_total and real_total
            else None
        ),
        "fake_recall": fake_recall,
        "real_recall": real_recall,
        "confusion_matrix": cm,
    }


def percentage(value):
    if value is None:
        return "N/A"
    return f"{value:.2%}"




print("DEEPTRACE AI - FOUR MODEL COMPARISON")
print("=" * 60)
print("Device:", DEVICE)

for test_name, test_path in TESTS.items():

    if not test_path.exists():
        print(f"\nSKIPPING {test_name}: {test_path}")
        continue

    allowed_mappings = [
        {"fake": 0, "real": 1},
        {"fake": 0},
    ]

    print(f"\n{'=' * 60}")
    print(f"DATASET: {test_name}")
    print(f"{'=' * 60}")

    for model_name, checkpoint_path in MODELS.items():

        print(f"\nMODEL: {model_name}")

        # Use the preprocessing appropriate for each model.
        selected_transform = (
            exp4_transform
            if model_name == "Experiment 4"
            else original_transform
        )

        dataset = datasets.ImageFolder(
            test_path,
            transform=selected_transform
        )

        # Validate the class mapping after dataset creation.
        if dataset.class_to_idx not in allowed_mappings:
            raise RuntimeError(
                f"Unexpected class mapping for {test_name}: "
                f"{dataset.class_to_idx}"
            )

        print("Images:", len(dataset))

        model = load_model(checkpoint_path)
        result = evaluate(model, dataset)

        print(
            "Accuracy:",
            percentage(result["accuracy"])
        )

        print(
            "Macro F1:",
            (
                f"{result['macro_f1']:.4f}"
                if result["macro_f1"] is not None
                else "N/A"
            )
        )

        print(
            "Fake Recall:",
            percentage(result["fake_recall"])
        )

        print(
            "Real Recall:",
            percentage(result["real_recall"])
        )

        print("Confusion Matrix:")
        print(result["confusion_matrix"])

        del model
        del dataset

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

print("\nEVALUATION COMPLETE")
