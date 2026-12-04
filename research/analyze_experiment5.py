
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "research/benchmark_results"
OUTPUT_DIR = RESULTS_DIR / "failure_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "experiment3": RESULTS_DIR / "experiment3_predictions.csv",
    "experiment4": RESULTS_DIR / "experiment4_predictions.csv",
}


def load_predictions(name, path):
    df = pd.read_csv(path)

    required = {
        "local_path",
        "actual_label",
        "predicted_label",
        "fake_probability",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}"
        )

    if df["local_path"].duplicated().any():
        raise ValueError(
            f"{name}: duplicate image paths"
        )

    df["fake_probability"] = pd.to_numeric(
        df["fake_probability"],
        errors="raise",
    )

    if not df["fake_probability"].between(0, 1).all():
        raise ValueError(
            f"{name}: invalid probabilities"
        )

    return df


def analyze_model(name, df):
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    correct = (
        df["actual_label"] == df["predicted_label"]
    )

    print("Total images:", len(df))
    print("Correct:", int(correct.sum()))
    print("Incorrect:", int((~correct).sum()))

    for label in ("real", "fake"):
        subset = df[df["actual_label"] == label]

        print(f"\nActual {label.upper()} images:")
        print("Count:", len(subset))
        print(
            "Mean fake probability:",
            round(subset["fake_probability"].mean(), 4),
        )
        print(
            "Median fake probability:",
            round(subset["fake_probability"].median(), 4),
        )
        print(
            "Predicted fake:",
            int((subset["predicted_label"] == "fake").sum()),
        )

    errors = df.loc[~correct].copy()

    errors["predicted_class_confidence"] = np.where(
        errors["predicted_label"] == "fake",
        errors["fake_probability"],
        1 - errors["fake_probability"],
    )

    errors = errors.sort_values(
        "predicted_class_confidence",
        ascending=False,
    )

    errors.to_csv(
        OUTPUT_DIR / f"{name}_errors.csv",
        index=False,
    )

    print("\nTop 10 most confident errors:")

    print(
        errors[
            [
                "local_path",
                "actual_label",
                "predicted_label",
                "predicted_class_confidence",
            ]
        ].head(10).to_string(index=False)
    )

    plt.figure(figsize=(9, 5))

    for label in ("real", "fake"):
        values = df.loc[
            df["actual_label"] == label,
            "fake_probability",
        ]

        plt.hist(
            values,
            bins=np.linspace(0, 1, 21),
            alpha=0.55,
            label=f"Actual {label}",
        )

    plt.axvline(
        0.5,
        linestyle="--",
        label="Decision threshold",
    )

    plt.xlabel("Predicted probability of fake")
    plt.ylabel("Number of images")
    plt.title(f"{name}: Confidence Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{name}_confidence.png",
        dpi=160,
    )

    plt.close()

    cm = confusion_matrix(
        df["actual_label"],
        df["predicted_label"],
        labels=["fake", "real"],
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["fake", "real"],
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title(f"{name}: Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{name}_confusion.png",
        dpi=160,
    )

    plt.close()

    return errors


def compare_models(exp3, exp4):
    merged = exp3.merge(
        exp4,
        on="local_path",
        suffixes=("_exp3", "_exp4"),
        validate="one_to_one",
    )

    if len(merged) != len(exp3) or len(merged) != len(exp4):
        raise ValueError(
            "Models were evaluated on different image sets"
        )

    if not (
        merged["actual_label_exp3"]
        == merged["actual_label_exp4"]
    ).all():
        raise ValueError(
            "Ground-truth labels differ between models"
        )

    agreement = (
        merged["predicted_label_exp3"]
        == merged["predicted_label_exp4"]
    )

    correct3 = (
        merged["actual_label_exp3"]
        == merged["predicted_label_exp3"]
    )

    correct4 = (
        merged["actual_label_exp4"]
        == merged["predicted_label_exp4"]
    )

    both_wrong = ~correct3 & ~correct4

    print("\n" + "=" * 60)
    print("CROSS-MODEL COMPARISON")
    print("=" * 60)

    print(
        "Prediction agreement:",
        f"{agreement.mean() * 100:.2f}%",
    )

    print("Both correct:", int((correct3 & correct4).sum()))
    print("Both wrong:", int(both_wrong.sum()))
    print(
        "Only Experiment 3 correct:",
        int((correct3 & ~correct4).sum()),
    )
    print(
        "Only Experiment 4 correct:",
        int((~correct3 & correct4).sum()),
    )

    print(
        "Fake images missed by both:",
        int(
            (
                both_wrong
                & (merged["actual_label_exp3"] == "fake")
            ).sum()
        ),
    )

    merged["both_wrong"] = both_wrong

    merged.to_csv(
        OUTPUT_DIR / "cross_model_comparison.csv",
        index=False,
    )

    merged.loc[both_wrong].to_csv(
        OUTPUT_DIR / "both_models_wrong.csv",
        index=False,
    )


def main():
    print("=" * 60)
    print("DEEPTRACE AI - EXPERIMENT 6")
    print("Failure Analysis")
    print("=" * 60)

    data = {
        name: load_predictions(name, path)
        for name, path in FILES.items()
    }

    for name, df in data.items():
        analyze_model(name, df)

    compare_models(
        data["experiment3"],
        data["experiment4"],
    )

    print("\nAnalysis complete.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
