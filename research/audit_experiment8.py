
from pathlib import Path

import numpy as np
import pandas as pd

from compare_experiment7 import (
    CHECKPOINTS,
    load_model,
    load_ff_records,
    predict,
)

MANIFEST = Path(
    "data/ff_c23_metadata/experiment7_faces.csv"
)

OUTPUT_DIR = Path("research/experiment8_audit")
THRESHOLD = 0.50


def main():
    print("=" * 60)
    print("DEEPTRACE AI - EXPERIMENT 8")
    print("Phase 1: Dataset and Prediction Audit")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    # Load the same filtered validation records
    # used in Experiment 7 evaluation.
    records = load_ff_records()

    print("\nValidation images:", len(records))

    model = load_model(
        CHECKPOINTS["Experiment 7"]
    )

    labels, fake_probs = predict(
        model, records
    )

    predictions = np.where(
        fake_probs >= THRESHOLD, 0, 1
    )

    # Load original metadata for crop-quality analysis.
    metadata = pd.read_csv(MANIFEST)

    metadata = metadata[
        (metadata["split"] == "val")
        & (metadata["crop_width"] >= 96)
        & (metadata["crop_height"] >= 96)
        & (metadata["face_count"] == 1)
    ].copy()

    # Use resolved paths to align metadata with predictions.
    metadata["resolved_path"] = metadata[
        "image_path"
    ].apply(
        lambda p: str(Path(p).resolve())
    )

    predictions_df = pd.DataFrame({
        "resolved_path": [
            str(Path(r["path"]).resolve())
            for r in records
        ],
        "true_label": labels,
        "predicted_label": predictions,
        "fake_probability": fake_probs,
    })

    results = metadata.merge(
        predictions_df,
        on="resolved_path",
        how="inner",
        validate="one_to_one",
    )

    if len(results) != len(records):
        raise RuntimeError(
            "Metadata and prediction counts differ."
        )

    results["correct"] = (
        results["true_label"]
        == results["predicted_label"]
    )

    results["error_type"] = np.select(
        [
            (results["true_label"] == 1)
            & (results["predicted_label"] == 0),

            (results["true_label"] == 0)
            & (results["predicted_label"] == 1),
        ],
        [
            "Real incorrectly classified as fake",
            "Fake incorrectly classified as real",
        ],
        default="Correct",
    )

    results.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    print("\nCATEGORY RESULTS")
    print("-" * 60)

    for category, group in results.groupby(
        "category"
    ):
        print(
            f"{category:<15}"
            f"Images={len(group):<5}"
            f"Accuracy={group['correct'].mean():.2%}"
        )

    print("\nCROP QUALITY COMPARISON")
    print("-" * 60)

    for category, group in results.groupby(
        "category"
    ):
        print(f"\n{category}")
        print(
            "Median crop width:",
            round(group["crop_width"].median(), 1)
        )
        print(
            "Median crop height:",
            round(group["crop_height"].median(), 1)
        )

        if "face_confidence" in group.columns:
            print(
                "Median face confidence:",
                round(
                    group["face_confidence"].median(), 4
                )
            )

        print(
            "Median fake probability:",
            round(
                group["fake_probability"].median(), 4
            )
        )

    print("\nHIGH-CONFIDENCE ERRORS")
    print("-" * 60)

    real_as_fake = results[
        (results["true_label"] == 1)
        & (results["fake_probability"] >= 0.80)
    ].sort_values(
        "fake_probability",
        ascending=False,
    )

    fake_as_real = results[
        (results["true_label"] == 0)
        & (results["fake_probability"] <= 0.20)
    ].sort_values(
        "fake_probability"
    )

    print(
        "Genuine images with P(fake) >= 0.80:",
        len(real_as_fake)
    )
    print(
        "Fake images with P(fake) <= 0.20:",
        len(fake_as_real)
    )

    real_as_fake.to_csv(
        OUTPUT_DIR / "real_as_fake.csv",
        index=False,
    )

    fake_as_real.to_csv(
        OUTPUT_DIR / "fake_as_real.csv",
        index=False,
    )

    print("\nPROBABILITY DISTRIBUTIONS")
    print("-" * 60)

    for category, group in results.groupby(
        "category"
    ):
        values = group["fake_probability"]

        print(
            f"{category:<15}"
            f"10th={values.quantile(0.10):.3f}  "
            f"Median={values.median():.3f}  "
            f"90th={values.quantile(0.90):.3f}"
        )

    print("\nAUDIT COMPLETE")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
