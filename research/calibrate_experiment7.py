
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

from compare_experiment7 import (
    DEVICE,
    CHECKPOINTS,
    load_model,
    load_ff_records,
    load_old_records,
    predict,
)

OUTPUT = Path("research/experiment8_threshold_results.csv")

THRESHOLDS = np.round(
    np.arange(0.05, 0.951, 0.05), 2
)


def calculate_results(labels, probabilities, threshold):
    # 0 = FAKE, 1 = REAL
    predictions = np.where(
        probabilities >= threshold, 0, 1
    )

    fake_mask = labels == 0
    real_mask = labels == 1

    fake_recall = np.mean(predictions[fake_mask] == 0)
    real_recall = np.mean(predictions[real_mask] == 1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            labels, predictions
        ),
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "fake_recall": fake_recall,
        "real_recall": real_recall,
        "false_positive_rate": 1 - real_recall,
    }


def main():
    print("DEEPTRACE AI - EXPERIMENT 7.1")
    print("Threshold Calibration")
    print("Device:", DEVICE)

    model = load_model(CHECKPOINTS["Experiment 8"])

    datasets_to_evaluate = {
        "FF-C23": load_ff_records(),
        "Multi-generator": load_old_records(),
    }

    all_results = []

    for dataset_name, records in datasets_to_evaluate.items():
        print("\n" + "=" * 65)
        print("DATASET:", dataset_name)
        print("Images:", len(records))

        labels, probabilities = predict(model, records)

        print(
            f"\n{'Threshold':<12}"
            f"{'Fake Recall':<15}"
            f"{'Real Recall':<15}"
            f"{'Balanced Acc.':<15}"
        )

        for threshold in THRESHOLDS:
            metrics = calculate_results(
                labels, probabilities, threshold
            )

            row = {
                "dataset": dataset_name,
                "threshold": float(threshold),
                **{
                    key: float(value)
                    for key, value in metrics.items()
                },
            }

            all_results.append(row)

            print(
                f"{threshold:<12.2f}"
                f"{metrics['fake_recall']:<15.2%}"
                f"{metrics['real_recall']:<15.2%}"
                f"{metrics['balanced_accuracy']:<15.2%}"
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(all_results)

    ff_results = [
        row for row in all_results
        if row["dataset"] == "FF-C23"
    ]

    candidates = [
        row for row in ff_results
        if row["real_recall"] >= 0.80
    ]

    print("\n" + "=" * 65)
    print("THRESHOLD ANALYSIS")
    print("=" * 65)

    if candidates:
        best = max(
            candidates,
            key=lambda row: (
                row["fake_recall"],
                row["balanced_accuracy"],
            ),
        )

        print(
            "Best threshold with >=80% genuine recall:",
            best["threshold"],
        )
        print(f"Fake recall: {best['fake_recall']:.2%}")
        print(f"Real recall: {best['real_recall']:.2%}")
        print(
            f"Balanced accuracy: "
            f"{best['balanced_accuracy']:.2%}"
        )
    else:
        print(
            "No tested threshold achieved "
            "80% genuine recall."
        )

    best_balanced = max(
        ff_results,
        key=lambda row: row["balanced_accuracy"],
    )

    print("\nHighest FF-C23 balanced accuracy:")
    print(f"Threshold: {best_balanced['threshold']}")
    print(
        f"Balanced accuracy: "
        f"{best_balanced['balanced_accuracy']:.2%}"
    )
    print(
        f"Fake recall: {best_balanced['fake_recall']:.2%}"
    )
    print(
        f"Real recall: {best_balanced['real_recall']:.2%}"
    )

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()
