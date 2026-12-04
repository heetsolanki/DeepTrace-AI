
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "research/benchmark_results"
OUTPUT = RESULTS / "failure_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

exp3 = pd.read_csv(
    RESULTS / "experiment3_predictions.csv"
)

exp4 = pd.read_csv(
    RESULTS / "experiment4_predictions.csv"
)

df = exp3.merge(
    exp4,
    on=["local_path", "actual_label"],
    suffixes=("_exp3", "_exp4"),
    validate="one_to_one",
)

df["both_wrong"] = (
    (df["predicted_label_exp3"] != df["actual_label"])
    & (df["predicted_label_exp4"] != df["actual_label"])
)

df["both_correct"] = (
    (df["predicted_label_exp3"] == df["actual_label"])
    & (df["predicted_label_exp4"] == df["actual_label"])
)

# Average probability of the fake class.
df["mean_fake_probability"] = (
    df["fake_probability_exp3"]
    + df["fake_probability_exp4"]
) / 2

missed_fakes = df[
    (df["actual_label"] == "fake")
    & df["both_wrong"]
].sort_values(
    "mean_fake_probability",
    ascending=True,
).head(12)

detected_fakes = df[
    (df["actual_label"] == "fake")
    & df["both_correct"]
].sort_values(
    "mean_fake_probability",
    ascending=False,
).head(6)

correct_reals = df[
    (df["actual_label"] == "real")
    & df["both_correct"]
].sort_values(
    "mean_fake_probability",
    ascending=True,
).head(6)


def make_contact_sheet(data, title, filename, columns=4):
    if data.empty:
        print(f"No images for {title}")
        return

    rows = (len(data) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 3.2, rows * 3.7),
        squeeze=False,
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (_, record) in zip(axes.flat, data.iterrows()):
        image_path = ROOT / record["local_path"]

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            ax.imshow(image)

        ax.set_title(
            f"{image_path.name}\n"
            f"Fake score: "
            f"{record['mean_fake_probability']:.3f}",
            fontsize=9,
        )

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    path = OUTPUT / filename
    fig.savefig(path, dpi=140)
    plt.close(fig)

    print("Saved:", path)


make_contact_sheet(
    missed_fakes,
    "Fake Images Missed by Both Models",
    "missed_fakes_contact_sheet.png",
)

make_contact_sheet(
    detected_fakes,
    "Fake Images Detected by Both Models",
    "detected_fakes_contact_sheet.png",
)

make_contact_sheet(
    correct_reals,
    "Real Images Correctly Classified",
    "correct_reals_contact_sheet.png",
)

print("\nVisual failure analysis complete.")
