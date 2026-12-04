
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("research/experiment8_audit/predictions.csv")
OUTPUT_DIR = Path("research/experiment8_audit")

def video_key(source_video):
    return Path(str(source_video)).stem


def main():
    print("=" * 60)
    print("DEEPTRACE AI - EXPERIMENT 8")
    print("Phase 2: Matched Original vs Manipulated Analysis")
    print("=" * 60)

    df = pd.read_csv(INPUT)

    # Check required columns.
    required = {
        "source_video",
        "category",
        "frame_position",
        "fake_probability",
        "component_id",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
        )

    # Aggregate probabilities at the video level.
    videos = (
        df.groupby(
            ["source_video", "category", "component_id"],
            as_index=False,
        )
        .agg(
            mean_fake_probability=(
                "fake_probability", "mean"
            ),
            frames=("fake_probability", "size"),
        )
    )

    originals = videos[
        videos["category"] == "original"
    ].copy()

    originals["source_id"] = originals[
        "source_video"
    ].apply(video_key)

    manipulated = videos[
        videos["category"] != "original"
    ].copy()

    # FF-C23 manipulated filenames use:
    # sourceID_targetID.mp4
    manipulated["source_id"] = manipulated[
        "source_video"
    ].apply(
        lambda value: video_key(value).split("_")[0]
    )

    # Match only within the same disconnected component.
    pairs = manipulated.merge(
        originals[
            [
                "source_id",
                "component_id",
                "mean_fake_probability",
                "frames",
                "source_video",
            ]
        ],
        on=["source_id", "component_id"],
        how="inner",
        suffixes=("_fake", "_real"),
        validate="many_to_one",
    )

    pairs["probability_difference"] = (
        pairs["mean_fake_probability_fake"]
        - pairs["mean_fake_probability_real"]
    )

    pairs["correct_direction"] = (
        pairs["probability_difference"] > 0
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / "matched_pairs.csv"
    pairs.to_csv(output, index=False)

    print("\nMATCHING SUMMARY")
    print("-" * 60)
    print("Original videos:", len(originals))
    print("Manipulated videos:", len(manipulated))
    print("Matched video pairs:", len(pairs))
    print(
        "Unmatched manipulated videos:",
        len(manipulated) - len(pairs),
    )

    if pairs.empty:
        print("\nNo matched pairs found.")
        return

    print("\nOVERALL RESULTS")
    print("-" * 60)
    print(
        "Mean probability difference:",
        f"{pairs['probability_difference'].mean():+.4f}",
    )
    print(
        "Median probability difference:",
        f"{pairs['probability_difference'].median():+.4f}",
    )
    print(
        "Correct direction:",
        f"{pairs['correct_direction'].mean():.2%}",
    )

    print("\nBY MANIPULATION METHOD")
    print("-" * 60)

    for category, group in pairs.groupby("category"):
        print(
            f"{category:<15}"
            f"Pairs={len(group):<5}"
            f"Mean delta={group['probability_difference'].mean():+.4f}  "
            f"Correct direction={group['correct_direction'].mean():.2%}"
        )

    print("\nWORST MATCHED PAIRS")
    print("-" * 60)

    columns = [
        "source_video_fake",
        "source_video_real",
        "mean_fake_probability_fake",
        "mean_fake_probability_real",
        "probability_difference",
    ]

    print(
        pairs.sort_values(
            "probability_difference"
        )[columns].head(10).to_string(index=False)
    )

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
