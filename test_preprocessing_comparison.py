
from pathlib import Path
from PIL import Image

from backend.services.inference import DeepfakeDetector

IMAGE_DIR = Path("data/inference_tests")
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    if not IMAGE_DIR.is_dir():
        print(f"Directory not found: {IMAGE_DIR}")
        return

    detector = DeepfakeDetector()

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED
    )

    if not images:
        print("No images found.")
        return

    direct_correct = 0
    cropped_correct = 0
    cropped_count = 0

    print("\nDIRECT vs FACE-CROPPED INFERENCE")
    print("=" * 65)

    for path in images:
        actual = (
            "real" if "test" in path.stem.lower()
            else "fake"
        )

        with Image.open(path) as image:
            direct = detector.predict(image.convert("RGB"))

        cropped = detector.predict_from_path(path)

        direct_prediction = direct["prediction"]

        if direct_prediction == actual:
            direct_correct += 1

        print(f"\nImage: {path.name}")
        print(f"Actual: {actual}")
        print(
            f"Direct: {direct_prediction} "
            f"({direct['confidence']:.2f}%)"
        )

        if cropped["face_detected"]:
            cropped_count += 1
            cropped_prediction = cropped["prediction"]

            if cropped_prediction == actual:
                cropped_correct += 1

            print(
                f"Cropped: {cropped_prediction} "
                f"({cropped['confidence']:.2f}%)"
            )
        else:
            print("Cropped: No face detected")

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    print(
        f"Direct accuracy: "
        f"{direct_correct}/{len(images)} "
        f"({direct_correct / len(images) * 100:.2f}%)"
    )

    if cropped_count:
        print(
            f"Cropped accuracy: "
            f"{cropped_correct}/{cropped_count} "
            f"({cropped_correct / cropped_count * 100:.2f}%)"
        )

    print(
        f"Face detection: {cropped_count}/{len(images)}"
    )


if __name__ == "__main__":
    main()
