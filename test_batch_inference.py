
from pathlib import Path

from backend.services.inference import DeepfakeDetector


IMAGE_DIR = Path("data/inference_tests")

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    detector = DeepfakeDetector()

    if not IMAGE_DIR.exists():
        print(f"Folder not found: {IMAGE_DIR}")
        return

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    )

    if not images:
        print("No test images found.")
        return

    print("\nDEEPTRACE AI - BATCH INFERENCE")
    print("=" * 65)

    for image_path in images:
        print(f"\nImage: {image_path.name}")

        try:
            result = detector.predict_from_path(image_path)

            if not result["face_detected"]:
                print("Status: No face detected")
                continue

            print("Prediction:", result["prediction"])
            print("Confidence:", result["confidence"], "%")

            print(
                "Fake score:",
                result["class_probabilities"]["fake"],
                "%"
            )

            print(
                "Real score:",
                result["class_probabilities"]["real"],
                "%"
            )

        except Exception as error:
            print("Error:", error)

    print("\nBatch inference completed.")


if __name__ == "__main__":
    main()
