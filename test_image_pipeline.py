
from pathlib import Path

from backend.services.inference import DeepfakeDetector


def main():
    print("=" * 55)
    print("DEEPTRACE AI - IMAGE DETECTION PIPELINE")
    print("=" * 55)

    detector = DeepfakeDetector()

    image_path = Path("test_face.jpg")

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print(f"\nAnalyzing: {image_path}")

    result = detector.predict_from_path(image_path)

    print("\nRESULT")
    print("-" * 55)

    if not result["face_detected"]:
        print(result["message"])
        return

    print("Prediction:", result["prediction"])
    print("Confidence:", result["confidence"], "%")
    print("Device:", result["device"])
    print("Face size:", result["face_size"])

    print("\nClass probabilities:")

    for label, score in result["class_probabilities"].items():
        print(f"  {label}: {score:.2f}%")

    print("=" * 55)


if __name__ == "__main__":
    main()
