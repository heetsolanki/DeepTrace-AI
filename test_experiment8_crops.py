
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

from backend.services.inference import DeepfakeDetector

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "inference_tests"
OUTPUT_DIR = ROOT / "data" / "experiment8_crop_tests"
YUNET_MODEL = ROOT / "models" / "face_detection" / "yunet.onnx"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_experiment8_face(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    height, width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL),
        "",
        (width, height),
        score_threshold=0.80,
        nms_threshold=0.30,
        top_k=5000
    )

    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        return None

    # Experiment 8: select highest-confidence face
    face = max(faces, key=lambda f: f[-1])

    x, y, w, h = face[:4]

    # Expand bounding box by 30% on each axis
    margin_x = 0.30 * w
    margin_y = 0.30 * h

    x1 = max(0, int(x - margin_x))
    y1 = max(0, int(y - margin_y))
    x2 = min(width, int(x + w + margin_x))
    y2 = min(height, int(y + h + margin_y))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb)


def format_prediction(result):
    if result is None:
        return "NO FACE"

    return (
        f"{result['prediction']} "
        f"({result['confidence']:.2f}%)"
    )


def main():
    if not IMAGE_DIR.exists():
        print(f"Image directory not found: {IMAGE_DIR}")
        return

    if not YUNET_MODEL.exists():
        print(f"YuNet model not found: {YUNET_MODEL}")
        return

    detector = DeepfakeDetector()

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    correct = {
        "direct": 0,
        "current": 0,
        "experiment8": 0
    }

    evaluated = {
        "direct": 0,
        "current": 0,
        "experiment8": 0
    }

    print("\nEXPERIMENT 8 PREPROCESSING COMPARISON")
    print("=" * 75)

    for path in images:
        # Labels are based on your existing 12-image naming convention.
        actual = (
            "real" if "test" in path.stem.lower()
            else "fake"
        )

        with Image.open(path) as image:
            direct_result = detector.predict(
                image.convert("RGB")
            )

        current_result = detector.predict_from_path(path)

        experiment8_face = extract_experiment8_face(path)

        if experiment8_face is not None:
            experiment8_face.save(
                OUTPUT_DIR / f"{path.stem}_exp8_crop.png"
            )
            experiment8_result = detector.predict(
                experiment8_face
            )
        else:
            experiment8_result = None

        results = {
            "direct": direct_result,
            "current": (
                current_result
                if current_result["face_detected"]
                else None
            ),
            "experiment8": experiment8_result
        }

        print(f"\nImage: {path.name}")
        print(f"Actual: {actual}")

        for method, result in results.items():
            print(
                f"{method.upper():12}: "
                f"{format_prediction(result)}"
            )

            if result is not None:
                evaluated[method] += 1

                if result["prediction"] == actual:
                    correct[method] += 1

    print("\n" + "=" * 75)
    print("FINAL RESULTS")
    print("=" * 75)

    for method in correct:
        total = evaluated[method]

        if total > 0:
            accuracy = 100 * correct[method] / total
            print(
                f"{method.upper():12}: "
                f"{correct[method]}/{total} "
                f"({accuracy:.2f}%)"
            )
        else:
            print(f"{method.upper():12}: No predictions")

    print(f"\nSaved crops: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
[]