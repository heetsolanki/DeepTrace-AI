
from pathlib import Path
from PIL import Image

from backend.services.inference import DeepfakeDetector

print("=" * 50)
print("DeepTrace AI - Deepfake Inference Test")
print("=" * 50)

detector = DeepfakeDetector()

image_path = Path("test_face.jpg")

if not image_path.exists():
    raise FileNotFoundError(
        f"Test image not found: {image_path}"
    )

with Image.open(image_path) as image:
    result = detector.predict(image)

print("\nPrediction Results")
print("-" * 50)

print("Prediction:", result["prediction"])
print("Confidence:", result["confidence"], "%")
print("Device:", result["device"])

print("\nClass probabilities:")

for label, score in result["class_probabilities"].items():
    print(f"{label}: {score:.2f}%")

print("=" * 50)
