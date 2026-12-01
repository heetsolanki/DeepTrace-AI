
from pathlib import Path
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN
from torchvision import models, transforms
from torch import nn
import torch

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODELS = {
    "Original": "models/efficientnet_b0_full_best.pth",
    "Generalized": "models/efficientnet_b0_generalized_best.pth",
    "Multi-generator": "models/efficientnet_b0_multigenerator_best.pth"
}

ROOT = Path("data/external_test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

detector = MTCNN(
    keep_all=True,
    device=DEVICE
)


def load_model(path):
    model = models.efficientnet_b0(weights=None)
    features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(features, 2)

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True
    )

    assert checkpoint["class_to_idx"] == {
        "fake": 0, "real": 1
    }

    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(DEVICE).eval()


def crop_face(image):
    boxes, probabilities = detector.detect(image)

    if boxes is None:
        return None

    index = probabilities.argmax()
    x1, y1, x2, y2 = boxes[index]

    width = x2 - x1
    height = y2 - y1

    margin = 0.20

    x1 = max(0, int(x1 - width * margin))
    y1 = max(0, int(y1 - height * margin))
    x2 = min(image.width, int(x2 + width * margin))
    y2 = min(image.height, int(y2 + height * margin))

    return image.crop((x1, y1, x2, y2))


def predict(model, image):
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    fake_probability = probabilities[0].item()
    prediction = "fake" if fake_probability >= 0.5 else "real"

    return prediction, fake_probability


images = sorted(
    path for path in ROOT.rglob("*")
    if path.suffix.lower() in EXTENSIONS
)

print("DEEPTRACE AI - PREPROCESSING ANALYSIS")
print("=" * 70)
print("Images:", len(images))
print("Device:", DEVICE)

for model_name, checkpoint_path in MODELS.items():
    model = load_model(checkpoint_path)

    print(f"\n{'=' * 70}")
    print("MODEL:", model_name)
    print("=" * 70)

    full_correct = 0
    crop_correct = 0
    crop_count = 0

    for path in images:
        actual = path.parent.name.lower()

        image = ImageOps.exif_transpose(
            Image.open(path)
        ).convert("RGB")

        full_pred, full_prob = predict(model, image)

        cropped = crop_face(image)

        if cropped is not None:
            crop_pred, crop_prob = predict(model, cropped)
            crop_count += 1
            crop_correct += int(crop_pred == actual)
            crop_result = f"{crop_pred} ({crop_prob:.1%} fake)"
        else:
            crop_result = "NO FACE DETECTED"

        full_correct += int(full_pred == actual)

        print(
            f"{path.name:22} | "
            f"Actual: {actual:4} | "
            f"Full: {full_pred:4} ({full_prob:.1%}) | "
            f"Crop: {crop_result}"
        )

    print("\nRESULTS")
    print(
        f"Full-image accuracy: "
        f"{full_correct}/{len(images)} "
        f"({full_correct / len(images):.2%})"
    )

    if crop_count:
        print(
            f"Face-crop accuracy: "
            f"{crop_correct}/{crop_count} "
            f"({crop_correct / crop_count:.2%})"
        )

    print(f"Faces detected: {crop_count}/{len(images)}")

    del model

print("\nANALYSIS COMPLETE")
