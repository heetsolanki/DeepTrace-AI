
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from backend.services.preprocessor import preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "efficientnet_b0_full_best.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class DeepfakeDetector:
    def __init__(self, model_path=MODEL_PATH):
        self.device = DEVICE

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        self.class_to_idx = checkpoint["class_to_idx"]

        if len(self.class_to_idx) != 2:
            raise ValueError("Expected exactly two classes")

        self.idx_to_class = {
            index: name
            for name, index in self.class_to_idx.items()
        }

        model = models.efficientnet_b0(weights=None)

        num_features = model.classifier[1].in_features

        model.classifier[1] = nn.Linear(
            num_features,
            len(self.class_to_idx)
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = model.to(self.device)
        self.model.eval()

        print(f"Model loaded: {model_path}")
        print(f"Device: {self.device}")
        print(f"Classes: {self.class_to_idx}")

    def predict(self, pil_image):
        tensor = preprocess_image(pil_image)
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_idx = int(probabilities.argmax().item())
        confidence = float(probabilities[predicted_idx].item())

        class_scores = {
            self.idx_to_class[i]: round(
                float(probabilities[i].item()) * 100, 2
            )
            for i in range(len(self.idx_to_class))
        }

        return {
            "prediction": self.idx_to_class[predicted_idx],
            "confidence": round(confidence * 100, 2),
            "class_probabilities": class_scores,
            "device": str(self.device)
        }
