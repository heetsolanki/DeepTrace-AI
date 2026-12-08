import logging
import math
import os
import pickle
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models

from backend.services.detector import (
    FaceDetectionError,
    detect_largest_face,
)
from backend.services.preprocessor import prepare_rgb_image, preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT9_MODEL_PATH = (
    PROJECT_ROOT / "models" / "efficientnet_b0_experiment9_best.pth"
)
EXPERIMENT8_MODEL_PATH = (
    PROJECT_ROOT / "models" / "efficientnet_b0_experiment8_best.pth"
)
MODEL_PATH = Path(
    os.environ.get("DEEPTRACE_MODEL_PATH", str(EXPERIMENT9_MODEL_PATH))
)
CLASS_TO_IDX = {"fake": 0, "real": 1}
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
logger = logging.getLogger(__name__)


def _read_rgb_image(image_path):
    try:
        with Image.open(image_path) as image:
            return prepare_rgb_image(image)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError(f"Invalid or corrupted image: {image_path}") from error


class DeepfakeDetector:
    def __init__(self, model_path=MODEL_PATH):
        selected_path = Path(model_path).expanduser()
        if not selected_path.is_absolute():
            selected_path = PROJECT_ROOT / selected_path
        self.checkpoint_path = selected_path.resolve()

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.checkpoint_path}"
            )

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        except (
            EOFError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            ValueError,
        ) as error:
            raise RuntimeError(
                f"Unable to safely load model checkpoint "
                f"'{self.checkpoint_path}': {error}"
            ) from error

        if not isinstance(checkpoint, dict):
            raise ValueError(
                f"Invalid model checkpoint '{self.checkpoint_path}': "
                "expected a metadata dictionary."
            )

        checkpoint_classes = checkpoint.get("class_to_idx")
        if checkpoint_classes != CLASS_TO_IDX:
            raise ValueError(
                f"Unexpected class mapping in '{self.checkpoint_path}': "
                f"{checkpoint_classes}; expected {CLASS_TO_IDX}."
            )

        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError(
                f"Invalid model checkpoint '{self.checkpoint_path}': "
                "model_state_dict is missing or invalid."
            )

        model = models.efficientnet_b0(weights=None)
        input_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(input_features, len(CLASS_TO_IDX))
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"Checkpoint '{self.checkpoint_path}' is incompatible with "
                "the expected EfficientNet-B0 architecture."
            ) from error

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.class_to_idx = CLASS_TO_IDX.copy()
        self.idx_to_class = {
            index: name for name, index in self.class_to_idx.items()
        }
        self.model_name = self._get_model_name(self.checkpoint_path)
        self.model = model.to(self.device)
        self.model.eval()
        self._inference_lock = Lock()

        print(f"Model loaded: {self.checkpoint_path}")
        print(f"Device: {self.device}")
        print(f"Classes: {self.class_to_idx}")

    @staticmethod
    def _get_model_name(checkpoint_path):
        if checkpoint_path == EXPERIMENT9_MODEL_PATH:
            return "experiment9"
        if checkpoint_path == EXPERIMENT8_MODEL_PATH:
            return "experiment8"
        return checkpoint_path.stem

    def _predict_probabilities(self, pil_image):
        tensor = preprocess_image(pil_image).unsqueeze(0).to(self.device)
        with self._inference_lock, torch.inference_mode():
            logits = self.model(tensor)
            if logits.shape != (1, len(CLASS_TO_IDX)):
                raise RuntimeError(
                    "EfficientNet-B0 returned an unexpected output shape: "
                    f"{tuple(logits.shape)}."
                )
            probabilities = torch.softmax(logits.float(), dim=1)[0].cpu()

        values = [
            float(probabilities[index])
            for index in range(len(CLASS_TO_IDX))
        ]
        if not all(
            math.isfinite(value) and 0.0 <= value <= 1.0
            for value in values
        ):
            raise RuntimeError(
                "Model produced non-finite or out-of-range probabilities."
            )
        if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError("Model probabilities do not sum to one.")
        return values

    def _format_prediction(self, probabilities):
        predicted_index = max(
            range(len(probabilities)),
            key=probabilities.__getitem__,
        )
        return {
            "prediction": self.idx_to_class[predicted_index],
            "fake_probability": probabilities[self.class_to_idx["fake"]],
            "real_probability": probabilities[self.class_to_idx["real"]],
        }

    def predict(self, pil_image):
        probabilities = self._predict_probabilities(pil_image)
        predicted_index = max(
            range(len(probabilities)),
            key=probabilities.__getitem__,
        )
        confidence = probabilities[predicted_index]
        class_scores = {
            self.idx_to_class[index]: round(probability * 100, 2)
            for index, probability in enumerate(probabilities)
        }
        return {
            "prediction": self.idx_to_class[predicted_index],
            "confidence": round(confidence * 100, 2),
            "class_probabilities": class_scores,
            "device": str(self.device),
        }

    def predict_image_views(self, pil_image):
        full_probabilities = self._predict_probabilities(pil_image)
        full_image = self._format_prediction(full_probabilities)

        detection_error = False
        try:
            detection = detect_largest_face(pil_image)
        except FaceDetectionError:
            logger.warning(
                "YuNet face analysis failed; returning full-image "
                "prediction only.",
                exc_info=True,
            )
            detection = None
            detection_error = True

        face_detected = (
            detection.face is not None if detection is not None else None
        )
        face_analysis = {
            "status": (
                "unavailable"
                if detection_error
                else "detected"
                if face_detected
                else "no_face"
            ),
            "face_detected": face_detected,
            "face_count": (
                detection.face_count if detection is not None else None
            ),
            "prediction": None,
            "fake_probability": None,
            "real_probability": None,
            "error_code": (
                "face_detection_unavailable" if detection_error else None
            ),
        }
        if detection is not None and detection.face is not None:
            face_analysis.update(
                self._format_prediction(
                    self._predict_probabilities(detection.face)
                )
            )

        predicted_index = max(
            range(len(full_probabilities)),
            key=full_probabilities.__getitem__,
        )
        class_scores = {
            self.idx_to_class[index]: round(probability * 100, 2)
            for index, probability in enumerate(full_probabilities)
        }
        return {
            "model": self.model_name,
            "device": str(self.device),
            "inference_strategy": "full_image_and_largest_yunet_crop",
            "probability_type": "uncalibrated_softmax",
            "probability_note": (
                "Uncalibrated softmax probabilities, not calibrated "
                "confidence estimates."
            ),
            "prediction": self.idx_to_class[predicted_index],
            "confidence": round(full_probabilities[predicted_index] * 100, 2),
            "class_probabilities": class_scores,
            "full_image": full_image,
            "face_analysis": face_analysis,
            "face_detection": {
                "status": face_analysis["status"],
                "face_detected": face_detected,
                "face_count": (
                    detection.face_count if detection is not None else None
                ),
                "face_index": (
                    detection.face_index if detection is not None else None
                ),
                "face_box": (
                    detection.face_box if detection is not None else None
                ),
                "selection_policy": "largest_valid_area_then_detector_order",
                "error_code": (
                    "face_detection_unavailable" if detection_error else None
                ),
            },
            "agreement": (
                full_image["prediction"] == face_analysis["prediction"]
                if face_detected
                else None
            ),
            "status": "partial" if detection_error else "success",
            "warning_codes": (
                ["face_detection_unavailable"]
                if detection_error
                else ["no_face_detected"]
                if not face_detected
                else []
            ),
        }

    def predict_from_path(self, image_path):
        """
        Run the existing YuNet face-crop inference path.

        The return format remains compatible with existing callers.
        """
        face = detect_largest_face(_read_rgb_image(image_path)).face

        if face is None:
            return {
                "prediction": None,
                "confidence": None,
                "class_probabilities": None,
                "face_detected": False,
                "device": str(self.device),
                "message": "No face detected in the image.",
            }

        result = self.predict(face)
        result["face_detected"] = True
        result["face_size"] = {
            "width": face.width,
            "height": face.height,
        }
        return result

    def predict_dual_view(self, image_path):
        """Return independent full-image and current-YuNet crop predictions."""
        image_path = Path(image_path).expanduser()
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        image_path = image_path.resolve()

        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValueError(
                f"Unsupported image format '{image_path.suffix}'. "
                "Supported formats: "
                f"{', '.join(sorted(SUPPORTED_IMAGE_SUFFIXES))}."
            )

        full_image = _read_rgb_image(image_path)
        full_result = self._format_prediction(
            self._predict_probabilities(full_image)
        )

        face = detect_largest_face(full_image).face
        if face is None:
            return {
                "status": "success",
                "model": self.model_name,
                "device": str(self.device),
                "probability_type": "uncalibrated_softmax",
                "probability_note": (
                    "Uncalibrated softmax probabilities, not calibrated "
                    "confidence estimates."
                ),
                "full_image": full_result,
                "face_analysis": {
                    "face_detected": False,
                    "prediction": None,
                    "fake_probability": None,
                    "real_probability": None,
                },
                "agreement": None,
            }

        face_result = self._format_prediction(
            self._predict_probabilities(face)
        )
        return {
            "status": "success",
            "model": self.model_name,
            "device": str(self.device),
            "probability_type": "uncalibrated_softmax",
            "probability_note": (
                "Uncalibrated softmax probabilities, not calibrated "
                "confidence estimates."
            ),
            "full_image": full_result,
            "face_analysis": {
                "face_detected": True,
                **face_result,
            },
            "agreement": (
                full_result["prediction"] == face_result["prediction"]
            ),
        }
