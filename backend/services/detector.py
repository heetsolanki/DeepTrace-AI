from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.services.preprocessor import prepare_rgb_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FACE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "face_detection" / "yunet.onnx"
)

class FaceDetectionError(RuntimeError):
    """Raised when YuNet is unavailable or returns invalid detections."""


@dataclass(frozen=True)
class FaceDetection:
    face: Image.Image | None
    face_count: int
    face_box: tuple[int, int, int, int] | None
    face_index: int | None


def detect_largest_face(image: Image.Image) -> FaceDetection:
    rgb_image = prepare_rgb_image(image)
    rgb_array = np.asarray(rgb_image)
    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return _detect_largest_face_bgr(bgr_image)


def _detect_largest_face_bgr(bgr_image: np.ndarray) -> FaceDetection:
    if not FACE_MODEL_PATH.is_file():
        raise FaceDetectionError(f"YuNet model not found: {FACE_MODEL_PATH}")

    height, width = bgr_image.shape[:2]

    try:
        detector = cv2.FaceDetectorYN.create(
            str(FACE_MODEL_PATH),
            "",
            (width, height),
            score_threshold=0.7,
            nms_threshold=0.3,
            top_k=5000,
        )
        _, faces = detector.detect(bgr_image)
    except cv2.error as error:
        raise FaceDetectionError("YuNet face detection failed.") from error

    if faces is None:
        return FaceDetection(None, 0, None, None)

    try:
        detections = np.asarray(faces)
        if detections.size == 0:
            return FaceDetection(None, 0, None, None)
        if detections.ndim != 2 or detections.shape[1] < 4:
            raise ValueError("unexpected face detection shape")

        valid_faces = []
        for index, detection in enumerate(detections):
            x, y, face_width, face_height = (
                float(value) for value in detection[:4]
            )
            if not np.isfinite((x, y, face_width, face_height)).all():
                continue
            if face_width <= 0 or face_height <= 0:
                continue

            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, int(x + face_width))
            y2 = min(height, int(y + face_height))
            if x2 <= x1 or y2 <= y1:
                continue
            valid_faces.append(
                (-(x2 - x1) * (y2 - y1), index, x1, y1, x2, y2)
            )
    except (TypeError, ValueError, OverflowError) as error:
        raise FaceDetectionError("YuNet returned invalid face detections.") from error

    if not valid_faces:
        raise FaceDetectionError("YuNet returned only invalid face detections.")

    _, face_index, x1, y1, x2, y2 = min(valid_faces)
    face_box = (x1, y1, x2 - x1, y2 - y1)
    face_rgb = cv2.cvtColor(
        bgr_image[y1:y2, x1:x2],
        cv2.COLOR_BGR2RGB,
    )
    return FaceDetection(
        Image.fromarray(face_rgb),
        len(valid_faces),
        face_box,
        face_index,
    )


def extract_face(image_path):
    """
    Detect the largest face using YuNet.

    Args:
        image_path: Path to the input image.

    Returns:
        PIL RGB image containing the detected face,
        or None if no face is detected.
    """

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return _detect_largest_face_bgr(image).face
