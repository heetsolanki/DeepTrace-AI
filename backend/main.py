import logging
import warnings
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Literal, NoReturn

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, computed_field
from PIL import Image, UnidentifiedImageError

from backend.services.detector import FaceDetectionError
from backend.services.inference import DeepfakeDetector
from backend.services.preprocessor import prepare_rgb_image


logger = logging.getLogger(__name__)
detector: DeepfakeDetector | None = None

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_DECODED_PIXELS = 20_000_000
SUPPORTED_IMAGE_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}


class PredictionView(BaseModel):
    prediction: Literal["fake", "real"]
    fake_probability: float
    real_probability: float


class FaceAnalysisResponse(BaseModel):
    status: Literal["detected", "no_face", "unavailable"]
    face_detected: bool | None
    face_count: int | None
    prediction: Literal["fake", "real"] | None
    fake_probability: float | None
    real_probability: float | None
    error_code: str | None


class FaceDetectionResponse(BaseModel):
    status: Literal["detected", "no_face", "unavailable"]
    face_detected: bool | None
    face_count: int | None
    face_index: int | None
    face_box: tuple[int, int, int, int] | None
    selection_policy: str
    error_code: str | None


class ImagePredictionResponse(BaseModel):
    status: Literal["success", "partial"]
    filename: str | None
    model: str
    device: str
    inference_strategy: str
    probability_type: Literal["uncalibrated_softmax"]
    probability_note: str
    prediction: Literal["fake", "real"]
    confidence: float
    class_probabilities: dict[str, float]
    full_image: PredictionView
    face_analysis: FaceAnalysisResponse
    face_detection: FaceDetectionResponse
    agreement: bool | None
    warning_codes: list[str]

    @computed_field(description=(
        "Absolute distance of the full-image fake softmax score from 0.5, "
        "on a 0 to 0.5 scale. Zero means a tie. This measures score "
        "separation and does not estimate the chance of a correct prediction."
    ))
    @property
    def full_image_boundary_distance(self) -> float:
        return abs(self.full_image.fake_probability - 0.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    logger.info("Loading image inference model for %s.", app.title)
    detector = DeepfakeDetector()
    yield
    detector = None


app = FastAPI(
    title="DeepTrace AI API",
    lifespan=lifespan,
)


def _raise_api_error(status_code: int, code: str, message: str) -> NoReturn:
    raise HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message},
    )


def _decode_image(contents: bytes, content_type: str) -> Image.Image:
    expected_format = SUPPORTED_IMAGE_TYPES.get(content_type)
    if expected_format is None:
        _raise_api_error(
            415,
            "unsupported_media_type",
            "Upload a JPEG, PNG, or WebP image.",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as decoded:
                if decoded.width * decoded.height > MAX_DECODED_PIXELS:
                    _raise_api_error(
                        413,
                        "image_dimensions_exceeded",
                        "Decoded image dimensions exceed the pixel limit.",
                    )
                if decoded.format != expected_format:
                    _raise_api_error(
                        415,
                        "media_type_mismatch",
                        "The uploaded image content does not match its media type.",
                    )
                decoded.load()
                return prepare_rgb_image(decoded)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        _raise_api_error(
            413,
            "image_dimensions_exceeded",
            "Decoded image dimensions exceed the pixel limit.",
        )
    except (UnidentifiedImageError, OSError, ValueError):
        _raise_api_error(
            400,
            "invalid_image",
            "The uploaded image is invalid or corrupted.",
        )


@app.get("/")
def read_root():
    return {"message": "DeepTrace AI Backend is running!"}


@app.get("/status")
def get_status():
    return {
        "status": "operational",
        "model_loaded": detector is not None,
        "model": detector.model_name if detector is not None else None,
        "device": str(detector.device) if detector is not None else None,
        "gpu_enabled": torch.cuda.is_available(),
    }


@app.post(
    "/predict/image",
    response_model=ImagePredictionResponse,
)
async def predict_image(file: UploadFile = File(...)):
    try:
        content_type = (
            (file.content_type or "")
            .split(";", maxsplit=1)[0]
            .strip()
            .lower()
        )
        if content_type not in SUPPORTED_IMAGE_TYPES:
            _raise_api_error(
                415,
                "unsupported_media_type",
                "Upload a JPEG, PNG, or WebP image.",
            )
        contents = await file.read(MAX_FILE_SIZE + 1)
    finally:
        await file.close()

    if len(contents) > MAX_FILE_SIZE:
        _raise_api_error(
            413,
            "upload_too_large",
            "Image upload exceeds the 10 MiB limit.",
        )

    image = _decode_image(contents, content_type)

    if detector is None:
        _raise_api_error(503, "model_unavailable", "The model is not loaded.")

    try:
        result = await run_in_threadpool(detector.predict_image_views, image)
    except FaceDetectionError as error:
        logger.exception("Face detection is unavailable for image inference.")
        raise HTTPException(
            status_code=503,
            detail={
                "code": "face_detection_unavailable",
                "message": "Face analysis is temporarily unavailable.",
            },
        ) from error
    except RuntimeError as error:
        logger.exception("Image inference failed.")
        raise HTTPException(
            status_code=500,
            detail={
                "code": "inference_failed",
                "message": "Image inference failed.",
            },
        ) from error

    result["filename"] = file.filename
    if "warning_codes" not in result:
        result["warning_codes"] = (
            ["face_detection_unavailable"]
            if result["face_detection"]["status"] == "unavailable"
            else ["no_face_detected"]
            if result["face_detection"]["face_detected"] is False
            else []
        )
    return result
