import logging
import tempfile
import warnings
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal, NoReturn

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, computed_field
from PIL import Image, UnidentifiedImageError

from backend.services.detector import FaceDetectionError
from backend.services.inference import DeepfakeDetector
from backend.services.preprocessor import prepare_rgb_image
from backend.services.video_inference import VideoInferenceError, analyze_video
from backend.services.video_processor import (
    VideoDurationError,
    VideoProcessingError,
)


logger = logging.getLogger(__name__)
detector: DeepfakeDetector | None = None

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_DECODED_PIXELS = 20_000_000
SUPPORTED_IMAGE_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}

MAX_VIDEO_FILE_SIZE = 100 * 1024 * 1024  # 100 MiB (104,857,600 bytes)
VIDEO_UPLOAD_CHUNK_SIZE = 1024 * 1024
MAX_CONCURRENT_VIDEO_REQUESTS = 2
_video_concurrency_lock = Lock()
_active_video_requests = 0
SUPPORTED_VIDEO_TYPES = {
    "video/mp4": {".mp4", ".m4v"},
    "video/quicktime": {".mov"},
    "video/x-msvideo": {".avi"},
    "video/avi": {".avi"},
    "video/webm": {".webm"},
    "video/x-matroska": {".mkv"},
}
CANONICAL_VIDEO_SUFFIXES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
    "video/avi": ".avi",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}
SUPPORTED_VIDEO_EXTENSIONS = frozenset().union(*SUPPORTED_VIDEO_TYPES.values())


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


class VideoScoresResponse(BaseModel):
    mean_full_image_fake_score: float | None
    mean_face_fake_score: float | None


class VideoFrameStatisticsResponse(BaseModel):
    frames_requested: int
    frames_analyzed: int
    frames_dropped: int
    faces_detected: int
    usable_face_predictions: int
    face_coverage: float
    frames_without_face: int
    frames_face_detection_unavailable: int
    frames_face_inference_failed: int


class VideoMetadataResponse(BaseModel):
    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int
    max_frames_sampled: int
    timestamps_available: bool


class VideoFramePredictionResponse(BaseModel):
    frame_index: int
    timestamp_seconds: float | None
    prediction: Literal["fake", "real"]
    fake_probability: float
    real_probability: float
    face_detected: bool | None
    face_detection_status: Literal["detected", "no_face", "unavailable"]
    face_analysis_status: Literal["detected", "no_face", "unavailable", "failed"]
    face_prediction: Literal["fake", "real"] | None
    face_fake_probability: float | None
    usable_face_prediction: bool
    status: Literal["success", "partial"]
    warning_codes: list[str]


class VideoPredictionResponse(BaseModel):
    status: Literal["success", "partial"]
    filename: str | None
    model: str
    device: str
    inference_strategy: str
    probability_type: Literal["uncalibrated_softmax"]
    probability_note: str
    verdict: Literal["LIKELY_AUTHENTIC", "POTENTIALLY_MANIPULATED", "INCONCLUSIVE"]
    reason: str
    threshold: float
    min_face_coverage: float
    scores: VideoScoresResponse
    frame_statistics: VideoFrameStatisticsResponse
    metadata: VideoMetadataResponse
    frames: list[VideoFramePredictionResponse]
    warning_codes: list[str]
    limitations: list[str]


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


def _validate_video_upload_metadata(file: UploadFile) -> str:
    content_type = (
        (file.content_type or "")
        .split(";", maxsplit=1)[0]
        .strip()
        .lower()
    )
    allowed_suffixes = SUPPORTED_VIDEO_TYPES.get(content_type)
    if allowed_suffixes is None:
        _raise_api_error(
            415,
            "unsupported_media_type",
            "Upload an MP4, MOV, AVI, WebM, or MKV video.",
        )

    suffix = Path(file.filename).suffix.lower() if file.filename else ""
    if suffix:
        if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            _raise_api_error(
                415,
                "unsupported_media_type",
                "Upload an MP4, MOV, AVI, WebM, or MKV video.",
            )
        if suffix not in allowed_suffixes:
            _raise_api_error(
                415,
                "media_type_mismatch",
                "The uploaded video filename extension does not match its media type.",
            )
        return suffix

    return CANONICAL_VIDEO_SUFFIXES[content_type]


async def _stream_upload_to_temp_file(file: UploadFile, suffix: str) -> Path:
    temp_path: Path | None = None
    total_bytes = 0

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            suffix=suffix,
            prefix="deeptrace_video_",
        ) as temp_file:
            temp_path = Path(temp_file.name)
            while True:
                chunk = await file.read(VIDEO_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_FILE_SIZE:
                    _raise_api_error(
                        413,
                        "upload_too_large",
                        "Video upload exceeds the 100 MiB limit.",
                    )
                temp_file.write(chunk)
            temp_file.flush()
    except HTTPException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    except OSError as error:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        logger.exception("Failed while buffering uploaded video to temporary storage.")
        _raise_api_error(
            500,
            "upload_processing_failed",
            "Unable to process the uploaded video.",
        )

    if total_bytes == 0:
        temp_path.unlink(missing_ok=True)
        _raise_api_error(
            400,
            "invalid_video",
            "The uploaded video file is empty.",
        )

    return temp_path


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


def _raise_for_video_processing_error(error: VideoProcessingError) -> NoReturn:
    if isinstance(error, VideoDurationError):
        _raise_api_error(
            422,
            "video_duration_exceeded",
            "Video exceeds the 60-second maximum duration limit.",
        )
    _raise_api_error(
        400,
        "invalid_video",
        "The uploaded video is invalid or cannot be decoded.",
    )


def _acquire_video_slot() -> bool:
    global _active_video_requests
    with _video_concurrency_lock:
        if _active_video_requests >= MAX_CONCURRENT_VIDEO_REQUESTS:
            return False
        _active_video_requests += 1
        return True


def _release_video_slot() -> None:
    global _active_video_requests
    with _video_concurrency_lock:
        if _active_video_requests > 0:
            _active_video_requests -= 1


@app.post(
    "/predict/video",
    response_model=VideoPredictionResponse,
)
async def predict_video(file: UploadFile = File(...)):
    temp_path: Path | None = None
    slot_acquired = False
    try:
        try:
            suffix = _validate_video_upload_metadata(file)
            if detector is None:
                _raise_api_error(503, "model_unavailable", "The model is not loaded.")
            if not _acquire_video_slot():
                _raise_api_error(
                    503,
                    "service_busy",
                    "Video analysis capacity is currently busy. Please retry shortly.",
                )
            slot_acquired = True
            temp_path = await _stream_upload_to_temp_file(file, suffix)
        finally:
            await file.close()

        try:
            result = await run_in_threadpool(analyze_video, temp_path, detector)
        except VideoProcessingError as error:
            _raise_for_video_processing_error(error)
        except FaceDetectionError as error:
            logger.exception("Face detection is unavailable for video inference.")
            _raise_api_error(
                503,
                "face_detection_unavailable",
                "Face analysis is temporarily unavailable.",
            )
        except (VideoInferenceError, ValueError, RuntimeError) as error:
            logger.exception("Video inference failed.")
            _raise_api_error(
                500,
                "inference_failed",
                "Video inference failed.",
            )
        except Exception as error:
            logger.exception("Unexpected error during video inference.")
            _raise_api_error(
                500,
                "inference_failed",
                "Video inference failed.",
            )
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if slot_acquired:
            _release_video_slot()

    result["filename"] = file.filename
    return result
