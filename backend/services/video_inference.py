
from pathlib import Path
import logging
import math

import backend.services.inference as inference_service
from backend.services.detector import FaceDetectionError
from backend.services.inference import DeepfakeDetector
from backend.services.video_processor import (
    MAX_VIDEO_FRAMES,
    ExtractedVideoFrame,
    VideoExtractionResult,
    extract_video_frames_with_metadata,
)

logger = logging.getLogger(__name__)
VALID_LABELS = {"fake", "real"}
_ORIGINAL_PREDICT_IMAGE_VIEWS = DeepfakeDetector.predict_image_views


class VideoInferenceError(RuntimeError):
    """Raised when video inference fails unrecoverably."""


class FullImageInferenceError(VideoInferenceError):
    """Raised when full-image frame inference fails."""


def _is_valid_probability(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


def _append_unique(target: list[str], code: str) -> None:
    if code not in target:
        target.append(code)


def _extract_valid_full_image(result: dict) -> tuple[str, float, float]:
    full_image = result.get("full_image")
    if not isinstance(full_image, dict):
        raise FullImageInferenceError(
            "Full-image inference result is missing."
        )

    prediction = full_image.get("prediction", result.get("prediction"))
    fake_probability = full_image.get("fake_probability")
    real_probability = full_image.get("real_probability")

    if (
        prediction not in VALID_LABELS
        or not _is_valid_probability(fake_probability)
        or not _is_valid_probability(real_probability)
    ):
        raise FullImageInferenceError(
            "Full-image inference returned invalid probabilities or label."
        )

    return prediction, float(fake_probability), float(real_probability)


def _uses_standard_detector_pipeline(detector: DeepfakeDetector) -> bool:
    return (
        isinstance(detector, DeepfakeDetector)
        and "predict_image_views" not in getattr(detector, "__dict__", {})
        and type(detector).predict_image_views is _ORIGINAL_PREDICT_IMAGE_VIEWS
    )


def _analyze_standard_detector_frame(
    frame: ExtractedVideoFrame,
    detector: DeepfakeDetector,
) -> dict:
    """
    Execute full-image inference, YuNet face detection, and face-crop inference
    in a single pass without retrying full-image inference on failure.
    """
    try:
        full_probabilities = detector._predict_probabilities(frame.image)
        full_image = detector._format_prediction(full_probabilities)
    except RuntimeError as error:
        raise FullImageInferenceError(
            f"Full-image inference failed on frame {frame.frame_index}."
        ) from error

    try:
        detection = inference_service.detect_largest_face(frame.image)
    except FaceDetectionError:
        logger.warning(
            "YuNet face analysis failed on frame %d; preserving full-image prediction.",
            frame.frame_index,
            exc_info=True,
        )
        return {
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "prediction": full_image["prediction"],
            "fake_probability": float(full_image["fake_probability"]),
            "real_probability": float(full_image["real_probability"]),
            "face_detected": None,
            "face_detection_status": "unavailable",
            "face_analysis_status": "unavailable",
            "face_prediction": None,
            "face_fake_probability": None,
            "usable_face_prediction": False,
            "status": "partial",
            "warning_codes": ["face_detection_unavailable"],
        }

    if detection is None or detection.face is None:
        return {
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "prediction": full_image["prediction"],
            "fake_probability": float(full_image["fake_probability"]),
            "real_probability": float(full_image["real_probability"]),
            "face_detected": False,
            "face_detection_status": "no_face",
            "face_analysis_status": "no_face",
            "face_prediction": None,
            "face_fake_probability": None,
            "usable_face_prediction": False,
            "status": "success",
            "warning_codes": ["no_face_detected"],
        }

    try:
        face_probabilities = detector._predict_probabilities(detection.face)
        face_result = detector._format_prediction(face_probabilities)
    except RuntimeError:
        logger.warning(
            "Face-crop inference failed on frame %d; preserving full-image prediction.",
            frame.frame_index,
            exc_info=True,
        )
        return {
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "prediction": full_image["prediction"],
            "fake_probability": float(full_image["fake_probability"]),
            "real_probability": float(full_image["real_probability"]),
            "face_detected": True,
            "face_detection_status": "detected",
            "face_analysis_status": "failed",
            "face_prediction": None,
            "face_fake_probability": None,
            "usable_face_prediction": False,
            "status": "partial",
            "warning_codes": ["face_inference_failed"],
        }

    return {
        "frame_index": frame.frame_index,
        "timestamp_seconds": frame.timestamp_seconds,
        "prediction": full_image["prediction"],
        "fake_probability": float(full_image["fake_probability"]),
        "real_probability": float(full_image["real_probability"]),
        "face_detected": True,
        "face_detection_status": "detected",
        "face_analysis_status": "detected",
        "face_prediction": face_result["prediction"],
        "face_fake_probability": float(face_result["fake_probability"]),
        "usable_face_prediction": True,
        "status": "success",
        "warning_codes": [],
    }


def _analyze_frame(
    frame: ExtractedVideoFrame,
    detector: DeepfakeDetector,
) -> dict:
    if _uses_standard_detector_pipeline(detector):
        return _analyze_standard_detector_frame(frame, detector)

    try:
        result = detector.predict_image_views(frame.image)
    except FaceDetectionError:
        raise
    except RuntimeError as error:
        raise FullImageInferenceError(
            f"Full-image inference failed on frame {frame.frame_index}."
        ) from error

    if not isinstance(result, dict):
        raise FullImageInferenceError(
            f"Frame {frame.frame_index} inference returned an invalid payload."
        )

    full_prediction, full_fake_prob, full_real_prob = _extract_valid_full_image(result)

    face_detection = result.get("face_detection") or {}
    face_analysis = result.get("face_analysis") or {}
    raw_face_detected = face_detection.get(
        "face_detected",
        face_analysis.get("face_detected"),
    )
    raw_detection_status = face_detection.get(
        "status",
        face_analysis.get("status"),
    )
    raw_face_analysis_status = face_analysis.get("status")
    raw_face_prediction = face_analysis.get("prediction")
    raw_face_fake_prob = face_analysis.get("fake_probability")
    raw_face_real_prob = face_analysis.get("real_probability")

    warning_codes: list[str] = []
    for code in result.get("warning_codes") or []:
        if isinstance(code, str) and code:
            _append_unique(warning_codes, code)

    if raw_detection_status == "unavailable" or raw_face_detected is None:
        _append_unique(warning_codes, "face_detection_unavailable")
        return {
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "prediction": full_prediction,
            "fake_probability": full_fake_prob,
            "real_probability": full_real_prob,
            "face_detected": None,
            "face_detection_status": "unavailable",
            "face_analysis_status": "unavailable",
            "face_prediction": None,
            "face_fake_probability": None,
            "usable_face_prediction": False,
            "status": "partial",
            "warning_codes": warning_codes,
        }

    if raw_face_detected is False or raw_detection_status == "no_face":
        if raw_face_detected is False and (
            raw_face_fake_prob is not None or raw_face_prediction is not None
        ):
            _append_unique(warning_codes, "invalid_face_prediction")
            return {
                "frame_index": frame.frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "prediction": full_prediction,
                "fake_probability": full_fake_prob,
                "real_probability": full_real_prob,
                "face_detected": False,
                "face_detection_status": "no_face",
                "face_analysis_status": "failed",
                "face_prediction": None,
                "face_fake_probability": None,
                "usable_face_prediction": False,
                "status": "partial",
                "warning_codes": warning_codes,
            }

        return {
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "prediction": full_prediction,
            "fake_probability": full_fake_prob,
            "real_probability": full_real_prob,
            "face_detected": False,
            "face_detection_status": "no_face",
            "face_analysis_status": "no_face",
            "face_prediction": None,
            "face_fake_probability": None,
            "usable_face_prediction": False,
            "status": result.get("status", "success"),
            "warning_codes": warning_codes,
        }

    if raw_face_detected is True:
        has_valid_real_prob = (
            raw_face_real_prob is None
            or _is_valid_probability(raw_face_real_prob)
        )
        face_failed_explicitly = raw_face_analysis_status in {"failed", "error", "unavailable"}
        has_usable_face_prediction = (
            not face_failed_explicitly
            and raw_face_prediction in VALID_LABELS
            and _is_valid_probability(raw_face_fake_prob)
            and has_valid_real_prob
        )
        if not has_usable_face_prediction:
            _append_unique(warning_codes, "face_inference_failed")
            return {
                "frame_index": frame.frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "prediction": full_prediction,
                "fake_probability": full_fake_prob,
                "real_probability": full_real_prob,
                "face_detected": True,
                "face_detection_status": "detected",
                "face_analysis_status": "failed",
                "face_prediction": None,
                "face_fake_probability": None,
                "usable_face_prediction": False,
                "status": "partial",
                "warning_codes": warning_codes,
            }

        return {
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "prediction": full_prediction,
            "fake_probability": full_fake_prob,
            "real_probability": full_real_prob,
            "face_detected": True,
            "face_detection_status": "detected",
            "face_analysis_status": "detected",
            "face_prediction": raw_face_prediction,
            "face_fake_probability": float(raw_face_fake_prob),
            "usable_face_prediction": True,
            "status": result.get("status", "success"),
            "warning_codes": warning_codes,
        }

    _append_unique(warning_codes, "face_detection_unavailable")
    return {
        "frame_index": frame.frame_index,
        "timestamp_seconds": frame.timestamp_seconds,
        "prediction": full_prediction,
        "fake_probability": full_fake_prob,
        "real_probability": full_real_prob,
        "face_detected": None,
        "face_detection_status": "unavailable",
        "face_analysis_status": "unavailable",
        "face_prediction": None,
        "face_fake_probability": None,
        "usable_face_prediction": False,
        "status": "partial",
        "warning_codes": warning_codes,
    }


def _analyze_extracted_frames(
    frames: tuple[ExtractedVideoFrame, ...] | list[ExtractedVideoFrame],
    detector: DeepfakeDetector,
) -> list[dict]:
    return [_analyze_frame(frame, detector) for frame in frames]


def normalize_predictions_for_aggregation(predictions: list[dict]) -> list[dict]:
    """
    Normalize frame-level results into strict aggregate_video_predictions inputs
    without dropping or mutating the original per-frame diagnostic statuses.
    """
    normalized = []
    for frame in predictions:
        full_score = frame.get("fake_probability")
        if not _is_valid_probability(full_score):
            raise FullImageInferenceError("Invalid or missing full-image score.")

        face_detected = frame.get("face_detected")
        face_score = frame.get("face_fake_probability")
        face_prediction = frame.get("face_prediction")
        face_analysis_status = frame.get("face_analysis_status")

        has_valid_prediction_label = (
            face_prediction is None
            and "face_prediction" not in frame
        ) or face_prediction in VALID_LABELS

        usable_face = (
            face_detected is True
            and face_analysis_status in (None, "detected")
            and _is_valid_probability(face_score)
            and has_valid_prediction_label
        )

        if usable_face:
            normalized.append({
                "fake_probability": float(full_score),
                "face_detected": True,
                "face_fake_probability": float(face_score),
            })
        else:
            normalized.append({
                "fake_probability": float(full_score),
                "face_detected": False,
                "face_fake_probability": None,
            })

    return normalized


def predict_video_frames(
    video_path: str | Path,
    detector: DeepfakeDetector,
) -> list[dict]:
    """Analyze sampled video frames using the existing image model."""
    extraction = extract_video_frames_with_metadata(video_path)
    return _analyze_extracted_frames(extraction.frames, detector)


def aggregate_video_predictions(
    predictions: list[dict],
    threshold: float = 0.50,
    min_face_coverage: float = 0.25,
) -> dict:
    """Aggregate frame-level predictions into a video-level result."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    if not 0.0 <= min_face_coverage <= 1.0:
        raise ValueError("min_face_coverage must be between 0 and 1.")

    total_frames = len(predictions)

    if total_frames == 0:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": "No frames were analyzed.",
            "frames_analyzed": 0,
            "faces_detected": 0,
            "face_coverage": 0.0,
            "mean_full_image_fake_score": None,
            "mean_face_fake_score": None,
        }

    
    full_scores = []
    face_scores = []

    for frame in predictions:
        full_score = frame.get("fake_probability")
        face_detected = frame.get("face_detected")
        face_score = frame.get("face_fake_probability")

        if (
            isinstance(full_score, bool)
            or not isinstance(full_score, (int, float))
            or not math.isfinite(full_score)
            or not 0.0 <= full_score <= 1.0
        ):
            raise ValueError("Invalid or missing full-image score.")

        if not isinstance(face_detected, bool):
            raise ValueError("Invalid face detection status.")

        if face_detected:
            if (
                isinstance(face_score, bool)
                or not isinstance(face_score, (int, float))
                or not math.isfinite(face_score)
                or not 0.0 <= face_score <= 1.0
            ):
                raise ValueError("Invalid or missing face score.")

            face_scores.append(face_score)

        elif face_score is not None:
            raise ValueError(
                "Face score must be None when no face is detected."
            )

        full_scores.append(full_score)

    faces_detected = len(face_scores)
    face_coverage = faces_detected / total_frames

    mean_full_score = (
        sum(full_scores) / len(full_scores)
        if full_scores else None
    )

    mean_face_score = (
        sum(face_scores) / len(face_scores)
        if face_scores else None
    )

    if faces_detected == 0:
        verdict = "INCONCLUSIVE"
        reason = "No usable face predictions were available."

    elif face_coverage < min_face_coverage:
        verdict = "INCONCLUSIVE"
        reason = "Insufficient face coverage."

    elif mean_face_score >= threshold:
        verdict = "POTENTIALLY_MANIPULATED"
        reason = "Mean face fake score exceeds the decision threshold."

    else:
        verdict = "LIKELY_AUTHENTIC"
        reason = "Mean face fake score is below the decision threshold."

    return {
        "verdict": verdict,
        "reason": reason,
        "frames_analyzed": total_frames,
        "faces_detected": faces_detected,
        "face_coverage": round(face_coverage, 4),
        "mean_full_image_fake_score": (
            round(mean_full_score, 4)
            if mean_full_score is not None else None
        ),
        "mean_face_fake_score": (
            round(mean_face_score, 4)
            if mean_face_score is not None else None
        ),
        "threshold": threshold,
        "probability_type": "uncalibrated_softmax",
    }


def analyze_video(
    video_path: str | Path,
    detector: DeepfakeDetector,
    threshold: float = 0.50,
    min_face_coverage: float = 0.25,
    max_frames: int = MAX_VIDEO_FRAMES,
) -> dict:
    """Run full video validation, frame extraction, dual-view inference, and aggregation."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    if not 0.0 <= min_face_coverage <= 1.0:
        raise ValueError("min_face_coverage must be between 0 and 1.")

    extraction: VideoExtractionResult = extract_video_frames_with_metadata(
        video_path,
        max_frames=max_frames,
    )
    frame_predictions = _analyze_extracted_frames(extraction.frames, detector)
    normalized = normalize_predictions_for_aggregation(frame_predictions)
    summary = aggregate_video_predictions(
        normalized,
        threshold=threshold,
        min_face_coverage=min_face_coverage,
    )

    frames_analyzed = len(frame_predictions)
    faces_detected = sum(
        1 for frame in frame_predictions
        if frame["face_detection_status"] == "detected"
    )
    usable_face_predictions = sum(
        1 for frame in frame_predictions
        if frame["usable_face_prediction"]
    )
    frames_without_face = sum(
        1 for frame in frame_predictions
        if frame["face_detection_status"] == "no_face"
    )
    frames_face_detection_unavailable = sum(
        1 for frame in frame_predictions
        if frame["face_detection_status"] == "unavailable"
    )
    frames_face_inference_failed = sum(
        1 for frame in frame_predictions
        if frame["face_detection_status"] == "detected"
        and frame["face_analysis_status"] == "failed"
    )

    warning_codes: list[str] = []
    for code in extraction.warning_codes:
        _append_unique(warning_codes, code)

    if frames_face_detection_unavailable > 0:
        _append_unique(warning_codes, "face_detection_unavailable")
    if frames_face_inference_failed > 0:
        _append_unique(warning_codes, "face_inference_failed")

    reason = summary["reason"]
    if usable_face_predictions == 0:
        if frames_face_detection_unavailable == frames_analyzed:
            reason = "Face detection was unavailable across all analyzed frames."
        elif frames_without_face == frames_analyzed:
            _append_unique(warning_codes, "no_faces_detected")
            reason = "No faces were detected in the analyzed frames."
        elif frames_face_inference_failed > 0:
            reason = (
                "No usable face predictions were available due to face "
                "inference failures."
            )
        else:
            reason = (
                "No usable face predictions were available; face detection "
                "was unavailable on some frames."
            )
    elif summary["verdict"] == "INCONCLUSIVE":
        _append_unique(warning_codes, "insufficient_face_coverage")
    elif frames_without_face > 0:
        _append_unique(warning_codes, "partial_face_coverage")

    overall_status = (
        "partial"
        if (
            extraction.is_partially_decoded
            or frames_face_detection_unavailable > 0
            or frames_face_inference_failed > 0
            or any(frame["status"] == "partial" for frame in frame_predictions)
        )
        else "success"
    )

    return {
        "status": overall_status,
        "model": getattr(detector, "model_name", "unknown"),
        "device": str(getattr(detector, "device", "unknown")),
        "inference_strategy": "uniform_frame_sampling_and_largest_yunet_crop",
        "probability_type": "uncalibrated_softmax",
        "probability_note": (
            "Scores are uncalibrated softmax outputs from per-frame "
            "image inference, not calibrated probabilities of authenticity. "
            "No temporal modeling is performed."
        ),
        "verdict": summary["verdict"],
        "reason": reason,
        "threshold": threshold,
        "min_face_coverage": min_face_coverage,
        "scores": {
            "mean_full_image_fake_score": summary["mean_full_image_fake_score"],
            "mean_face_fake_score": summary["mean_face_fake_score"],
        },
        "frame_statistics": {
            "frames_requested": extraction.requested_frame_count,
            "frames_analyzed": frames_analyzed,
            "frames_dropped": extraction.dropped_frame_count,
            "faces_detected": faces_detected,
            "usable_face_predictions": usable_face_predictions,
            "face_coverage": summary["face_coverage"],
            "frames_without_face": frames_without_face,
            "frames_face_detection_unavailable": frames_face_detection_unavailable,
            "frames_face_inference_failed": frames_face_inference_failed,
        },
        "metadata": {
            "fps": extraction.metadata.fps,
            "frame_count": extraction.metadata.frame_count,
            "duration_seconds": extraction.metadata.duration_seconds,
            "width": extraction.metadata.width,
            "height": extraction.metadata.height,
            "max_frames_sampled": max_frames,
            "timestamps_available": extraction.timestamps_available,
        },
        "frames": frame_predictions,
        "warning_codes": warning_codes,
        "limitations": [
            "largest_face_only",
            "uncalibrated_softmax_scores",
            "no_temporal_modeling",
        ],
    }
