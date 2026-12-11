
from pathlib import Path
import math

from backend.services.inference import DeepfakeDetector
from backend.services.video_processor import extract_video_frames


def predict_video_frames(
    video_path: str | Path,
    detector: DeepfakeDetector,
) -> list[dict]:
    """Analyze sampled video frames using the existing image model."""

    frames = extract_video_frames(video_path)

    predictions = []

    for frame_index, image in frames:
        result = detector.predict_image_views(image)

        predictions.append({
            "frame_index": frame_index,
            "prediction": result["prediction"],
            "fake_probability": result["full_image"]["fake_probability"],
            "real_probability": result["full_image"]["real_probability"],
            "face_detected": result["face_detection"]["face_detected"],
            "face_prediction": result["face_analysis"]["prediction"],
            "face_fake_probability": result["face_analysis"]["fake_probability"],
            "status": result["status"],
            "warning_codes": result["warning_codes"],
        })

    return predictions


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
