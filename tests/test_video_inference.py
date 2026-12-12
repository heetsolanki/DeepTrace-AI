from threading import Lock
from unittest import mock

import pytest
import torch
from PIL import Image

from backend.services.detector import FaceDetection
from backend.services.inference import CLASS_TO_IDX, DeepfakeDetector
from backend.services.video_inference import (
    FullImageInferenceError,
    aggregate_video_predictions,
    analyze_video,
    normalize_predictions_for_aggregation,
    predict_video_frames,
)
from backend.services.video_processor import (
    ExtractedVideoFrame,
    VideoExtractionResult,
    VideoMetadata,
)


def test_video_aggregation_authentic():
    predictions = [
        {
            "fake_probability": 0.10,
            "face_detected": True,
            "face_fake_probability": 0.20,
        },
        {
            "fake_probability": 0.30,
            "face_detected": True,
            "face_fake_probability": 0.40,
        },
        {
            "fake_probability": 0.20,
            "face_detected": False,
            "face_fake_probability": None,
        },
        {
            "fake_probability": 0.40,
            "face_detected": False,
            "face_fake_probability": None,
        },
    ]

    result = aggregate_video_predictions(predictions)

    assert result["verdict"] == "LIKELY_AUTHENTIC"
    assert result["frames_analyzed"] == 4
    assert result["faces_detected"] == 2
    assert result["face_coverage"] == 0.5
    assert result["mean_full_image_fake_score"] == 0.25
    assert result["mean_face_fake_score"] == 0.3



def test_video_aggregation_manipulated():
    predictions = [
        {
            "fake_probability": 0.70,
            "face_detected": True,
            "face_fake_probability": 0.85,
        },
        {
            "fake_probability": 0.60,
            "face_detected": True,
            "face_fake_probability": 0.75,
        },
        {
            "fake_probability": 0.40,
            "face_detected": True,
            "face_fake_probability": 0.65,
        },
        {
            "fake_probability": 0.30,
            "face_detected": False,
            "face_fake_probability": None,
        },
    ]

    result = aggregate_video_predictions(predictions)

    assert result["verdict"] == "POTENTIALLY_MANIPULATED"
    assert result["frames_analyzed"] == 4
    assert result["faces_detected"] == 3
    assert result["face_coverage"] == 0.75
    assert result["mean_full_image_fake_score"] == 0.5
    assert result["mean_face_fake_score"] == 0.75


def test_video_aggregation_no_faces():
    predictions = [
        {
            "fake_probability": 0.20,
            "face_detected": False,
            "face_fake_probability": None,
        },
        {
            "fake_probability": 0.35,
            "face_detected": False,
            "face_fake_probability": None,
        },
        {
            "fake_probability": 0.15,
            "face_detected": False,
            "face_fake_probability": None,
        },
        {
            "fake_probability": 0.40,
            "face_detected": False,
            "face_fake_probability": None,
        },
    ]

    result = aggregate_video_predictions(predictions)

    assert result["verdict"] == "INCONCLUSIVE"
    assert result["reason"] == "No usable face predictions were available."
    assert result["frames_analyzed"] == 4
    assert result["faces_detected"] == 0
    assert result["face_coverage"] == 0.0
    assert result["mean_full_image_fake_score"] == 0.275
    assert result["mean_face_fake_score"] is None


def test_video_aggregation_insufficient_face_coverage():
    predictions = []

    for index in range(16):
        face_detected = index < 2

        predictions.append({
            "fake_probability": 0.30,
            "face_detected": face_detected,
            "face_fake_probability": (
                0.90 if face_detected else None
            ),
        })

    result = aggregate_video_predictions(predictions)

    assert result["verdict"] == "INCONCLUSIVE"
    assert result["reason"] == "Insufficient face coverage."
    assert result["frames_analyzed"] == 16
    assert result["faces_detected"] == 2
    assert result["face_coverage"] == 0.125
    assert result["mean_full_image_fake_score"] == 0.3
    assert result["mean_face_fake_score"] == 0.9

@pytest.mark.parametrize(
    "face_score, expected_verdict",
    [
        (0.4999, "LIKELY_AUTHENTIC"),
        (0.5000, "POTENTIALLY_MANIPULATED"),
        (0.5001, "POTENTIALLY_MANIPULATED"),
    ],
)
def test_video_aggregation_threshold_boundary(
    face_score,
    expected_verdict,
):
    predictions = [
        {
            "fake_probability": 0.40,
            "face_detected": True,
            "face_fake_probability": face_score,
        }
        for _ in range(4)
    ]

    result = aggregate_video_predictions(predictions)

    assert result["verdict"] == expected_verdict
    assert result["faces_detected"] == 4
    assert result["face_coverage"] == 1.0
    assert result["mean_face_fake_score"] == round(face_score, 4)


@pytest.mark.parametrize(
    "invalid_score",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
@pytest.mark.parametrize(
    "score_field",
    ["fake_probability", "face_fake_probability"],
)
def test_video_aggregation_invalid_scores(
    invalid_score,
    score_field,
):
    predictions = [
        {
            "fake_probability": 0.30,
            "face_detected": True,
            "face_fake_probability": 0.40,
        }
    ]

    predictions[0][score_field] = invalid_score

    with pytest.raises(ValueError):
        aggregate_video_predictions(predictions)


def test_video_aggregation_empty_predictions():
    result = aggregate_video_predictions([])

    assert result["verdict"] == "INCONCLUSIVE"
    assert result["reason"] == "No frames were analyzed."
    assert result["frames_analyzed"] == 0
    assert result["faces_detected"] == 0
    assert result["face_coverage"] == 0.0
    assert result["mean_full_image_fake_score"] is None
    assert result["mean_face_fake_score"] is None



@pytest.mark.parametrize(
    "parameter, invalid_value",
    [
        ("threshold", -0.1),
        ("threshold", 1.1),
        ("threshold", float("nan")),
        ("threshold", float("inf")),
        ("threshold", float("-inf")),
        ("min_face_coverage", -0.1),
        ("min_face_coverage", 1.1),
        ("min_face_coverage", float("nan")),
        ("min_face_coverage", float("inf")),
        ("min_face_coverage", float("-inf")),
    ],
)

def test_video_aggregation_invalid_configuration(
    parameter,
    invalid_value,
):
    predictions = [
        {
            "fake_probability": 0.30,
            "face_detected": True,
            "face_fake_probability": 0.40,
        }
    ]

    with pytest.raises(ValueError):
        aggregate_video_predictions(
            predictions,
            **{parameter: invalid_value},
        )


@pytest.mark.parametrize(
    "invalid_frame",
    [
        {
            "fake_probability": None,
            "face_detected": True,
            "face_fake_probability": 0.40,
        },
        {
            "face_detected": True,
            "face_fake_probability": 0.40,
        },
        {
            "fake_probability": 0.30,
            "face_detected": True,
            "face_fake_probability": None,
        },
        {
            "fake_probability": 0.30,
            "face_detected": False,
            "face_fake_probability": 0.40,
        },
        {
            "fake_probability": 0.30,
            "face_fake_probability": 0.40,
        },
        {
            "fake_probability": True,
            "face_detected": True,
            "face_fake_probability": 0.40,
        },
    ],
)
def test_video_aggregation_rejects_inconsistent_frames(invalid_frame):
    with pytest.raises(ValueError):
        aggregate_video_predictions([invalid_frame])


def _make_extraction_result(
    frame_count=4,
    requested_count=None,
    timestamps_available=True,
):
    requested = frame_count if requested_count is None else requested_count
    dropped = requested - frame_count
    frames = tuple(
        ExtractedVideoFrame(
            frame_index=index * 2,
            image=Image.new("RGB", (32, 32), (10 * index, 20, 30)),
            timestamp_seconds=(round((index * 2) / 10.0, 3) if timestamps_available else None),
        )
        for index in range(frame_count)
    )
    warning_codes = []
    if dropped > 0:
        warning_codes.append("partial_video_decode")
    if not timestamps_available:
        warning_codes.append("frame_timestamps_unavailable")

    return VideoExtractionResult(
        metadata=VideoMetadata(
            fps=10.0,
            frame_count=max(requested * 2, 1),
            duration_seconds=round(max(requested * 2, 1) / 10.0, 3),
            width=32,
            height=32,
        ),
        frames=frames,
        requested_frame_count=requested,
        decoded_frame_count=frame_count,
        dropped_frame_count=dropped,
        is_partially_decoded=dropped > 0,
        timestamps_available=timestamps_available,
        warning_codes=tuple(warning_codes),
    )


def _frame_view_payload(
    *,
    full_fake=0.2,
    face_detected=True,
    face_status="detected",
    face_prediction="real",
    face_fake=0.15,
    status="success",
    warning_codes=None,
):
    full_pred = "fake" if full_fake >= 0.5 else "real"
    return {
        "status": status,
        "model": "experiment9",
        "device": "cpu",
        "prediction": full_pred,
        "full_image": {
            "prediction": full_pred,
            "fake_probability": full_fake,
            "real_probability": round(1.0 - full_fake, 6),
        },
        "face_detection": {
            "status": face_status,
            "face_detected": face_detected,
        },
        "face_analysis": {
            "status": face_status,
            "face_detected": face_detected,
            "prediction": face_prediction,
            "fake_probability": face_fake,
            "real_probability": (
                round(1.0 - face_fake, 6)
                if isinstance(face_fake, (int, float)) and not isinstance(face_fake, bool)
                else None
            ),
        },
        "warning_codes": list(warning_codes or []),
    }


def test_analyze_video_distinguishes_unavailable_detection_from_no_face():
    extraction = _make_extraction_result(frame_count=4)
    detector = mock.Mock()
    detector.model_name = "experiment9"
    detector.device = "cpu"
    detector.predict_image_views.return_value = _frame_view_payload(
        full_fake=0.25,
        face_detected=None,
        face_status="unavailable",
        face_prediction=None,
        face_fake=None,
        status="partial",
        warning_codes=["face_detection_unavailable"],
    )

    with mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        result = analyze_video("dummy.mp4", detector)

    assert result["status"] == "partial"
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["scores"]["mean_full_image_fake_score"] == 0.25
    assert result["scores"]["mean_face_fake_score"] is None
    assert result["frame_statistics"]["frames_analyzed"] == 4
    assert result["frame_statistics"]["faces_detected"] == 0
    assert result["frame_statistics"]["frames_without_face"] == 0
    assert result["frame_statistics"]["frames_face_detection_unavailable"] == 4
    assert "face_detection_unavailable" in result["warning_codes"]
    assert "no_faces_detected" not in result["warning_codes"]
    assert all(frame["face_detected"] is None for frame in result["frames"])
    assert all(
        frame["face_detection_status"] == "unavailable"
        for frame in result["frames"]
    )


def test_analyze_video_handles_face_detected_without_valid_prediction():
    extraction = _make_extraction_result(frame_count=4)
    detector = mock.Mock()
    detector.model_name = "experiment9"
    detector.device = "cpu"
    detector.predict_image_views.side_effect = [
        _frame_view_payload(
            full_fake=0.30,
            face_detected=True,
            face_status="detected",
            face_prediction=None,
            face_fake=None,
        ),
        _frame_view_payload(
            full_fake=0.30,
            face_detected=True,
            face_status="detected",
            face_prediction="fake",
            face_fake=float("nan"),
        ),
        _frame_view_payload(
            full_fake=0.30,
            face_detected=True,
            face_status="detected",
            face_prediction="real",
            face_fake=0.10,
        ),
        _frame_view_payload(
            full_fake=0.30,
            face_detected=True,
            face_status="detected",
            face_prediction="real",
            face_fake=0.20,
        ),
    ]

    with mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        result = analyze_video("dummy.mp4", detector)

    assert result["status"] == "partial"
    assert result["verdict"] == "LIKELY_AUTHENTIC"
    assert result["scores"]["mean_face_fake_score"] == 0.15
    assert result["frame_statistics"]["faces_detected"] == 4
    assert result["frame_statistics"]["usable_face_predictions"] == 2
    assert result["frame_statistics"]["frames_face_inference_failed"] == 2
    assert result["frame_statistics"]["face_coverage"] == 0.5
    assert "face_inference_failed" in result["warning_codes"]
    assert result["frames"][0]["face_detected"] is True
    assert result["frames"][0]["face_analysis_status"] == "failed"
    assert result["frames"][0]["usable_face_prediction"] is False


def test_analyze_video_isolates_face_crop_runtime_failure_on_real_detector():
    extraction = _make_extraction_result(frame_count=2)
    detector = DeepfakeDetector.__new__(DeepfakeDetector)
    detector.device = torch.device("cpu")
    detector.class_to_idx = CLASS_TO_IDX.copy()
    detector.idx_to_class = {index: label for label, index in CLASS_TO_IDX.items()}
    detector.model_name = "experiment9"
    detector._inference_lock = Lock()

    face_image = Image.new("RGB", (24, 24), (100, 120, 140))

    def fake_predict_probabilities(image):
        if image.size == (24, 24):
            raise RuntimeError("face crop tensor failed")
        return [0.2, 0.8]

    with mock.patch.object(
        detector,
        "_predict_probabilities",
        side_effect=fake_predict_probabilities,
    ), mock.patch(
        "backend.services.inference.detect_largest_face",
        return_value=FaceDetection(face_image, 1, (0, 0, 24, 24), 0),
    ), mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        result = analyze_video("dummy.mp4", detector)

    assert result["status"] == "partial"
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["scores"]["mean_full_image_fake_score"] == 0.2
    assert result["scores"]["mean_face_fake_score"] is None
    assert result["frame_statistics"]["faces_detected"] == 2
    assert result["frame_statistics"]["frames_face_inference_failed"] == 2
    assert result["frame_statistics"]["frames_without_face"] == 0
    assert "face_inference_failed" in result["warning_codes"]


def test_analyze_video_raises_full_image_inference_error_on_full_image_failure():
    extraction = _make_extraction_result(frame_count=2)
    detector = mock.Mock()
    detector.predict_image_views.side_effect = RuntimeError("full image model crash")

    with mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        with pytest.raises(FullImageInferenceError):
            analyze_video("dummy.mp4", detector)


def test_analyze_video_reports_partial_decode_coverage_accurately():
    extraction = _make_extraction_result(
        frame_count=4,
        requested_count=16,
        timestamps_available=False,
    )
    detector = mock.Mock()
    detector.model_name = "experiment9"
    detector.device = "cpu"
    detector.predict_image_views.side_effect = [
        _frame_view_payload(full_fake=0.8, face_detected=True, face_fake=0.9, face_prediction="fake"),
        _frame_view_payload(full_fake=0.7, face_detected=True, face_fake=0.8, face_prediction="fake"),
        _frame_view_payload(full_fake=0.2, face_detected=False, face_status="no_face", face_prediction=None, face_fake=None),
        _frame_view_payload(full_fake=0.3, face_detected=False, face_status="no_face", face_prediction=None, face_fake=None),
    ]

    with mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        result = analyze_video("dummy.mp4", detector)

    assert result["status"] == "partial"
    assert result["verdict"] == "POTENTIALLY_MANIPULATED"
    assert result["frame_statistics"]["frames_requested"] == 16
    assert result["frame_statistics"]["frames_analyzed"] == 4
    assert result["frame_statistics"]["frames_dropped"] == 12
    assert result["frame_statistics"]["face_coverage"] == 0.5
    assert result["metadata"]["timestamps_available"] is False
    assert all(frame["timestamp_seconds"] is None for frame in result["frames"])
    assert "partial_video_decode" in result["warning_codes"]
    assert "frame_timestamps_unavailable" in result["warning_codes"]


def test_predict_video_frames_and_normalize_preserve_strict_aggregation():
    extraction = _make_extraction_result(frame_count=2, timestamps_available=True)
    detector = mock.Mock()
    detector.predict_image_views.side_effect = [
        _frame_view_payload(
            full_fake=0.4,
            face_detected=None,
            face_status="unavailable",
            face_prediction=None,
            face_fake=None,
            status="partial",
            warning_codes=["face_detection_unavailable"],
        ),
        _frame_view_payload(
            full_fake=0.2,
            face_detected=True,
            face_status="detected",
            face_prediction="real",
            face_fake=0.1,
        ),
    ]

    with mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        frames = predict_video_frames("dummy.mp4", detector)

    assert frames[0]["face_detected"] is None
    assert frames[0]["timestamp_seconds"] == 0.0
    assert frames[1]["timestamp_seconds"] == 0.2

    with pytest.raises(ValueError):
        aggregate_video_predictions(frames)

    normalized = normalize_predictions_for_aggregation(frames)
    summary = aggregate_video_predictions(normalized)
    assert summary["verdict"] == "LIKELY_AUTHENTIC"
    assert summary["faces_detected"] == 1
    assert summary["face_coverage"] == 0.5


def test_standard_detector_does_not_retry_failed_full_image_inference():
    extraction = _make_extraction_result(frame_count=1)
    detector = DeepfakeDetector.__new__(DeepfakeDetector)
    detector.device = torch.device("cpu")
    detector.class_to_idx = CLASS_TO_IDX.copy()
    detector.idx_to_class = {index: label for label, index in CLASS_TO_IDX.items()}
    detector.model_name = "experiment9"
    detector._inference_lock = Lock()

    with mock.patch.object(
        detector,
        "_predict_probabilities",
        side_effect=[RuntimeError("transient full image error"), [0.1, 0.9]],
    ) as predict_probs, mock.patch(
        "backend.services.video_inference.extract_video_frames_with_metadata",
        return_value=extraction,
    ):
        with pytest.raises(FullImageInferenceError):
            analyze_video("dummy.mp4", detector)

    assert predict_probs.call_count == 1
