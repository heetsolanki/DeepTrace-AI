import pytest
from backend.services.video_inference import aggregate_video_predictions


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
