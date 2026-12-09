
import cv2
import numpy as np
import pytest

from backend.services.video_processor import (
    VideoProcessingError,
    extract_video_frames,
    get_video_metadata,
)


@pytest.fixture
def sample_video(tmp_path):
    """Create a short synthetic video for testing."""

    video_path = tmp_path / "sample.avi"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (320, 240),
    )

    if not writer.isOpened():
        pytest.skip("MJPG video encoder unavailable")

    for index in range(30):
        frame = np.full(
            (240, 320, 3),
            index * 5,
            dtype=np.uint8,
        )
        writer.write(frame)

    writer.release()

    return video_path


def test_video_metadata(sample_video):
    metadata = get_video_metadata(sample_video)

    assert metadata.frame_count == 30
    assert metadata.fps == pytest.approx(10.0)
    assert metadata.duration_seconds == pytest.approx(3.0)
    assert metadata.width == 320
    assert metadata.height == 240


def test_frame_extraction(sample_video):
    frames = extract_video_frames(sample_video)

    assert len(frames) == 16
    assert frames[0][0] == 0
    assert frames[-1][0] == 29

    for _, image in frames:
        assert image.size == (320, 240)
        assert image.mode == "RGB"


def test_custom_frame_count(sample_video):
    frames = extract_video_frames(
        sample_video,
        max_frames=5,
    )

    assert len(frames) == 5


def test_invalid_frame_count(sample_video):
    with pytest.raises(ValueError):
        extract_video_frames(
            sample_video,
            max_frames=0,
        )


def test_invalid_video(tmp_path):
    invalid_path = tmp_path / "invalid.mp4"
    invalid_path.write_bytes(b"not a valid video")

    with pytest.raises(VideoProcessingError):
        get_video_metadata(invalid_path)
