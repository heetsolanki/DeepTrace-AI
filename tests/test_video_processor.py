
from unittest import mock

import cv2
import numpy as np
import pytest

from backend.services.video_processor import (
    VideoDurationError,
    VideoProcessingError,
    extract_video_frames,
    extract_video_frames_with_metadata,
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


def test_empty_and_missing_video_rejected(tmp_path):
    empty_path = tmp_path / "empty.mp4"
    empty_path.write_bytes(b"")

    with pytest.raises(VideoProcessingError):
        get_video_metadata(empty_path)

    with pytest.raises(VideoProcessingError):
        get_video_metadata(tmp_path / "missing.mp4")


def test_duration_over_limit_raises_video_duration_error(tmp_path):
    video_path = tmp_path / "long.mp4"
    video_path.write_bytes(b"placeholder")

    fake_capture = mock.Mock()
    fake_capture.isOpened.return_value = True
    fake_capture.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 10.0,
        cv2.CAP_PROP_FRAME_COUNT: 601.0,
        cv2.CAP_PROP_FRAME_WIDTH: 320.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
    }[prop]

    with mock.patch("backend.services.video_processor.cv2.VideoCapture", return_value=fake_capture):
        with pytest.raises(VideoDurationError):
            get_video_metadata(video_path)

    fake_capture.release.assert_called_once()


def test_oversized_dimensions_rejected(tmp_path):
    video_path = tmp_path / "huge.mp4"
    video_path.write_bytes(b"placeholder")

    fake_capture = mock.Mock()
    fake_capture.isOpened.return_value = True
    fake_capture.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 30.0,
        cv2.CAP_PROP_FRAME_COUNT: 30.0,
        cv2.CAP_PROP_FRAME_WIDTH: 10000.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 10000.0,
    }[prop]

    with mock.patch("backend.services.video_processor.cv2.VideoCapture", return_value=fake_capture):
        with pytest.raises(VideoProcessingError):
            get_video_metadata(video_path)

    fake_capture.release.assert_called_once()


def test_extract_with_metadata_reports_timestamps_on_cfr_video(sample_video):
    extraction = extract_video_frames_with_metadata(sample_video)

    assert extraction.requested_frame_count == 16
    assert extraction.decoded_frame_count == 16
    assert extraction.dropped_frame_count == 0
    assert extraction.is_partially_decoded is False
    assert extraction.timestamps_available is True
    assert extraction.warning_codes == ()
    assert extraction.frames[0].timestamp_seconds == pytest.approx(0.0)
    assert extraction.frames[-1].timestamp_seconds == pytest.approx(2.9)
    timestamps = [frame.timestamp_seconds for frame in extraction.frames]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)


def test_extract_with_metadata_does_not_invent_unreliable_timestamps(tmp_path):
    video_path = tmp_path / "vfr_or_missing_pts.mp4"
    video_path.write_bytes(b"placeholder")

    metadata_capture = mock.Mock()
    metadata_capture.isOpened.return_value = True
    metadata_capture.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 30.0,
        cv2.CAP_PROP_FRAME_COUNT: 10.0,
        cv2.CAP_PROP_FRAME_WIDTH: 64.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
    }[prop]

    decode_capture = mock.Mock()
    decode_capture.isOpened.return_value = True
    decode_capture.read.return_value = (
        True,
        np.zeros((64, 64, 3), dtype=np.uint8),
    )
    decode_capture.get.return_value = 0.0

    with mock.patch(
        "backend.services.video_processor.cv2.VideoCapture",
        side_effect=[metadata_capture, decode_capture],
    ):
        extraction = extract_video_frames_with_metadata(video_path, max_frames=4)

    assert extraction.decoded_frame_count == 4
    assert extraction.timestamps_available is False
    assert all(frame.timestamp_seconds is None for frame in extraction.frames)
    assert "frame_timestamps_unavailable" in extraction.warning_codes


def test_extract_with_metadata_reports_partial_decode(tmp_path):
    video_path = tmp_path / "partial.mp4"
    video_path.write_bytes(b"placeholder")

    metadata_capture = mock.Mock()
    metadata_capture.isOpened.return_value = True
    metadata_capture.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 10.0,
        cv2.CAP_PROP_FRAME_COUNT: 10.0,
        cv2.CAP_PROP_FRAME_WIDTH: 64.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
    }[prop]

    decode_capture = mock.Mock()
    decode_capture.isOpened.return_value = True
    valid_frame = np.zeros((64, 64, 3), dtype=np.uint8)
    read_results = [
        (True, valid_frame),
        (False, None),
        (True, valid_frame),
        (False, None),
    ]
    pos_values = [0.0, 0.0, 600.0, 0.0]
    decode_capture.read.side_effect = read_results
    decode_capture.get.side_effect = lambda prop: (
        pos_values.pop(0) if prop == cv2.CAP_PROP_POS_MSEC else 0.0
    )

    with mock.patch(
        "backend.services.video_processor.cv2.VideoCapture",
        side_effect=[metadata_capture, decode_capture],
    ):
        extraction = extract_video_frames_with_metadata(video_path, max_frames=4)

    assert extraction.requested_frame_count == 4
    assert extraction.decoded_frame_count == 2
    assert extraction.dropped_frame_count == 2
    assert extraction.is_partially_decoded is True
    assert extraction.timestamps_available is True
    assert [frame.frame_index for frame in extraction.frames] == [0, 6]
    assert [frame.timestamp_seconds for frame in extraction.frames] == [0.0, 0.6]
    assert "partial_video_decode" in extraction.warning_codes
