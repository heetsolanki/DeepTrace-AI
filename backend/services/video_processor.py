
from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image

MAX_VIDEO_DURATION = 60.0
MAX_VIDEO_FRAMES = 16
MAX_VIDEO_FRAME_PIXELS = 40_000_000


class VideoProcessingError(ValueError):
    """Raised when video metadata or content is invalid."""


class VideoDurationError(VideoProcessingError):
    """Raised when a video exceeds the maximum supported duration."""


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int


@dataclass(frozen=True)
class ExtractedVideoFrame:
    frame_index: int
    image: Image.Image
    timestamp_seconds: float | None = None


@dataclass(frozen=True)
class VideoExtractionResult:
    metadata: VideoMetadata
    frames: tuple[ExtractedVideoFrame, ...]
    requested_frame_count: int
    decoded_frame_count: int
    dropped_frame_count: int
    is_partially_decoded: bool
    timestamps_available: bool
    warning_codes: tuple[str, ...]


def _validate_video_path(video_path: str | Path) -> Path:
    path = Path(video_path)
    try:
        if not path.is_file():
            raise VideoProcessingError("Video file does not exist.")
        if path.stat().st_size <= 0:
            raise VideoProcessingError("Video file is empty.")
    except OSError as error:
        raise VideoProcessingError("Unable to access the video file.") from error
    return path


def _validate_frame_dimensions(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise VideoProcessingError("Video dimensions are invalid.")
    if width * height > MAX_VIDEO_FRAME_PIXELS:
        raise VideoProcessingError(
            "Video frame dimensions exceed the maximum supported pixel limit."
        )


def _resolve_frame_timestamps(
    raw_frames: list[tuple[int, Image.Image, float | None]],
) -> tuple[list[float | None], bool]:
    """
    Use decoder presentation timestamps only when they are finite, non-negative,
    and strictly increasing across increasing frame indices.

    Never synthesize timestamps from nominal FPS so variable-frame-rate videos
    do not receive invented timestamps.
    """
    if not raw_frames:
        return [], False

    raw_positions = [pos_msec for _, _, pos_msec in raw_frames]
    if any(
        isinstance(pos, bool)
        or not isinstance(pos, (int, float))
        or not math.isfinite(pos)
        or pos < 0.0
        for pos in raw_positions
    ):
        return [None] * len(raw_frames), False

    if len(raw_frames) == 1:
        frame_index, _, pos_msec = raw_frames[0]
        if frame_index > 0 and pos_msec <= 0.0:
            return [None], False
        return [round(float(pos_msec) / 1000.0, 3)], True

    for index in range(1, len(raw_frames)):
        prev_frame_idx, _, prev_pos = raw_frames[index - 1]
        curr_frame_idx, _, curr_pos = raw_frames[index]
        if curr_frame_idx <= prev_frame_idx or curr_pos <= prev_pos:
            return [None] * len(raw_frames), False

    return [round(float(pos) / 1000.0, 3) for pos in raw_positions], True


def get_video_metadata(
    video_path: str | Path, *, enforce_duration_limit: bool = True
) -> VideoMetadata:
    """Read and validate basic video metadata."""
    path = _validate_video_path(video_path)
    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            raise VideoProcessingError(
                "Unable to open the video file."
            )

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count_raw = capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
        width_raw = capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
        height_raw = capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )

        values = (
            fps,
            frame_count_raw,
            width_raw,
            height_raw,
        )

        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in values
        ):
            raise VideoProcessingError(
                "Video contains invalid metadata."
            )

        if any(v <= 0 for v in values):
            raise VideoProcessingError(
                "Video metadata is incomplete or invalid."
            )

        frame_count = int(frame_count_raw)
        width = int(width_raw)
        height = int(height_raw)

        if frame_count < 1:
            raise VideoProcessingError(
                "Video dimensions or frame count are invalid."
            )
        _validate_frame_dimensions(width, height)

        duration = frame_count / fps

        if enforce_duration_limit and duration > MAX_VIDEO_DURATION:
            raise VideoDurationError(
                "Video exceeds the 60-second limit."
            )

        return VideoMetadata(
            fps=float(fps),
            frame_count=frame_count,
            duration_seconds=round(duration, 3),
            width=width,
            height=height,
        )

    except cv2.error as error:
        raise VideoProcessingError(
            "Unable to read video metadata."
        ) from error
    finally:
        capture.release()


def extract_video_frames_with_metadata(
    video_path: str | Path,
    max_frames: int = MAX_VIDEO_FRAMES,
    *,
    enforce_duration_limit: bool = True,
) -> VideoExtractionResult:
    """
    Validate video decodability and extract uniformly sampled RGB frames along
    with metadata, decode statistics, and reliable decoder timestamps.
    """
    if isinstance(max_frames, bool) or max_frames < 1 or max_frames > MAX_VIDEO_FRAMES:
        raise ValueError(
            f"max_frames must be between 1 and {MAX_VIDEO_FRAMES}."
        )

    metadata = get_video_metadata(video_path, enforce_duration_limit=enforce_duration_limit)
    sample_count = min(metadata.frame_count, max_frames)
    frame_indices = np.linspace(
        0, metadata.frame_count - 1, num=sample_count, dtype=int
    )

    capture = cv2.VideoCapture(str(video_path))
    raw_frames: list[tuple[int, Image.Image, float | None]] = []

    try:
        if not capture.isOpened():
            raise VideoProcessingError(
                "Unable to open video for frame extraction."
            )

        for frame_index in frame_indices:
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                success, frame = capture.read()
                pos_msec = capture.get(cv2.CAP_PROP_POS_MSEC)
            except cv2.error:
                continue

            if (
                not success
                or frame is None
                or not isinstance(frame, np.ndarray)
                or frame.size == 0
                or frame.ndim < 2
            ):
                continue

            frame_height, frame_width = frame.shape[:2]
            _validate_frame_dimensions(frame_width, frame_height)

            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            except cv2.error:
                continue

            pil_image = Image.fromarray(rgb_frame)
            raw_frames.append((int(frame_index), pil_image, pos_msec))

        if not raw_frames:
            raise VideoProcessingError(
                "No valid frames could be extracted."
            )
    except cv2.error as error:
        raise VideoProcessingError(
            "Unable to decode video frames."
        ) from error
    finally:
        capture.release()

    timestamps, timestamps_available = _resolve_frame_timestamps(raw_frames)
    extracted_frames = tuple(
        ExtractedVideoFrame(
            frame_index=frame_index,
            image=image,
            timestamp_seconds=timestamp,
        )
        for (frame_index, image, _), timestamp in zip(raw_frames, timestamps)
    )

    requested_count = len(frame_indices)
    decoded_count = len(extracted_frames)
    dropped_count = requested_count - decoded_count
    is_partially_decoded = dropped_count > 0

    warning_codes: list[str] = []
    if is_partially_decoded:
        warning_codes.append("partial_video_decode")
    if not timestamps_available:
        warning_codes.append("frame_timestamps_unavailable")

    return VideoExtractionResult(
        metadata=metadata,
        frames=extracted_frames,
        requested_frame_count=requested_count,
        decoded_frame_count=decoded_count,
        dropped_frame_count=dropped_count,
        is_partially_decoded=is_partially_decoded,
        timestamps_available=timestamps_available,
        warning_codes=tuple(warning_codes),
    )


def extract_video_frames(
    video_path: str | Path,
    max_frames: int = MAX_VIDEO_FRAMES,
) -> list[tuple[int, Image.Image]]:
    """Extract uniformly sampled RGB frames from a video."""
    extraction = extract_video_frames_with_metadata(
        video_path,
        max_frames=max_frames,
    )
    return [(frame.frame_index, frame.image) for frame in extraction.frames]
