
from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image

MAX_VIDEO_DURATION = 60.0
MAX_VIDEO_FRAMES = 16


class VideoProcessingError(ValueError):
    """Raised when video metadata or content is invalid."""


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read and validate basic video metadata."""

    capture = cv2.VideoCapture(str(video_path))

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

        if not all(math.isfinite(v) for v in values):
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

        if frame_count < 1 or width < 1 or height < 1:
            raise VideoProcessingError(
                "Video dimensions or frame count are invalid."
            )

        duration = frame_count / fps

        if duration > MAX_VIDEO_DURATION:
            raise VideoProcessingError(
                "Video exceeds the 60-second limit."
            )

        return VideoMetadata(
            fps=float(fps),
            frame_count=frame_count,
            duration_seconds=round(duration, 3),
            width=width,
            height=height,
        )

    finally:
        capture.release()


def extract_video_frames(
    video_path: str | Path,
    max_frames: int = MAX_VIDEO_FRAMES,
) -> list[tuple[int, Image.Image]]:
    """Extract uniformly sampled RGB frames from a video."""

    if max_frames < 1 or max_frames > MAX_VIDEO_FRAMES:
        raise ValueError(
            f"max_frames must be between 1 and {MAX_VIDEO_FRAMES}."
        )

    metadata = get_video_metadata(video_path)

    sample_count = min(metadata.frame_count, max_frames)

    frame_indices = np.linspace(0, metadata.frame_count - 1, num=sample_count, dtype=int)

    capture = cv2.VideoCapture(str(video_path))
    frames = []

    try:
        if not capture.isOpened():
            raise VideoProcessingError(
                "Unable to open video for frame extraction."
            )

        for frame_index in frame_indices:
            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index),
            )

            success, frame = capture.read()

            if not success or frame is None:
                continue

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            pil_image = Image.fromarray(rgb_frame)

            frames.append(
                (int(frame_index), pil_image)
            )

        if not frames:
            raise VideoProcessingError(
                "No valid frames could be extracted."
            )

        return frames

    finally:
        capture.release()
