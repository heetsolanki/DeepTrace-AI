"""Lazy PyAV adapter for deterministic FF-C23 frame PTS inspection.

The adapter records file-relative presentation times only. It does not infer
source-time offsets or assign verified alignment statuses.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from research.align_ff_c23_v1 import (
    ALLOWED_DEVELOPMENT_SPLITS,
    ALLOWED_ORIGINAL_SPLITS,
    DatasetRecord,
    FrameTimestamp,
    ValidatedPilotInputs,
    VideoAllowlistEntry,
    VideoStreamMetadata,
    validate_video_paths,
)


PROCESSING_VERSION = "ff_c23_pts_decoder_v1"
AV_TIME_BASE = 1_000_000


class PyAVStatus(str, Enum):
    READY = "READY"
    BLOCKED = "BLOCKED"


class PtsIssueCode(str, Enum):
    NO_FRAMES = "no_frames_decoded"
    MISSING_PTS = "missing_pts"
    DUPLICATE_PTS = "duplicate_pts"
    NONMONOTONIC_PTS = "nonmonotonic_pts"
    FRAME_COUNT_MISMATCH = "decoded_frame_count_mismatch"


class PyAVAdapterError(RuntimeError):
    """Base class for adapter errors."""


class PyAVUnavailableError(PyAVAdapterError):
    """Raised when PyAV is missing or unavailable."""


class PyAVDecodeError(PyAVAdapterError):
    """Raised when PyAV cannot inspect or decode an allowlisted video."""


class UnsafeVideoInputError(PyAVAdapterError):
    """Raised when the requested video is outside the validated dev allowlist."""


class PtsSequenceError(PyAVAdapterError):
    """Raised when timestamps are unsafe to bind for alignment."""


@dataclass(frozen=True)
class PyAVPreflight:
    status: PyAVStatus
    version: str
    message: str


@dataclass(frozen=True)
class PtsIssue:
    code: PtsIssueCode
    frame_index: int | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code.value,
            "frame_index": self.frame_index,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DecodedFramePts:
    frame_index: int
    pts: int | None
    time_base: Fraction
    time_base_source: str
    absolute_presentation_time: Fraction | None
    file_relative_time: Fraction | None
    local_frame_interval: Fraction | None

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "pts": self.pts,
            "time_base": _rational_text(self.time_base),
            "time_base_source": self.time_base_source,
            "absolute_presentation_time": _rational_text(
                self.absolute_presentation_time
            ),
            "file_relative_time": _rational_text(self.file_relative_time),
            "local_frame_interval": _rational_text(self.local_frame_interval),
        }


@dataclass(frozen=True)
class VideoPtsSequence:
    video_id: str
    component_id: str
    development_split: str
    source_manifest_hash: str
    allowed_record_ids: tuple[str, ...]
    approved_record_positions: tuple[tuple[str, int | None], ...]
    stream_metadata: VideoStreamMetadata
    stream_index: int
    codec_name: str
    width: int | None
    height: int | None
    container_start_time: Fraction | None
    effective_file_start_time: Fraction | None
    start_time_source: str
    reported_frame_count: int | None
    frames: tuple[DecodedFramePts, ...]
    issues: tuple[PtsIssue, ...]
    variable_frame_rate: bool | None
    _approved_records: tuple[DatasetRecord, ...] = field(
        repr=False, compare=False
    )

    @property
    def valid_for_alignment(self) -> bool:
        return bool(self.frames) and not self.issues

    @property
    def frame_index_to_pts(self) -> Mapping[int, tuple[int | None, Fraction]]:
        return {
            frame.frame_index: (frame.pts, frame.time_base)
            for frame in self.frames
        }

    def to_dict(self) -> dict[str, object]:
        metadata = self.stream_metadata
        return {
            "processing_version": PROCESSING_VERSION,
            "video_id": self.video_id,
            "component_id": self.component_id,
            "development_split": self.development_split,
            "source_manifest_hash": self.source_manifest_hash,
            "approved_record_positions": [
                {"record_id": record_id, "frame_position": frame_position}
                for record_id, frame_position in self.approved_record_positions
            ],
            "stream": {
                "stream_index": self.stream_index,
                "time_base": _rational_text(metadata.time_base),
                "stream_start_pts": metadata.stream_start_pts,
                "nominal_fps": _rational_text(metadata.nominal_fps),
                "reported_frame_count": metadata.frame_count,
                "codec_name": self.codec_name,
                "width": self.width,
                "height": self.height,
                "container_start_time": _rational_text(
                    self.container_start_time
                ),
                "effective_file_start_time": _rational_text(
                    self.effective_file_start_time
                ),
                "start_time_source": self.start_time_source,
            },
            "variable_frame_rate": self.variable_frame_rate,
            "valid_for_alignment": self.valid_for_alignment,
            "frames": [frame.to_dict() for frame in self.frames],
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def serialize(self) -> str:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ) + "\n"

    def bind_records(
        self, records: Sequence[DatasetRecord]
    ) -> tuple[FrameTimestamp, ...]:
        """Bind decoded frame positions to existing dev manifest records."""
        if not self.valid_for_alignment:
            raise PtsSequenceError(
                f"PTS sequence for {self.video_id!r} has issues: "
                + ", ".join(issue.code.value for issue in self.issues)
            )
        if self.effective_file_start_time is None:
            raise PtsSequenceError(
                f"No file-relative time origin for {self.video_id!r}"
            )
        if not records:
            return ()

        if any(
            record.video_id != self.video_id
            or not record.is_ff_c23
            or record.component_id != self.component_id
            or record.development_split != self.development_split
            or record.development_split not in ALLOWED_DEVELOPMENT_SPLITS
            or record.record_id not in self.allowed_record_ids
            for record in records
        ):
            raise UnsafeVideoInputError(
                "Frame binding records must be FF-C23 development records "
                "from one video"
            )
        splits = {record.development_split for record in records}
        if len(splits) != 1:
            raise UnsafeVideoInputError("Frame binding records cross splits")
        record_ids = [record.record_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise UnsafeVideoInputError("Frame binding has duplicate record IDs")
        if not set(record_ids).issubset(self.allowed_record_ids):
            raise UnsafeVideoInputError(
                "Frame binding contains records outside this allowlist entry"
            )
        approved_positions = dict(self.approved_record_positions)
        approved_records = {
            record.record_id: record for record in self._approved_records
        }
        if any(
            approved_positions.get(record.record_id) != record.frame_position
            or approved_records.get(record.record_id) != record
            or record.original_split not in ALLOWED_ORIGINAL_SPLITS
            for record in records
        ):
            raise UnsafeVideoInputError(
                "Frame-to-record assignment differs from the approved manifest"
            )

        frames_by_index = {frame.frame_index: frame for frame in self.frames}
        common_time_base = _fraction_gcd(
            [self.stream_metadata.time_base]
            + [frame.time_base for frame in self.frames]
        )
        start_pts = _exact_integer(
            self.effective_file_start_time / common_time_base,
            "effective file start time",
        )

        bound: list[FrameTimestamp] = []
        for record in sorted(records, key=lambda item: (item.frame_position, item.record_id)):
            if record.frame_position is None:
                raise UnsafeVideoInputError(
                    f"Record {record.record_id!r} lacks frame_position"
                )
            frame = frames_by_index.get(record.frame_position)
            if frame is None or frame.pts is None:
                raise PtsSequenceError(
                    f"Manifest frame position {record.frame_position} is "
                    f"unavailable for {record.record_id!r}"
                )
            absolute_time = frame.absolute_presentation_time
            if absolute_time is None:
                raise PtsSequenceError(
                    f"Frame {frame.frame_index} has no presentation time"
                )
            pts = _exact_integer(
                absolute_time / common_time_base,
                f"frame {frame.frame_index} PTS",
            )
            bound.append(
                FrameTimestamp(
                    record_id=record.record_id,
                    video_id=self.video_id,
                    frame_index=frame.frame_index,
                    pts=pts,
                    time_base=common_time_base,
                    stream_start_pts=start_pts,
                    local_frame_interval=frame.local_frame_interval,
                )
            )
        return tuple(bound)


class ContainerOpener(Protocol):
    def __call__(self, path: str, *, mode: str = "r") -> Any:
        """Open a media container."""


def _fraction(value: object, name: str) -> Fraction:
    if isinstance(value, bool):
        raise PyAVDecodeError(f"{name} must be a rational number")
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, int):
        result = Fraction(value)
    elif (
        hasattr(value, "numerator")
        and hasattr(value, "denominator")
    ):
        result = Fraction(int(value.numerator), int(value.denominator))
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise PyAVDecodeError(f"Invalid {name}: {value!r}") from exc
    else:
        raise PyAVDecodeError(
            f"{name} must be an exact rational, got {type(value).__name__}"
        )
    return result


def _optional_fraction(value: object, name: str) -> Fraction | None:
    if value is None:
        return None
    return _fraction(value, name)


def _rational_text(value: Fraction | None) -> str:
    if value is None:
        return ""
    return f"{value.numerator}/{value.denominator}"


def _contains_reserved_scope_path(value: str) -> bool:
    reserved = {"test", "holdout", "final_test", "final_holdout"}
    return any(
        part.casefold() in reserved
        for part in value.replace("\\", "/").split("/")
    )


def _fraction_gcd(values: Sequence[Fraction]) -> Fraction:
    if not values:
        raise ValueError("At least one time base is required")
    if any(value <= 0 for value in values):
        raise ValueError("Time bases must be positive")
    denominator = lcm(*(value.denominator for value in values))
    scaled = [
        abs(value.numerator) * (denominator // value.denominator)
        for value in values
    ]
    numerator = reduce(gcd, scaled)
    if numerator == 0:
        raise ValueError("Cannot derive a zero common time base")
    return Fraction(numerator, denominator)


def _exact_integer(value: Fraction, description: str) -> int:
    if value.denominator != 1:
        raise PtsSequenceError(
            f"{description} cannot be represented exactly on the common time base"
        )
    return value.numerator


def preflight_pyav() -> PyAVPreflight:
    """Check PyAV availability without importing it or opening media."""
    try:
        spec = importlib.util.find_spec("av")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return PyAVPreflight(
            status=PyAVStatus.BLOCKED,
            version="",
            message="BLOCKED: PyAV is unavailable; no fallback to OpenCV is allowed.",
        )
    try:
        version = importlib.metadata.version("av")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return PyAVPreflight(
        status=PyAVStatus.READY,
        version=version,
        message="PyAV is available; verify the pinned runtime before decoding.",
    )


class PyAVPtsDecoder:
    """Decode authoritative frame PTS for explicitly allowlisted dev videos."""

    def __init__(
        self,
        approved_video_root: Path | str,
        approved_manifest_sha256: str,
        *,
        opener: ContainerOpener | None = None,
        stream_index: int | None = None,
    ) -> None:
        self.approved_video_root = Path(approved_video_root)
        if (
            len(approved_manifest_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in approved_manifest_sha256.casefold()
            )
        ):
            raise ValueError("approved_manifest_sha256 must be a SHA-256 hex digest")
        self.approved_manifest_sha256 = approved_manifest_sha256.casefold()
        self._opener = opener
        self.stream_index = stream_index

    def decode_video(
        self, pilot_inputs: ValidatedPilotInputs, video_id: str
    ) -> VideoPtsSequence:
        entry = self._validated_entry(pilot_inputs, video_id)
        path_map = validate_video_paths(
            (entry,), self.approved_video_root
        )
        validated_path = path_map[video_id]
        declared_path = pilot_inputs.resolved_video_paths.get(video_id)
        if declared_path is None or declared_path.resolve(strict=True) != validated_path:
            raise UnsafeVideoInputError(
                "Validated input path does not match the approved video root"
            )

        av_module = None
        if self._opener is None:
            preflight = preflight_pyav()
            if preflight.status is PyAVStatus.BLOCKED:
                raise PyAVUnavailableError(preflight.message)
            try:
                av_module = importlib.import_module("av")
            except ImportError as exc:
                raise PyAVUnavailableError(
                    "PyAV preflight succeeded but its module could not be imported"
                ) from exc
            opener = av_module.open
        else:
            opener = self._opener

        decoder_errors: tuple[type[BaseException], ...] = (
            OSError,
            ValueError,
            RuntimeError,
        )
        if av_module is not None:
            ffmpeg_error = getattr(
                getattr(av_module, "error", None), "FFmpegError", None
            )
            if isinstance(ffmpeg_error, type):
                decoder_errors += (ffmpeg_error,)

        try:
            with opener(str(validated_path), mode="r") as container:
                video_records = tuple(
                    record
                    for record in pilot_inputs.snapshot.ff_c23_records
                    if record.video_id == video_id
                )
                return self._decode_container(
                    container,
                    entry,
                    video_id,
                    video_records,
                    pilot_inputs.snapshot.manifest_sha256,
                )
        except PyAVAdapterError:
            raise
        except decoder_errors as exc:
            raise PyAVDecodeError(
                f"PyAV failed while decoding allowlisted video {video_id!r}: "
                f"{exc}"
            ) from exc

    def _validated_entry(
        self, pilot_inputs: ValidatedPilotInputs, video_id: str
    ) -> VideoAllowlistEntry:
        if not isinstance(pilot_inputs, ValidatedPilotInputs):
            raise UnsafeVideoInputError(
                "Decoder requires ValidatedPilotInputs from the scope preflight"
            )
        if (
            pilot_inputs.snapshot.manifest_sha256.casefold()
            != self.approved_manifest_sha256
        ):
            raise UnsafeVideoInputError(
                "Manifest hash does not match the explicitly approved digest"
            )
        if any(
            record.original_split not in ALLOWED_ORIGINAL_SPLITS
            or record.development_split not in ALLOWED_DEVELOPMENT_SPLITS
            for record in pilot_inputs.snapshot.records
        ):
            raise UnsafeVideoInputError(
                "Validated manifest contains disallowed split provenance"
            )
        if video_id not in pilot_inputs.resolved_video_paths:
            raise UnsafeVideoInputError(
                f"Video is not in the validated allowlist: {video_id!r}"
            )
        entries = [
            entry
            for entry in pilot_inputs.video_allowlist
            if entry.video_id == video_id
        ]
        if len(entries) != 1:
            raise UnsafeVideoInputError(
                f"Expected exactly one allowlist entry for {video_id!r}"
            )
        entry = entries[0]
        if entry.development_split not in ALLOWED_DEVELOPMENT_SPLITS:
            raise UnsafeVideoInputError(
                f"Video has disallowed split {entry.development_split!r}"
            )
        if _contains_reserved_scope_path(video_id):
            raise UnsafeVideoInputError(
                f"Video path has reserved test/holdout provenance: {video_id!r}"
            )

        records = [
            record
            for record in pilot_inputs.snapshot.ff_c23_records
            if record.video_id == video_id
        ]
        if (
            not records
            or any(
                record.development_split != entry.development_split
                or record.development_split not in ALLOWED_DEVELOPMENT_SPLITS
                or record.component_id != entry.component_id
                or record.source != entry.source
                or record.is_original != entry.is_original
                or record.generator_or_method != entry.manipulation_method
                or record.original_split not in ALLOWED_ORIGINAL_SPLITS
                or _contains_reserved_scope_path(record.image_path)
                for record in records
            )
            or set(entry.record_ids) != {record.record_id for record in records}
        ):
            raise UnsafeVideoInputError(
                "Allowlist entry does not match the validated development manifest"
            )
        return entry

    def _decode_container(
        self,
        container: Any,
        entry: VideoAllowlistEntry,
        video_id: str,
        video_records: Sequence[DatasetRecord],
        source_manifest_hash: str,
    ) -> VideoPtsSequence:
        streams = list(container.streams.video)
        if not streams:
            raise PyAVDecodeError(f"No video stream found in {video_id!r}")
        if self.stream_index is None:
            if len(streams) != 1:
                raise PyAVDecodeError(
                    f"Ambiguous video streams in {video_id!r}; specify stream_index"
                )
            stream = streams[0]
        else:
            selected = [
                candidate
                for candidate in streams
                if getattr(candidate, "index", None) == self.stream_index
            ]
            if len(selected) != 1:
                raise PyAVDecodeError(
                    f"Video stream index {self.stream_index} not found uniquely"
                )
            stream = selected[0]

        stream_time_base = _optional_fraction(
            getattr(stream, "time_base", None), "stream time_base"
        )
        if stream_time_base is None or stream_time_base <= 0:
            raise PyAVDecodeError(
                f"Stream {getattr(stream, 'index', 0)} has no valid time_base"
            )
        stream_start_pts = _optional_integer(
            getattr(stream, "start_time", None), "stream start_time"
        )
        nominal_fps = _optional_fraction(
            getattr(stream, "average_rate", None), "stream average_rate"
        )
        if nominal_fps is None:
            nominal_fps = _optional_fraction(
                getattr(stream, "base_rate", None), "stream base_rate"
            )
        if nominal_fps is not None and nominal_fps <= 0:
            nominal_fps = None
        reported_frames = _optional_integer(
            getattr(stream, "frames", None), "stream frame count"
        )
        if reported_frames is not None and reported_frames <= 0:
            reported_frames = None

        codec_context = getattr(stream, "codec_context", None)
        codec_name = str(getattr(codec_context, "name", "") or "")
        width = _optional_integer(getattr(codec_context, "width", None), "width")
        height = _optional_integer(getattr(codec_context, "height", None), "height")
        container_start = _optional_integer(
            getattr(container, "start_time", None), "container start_time"
        )
        container_start_time = (
            Fraction(container_start, AV_TIME_BASE)
            if container_start is not None
            else None
        )

        decoded: list[tuple[int, int | None, Fraction, str, Fraction | None]] = []
        for frame_index, decoded_frame in enumerate(container.decode(stream)):
            pts = _optional_integer(
                getattr(decoded_frame, "pts", None),
                f"frame {frame_index} PTS",
            )
            frame_time_base = _optional_fraction(
                getattr(decoded_frame, "time_base", None),
                f"frame {frame_index} time_base",
            )
            if frame_time_base is None:
                frame_time_base = stream_time_base
                time_base_source = "stream_fallback"
            else:
                time_base_source = "frame"
            if frame_time_base <= 0:
                raise PyAVDecodeError(
                    f"Frame {frame_index} has a nonpositive time_base"
                )
            absolute_time = (
                Fraction(pts) * frame_time_base if pts is not None else None
            )
            decoded.append(
                (
                    frame_index,
                    pts,
                    frame_time_base,
                    time_base_source,
                    absolute_time,
                )
            )

        if stream_start_pts is not None:
            effective_start = Fraction(stream_start_pts) * stream_time_base
            start_source = "stream_start_pts"
        else:
            first_valid = next(
                (frame[4] for frame in decoded if frame[4] is not None),
                None,
            )
            effective_start = first_valid
            start_source = (
                "first_decoded_pts" if first_valid is not None else "unknown"
            )

        issues: list[PtsIssue] = []
        if not decoded:
            issues.append(
                PtsIssue(
                    PtsIssueCode.NO_FRAMES,
                    None,
                    "Decoder returned no presentation frames",
                )
            )
        for frame in decoded:
            index, pts = frame[0], frame[1]
            if pts is None:
                issues.append(
                    PtsIssue(
                        PtsIssueCode.MISSING_PTS,
                        index,
                        "Decoded frame has no PTS",
                    )
                )

        times = [frame[4] for frame in decoded]
        occurrences: dict[Fraction, list[int]] = {}
        for index, timestamp in enumerate(times):
            if timestamp is not None:
                occurrences.setdefault(timestamp, []).append(index)
        for timestamp, indices in occurrences.items():
            if len(indices) > 1:
                for index in indices:
                    issues.append(
                        PtsIssue(
                            PtsIssueCode.DUPLICATE_PTS,
                            index,
                            f"Presentation time {_rational_text(timestamp)} "
                            "is duplicated",
                        )
                    )

        intervals_by_left_index: dict[int, Fraction] = {}
        for index in range(1, len(times)):
            previous = times[index - 1]
            current = times[index]
            if previous is None or current is None:
                continue
            difference = current - previous
            if difference <= 0:
                issues.append(
                    PtsIssue(
                        PtsIssueCode.NONMONOTONIC_PTS,
                        index,
                        "Presentation PTS is not strictly increasing",
                    )
                )
            else:
                intervals_by_left_index[index - 1] = difference

        if (
            reported_frames is not None
            and reported_frames != len(decoded)
        ):
            issues.append(
                PtsIssue(
                    PtsIssueCode.FRAME_COUNT_MISMATCH,
                    None,
                    f"Stream reports {reported_frames} frames but decoder "
                    f"returned {len(decoded)}",
                )
            )

        local_intervals: dict[int, Fraction | None] = {}
        for index in range(len(decoded)):
            next_interval = intervals_by_left_index.get(index)
            previous_interval = intervals_by_left_index.get(index - 1)
            local_intervals[index] = next_interval or previous_interval

        frames = tuple(
            DecodedFramePts(
                frame_index=index,
                pts=pts,
                time_base=time_base,
                time_base_source=time_base_source,
                absolute_presentation_time=absolute_time,
                file_relative_time=(
                    absolute_time - effective_start
                    if absolute_time is not None and effective_start is not None
                    else None
                ),
                local_frame_interval=local_intervals[index],
            )
            for index, pts, time_base, time_base_source, absolute_time in decoded
        )
        intervals = tuple(intervals_by_left_index.values())
        distinct_intervals = set(intervals)
        variable_frame_rate = (
            len(distinct_intervals) > 1
            if len(intervals) >= 2
            else None
        )
        metadata = VideoStreamMetadata(
            video_id=video_id,
            time_base=stream_time_base,
            stream_start_pts=stream_start_pts,
            nominal_fps=nominal_fps,
            frame_count=reported_frames,
        )
        return VideoPtsSequence(
            video_id=video_id,
            component_id=entry.component_id,
            development_split=entry.development_split,
            source_manifest_hash=source_manifest_hash,
            allowed_record_ids=entry.record_ids,
            approved_record_positions=tuple(
                sorted(
                    (
                        record.record_id,
                        record.frame_position,
                    )
                    for record in video_records
                )
            ),
            stream_metadata=metadata,
            stream_index=int(getattr(stream, "index", 0)),
            codec_name=codec_name,
            width=width,
            height=height,
            container_start_time=container_start_time,
            effective_file_start_time=effective_start,
            start_time_source=start_source,
            reported_frame_count=reported_frames,
            frames=frames,
            issues=tuple(
                sorted(
                    issues,
                    key=lambda issue: (
                        issue.frame_index if issue.frame_index is not None else -1,
                        issue.code.value,
                        issue.detail,
                    ),
                )
            ),
            variable_frame_rate=variable_frame_rate,
            _approved_records=tuple(video_records),
        )


def _optional_integer(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise PyAVDecodeError(f"{name} must be an integer or None")
    return value
