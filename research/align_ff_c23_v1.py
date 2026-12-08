"""Metadata-only foundation for source-time-aware FF-C23 alignment.

This module validates development scope and timestamps but intentionally does
not implement a video decoder. A future adapter must provide authoritative
frame PTS values; OpenCV's CAP_PROP_POS_MSEC is not accepted as that evidence.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
from dataclasses import asdict, dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, Mapping, Protocol, Sequence


PROCESSING_VERSION = "ff_c23_alignment_v1.1"
_TRUSTED_EVIDENCE_AUTHORITY: EvidenceAuthority | None = None
ALLOWED_ORIGINAL_SPLITS = frozenset({"train", "val", "valid"})
ALLOWED_DEVELOPMENT_SPLITS = frozenset(
    {"development_train", "development_validation"}
)
FF_C23_DATASET_NAMES = frozenset(
    {"faceforensics++ c23", "faceforensics++"}
)
UNKNOWN_VALUES = frozenset({"", "unknown", "none", "null", "nan"})
REQUIRED_MANIFEST_FIELDS = frozenset(
    {
        "record_id",
        "original_dataset",
        "source",
        "binary_label",
        "detailed_category",
        "video_id",
        "component_id",
        "frame_position",
        "frame_ordinal",
        "original_split",
        "v4_proposed_split",
    }
)


class AlignmentError(ValueError):
    """Base class for invalid alignment inputs."""


class ScopeValidationError(AlignmentError):
    """Raised when an input is outside the approved development scope."""


class MappingValidationError(AlignmentError):
    """Raised when explicit source mapping evidence conflicts with metadata."""


class VideoPathError(AlignmentError):
    """Raised for unsafe, missing, or ambiguous video paths."""


class AlignmentStatus(str, Enum):
    VERIFIED_EXACT = "verified_exact"
    VERIFIED_APPROXIMATE = "verified_approximate"
    UNRESOLVED = "unresolved"
    REJECTED = "rejected"


class DecoderStatus(str, Enum):
    READY = "READY"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class DatasetRecord:
    record_id: str
    original_dataset: str
    source: str
    binary_label: int
    detailed_category: str
    video_id: str
    component_id: str
    frame_position: int | None
    frame_ordinal: str
    pair_group_id: str
    original_split: str
    development_split: str
    image_path: str
    generator_or_method: str

    @property
    def is_ff_c23(self) -> bool:
        return self.original_dataset.strip().casefold() in FF_C23_DATASET_NAMES

    @property
    def is_original(self) -> bool:
        return self.is_ff_c23 and self.source.strip().casefold() == "ff_c23_original"

    @property
    def is_manipulated(self) -> bool:
        return self.is_ff_c23 and self.source.strip().casefold() != "ff_c23_original"


@dataclass(frozen=True)
class ManifestSnapshot:
    manifest_path: Path
    manifest_sha256: str
    records: tuple[DatasetRecord, ...]

    @property
    def ff_c23_records(self) -> tuple[DatasetRecord, ...]:
        return tuple(record for record in self.records if record.is_ff_c23)


@dataclass(frozen=True)
class VideoAllowlistEntry:
    video_id: str
    component_id: str
    development_split: str
    source: str
    is_original: bool
    manipulation_method: str
    record_ids: tuple[str, ...]


@dataclass(frozen=True)
class ValidatedPilotInputs:
    snapshot: ManifestSnapshot
    video_allowlist: tuple[VideoAllowlistEntry, ...]
    resolved_video_paths: Mapping[str, Path]
    relationships: tuple["RelationshipResolution", ...]
    unmapped_records: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class SourceMappingEvidence:
    mapping_id: str
    original_video_id: str
    manipulated_video_id: str
    source_video_id: str
    component_id: str
    development_split: str
    manipulation_method: str
    evidence_type: str
    evidence_reference: str
    verified: bool


@dataclass(frozen=True)
class EvidenceAttestation:
    evidence_sha256: str
    authority_id: str


class EvidenceAuthority(Protocol):
    """Trusted application service that independently validates evidence.

    Implementations must be configured by the application, not supplied as
    evidence data by an untrusted caller.
    """

    def attest_source_mapping(
        self,
        evidence: SourceMappingEvidence,
        records: Sequence[DatasetRecord],
    ) -> EvidenceAttestation | None:
        """Validate source mapping provenance against an independent source."""

    def attest_synchronization(
        self, evidence: SynchronizationEvidence
    ) -> EvidenceAttestation | None:
        """Validate synchronization provenance against an independent source."""


@dataclass(frozen=True)
class RelationshipResolution:
    evidence: SourceMappingEvidence
    mapping_verified: bool
    reason: str
    attestation: EvidenceAttestation | None = None


def source_mapping_evidence_digest(
    evidence: SourceMappingEvidence,
) -> str:
    payload = {
        "mapping_id": evidence.mapping_id,
        "original_video_id": evidence.original_video_id,
        "manipulated_video_id": evidence.manipulated_video_id,
        "source_video_id": evidence.source_video_id,
        "component_id": evidence.component_id,
        "development_split": evidence.development_split,
        "manipulation_method": evidence.manipulation_method,
        "evidence_type": evidence.evidence_type,
        "evidence_reference": evidence.evidence_reference,
        "verified": evidence.verified,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def synchronization_evidence_digest(
    evidence: SynchronizationEvidence,
) -> str:
    payload = {
        "video_id": evidence.video_id,
        "offset_to_source_time": _rational_text(
            evidence.offset_to_source_time
        ),
        "evidence_id": evidence.evidence_id,
        "evidence_type": evidence.evidence_type,
        "verified": evidence.verified,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _attestation_is_valid(
    attestation: EvidenceAttestation | None, expected_digest: str
) -> bool:
    return (
        isinstance(attestation, EvidenceAttestation)
        and attestation.evidence_sha256 == expected_digest
        and bool(attestation.authority_id.strip())
    )


def _require_fraction(value: Fraction | int, field_name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int)):
        raise TypeError(f"{field_name} must be a Fraction or integer")
    return Fraction(value)


@dataclass(frozen=True)
class VideoStreamMetadata:
    video_id: str
    time_base: Fraction
    stream_start_pts: int | None
    nominal_fps: Fraction | None = None
    frame_count: int | None = None

    def __post_init__(self) -> None:
        time_base = _require_fraction(self.time_base, "time_base")
        object.__setattr__(self, "time_base", time_base)
        if self.nominal_fps is not None:
            nominal_fps = _require_fraction(self.nominal_fps, "nominal_fps")
            object.__setattr__(self, "nominal_fps", nominal_fps)
        if time_base <= 0:
            raise ValueError("time_base must be positive")
        if self.nominal_fps is not None and self.nominal_fps <= 0:
            raise ValueError("nominal_fps must be positive when supplied")
        if self.frame_count is not None and self.frame_count < 0:
            raise ValueError("frame_count cannot be negative")


@dataclass(frozen=True)
class FrameTimestamp:
    record_id: str
    video_id: str
    frame_index: int
    pts: int | None
    time_base: Fraction
    stream_start_pts: int | None
    local_frame_interval: Fraction | None = None

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("frame_index cannot be negative")
        time_base = _require_fraction(self.time_base, "time_base")
        object.__setattr__(self, "time_base", time_base)
        if self.local_frame_interval is not None:
            interval = _require_fraction(
                self.local_frame_interval, "local_frame_interval"
            )
            object.__setattr__(self, "local_frame_interval", interval)
        if time_base <= 0:
            raise ValueError("time_base must be positive")
        if (
            self.local_frame_interval is not None
            and self.local_frame_interval <= 0
        ):
            raise ValueError("local_frame_interval must be positive")

    @property
    def file_relative_time(self) -> Fraction | None:
        if self.pts is None or self.stream_start_pts is None:
            return None
        return Fraction(self.pts - self.stream_start_pts) * self.time_base


@dataclass(frozen=True)
class SynchronizationEvidence:
    video_id: str
    offset_to_source_time: Fraction | None
    evidence_id: str
    evidence_type: str
    verified: bool

    def __post_init__(self) -> None:
        if self.offset_to_source_time is not None:
            object.__setattr__(
                self,
                "offset_to_source_time",
                _require_fraction(
                    self.offset_to_source_time, "offset_to_source_time"
                ),
            )


@dataclass(frozen=True)
class AlignmentConfig:
    """Tolerance = half each local frame interval plus half each PTS tick."""

    frame_interval_fraction: Fraction = Fraction(1, 2)
    time_base_fraction: Fraction = Fraction(1, 2)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frame_interval_fraction",
            _require_fraction(
                self.frame_interval_fraction, "frame_interval_fraction"
            ),
        )
        object.__setattr__(
            self,
            "time_base_fraction",
            _require_fraction(self.time_base_fraction, "time_base_fraction"),
        )
        if self.frame_interval_fraction < 0 or self.time_base_fraction < 0:
            raise ValueError("Tolerance fractions cannot be negative")


@dataclass(frozen=True)
class AlignmentRecord:
    original_record_id: str
    manipulated_record_id: str
    original_video_id: str
    manipulated_video_id: str
    source_video_id: str
    manipulation_method: str
    development_split: str
    original_frame_index: int | None
    manipulated_frame_index: int | None
    original_pts: int | None
    original_time_base: str
    manipulated_pts: int | None
    manipulated_time_base: str
    original_file_relative_time: str
    manipulated_file_relative_time: str
    original_source_relative_time: str
    manipulated_source_relative_time: str
    original_sync_offset: str
    manipulated_sync_offset: str
    source_mapping_evidence_id: str
    source_mapping_evidence_type: str
    source_mapping_attestation_sha256: str
    source_mapping_authority_id: str
    original_sync_evidence_id: str
    manipulated_sync_evidence_id: str
    original_sync_attestation_sha256: str
    original_sync_authority_id: str
    manipulated_sync_attestation_sha256: str
    manipulated_sync_authority_id: str
    timestamp_delta: str
    absolute_timestamp_delta: str
    nearest_frame_tolerance: str
    alignment_status: str
    unmatched_reason: str
    exclusion_reason: str
    source_manifest_hash: str
    processing_version: str = PROCESSING_VERSION

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DecoderPreflight:
    status: DecoderStatus
    available_decoders: tuple[str, ...]
    message: str


class PtsDecoder(Protocol):
    """Interface for a future PyAV/FFmpeg-backed metadata adapter."""

    def read_frame_timestamps(
        self, video_path: Path, video_id: str
    ) -> Iterable[FrameTimestamp]:
        """Return frame PTS values without substituting OpenCV position data."""


def _text(value: object) -> str:
    return str(value if value is not None else "").strip()


def _is_unknown(value: object) -> bool:
    return _text(value).casefold() in UNKNOWN_VALUES


def _parse_optional_int(value: object, field_name: str) -> int | None:
    text = _text(value)
    if text.casefold() in UNKNOWN_VALUES:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ScopeValidationError(
            f"Invalid integer in {field_name}: {text!r}"
        ) from exc


def _validate_split_fields(row: Mapping[str, str], row_number: int) -> str:
    original_split = _text(row.get("original_split")).casefold()
    development_split = _text(row.get("v4_proposed_split")).casefold()

    if original_split not in ALLOWED_ORIGINAL_SPLITS:
        raise ScopeValidationError(
            f"Row {row_number} has disallowed original_split "
            f"{original_split!r}"
        )
    if development_split not in ALLOWED_DEVELOPMENT_SPLITS:
        raise ScopeValidationError(
            f"Row {row_number} has disallowed v4_proposed_split "
            f"{development_split!r}"
        )

    proposed_split = _text(row.get("proposed_split")).casefold()
    allowed_proposed = ALLOWED_ORIGINAL_SPLITS | ALLOWED_DEVELOPMENT_SPLITS
    if proposed_split and proposed_split not in allowed_proposed:
        raise ScopeValidationError(
            f"Row {row_number} has unexpected proposed_split "
            f"{proposed_split!r}"
        )
    return development_split


def _contains_reserved_path_component(value: str) -> bool:
    parts = value.replace("\\", "/").casefold().split("/")
    return any(
        part in {"test", "holdout", "final_test", "final_holdout"}
        for part in parts
    )


def _parse_dataset_record(
    row: Mapping[str, str], row_number: int
) -> DatasetRecord:
    development_split = _validate_split_fields(row, row_number)
    record_id = _text(row.get("record_id"))
    if not record_id:
        raise ScopeValidationError(f"Row {row_number} has an empty record_id")

    dataset = _text(row.get("original_dataset"))
    source = _text(row.get("source"))
    category = _text(row.get("detailed_category"))
    label_value = _parse_optional_int(row.get("binary_label"), "binary_label")
    if label_value not in {0, 1}:
        raise ScopeValidationError(
            f"Row {row_number} has invalid binary_label {label_value!r}"
        )

    video_id = _text(row.get("video_id"))
    component_id = _text(row.get("component_id"))
    image_path = _text(row.get("image_path"))
    if _contains_reserved_path_component(video_id) or _contains_reserved_path_component(
        image_path
    ):
        raise ScopeValidationError(
            f"Row {row_number} contains a test/holdout path"
        )
    frame_position = _parse_optional_int(
        row.get("frame_position"), "frame_position"
    )
    if frame_position is not None and frame_position < 0:
        raise ScopeValidationError(
            f"Row {row_number} has negative frame_position"
        )

    record = DatasetRecord(
        record_id=record_id,
        original_dataset=dataset,
        source=source,
        binary_label=label_value,
        detailed_category=category,
        video_id=video_id,
        component_id=component_id,
        frame_position=frame_position,
        frame_ordinal=_text(row.get("frame_ordinal")),
        pair_group_id=_text(row.get("pair_group_id")),
        original_split=_text(row.get("original_split")).casefold(),
        development_split=development_split,
        image_path=image_path,
        generator_or_method=_text(row.get("generator_or_method")),
    )

    if record.is_ff_c23:
        if not record.video_id or _is_unknown(record.video_id):
            raise ScopeValidationError(
                f"FF-C23 row {row_number} has no video_id"
            )
        if not record.component_id or _is_unknown(record.component_id):
            raise ScopeValidationError(
                f"FF-C23 row {row_number} has no component_id"
            )
        if not record.source.casefold().startswith("ff_c23_"):
            raise ScopeValidationError(
                f"FF-C23 row {row_number} has unexpected source {source!r}"
            )
        if record.is_original and label_value != 1:
            raise ScopeValidationError(
                f"FF-C23 original row {row_number} must have label 1"
            )
        if record.is_manipulated and label_value != 0:
            raise ScopeValidationError(
                f"FF-C23 manipulated row {row_number} must have label 0"
            )
    return record


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_development_manifest(manifest_path: Path | str) -> ManifestSnapshot:
    """Load v4 metadata and fail closed before any media path is resolved."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Development manifest not found: {path}")

    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or ())
        missing_fields = REQUIRED_MANIFEST_FIELDS - fields
        if missing_fields:
            raise ScopeValidationError(
                "Manifest is missing required fields: "
                + ", ".join(sorted(missing_fields))
            )

        records: list[DatasetRecord] = []
        seen_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            record = _parse_dataset_record(row, row_number)
            if record.record_id in seen_ids:
                raise ScopeValidationError(
                    f"Duplicate record_id at row {row_number}: "
                    f"{record.record_id}"
                )
            seen_ids.add(record.record_id)
            records.append(record)

    if not records:
        raise ScopeValidationError("Development manifest contains no records")
    return ManifestSnapshot(
        manifest_path=path.resolve(),
        manifest_sha256=_sha256_file(path),
        records=tuple(records),
    )


def build_video_allowlist(
    records: Sequence[DatasetRecord],
) -> tuple[VideoAllowlistEntry, ...]:
    """Construct a deterministic allowlist without inferring source mappings."""
    grouped: dict[str, list[DatasetRecord]] = {}
    for record in records:
        if record.is_ff_c23:
            grouped.setdefault(record.video_id, []).append(record)

    entries: list[VideoAllowlistEntry] = []
    seen_video_ids: set[str] = set()
    for video_id, video_records in sorted(grouped.items()):
        signatures = {
            (
                record.component_id,
                record.development_split,
                record.source,
                record.is_original,
                record.generator_or_method,
            )
            for record in video_records
        }
        if len(signatures) != 1:
            raise MappingValidationError(
                f"Inconsistent metadata for video_id {video_id!r}"
            )
        frame_positions = [
            record.frame_position
            for record in video_records
            if record.frame_position is not None
        ]
        if len(frame_positions) != len(set(frame_positions)):
            raise MappingValidationError(
                f"Duplicate frame_position records for video_id {video_id!r}"
            )
        component_id, split, source, is_original, method = next(iter(signatures))
        if video_id in seen_video_ids:
            raise MappingValidationError(f"Duplicate video_id: {video_id}")
        seen_video_ids.add(video_id)
        entries.append(
            VideoAllowlistEntry(
                video_id=video_id,
                component_id=component_id,
                development_split=split,
                source=source,
                is_original=is_original,
                manipulation_method=method,
                record_ids=tuple(sorted(record.record_id for record in video_records)),
            )
        )
    return tuple(entries)


def _safe_relative_video_id(video_id: str) -> tuple[str, ...]:
    normalized = video_id.replace("\\", "/").strip()
    posix_path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(video_id)
    if (
        not normalized
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {"", ".", ".."} for part in posix_path.parts)
    ):
        raise VideoPathError(f"Unsafe relative video_id: {video_id!r}")
    return posix_path.parts


def validate_video_paths(
    allowlist: Sequence[VideoAllowlistEntry],
    approved_video_root: Path | str,
) -> dict[str, Path]:
    """Resolve only allowlisted paths and reject traversal or symlink escapes."""
    try:
        root = Path(approved_video_root).resolve(strict=True)
    except FileNotFoundError as exc:
        raise VideoPathError(
            f"Approved video root does not exist: {approved_video_root}"
        ) from exc
    if not root.is_dir():
        raise VideoPathError(f"Approved video root is not a directory: {root}")

    resolved: dict[str, Path] = {}
    path_owners: dict[str, str] = {}
    for entry in allowlist:
        parts = _safe_relative_video_id(entry.video_id)
        candidate = root.joinpath(*parts)
        try:
            actual_path = candidate.resolve(strict=True)
        except FileNotFoundError as exc:
            raise VideoPathError(
                f"Allowlisted video does not exist: {entry.video_id}"
            ) from exc

        try:
            actual_path.relative_to(root)
        except ValueError as exc:
            raise VideoPathError(
                f"Video path escapes approved root: {entry.video_id}"
            ) from exc
        if not actual_path.is_file():
            raise VideoPathError(
                f"Allowlisted video path is not a file: {entry.video_id}"
            )

        path_key = os.path.normcase(str(actual_path)).casefold()
        previous_owner = path_owners.get(path_key)
        if previous_owner is not None and previous_owner != entry.video_id:
            raise VideoPathError(
                f"Ambiguous video path resolution: {previous_owner!r} and "
                f"{entry.video_id!r}"
            )
        path_owners[path_key] = entry.video_id
        resolved[entry.video_id] = actual_path
    return resolved


_INSUFFICIENT_EVIDENCE_MARKERS = (
    "filename",
    "frame_index",
    "ordinal",
    "normalized_position",
    "file_relative_timestamp",
)


def _mapping_evidence_is_sufficient(evidence_type: str) -> bool:
    normalized = evidence_type.strip().casefold().replace("-", "_").replace(" ", "_")
    return normalized not in {"", "unknown", "none", "unspecified"} and not any(
        marker in normalized for marker in _INSUFFICIENT_EVIDENCE_MARKERS
    )


def _synchronization_evidence_is_sufficient(evidence_type: str) -> bool:
    normalized = evidence_type.strip().casefold().replace("-", "_").replace(" ", "_")
    insufficient_markers = (
        "filename",
        "frame_index",
        "ordinal",
        "normalized_position",
        "file_relative",
        "nominal_fps",
        "frame_count",
    )
    return normalized not in {"", "unknown", "none", "unspecified"} and not any(
        marker in normalized for marker in insufficient_markers
    )


def resolve_source_mappings(
    records: Sequence[DatasetRecord],
    mapping_evidence: Sequence[SourceMappingEvidence],
) -> tuple[RelationshipResolution, ...]:
    """Validate mappings and require independent authority to verify them."""
    evidence_authority = _TRUSTED_EVIDENCE_AUTHORITY
    videos: dict[str, list[DatasetRecord]] = {}
    for record in records:
        if record.is_ff_c23:
            videos.setdefault(record.video_id, []).append(record)

    seen_mapping_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    resolutions: list[RelationshipResolution] = []
    for evidence in mapping_evidence:
        if (
            _is_unknown(evidence.mapping_id)
            or evidence.mapping_id in seen_mapping_ids
        ):
            raise MappingValidationError(
                f"Missing or duplicate mapping_id: {evidence.mapping_id!r}"
            )
        seen_mapping_ids.add(evidence.mapping_id)
        pair_key = (evidence.original_video_id, evidence.manipulated_video_id)
        if pair_key in seen_pairs:
            raise MappingValidationError(
                f"Duplicate source mapping for {pair_key!r}"
            )
        seen_pairs.add(pair_key)

        original_records = videos.get(evidence.original_video_id, [])
        manipulated_records = videos.get(evidence.manipulated_video_id, [])
        if not original_records or not manipulated_records:
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} references an unknown video"
            )
        if not all(record.is_original for record in original_records):
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} original video is not "
                "classified as FF-C23 original"
            )
        if not all(record.is_manipulated for record in manipulated_records):
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} manipulated video is not "
                "classified as manipulated"
            )

        original_components = {record.component_id for record in original_records}
        manipulated_components = {
            record.component_id for record in manipulated_records
        }
        if (
            evidence.component_id not in original_components
            or evidence.component_id not in manipulated_components
        ):
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} conflicts with component_id"
            )
        original_splits = {
            record.development_split for record in original_records
        }
        manipulated_splits = {
            record.development_split for record in manipulated_records
        }
        if (
            original_splits != {evidence.development_split}
            or manipulated_splits != {evidence.development_split}
        ):
            raise ScopeValidationError(
                f"Mapping {evidence.mapping_id!r} crosses development splits"
            )
        if _is_unknown(evidence.source_video_id):
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} lacks source_video_id"
            )
        if not evidence.manipulation_method:
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} lacks manipulation_method"
            )
        observed_methods = {
            record.generator_or_method
            for record in manipulated_records
            if not _is_unknown(record.generator_or_method)
        }
        if observed_methods and observed_methods != {
            evidence.manipulation_method
        }:
            raise MappingValidationError(
                f"Mapping {evidence.mapping_id!r} conflicts with manipulation "
                "method metadata"
            )

        evidence_type = evidence.evidence_type.strip().casefold()
        if not evidence.evidence_reference.strip():
            reason = "source_mapping_reference_missing"
            attestation = None
        elif not _mapping_evidence_is_sufficient(evidence_type):
            reason = "filename_or_position_is_insufficient_mapping_evidence"
            attestation = None
        elif evidence_authority is None:
            reason = "independent_source_mapping_authority_missing"
            attestation = None
        else:
            mapping_records = tuple(
                sorted(
                    original_records + manipulated_records,
                    key=lambda record: record.record_id,
                )
            )
            attestation = evidence_authority.attest_source_mapping(
                evidence, mapping_records
            )
            if not _attestation_is_valid(
                attestation, source_mapping_evidence_digest(evidence)
            ):
                reason = "independent_source_mapping_attestation_missing_or_invalid"
                attestation = None
            else:
                reason = "explicit_source_mapping_independently_verified"

        if attestation is None:
            resolutions.append(
                RelationshipResolution(
                    evidence=evidence,
                    mapping_verified=False,
                    reason=reason,
                )
            )
            continue

        resolutions.append(
            RelationshipResolution(
                evidence=evidence,
                mapping_verified=True,
                reason=reason,
                attestation=attestation,
            )
        )
    return tuple(
        sorted(
            resolutions,
            key=lambda result: (
                result.evidence.development_split,
                result.evidence.original_video_id,
                result.evidence.manipulated_video_id,
                result.evidence.mapping_id,
            ),
        )
    )


def validate_pilot_inputs(
    manifest_path: Path | str,
    approved_video_root: Path | str,
    mapping_evidence: Sequence[SourceMappingEvidence],
) -> ValidatedPilotInputs:
    """Complete all metadata and path checks before a decoder can be called."""
    snapshot = load_development_manifest(manifest_path)
    allowlist = build_video_allowlist(snapshot.ff_c23_records)
    relationships = resolve_source_mappings(snapshot.ff_c23_records, mapping_evidence)
    paths = validate_video_paths(allowlist, approved_video_root)
    return ValidatedPilotInputs(
        snapshot=snapshot,
        video_allowlist=allowlist,
        resolved_video_paths=paths,
        relationships=relationships,
        unmapped_records=report_unmapped_records(
            snapshot.ff_c23_records, mapping_evidence
        ),
    )


def _rational_text(value: Fraction | None) -> str:
    if value is None:
        return ""
    return f"{value.numerator}/{value.denominator}"


def _empty_alignment_record(
    relationship: RelationshipResolution,
    manifest_hash: str,
    original_frame: FrameTimestamp | None,
    manipulated_frame: FrameTimestamp | None,
    original_sync: SynchronizationEvidence | None,
    manipulated_sync: SynchronizationEvidence | None,
    *,
    status: AlignmentStatus,
    reason: str,
    timestamp_delta: Fraction | None = None,
    tolerance: Fraction | None = None,
    original_source_time: Fraction | None = None,
    manipulated_source_time: Fraction | None = None,
    original_sync_attestation: EvidenceAttestation | None = None,
    manipulated_sync_attestation: EvidenceAttestation | None = None,
) -> AlignmentRecord:
    evidence = relationship.evidence
    original_file_time = (
        original_frame.file_relative_time if original_frame else None
    )
    manipulated_file_time = (
        manipulated_frame.file_relative_time if manipulated_frame else None
    )
    is_rejected = status is AlignmentStatus.REJECTED
    return AlignmentRecord(
        original_record_id=original_frame.record_id if original_frame else "",
        manipulated_record_id=(
            manipulated_frame.record_id if manipulated_frame else ""
        ),
        original_video_id=evidence.original_video_id,
        manipulated_video_id=evidence.manipulated_video_id,
        source_video_id=evidence.source_video_id,
        manipulation_method=evidence.manipulation_method,
        development_split=evidence.development_split,
        original_frame_index=(
            original_frame.frame_index if original_frame else None
        ),
        manipulated_frame_index=(
            manipulated_frame.frame_index if manipulated_frame else None
        ),
        original_pts=original_frame.pts if original_frame else None,
        original_time_base=(
            _rational_text(original_frame.time_base) if original_frame else ""
        ),
        manipulated_pts=manipulated_frame.pts if manipulated_frame else None,
        manipulated_time_base=(
            _rational_text(manipulated_frame.time_base)
            if manipulated_frame
            else ""
        ),
        original_file_relative_time=_rational_text(original_file_time),
        manipulated_file_relative_time=_rational_text(manipulated_file_time),
        original_source_relative_time=_rational_text(original_source_time),
        manipulated_source_relative_time=_rational_text(
            manipulated_source_time
        ),
        original_sync_offset=_rational_text(
            original_sync.offset_to_source_time if original_sync else None
        ),
        manipulated_sync_offset=_rational_text(
            manipulated_sync.offset_to_source_time if manipulated_sync else None
        ),
        source_mapping_evidence_id=evidence.mapping_id,
        source_mapping_evidence_type=evidence.evidence_type,
        source_mapping_attestation_sha256=(
            relationship.attestation.evidence_sha256
            if relationship.attestation
            else ""
        ),
        source_mapping_authority_id=(
            relationship.attestation.authority_id
            if relationship.attestation
            else ""
        ),
        original_sync_evidence_id=original_sync.evidence_id if original_sync else "",
        manipulated_sync_evidence_id=(
            manipulated_sync.evidence_id if manipulated_sync else ""
        ),
        original_sync_attestation_sha256=(
            original_sync_attestation.evidence_sha256
            if original_sync_attestation
            else ""
        ),
        original_sync_authority_id=(
            original_sync_attestation.authority_id
            if original_sync_attestation
            else ""
        ),
        manipulated_sync_attestation_sha256=(
            manipulated_sync_attestation.evidence_sha256
            if manipulated_sync_attestation
            else ""
        ),
        manipulated_sync_authority_id=(
            manipulated_sync_attestation.authority_id
            if manipulated_sync_attestation
            else ""
        ),
        timestamp_delta=_rational_text(timestamp_delta),
        absolute_timestamp_delta=_rational_text(
            abs(timestamp_delta) if timestamp_delta is not None else None
        ),
        nearest_frame_tolerance=_rational_text(tolerance),
        alignment_status=status.value,
        unmatched_reason="" if is_rejected else reason,
        exclusion_reason=reason if is_rejected else "",
        source_manifest_hash=manifest_hash,
    )


def _source_time(
    frame: FrameTimestamp,
    synchronization: SynchronizationEvidence,
    *,
    independently_verified: bool,
) -> Fraction | None:
    file_time = frame.file_relative_time
    if (
        file_time is None
        or not independently_verified
        or synchronization.offset_to_source_time is None
        or not synchronization.evidence_id.strip()
        or not _synchronization_evidence_is_sufficient(
            synchronization.evidence_type
        )
    ):
        return None
    return file_time + synchronization.offset_to_source_time


def _is_ambiguous_time(
    frames: Sequence[FrameTimestamp],
    frame: FrameTimestamp,
    synchronization: SynchronizationEvidence,
    *,
    independently_verified: bool,
) -> bool:
    selected_time = _source_time(
        frame,
        synchronization,
        independently_verified=independently_verified,
    )
    if selected_time is None:
        return False
    matches = [
        candidate
        for candidate in frames
        if candidate.record_id != frame.record_id
        and _source_time(
            candidate,
            synchronization,
            independently_verified=independently_verified,
        )
        == selected_time
    ]
    return bool(matches)


def _nearest_tolerance(
    original: FrameTimestamp,
    manipulated: FrameTimestamp,
    config: AlignmentConfig,
) -> Fraction | None:
    if (
        original.local_frame_interval is None
        or manipulated.local_frame_interval is None
    ):
        return None
    return (
        config.frame_interval_fraction
        * (original.local_frame_interval + manipulated.local_frame_interval)
        + config.time_base_fraction
        * (original.time_base + manipulated.time_base)
    )


def validate_frame_observations(
    frames: Sequence[FrameTimestamp],
    dataset_records: Sequence[DatasetRecord],
    relationship: RelationshipResolution,
    *,
    expect_original: bool,
) -> None:
    """Bind decoded observations to approved manifest records and positions."""
    records_by_id = {record.record_id: record for record in dataset_records}
    if len(records_by_id) != len(dataset_records):
        raise MappingValidationError("Dataset records contain duplicate record_id")
    expected_video_id = (
        relationship.evidence.original_video_id
        if expect_original
        else relationship.evidence.manipulated_video_id
    )
    expected_split = relationship.evidence.development_split
    expected_records = tuple(
        record
        for record in dataset_records
        if record.is_ff_c23 and record.video_id == expected_video_id
    )
    if not expected_records:
        raise MappingValidationError(
            f"No approved manifest records for video {expected_video_id!r}"
        )
    if any(
        record.development_split != expected_split
        or record.component_id != relationship.evidence.component_id
        or record.is_original != expect_original
        for record in expected_records
    ):
        raise MappingValidationError(
            f"Manifest records for {expected_video_id!r} conflict with "
            "the proposed relationship"
        )
    expected_positions = [
        record.frame_position for record in expected_records
    ]
    if (
        any(position is None for position in expected_positions)
        or len(expected_positions) != len(set(expected_positions))
    ):
        raise MappingValidationError(
            f"Manifest frame positions for {expected_video_id!r} are missing "
            "or ambiguous"
        )

    seen_record_ids: set[str] = set()
    for frame in frames:
        if frame.record_id in seen_record_ids:
            raise MappingValidationError(
                f"Duplicate frame observation for record_id {frame.record_id!r}"
            )
        seen_record_ids.add(frame.record_id)
        record = records_by_id.get(frame.record_id)
        if record is None or not record.is_ff_c23:
            raise MappingValidationError(
                f"Frame observation is not in the approved manifest: "
                f"{frame.record_id!r}"
            )
        if (
            record.video_id != expected_video_id
            or frame.video_id != expected_video_id
        ):
            raise MappingValidationError(
                f"Frame observation {frame.record_id!r} belongs to the wrong video"
            )
        if record.frame_position != frame.frame_index:
            raise MappingValidationError(
                f"Frame index disagrees with manifest for {frame.record_id!r}"
            )
        if record.development_split != expected_split:
            raise ScopeValidationError(
                f"Frame observation {frame.record_id!r} crosses development splits"
            )
        if record.is_original != expect_original:
            raise MappingValidationError(
                f"Frame observation {frame.record_id!r} has the wrong class role"
            )


    if frames and seen_record_ids != {
        record.record_id for record in expected_records
    }:
        missing_record_ids = sorted(
            {record.record_id for record in expected_records} - seen_record_ids
        )
        raise MappingValidationError(
            "Frame observations do not cover the approved manifest records; "
            f"missing {missing_record_ids!r}"
        )


def _validate_manifest_binding(
    snapshot: ManifestSnapshot | None,
    source_manifest_hash: str,
    dataset_records: Sequence[DatasetRecord],
) -> tuple[DatasetRecord, ...] | None:
    if snapshot is None:
        return None
    actual_hash = _sha256_file(snapshot.manifest_path)
    if (
        snapshot.manifest_sha256 != actual_hash
        or source_manifest_hash != snapshot.manifest_sha256
    ):
        raise MappingValidationError(
            "Alignment manifest hash does not match the loaded development manifest"
        )
    reloaded = load_development_manifest(snapshot.manifest_path)
    if reloaded.records != snapshot.records:
        raise MappingValidationError(
            "Development manifest records changed after validation"
        )
    manifest_records = {
        record.record_id: record for record in snapshot.records
    }
    if len(manifest_records) != len(snapshot.records):
        raise MappingValidationError(
            "Approved development manifest contains duplicate record IDs"
        )
    if any(
        manifest_records.get(record.record_id) != record
        for record in dataset_records
    ):
        raise MappingValidationError(
            "Alignment records are not bound to the approved development manifest"
        )
    return snapshot.ff_c23_records


def _independent_sync_attestation(
    synchronization: SynchronizationEvidence | None,
    expected_video_id: str,
) -> EvidenceAttestation | None:
    evidence_authority = _TRUSTED_EVIDENCE_AUTHORITY
    if (
        synchronization is None
        or evidence_authority is None
        or synchronization.video_id != expected_video_id
        or synchronization.offset_to_source_time is None
        or _is_unknown(synchronization.evidence_id)
        or not _synchronization_evidence_is_sufficient(
            synchronization.evidence_type
        )
    ):
        return None
    attestation = evidence_authority.attest_synchronization(synchronization)
    if not _attestation_is_valid(
        attestation, synchronization_evidence_digest(synchronization)
    ):
        return None
    return attestation


def _timestamp_integrity_issue(
    frames: Sequence[FrameTimestamp],
) -> str:
    if not frames:
        return ""
    ordered = sorted(
        frames, key=lambda frame: (frame.frame_index, frame.record_id)
    )
    if any(frame.pts is None for frame in ordered):
        return "missing_pts_in_candidate_stream"
    if any(
        not isinstance(frame.time_base, Fraction) or frame.time_base <= 0
        for frame in ordered
    ):
        return "unknown_or_invalid_time_base"
    file_times = [frame.file_relative_time for frame in ordered]
    if any(timestamp is None for timestamp in file_times):
        return "stream_start_time_unavailable"
    valid_times = [timestamp for timestamp in file_times if timestamp is not None]
    if len(valid_times) != len(set(valid_times)):
        return "duplicate_pts_in_candidate_stream"
    if any(right <= left for left, right in zip(valid_times, valid_times[1:])):
        return "nonmonotonic_pts_in_candidate_stream"
    return ""


def align_relationship(
    relationship: RelationshipResolution,
    original_frames: Sequence[FrameTimestamp],
    manipulated_frames: Sequence[FrameTimestamp],
    original_sync: SynchronizationEvidence | None,
    manipulated_sync: SynchronizationEvidence | None,
    source_manifest_hash: str,
    dataset_records: Sequence[DatasetRecord],
    *,
    config: AlignmentConfig = AlignmentConfig(),
    manifest_snapshot: ManifestSnapshot | None = None,
) -> tuple[AlignmentRecord, ...]:
    """Match only independently verified source-relative rational times."""
    evidence = relationship.evidence
    approved_records = _validate_manifest_binding(
        manifest_snapshot, source_manifest_hash, dataset_records
    )
    if approved_records is not None:
        dataset_records = approved_records
    relationship = resolve_source_mappings(dataset_records, (evidence,))[0]
    validate_frame_observations(
        original_frames,
        dataset_records,
        relationship,
        expect_original=True,
    )
    validate_frame_observations(
        manipulated_frames,
        dataset_records,
        relationship,
        expect_original=False,
    )
    if any(frame.video_id != evidence.original_video_id for frame in original_frames):
        raise MappingValidationError("Original frame belongs to the wrong video")
    if any(
        frame.video_id != evidence.manipulated_video_id
        for frame in manipulated_frames
    ):
        raise MappingValidationError("Manipulated frame belongs to the wrong video")

    ordered_originals = sorted(
        original_frames, key=lambda frame: (frame.frame_index, frame.record_id)
    )
    ordered_manipulated = sorted(
        manipulated_frames,
        key=lambda frame: (frame.frame_index, frame.record_id),
    )
    if not ordered_originals:
        return (
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                None,
                None,
                original_sync,
                manipulated_sync,
                status=AlignmentStatus.UNRESOLVED,
                reason="no_original_frames_available",
            ),
        )

    if not relationship.mapping_verified:
        return tuple(
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                original,
                None,
                original_sync,
                manipulated_sync,
                status=AlignmentStatus.UNRESOLVED,
                reason=relationship.reason,
            )
            for original in ordered_originals
        )

    if approved_records is None:
        return tuple(
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                original,
                None,
                original_sync,
                manipulated_sync,
                status=AlignmentStatus.UNRESOLVED,
                reason="approved_manifest_snapshot_missing",
            )
            for original in ordered_originals
        )

    original_sync_attestation = _independent_sync_attestation(
        original_sync, evidence.original_video_id
    )
    manipulated_sync_attestation = _independent_sync_attestation(
        manipulated_sync, evidence.manipulated_video_id
    )
    if (
        original_sync is None
        or manipulated_sync is None
        or original_sync_attestation is None
        or manipulated_sync_attestation is None
    ):
        reason = "independent_synchronization_attestation_missing_or_invalid"
        return tuple(
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                original,
                None,
                original_sync,
                manipulated_sync,
                status=AlignmentStatus.UNRESOLVED,
                reason=reason,
            )
            for original in ordered_originals
        )

    timestamp_issue = _timestamp_integrity_issue(
        ordered_originals
    ) or _timestamp_integrity_issue(ordered_manipulated)
    if timestamp_issue:
        return tuple(
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                original,
                None,
                original_sync,
                manipulated_sync,
                status=AlignmentStatus.UNRESOLVED,
                reason=timestamp_issue,
                original_sync_attestation=original_sync_attestation,
                manipulated_sync_attestation=manipulated_sync_attestation,
            )
            for original in ordered_originals
        )
    if not ordered_manipulated:
        return tuple(
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                original,
                None,
                original_sync,
                manipulated_sync,
                status=AlignmentStatus.UNRESOLVED,
                reason="no_manipulated_frames_available",
            )
            for original in ordered_originals
        )

    used_manipulated_ids: set[str] = set()
    output: list[AlignmentRecord] = []
    for original in ordered_originals:
        original_time = _source_time(
            original,
            original_sync,
            independently_verified=original_sync_attestation is not None,
        )
        if original_time is None:
            output.append(
                _empty_alignment_record(
                    relationship,
                    source_manifest_hash,
                    original,
                    None,
                    original_sync,
                    manipulated_sync,
                    status=AlignmentStatus.UNRESOLVED,
                    reason="original_pts_or_start_pts_missing",
                )
            )
            continue
        if _is_ambiguous_time(
            ordered_originals,
            original,
            original_sync,
            independently_verified=original_sync_attestation is not None,
        ):
            output.append(
                _empty_alignment_record(
                    relationship,
                    source_manifest_hash,
                    original,
                    None,
                    original_sync,
                    manipulated_sync,
                    status=AlignmentStatus.UNRESOLVED,
                    reason="duplicate_original_pts_ambiguous",
                )
            )
            continue

        candidates = [
            (abs(candidate_time - original_time), candidate_time, candidate)
            for candidate in ordered_manipulated
            if (
                (
                    candidate_time := _source_time(
                        candidate,
                        manipulated_sync,
                        independently_verified=(
                            manipulated_sync_attestation is not None
                        ),
                    )
                )
                is not None
            )
        ]
        if not candidates:
            output.append(
                _empty_alignment_record(
                    relationship,
                    source_manifest_hash,
                    original,
                    None,
                    original_sync,
                    manipulated_sync,
                    status=AlignmentStatus.UNRESOLVED,
                    reason="no_manipulated_frames_with_verified_pts",
                )
            )
            continue

        candidates.sort(
            key=lambda item: (item[0], item[2].frame_index, item[2].record_id)
        )
        nearest_delta, nearest_time, nearest = candidates[0]
        if len(candidates) > 1 and candidates[1][0] == nearest_delta:
            output.append(
                _empty_alignment_record(
                    relationship,
                    source_manifest_hash,
                    original,
                    None,
                    original_sync,
                    manipulated_sync,
                    status=AlignmentStatus.UNRESOLVED,
                    reason="equidistant_manipulated_frames_ambiguous",
                    timestamp_delta=nearest_time - original_time,
                )
            )
            continue
        if _is_ambiguous_time(
            ordered_manipulated,
            nearest,
            manipulated_sync,
            independently_verified=manipulated_sync_attestation is not None,
        ):
            output.append(
                _empty_alignment_record(
                    relationship,
                    source_manifest_hash,
                    original,
                    None,
                    original_sync,
                    manipulated_sync,
                    status=AlignmentStatus.UNRESOLVED,
                    reason="duplicate_manipulated_pts_ambiguous",
                    timestamp_delta=nearest_time - original_time,
                )
            )
            continue
        if nearest.record_id in used_manipulated_ids:
            output.append(
                _empty_alignment_record(
                    relationship,
                    source_manifest_hash,
                    original,
                    None,
                    original_sync,
                    manipulated_sync,
                    status=AlignmentStatus.UNRESOLVED,
                    reason="manipulated_frame_reused",
                    timestamp_delta=nearest_time - original_time,
                )
            )
            continue

        signed_delta = nearest_time - original_time
        quantization_tolerance = (
            original.time_base + nearest.time_base
        ) / 2
        if abs(signed_delta) <= quantization_tolerance:
            status = AlignmentStatus.VERIFIED_EXACT
            tolerance = quantization_tolerance
            reason = "source_time_matches_within_pts_quantization"
        else:
            tolerance = _nearest_tolerance(original, nearest, config)
            if tolerance is None:
                output.append(
                    _empty_alignment_record(
                        relationship,
                        source_manifest_hash,
                        original,
                        nearest,
                        original_sync,
                        manipulated_sync,
                        status=AlignmentStatus.UNRESOLVED,
                        reason="local_frame_interval_unavailable",
                        timestamp_delta=signed_delta,
                    )
                )
                continue
            if abs(signed_delta) <= tolerance:
                status = AlignmentStatus.VERIFIED_APPROXIMATE
                reason = "source_time_within_nearest_frame_tolerance"
            else:
                status = AlignmentStatus.REJECTED
                reason = "timestamp_outside_nearest_frame_tolerance"

        if status in {
            AlignmentStatus.VERIFIED_EXACT,
            AlignmentStatus.VERIFIED_APPROXIMATE,
        }:
            used_manipulated_ids.add(nearest.record_id)
        output.append(
            _empty_alignment_record(
                relationship,
                source_manifest_hash,
                original,
                nearest,
                original_sync,
                manipulated_sync,
                status=status,
                reason=reason,
                timestamp_delta=signed_delta,
                tolerance=tolerance,
                original_source_time=original_time,
                manipulated_source_time=nearest_time,
                original_sync_attestation=original_sync_attestation,
                manipulated_sync_attestation=manipulated_sync_attestation,
            )
        )
    return tuple(output)


def summarize_alignment_records(
    records: Sequence[AlignmentRecord],
) -> dict[str, object]:
    counts = {status.value: 0 for status in AlignmentStatus}
    unmatched: list[dict[str, str]] = []
    for record in records:
        counts[record.alignment_status] += 1
        reason = record.unmatched_reason or record.exclusion_reason
        if reason:
            unmatched.append(
                {
                    "original_record_id": record.original_record_id,
                    "manipulated_record_id": record.manipulated_record_id,
                    "reason": reason,
                    "status": record.alignment_status,
                }
            )
    unmatched.sort(
        key=lambda item: (
            item["original_record_id"],
            item["manipulated_record_id"],
            item["reason"],
        )
    )
    return {
        "processing_version": PROCESSING_VERSION,
        "record_count": len(records),
        "status_counts": counts,
        "unmatched_or_unresolved": unmatched,
    }


def report_unmapped_records(
    records: Sequence[DatasetRecord],
    mapping_evidence: Sequence[SourceMappingEvidence],
) -> tuple[dict[str, str], ...]:
    """Report development video records not covered by explicit mapping input."""
    mapped_video_ids = {
        video_id
        for evidence in mapping_evidence
        for video_id in (
            evidence.original_video_id,
            evidence.manipulated_video_id,
        )
    }
    unmatched = [
        {
            "record_id": record.record_id,
            "video_id": record.video_id,
            "development_split": record.development_split,
            "reason": "no_explicit_source_mapping",
        }
        for record in records
        if record.is_ff_c23 and record.video_id not in mapped_video_ids
    ]
    return tuple(
        sorted(
            unmatched,
            key=lambda row: (
                row["development_split"],
                row["video_id"],
                row["record_id"],
            ),
        )
    )


def serialize_alignment_records(
    records: Sequence[AlignmentRecord],
) -> str:
    """Serialize stable JSONL with canonical rational strings and key order."""
    ordered = sorted(
        records,
        key=lambda record: (
            record.development_split,
            record.original_video_id,
            record.original_record_id,
            record.manipulated_video_id,
            record.manipulated_record_id,
            record.alignment_status,
        ),
    )
    return "".join(
        json.dumps(
            record.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
        for record in ordered
    )


def preflight_pts_decoder() -> DecoderPreflight:
    """Detect PyAV or ffprobe; never treat OpenCV as authoritative PTS."""
    available: list[str] = []
    try:
        if importlib.util.find_spec("av") is not None:
            available.append("PyAV")
    except (ImportError, ValueError):
        pass
    if shutil.which("ffprobe"):
        available.append("ffprobe")
    if available:
        return DecoderPreflight(
            status=DecoderStatus.READY,
            available_decoders=tuple(available),
            message="PTS-capable tooling detected; adapter/version validation remains required.",
        )
    return DecoderPreflight(
        status=DecoderStatus.BLOCKED,
        available_decoders=(),
        message=(
            "BLOCKED: install or configure PyAV or FFmpeg ffprobe only after "
            "approval. OpenCV CAP_PROP_POS_MSEC is not authoritative PTS."
        ),
    )


def require_pts_decoder(
    preflight: DecoderPreflight | None = None,
) -> DecoderPreflight:
    result = preflight or preflight_pts_decoder()
    if result.status is DecoderStatus.BLOCKED:
        raise RuntimeError(result.message)
    return result
