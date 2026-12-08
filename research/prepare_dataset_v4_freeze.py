"""Prepare a deterministic, development-only Dataset v4 freeze bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.prepare_dataset_v4 import (
    group_duplicate_candidates,
    validate_development_scope,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "data" / "dataset_v4_draft" / "manifest.csv"
REVIEW_QUEUE = ROOT / "data" / "dataset_v4_draft" / "review_queue.csv"
REVIEW_DECISIONS = ROOT / "data" / "dataset_v4_draft" / "review_decisions.csv"
FROZEN_OUTPUT = ROOT / "data" / "dataset_v4_frozen"

BUILDER_VERSION = "dataset_v4_freeze_builder_v1"
SCHEMA_VERSION = "dataset_v4_freeze_schema_v1"
POLICY_VERSION = "dataset_v4_review_policy_v1"
EXPECTED_SOURCE_MANIFEST_SHA256 = (
    "f58bfbbf47c34dc754417f019851865c40315db34264b73a52ef8749807bba90"
)
EXPECTED_RETAINED_COUNTS = {
    "development_train": 15_992,
    "development_validation": 2_406,
}
EXPECTED_REVIEW_DISPOSITION_COUNTS = {
    "strong_near_duplicate": 10,
    "legitimate_similarity": 5,
}

SPLITS = {"development_train", "development_validation"}
UNKNOWN_RELATIONS = {"", "unknown", "none", "null"}
REVIEW_DECISION_FIELDS = (
    "group_id",
    "sorted_record_ids",
    "disposition",
    "action",
    "rationale_code",
    "review_source",
    "policy_version",
)
REVIEW_QUEUE_FIELDS = {"group_id", "classification", "record_ids"}
REQUIRED_MANIFEST_FIELDS = {
    "record_id",
    "image_path",
    "binary_label",
    "detailed_category",
    "source",
    "original_split",
    "proposed_split",
    "component_id",
    "pair_group_id",
    "sha256",
    "perceptual_hash",
    "audit_status",
    "v4_duplicate_group_id",
    "v4_duplicate_group_type",
    "v4_proposed_split",
    "v4_exclusion_reason",
    "v4_manual_review",
}
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
PHASH_PATTERN = re.compile(r"^[0-9a-fA-F]{1,16}$")
EXACT_DUPLICATE_REASON = re.compile(r"^exact_sha256_duplicate_of:(.+)$")

_REVIEW_ACTIONS = {
    "strong_near_duplicate": (
        "retain_keep_grouped_document",
        "visual_near_duplicate",
    ),
    "legitimate_similarity": (
        "retain_keep_grouped_document",
        "visual_legitimate_similarity",
    ),
}


class FreezePreparationError(ValueError):
    """Raised when a freeze input fails a fail-closed validation."""


@dataclass(frozen=True)
class FreezePreparation:
    manifest_bytes: bytes
    review_decisions_bytes: bytes
    metadata_bytes: bytes
    metadata: Mapping[str, Any]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_csv_bytes(
    content: bytes,
    *,
    required_fields: set[str] | None = None,
    exact_fields: Sequence[str] | None = None,
    artifact_name: str,
    allow_empty_rows: bool = False,
) -> tuple[list[dict[str, str]], list[str]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise FreezePreparationError(
            f"{artifact_name} must be UTF-8 encoded"
        ) from error
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fields = reader.fieldnames or []
    if not fields or len(fields) != len(set(fields)):
        raise FreezePreparationError(
            f"{artifact_name} has missing or duplicate CSV headers"
        )
    if required_fields:
        missing = required_fields - set(fields)
        if missing:
            raise FreezePreparationError(
                f"{artifact_name} is missing required columns: "
                f"{sorted(missing)}"
            )
    if exact_fields is not None and fields != list(exact_fields):
        raise FreezePreparationError(
            f"{artifact_name} columns must be exactly "
            f"{list(exact_fields)} in that order"
        )
    rows = list(reader)
    if not rows and not allow_empty_rows:
        raise FreezePreparationError(f"{artifact_name} contains no records")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise FreezePreparationError(
            f"{artifact_name} contains rows with missing or extra CSV fields"
        )
    return rows, fields


def _serialize_csv(
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=list(fields),
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _validate_manifest_rows(
    rows: Sequence[Mapping[str, str]],
) -> None:
    if not rows:
        raise FreezePreparationError("The source manifest is empty")
    missing = REQUIRED_MANIFEST_FIELDS - set(rows[0])
    if missing:
        raise FreezePreparationError(
            f"Source manifest is missing required columns: {sorted(missing)}"
        )
    try:
        validate_development_scope(rows)
    except ValueError as error:
        raise FreezePreparationError(str(error)) from error

    record_ids: set[str] = set()
    for row in rows:
        record_id = row["record_id"].strip()
        if not record_id or record_id in record_ids:
            raise FreezePreparationError(
                "Manifest record_id values must be non-empty and unique"
            )
        record_ids.add(record_id)
        if row["v4_proposed_split"].strip() not in SPLITS:
            raise FreezePreparationError(
                f"Unsupported v4 split for record {record_id}"
            )
        if row["binary_label"].strip() not in {"0", "1"}:
            raise FreezePreparationError(
                f"Unsupported binary label for record {record_id}"
            )
        if not SHA256_PATTERN.fullmatch(row["sha256"].strip()):
            raise FreezePreparationError(
                f"Invalid or missing SHA256 for record {record_id}"
            )
        if not PHASH_PATTERN.fullmatch(row["perceptual_hash"].strip()):
            raise FreezePreparationError(
                f"Invalid or missing perceptual hash for record {record_id}"
            )


def _validate_exact_duplicate_groups(
    rows: Sequence[Mapping[str, str]],
    retained_ids: set[str],
) -> None:
    by_sha: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        by_sha[row["sha256"].strip().lower()].append(row)

    for sha, group in by_sha.items():
        labels = {
            (row["binary_label"].strip(), row["detailed_category"].strip())
            for row in group
        }
        if len(labels) != 1:
            raise FreezePreparationError(
                f"Conflicting labels or categories for exact SHA256 group {sha}"
            )
        if len(group) == 1:
            if group[0]["v4_exclusion_reason"].strip():
                raise FreezePreparationError(
                    f"Excluded record {group[0]['record_id']} has no exact-hash canonical"
                )
            continue

        canonical = min(
            group,
            key=lambda row: (
                row["audit_status"].strip() != "decoded",
                row["record_id"].strip(),
            ),
        )
        canonical_id = canonical["record_id"].strip()
        if canonical["audit_status"].strip() != "decoded":
            raise FreezePreparationError(
                f"Exact SHA256 group {sha} has no decoded canonical record"
            )
        if canonical_id not in retained_ids:
            raise FreezePreparationError(
                f"Canonical exact duplicate {canonical_id} was not retained"
            )
        if sum(row["record_id"].strip() in retained_ids for row in group) != 1:
            raise FreezePreparationError(
                f"Exact SHA256 group {sha} must retain exactly one canonical record"
            )
        for row in group:
            record_id = row["record_id"].strip()
            if record_id == canonical_id:
                if row["v4_exclusion_reason"].strip():
                    raise FreezePreparationError(
                        f"Canonical record {canonical_id} has an exclusion reason"
                    )
                continue
            match = EXACT_DUPLICATE_REASON.fullmatch(
                row["v4_exclusion_reason"].strip()
            )
            if not match or match.group(1).strip() != canonical_id:
                raise FreezePreparationError(
                    f"Exact duplicate {record_id} must reference canonical "
                    f"record {canonical_id}"
                )


def filter_eligible_records(
    rows: Sequence[Mapping[str, str]],
    *,
    expected_counts: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Exclude explicitly marked records and validate canonical retention."""
    if not rows:
        raise FreezePreparationError("The source manifest is empty")
    required = REQUIRED_MANIFEST_FIELDS
    missing = required - set(rows[0])
    if missing:
        raise FreezePreparationError(
            f"Source manifest is missing required columns: {sorted(missing)}"
        )
    _validate_manifest_rows(rows)

    eligible: list[dict[str, str]] = []
    exclusion_counts: Counter[str] = Counter()
    for row in rows:
        record_id = row["record_id"].strip()
        reason = row["v4_exclusion_reason"].strip()
        status = row["audit_status"].strip()
        if not reason:
            if status != "decoded":
                raise FreezePreparationError(
                    f"Non-decoded record {record_id} has no exclusion reason"
                )
            eligible.append(dict(row))
            continue
        if not EXACT_DUPLICATE_REASON.fullmatch(reason):
            raise FreezePreparationError(
                f"Unexpected exclusion reason for record {record_id}: {reason!r}"
            )
        exclusion_counts[reason] += 1

    eligible_ids = {row["record_id"].strip() for row in eligible}
    _validate_exact_duplicate_groups(rows, eligible_ids)

    counts = Counter(row["v4_proposed_split"].strip() for row in eligible)
    if expected_counts is not None and dict(counts) != dict(expected_counts):
        raise FreezePreparationError(
            f"Retained split counts {dict(counts)} do not match "
            f"expected counts {dict(expected_counts)}"
        )
    return eligible, dict(sorted(exclusion_counts.items()))


def audit_split_integrity(
    rows: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """Fail if exact, perceptual, component, or pair groups cross dev splits."""
    _validate_manifest_rows(rows)
    duplicate_groups = group_duplicate_candidates(rows)
    exact_groups = 0
    perceptual_groups = 0
    for group in duplicate_groups:
        splits = {rows[index]["v4_proposed_split"].strip() for index in group.indices}
        if len(splits) != 1:
            raise FreezePreparationError(
                f"Duplicate candidate group {group.group_id} crosses v4 splits"
            )
        for index in group.indices:
            if rows[index]["v4_duplicate_group_id"].strip() != group.group_id:
                raise FreezePreparationError(
                    f"Incorrect v4 duplicate-group binding for "
                    f"{rows[index]['record_id']}"
                )
        if group.has_exact_sha256_duplicate:
            exact_groups += 1
        if group.has_perceptual_candidate:
            perceptual_groups += 1

    relation_counts: dict[str, int] = {}
    for field in ("component_id", "pair_group_id"):
        grouped: dict[str, list[Mapping[str, str]]] = defaultdict(list)
        for row in rows:
            source = row["source"].strip().lower()
            value = row[field].strip()
            if not source.startswith("ff_c23_") or value.lower() in UNKNOWN_RELATIONS:
                continue
            grouped[value].append(row)
        for relation_id, members in grouped.items():
            if len({member["v4_proposed_split"].strip() for member in members}) > 1:
                raise FreezePreparationError(
                    f"FF-C23 {field} {relation_id} crosses v4 splits"
                )
        relation_counts[field] = len(grouped)

    return {
        "exact_sha256_groups": exact_groups,
        "perceptual_candidate_groups": perceptual_groups,
        "ff_c23_component_groups": relation_counts["component_id"],
        "ff_c23_pair_groups": relation_counts["pair_group_id"],
        "cross_split_groups": 0,
        "identity_disjointness_verified": False,
        "source_disjointness_verified": False,
    }


def _validate_review_decisions(
    decision_rows: Sequence[Mapping[str, str]],
    queue_rows: Sequence[Mapping[str, str]],
    manifest_rows: Sequence[Mapping[str, str]],
    *,
    expected_counts: Mapping[str, int] | None,
) -> list[dict[str, str]]:
    if not decision_rows:
        raise FreezePreparationError(
            "BLOCKED: group-level visual review decisions are missing"
        )
    queue_missing = REVIEW_QUEUE_FIELDS - set(queue_rows[0])
    if queue_missing:
        raise FreezePreparationError(
            f"Review queue is missing required columns: {sorted(queue_missing)}"
        )

    manifest_groups: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        manifest_groups[row["v4_duplicate_group_id"].strip()].append(row)
    flagged_candidate_groups = {
        group_id
        for group_id, members in manifest_groups.items()
        if any(row["v4_manual_review"].strip() == "review" for row in members)
        and any("perceptual_candidate" in row["v4_duplicate_group_type"] for row in members)
    }

    ambiguous: dict[str, tuple[str, ...]] = {}
    seen_queue_ids: set[str] = set()
    for row in queue_rows:
        group_id = row["group_id"].strip()
        if not group_id or group_id in seen_queue_ids:
            raise FreezePreparationError(
                "Review queue group IDs must be non-empty and unique"
            )
        seen_queue_ids.add(group_id)
        classification = row["classification"].strip()
        if classification == "exact_sha256_label_conflict":
            raise FreezePreparationError(
                f"Exact-hash label conflict requires separate resolution: {group_id}"
            )
        if classification != "ambiguous_perceptual_candidate":
            continue
        record_ids = tuple(sorted(
            value.strip()
            for value in row["record_ids"].split("|")
            if value.strip()
        ))
        if len(record_ids) < 2 or len(set(record_ids)) != len(record_ids):
            raise FreezePreparationError(
                f"Invalid record binding in review queue group {group_id}"
            )
        manifest_members = manifest_groups.get(group_id)
        if not manifest_members:
            raise FreezePreparationError(
                f"Review queue group ID {group_id} is absent from the source manifest"
            )
        manifest_record_ids = tuple(sorted(
            member["record_id"].strip() for member in manifest_members
        ))
        if record_ids != manifest_record_ids:
            raise FreezePreparationError(
                f"Review queue record mapping is incorrect for group {group_id}"
            )
        ambiguous[group_id] = record_ids

    if set(ambiguous) != flagged_candidate_groups:
        raise FreezePreparationError(
            "Ambiguous review queue group IDs do not match the manifest's "
            "flagged perceptual candidate groups"
        )

    if not ambiguous:
        if decision_rows:
            raise FreezePreparationError(
                "Review decisions contain entries but the queue has no ambiguous groups"
            )
        return []

    decision_ids = [row.get("group_id", "").strip() for row in decision_rows]
    if len(decision_ids) != len(set(decision_ids)) or any(not value for value in decision_ids):
        raise FreezePreparationError(
            "Review decision group IDs must be non-empty and unique"
        )
    if set(decision_ids) != set(ambiguous):
        missing_ids = sorted(set(ambiguous) - set(decision_ids))
        extra_ids = sorted(set(decision_ids) - set(ambiguous))
        raise FreezePreparationError(
            f"Review decision mapping does not match ambiguous queue groups; "
            f"missing={missing_ids}, extra={extra_ids}"
        )

    manifest_record_ids = {
        value
        for row in queue_rows
        if row["group_id"].strip() in ambiguous
        for value in row["record_ids"].split("|")
        if value.strip()
    }
    counts: Counter[str] = Counter()
    normalized: list[dict[str, str]] = []
    for row in decision_rows:
        group_id = row["group_id"].strip()
        sorted_ids = tuple(
            value.strip()
            for value in row["sorted_record_ids"].split("|")
            if value.strip()
        )
        if sorted_ids != tuple(sorted(set(sorted_ids))):
            raise FreezePreparationError(
                f"sorted_record_ids must be unique and sorted for {group_id}"
            )
        if sorted_ids != ambiguous[group_id]:
            raise FreezePreparationError(
                f"Incorrect record-ID mapping for review group {group_id}"
            )
        if not set(sorted_ids).issubset(manifest_record_ids):
            raise FreezePreparationError(
                f"Review group {group_id} references unknown manifest records"
            )

        disposition = row["disposition"].strip()
        if disposition == "unresolved":
            raise FreezePreparationError(
                f"BLOCKED: review group {group_id} remains unresolved"
            )
        if disposition not in _REVIEW_ACTIONS:
            raise FreezePreparationError(
                f"Unsupported review disposition for {group_id}: {disposition!r}"
            )
        expected_action, expected_rationale = _REVIEW_ACTIONS[disposition]
        if row["action"].strip() != expected_action:
            raise FreezePreparationError(
                f"Unexpected action for review group {group_id}"
            )
        if row["rationale_code"].strip() != expected_rationale:
            raise FreezePreparationError(
                f"Unexpected rationale_code for review group {group_id}"
            )
        if not row["review_source"].strip():
            raise FreezePreparationError(
                f"review_source is required for group {group_id}"
            )
        if row["policy_version"].strip() != POLICY_VERSION:
            raise FreezePreparationError(
                f"Unsupported policy_version for review group {group_id}"
            )
        counts[disposition] += 1
        normalized.append({
            field: row[field].strip()
            for field in REVIEW_DECISION_FIELDS
        })

    if expected_counts is not None and dict(counts) != dict(expected_counts):
        raise FreezePreparationError(
            f"Review disposition counts {dict(counts)} do not match "
            f"expected counts {dict(expected_counts)}"
        )
    return sorted(normalized, key=lambda row: row["group_id"])


def prepare_freeze(
    source_manifest_bytes: bytes,
    review_queue_bytes: bytes,
    review_decisions_bytes: bytes,
    *,
    expected_source_sha256: str | None = None,
    expected_retained_counts: Mapping[str, int] | None = None,
    expected_review_counts: Mapping[str, int] | None = None,
) -> FreezePreparation:
    """Validate metadata-only inputs and build deterministic output bytes."""
    if not review_decisions_bytes.strip():
        raise FreezePreparationError(
            "BLOCKED: group-level visual review decisions are missing"
        )
    source_sha256 = _sha256(source_manifest_bytes)
    if expected_source_sha256 and source_sha256 != expected_source_sha256:
        raise FreezePreparationError(
            "Source v4 manifest SHA256 does not match the approved version"
        )
    source_rows, source_fields = _read_csv_bytes(
        source_manifest_bytes,
        required_fields=REQUIRED_MANIFEST_FIELDS,
        artifact_name="Source v4 manifest",
    )
    queue_rows, _ = _read_csv_bytes(
        review_queue_bytes,
        required_fields=REVIEW_QUEUE_FIELDS,
        artifact_name="Review queue",
    )
    decision_rows, decision_fields = _read_csv_bytes(
        review_decisions_bytes,
        exact_fields=REVIEW_DECISION_FIELDS,
        artifact_name="Review decisions",
        allow_empty_rows=True,
    )
    if decision_fields != list(REVIEW_DECISION_FIELDS):
        raise FreezePreparationError("Review decision schema mismatch")

    _validate_manifest_rows(source_rows)
    split_audit = audit_split_integrity(source_rows)
    retained, exclusion_counts = filter_eligible_records(
        source_rows,
        expected_counts=expected_retained_counts,
    )
    validated_decisions = _validate_review_decisions(
        decision_rows,
        queue_rows,
        source_rows,
        expected_counts=expected_review_counts,
    )
    canonical_decision_bytes = _serialize_csv(
        validated_decisions,
        REVIEW_DECISION_FIELDS,
    )
    if review_decisions_bytes != canonical_decision_bytes:
        raise FreezePreparationError(
            "Review decisions must use canonical UTF-8 CSV with sorted rows, "
            "the specified column order, and LF line endings"
        )

    retained.sort(
        key=lambda row: (row["v4_proposed_split"].strip(), row["record_id"].strip())
    )
    frozen_manifest_bytes = _serialize_csv(retained, source_fields)
    retained_by_split = Counter(
        row["v4_proposed_split"].strip() for row in retained
    )
    excluded_count = sum(exclusion_counts.values())
    metadata = {
        "builder_version": BUILDER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "source_v4_manifest_sha256": source_sha256,
        "review_queue_sha256": _sha256(review_queue_bytes),
        "review_decisions_sha256": _sha256(canonical_decision_bytes),
        "frozen_manifest_sha256": _sha256(frozen_manifest_bytes),
        "record_counts": {
            "source_records": len(source_rows),
            "retained_records": len(retained),
            "excluded_records": excluded_count,
            "retained_by_split": dict(sorted(retained_by_split.items())),
            "excluded_by_reason": exclusion_counts,
        },
        "split_integrity": split_audit,
        "sorting_policy": [
            "v4_proposed_split ascending",
            "record_id ascending within split",
        ],
        "exclusion_policy": (
            "Retain only decoded records with an empty v4_exclusion_reason; "
            "noncanonical exact-SHA256 duplicates must reference the retained "
            "canonical record."
        ),
    }
    metadata_bytes = (
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("utf-8")
    return FreezePreparation(
        manifest_bytes=frozen_manifest_bytes,
        review_decisions_bytes=canonical_decision_bytes,
        metadata_bytes=metadata_bytes,
        metadata=metadata,
    )


def write_freeze_bundle(
    preparation: FreezePreparation,
    output_dir: Path,
) -> None:
    """Atomically create a new bundle directory without overwriting outputs."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")

    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.tmp-",
        dir=parent,
    ) as temporary_root:
        staging_dir = Path(temporary_root) / "bundle"
        staging_dir.mkdir()
        files = {
            "manifest.csv": preparation.manifest_bytes,
            "review_decisions.csv": preparation.review_decisions_bytes,
            "freeze_metadata.json": preparation.metadata_bytes,
        }
        for filename, content in files.items():
            path = staging_dir / filename
            with path.open("xb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
        os.rename(staging_dir, output_dir)


def _require_approved_paths(args: argparse.Namespace) -> None:
    approved_paths = (
        (Path(args.source_manifest), SOURCE_MANIFEST),
        (Path(args.review_queue), REVIEW_QUEUE),
        (Path(args.review_decisions), REVIEW_DECISIONS),
        (Path(args.output_dir), FROZEN_OUTPUT),
    )
    for provided, approved in approved_paths:
        if provided.resolve() != approved.resolve():
            raise FreezePreparationError(
                f"Path is outside the approved Dataset v4 freeze location: {provided}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", default=str(SOURCE_MANIFEST), type=Path)
    parser.add_argument("--review-queue", default=str(REVIEW_QUEUE), type=Path)
    parser.add_argument("--review-decisions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        _require_approved_paths(args)
        if not args.review_decisions.is_file():
            print(
                "BLOCKED: development-only review_decisions.csv is missing. "
                "Provide the authoritative group_id-to-record-ID mapping for "
                "the 10 strong and 5 legitimate similarity groups.",
                file=sys.stderr,
            )
            return 2
        if not args.source_manifest.is_file() or not args.review_queue.is_file():
            raise FileNotFoundError("Approved Dataset v4 source artifacts are missing")
        if args.output_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {args.output_dir}"
            )

        preparation = prepare_freeze(
            args.source_manifest.read_bytes(),
            args.review_queue.read_bytes(),
            args.review_decisions.read_bytes(),
            expected_source_sha256=EXPECTED_SOURCE_MANIFEST_SHA256,
            expected_retained_counts=EXPECTED_RETAINED_COUNTS,
            expected_review_counts=EXPECTED_REVIEW_DISPOSITION_COUNTS,
        )
        write_freeze_bundle(preparation, args.output_dir)
    except (FreezePreparationError, FileExistsError, FileNotFoundError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2

    print(
        "Prepared Dataset v4 freeze bundle: "
        f"{preparation.metadata['record_counts']['retained_records']} records"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
