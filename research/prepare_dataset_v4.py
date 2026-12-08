"""Prepare a non-destructive Dataset v4 draft from the dev-only v3 manifest.

This workflow uses stored manifest metadata only. It never opens source images,
and it refuses inputs or outputs outside the versioned v3/v4 draft locations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
V3_MANIFEST = ROOT / "data" / "dataset_v1_draft_v3" / "manifest.csv"
V4_OUTPUT = ROOT / "data" / "dataset_v4_draft"
DATASET_VERSION = "dataset_v4_draft"
HAMMING_LIMIT = 4
ALLOWED_ORIGINAL_SPLITS = {"train", "valid", "val"}
ALLOWED_PROPOSED_SPLITS = {
    "development_train",
    "development_validation",
}
UNKNOWN_VALUES = {"", "unknown", "none", "null"}
SPLIT_GROUP_FIELDS = ("component_id", "pair_group_id")

V4_FIELDS = [
    "v4_duplicate_group_id",
    "v4_duplicate_group_type",
    "v4_split_group_id",
    "v4_proposed_split",
    "v4_split_decision",
    "v4_exclusion_reason",
    "v4_manual_review",
]

REVIEW_FIELDS = [
    "group_id",
    "classification",
    "record_ids",
    "image_paths",
    "sources",
    "labels",
    "categories",
    "hamming_distances",
    "split",
    "action",
]


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


@dataclass(frozen=True)
class DuplicateGroup:
    group_id: str
    indices: tuple[int, ...]
    has_exact_sha256_duplicate: bool
    has_perceptual_candidate: bool
    hamming_distances: tuple[int, ...]


@dataclass(frozen=True)
class SplitGroup:
    group_id: str
    indices: tuple[int, ...]
    split: str
    decision: str


def _is_known(value: Any) -> bool:
    return str(value or "").strip().lower() not in UNKNOWN_VALUES


def _stable_group_id(records: Sequence[Mapping[str, Any]], indices: Iterable[int],
                     prefix: str) -> str:
    record_ids = sorted(str(records[index]["record_id"]) for index in indices)
    digest = hashlib.sha256("\n".join(record_ids).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:16]}"


def _parse_sha256(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        return None
    return text


def _parse_phash(value: Any) -> int | None:
    text = str(value or "").strip().lower()
    if not text or len(text) > 16:
        return None
    try:
        parsed = int(text, 16)
    except ValueError:
        return None
    return parsed if 0 <= parsed < (1 << 64) else None


def _hash_segments(value: int) -> tuple[tuple[int, int], ...]:
    boundaries = ((0, 13), (13, 26), (26, 39), (39, 52), (52, 64))
    return tuple(
        (segment, (value >> start) & ((1 << (end - start)) - 1))
        for segment, (start, end) in enumerate(boundaries)
    )


def _candidate_hash_pairs(values: Sequence[int]) -> set[tuple[int, int]]:
    """Return possible Hamming-neighbor pairs using five exact hash bands."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, value in enumerate(values):
        for segment in _hash_segments(value):
            buckets[segment].append(index)

    pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        for offset, left in enumerate(members):
            for right in members[offset + 1:]:
                pairs.add((min(left, right), max(left, right)))
    return pairs


def group_duplicate_candidates(
    records: Sequence[Mapping[str, Any]],
    hamming_limit: int = HAMMING_LIMIT,
) -> list[DuplicateGroup]:
    """Group exact SHA matches and connected pHash candidates without removal."""
    if not 0 <= hamming_limit <= 4:
        raise ValueError("hamming_limit must be between 0 and 4")
    record_ids = [str(row.get("record_id", "")) for row in records]
    if not all(record_ids) or len(set(record_ids)) != len(record_ids):
        raise ValueError("Every record must have a unique, non-empty record_id")

    union_find = UnionFind(len(records))
    sha_to_indices: dict[str, list[int]] = defaultdict(list)
    phash_to_indices: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        sha = _parse_sha256(row.get("sha256"))
        phash = _parse_phash(row.get("perceptual_hash"))
        if sha is not None:
            sha_to_indices[sha].append(index)
        if phash is not None:
            phash_to_indices[phash].append(index)

    exact_roots: set[int] = set()
    for indices in sha_to_indices.values():
        if len(indices) > 1:
            for index in indices[1:]:
                union_find.union(indices[0], index)
            exact_roots.add(union_find.find(indices[0]))

    # Equal pHashes must be connected even when their file SHA256 values differ.
    perceptual_edges: list[tuple[int, int, int]] = []
    for phash, indices in phash_to_indices.items():
        if len(indices) > 1:
            for index in indices[1:]:
                union_find.union(indices[0], index)
            distinct_shas = {
                _parse_sha256(records[index].get("sha256"))
                for index in indices
            }
            if len(distinct_shas) > 1:
                perceptual_edges.append((phash, phash, 0))

    unique_hashes = sorted(phash_to_indices)
    candidate_pairs = _candidate_hash_pairs(unique_hashes)
    for left_index, right_index in candidate_pairs:
        left_hash = unique_hashes[left_index]
        right_hash = unique_hashes[right_index]
        distance = (left_hash ^ right_hash).bit_count()
        if distance > hamming_limit:
            continue
        union_find.union(
            phash_to_indices[left_hash][0],
            phash_to_indices[right_hash][0],
        )
        perceptual_edges.append((left_hash, right_hash, distance))

    members_by_root: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        members_by_root[union_find.find(index)].append(index)

    exact_roots = {union_find.find(root) for root in exact_roots}
    perceptual_roots = {
        union_find.find(phash_to_indices[left_hash][0])
        for left_hash, _right_hash, _distance in perceptual_edges
    }
    distances_by_root: dict[int, set[int]] = defaultdict(set)
    for left_hash, _right_hash, distance in perceptual_edges:
        root = union_find.find(phash_to_indices[left_hash][0])
        distances_by_root[root].add(distance)

    groups: list[DuplicateGroup] = []
    for root, indices in members_by_root.items():
        stable_id = _stable_group_id(records, indices, "v4dup")
        groups.append(DuplicateGroup(
            group_id=stable_id,
            indices=tuple(sorted(indices)),
            has_exact_sha256_duplicate=root in exact_roots,
            has_perceptual_candidate=root in perceptual_roots,
            hamming_distances=tuple(sorted(distances_by_root[root])),
        ))
    return sorted(groups, key=lambda group: group.group_id)


def assign_split_groups(
    records: Sequence[Mapping[str, Any]],
    duplicate_groups: Sequence[DuplicateGroup],
) -> list[SplitGroup]:
    """Combine duplicate, component, and pair constraints into dev partitions."""
    union_find = UnionFind(len(records))
    for group in duplicate_groups:
        for index in group.indices[1:]:
            union_find.union(group.indices[0], index)

    for field in SPLIT_GROUP_FIELDS:
        first_by_value: dict[str, int] = {}
        for index, row in enumerate(records):
            value = str(row.get(field, "")).strip()
            if not _is_known(value):
                continue
            if value in first_by_value:
                union_find.union(first_by_value[value], index)
            else:
                first_by_value[value] = index

    members_by_root: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        members_by_root[union_find.find(index)].append(index)

    groups: list[SplitGroup] = []
    for indices in members_by_root.values():
        inherited = {
            str(records[index].get("proposed_split", "")).strip()
            for index in indices
        }
        invalid = inherited - ALLOWED_PROPOSED_SPLITS
        if invalid:
            raise ValueError(f"Unsupported proposed split value(s): {sorted(invalid)}")
        split = (
            "development_validation"
            if "development_validation" in inherited
            else "development_train"
        )
        decision = (
            "group_contains_validation_record"
            if len(inherited) > 1
            else "inherited_existing_development_split"
        )
        groups.append(SplitGroup(
            group_id=_stable_group_id(records, indices, "v4split"),
            indices=tuple(sorted(indices)),
            split=split,
            decision=decision,
        ))
    return sorted(groups, key=lambda group: group.group_id)


def validate_development_scope(records: Sequence[Mapping[str, Any]]) -> None:
    """Reject manifests outside the already-curated development-only scope."""
    if not records:
        raise ValueError("The development manifest is empty")
    for row in records:
        original_split = str(row.get("original_split", "")).strip().lower()
        proposed_split = str(row.get("proposed_split", "")).strip()
        if original_split not in ALLOWED_ORIGINAL_SPLITS:
            raise ValueError(
                f"Input is not development-only: record {row.get('record_id')} "
                f"has original_split={original_split!r}"
            )
        if proposed_split not in ALLOWED_PROPOSED_SPLITS:
            raise ValueError(
                f"Unsupported proposed split for record {row.get('record_id')}: "
                f"{proposed_split!r}"
            )


def _group_lookup(groups: Sequence[DuplicateGroup]) -> dict[int, DuplicateGroup]:
    return {
        index: group
        for group in groups
        for index in group.indices
    }


def _has_shared_relation(
    records: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    field: str,
) -> bool:
    counts = Counter(
        str(records[index].get(field, "")).strip()
        for index in indices
        if _is_known(records[index].get(field))
    )
    return any(count > 1 for count in counts.values())


def build_v4_records(
    records: Sequence[Mapping[str, Any]],
    duplicate_groups: Sequence[DuplicateGroup],
    split_groups: Sequence[SplitGroup],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    duplicate_by_index = _group_lookup(duplicate_groups)
    split_by_index = {
        index: group
        for group in split_groups
        for index in group.indices
    }
    exact_groups_by_sha: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        sha = _parse_sha256(row.get("sha256"))
        if sha is not None:
            exact_groups_by_sha[sha].append(index)

    exclusion_reasons: dict[int, str] = {}
    exact_conflict_indices: set[int] = set()
    for indices in exact_groups_by_sha.values():
        if len(indices) < 2:
            continue
        labels = {
            (str(records[index].get("binary_label", "")),
             str(records[index].get("detailed_category", "")))
            for index in indices
        }
        if len(labels) > 1:
            for index in indices:
                exclusion_reasons[index] = "exact_sha256_label_conflict_manual_review"
                exact_conflict_indices.add(index)
            continue
        canonical = min(
            indices,
            key=lambda index: (
                str(records[index].get("audit_status", "")) != "decoded",
                str(records[index]["record_id"]),
            ),
        )
        canonical_id = str(records[canonical]["record_id"])
        for index in indices:
            if index != canonical:
                exclusion_reasons[index] = f"exact_sha256_duplicate_of:{canonical_id}"

    for index, row in enumerate(records):
        if str(row.get("audit_status", "")) != "decoded":
            exclusion_reasons.setdefault(
                index,
                f"source_audit_status:{row.get('audit_status') or 'unknown'}",
            )

    output_records: list[dict[str, Any]] = []
    for index, source_row in enumerate(records):
        row = dict(source_row)
        duplicate_group = duplicate_by_index[index]
        split_group = split_by_index[index]
        if duplicate_group.has_exact_sha256_duplicate and duplicate_group.has_perceptual_candidate:
            duplicate_type = "exact_and_perceptual_candidate"
        elif duplicate_group.has_exact_sha256_duplicate:
            duplicate_type = "exact_sha256"
        elif duplicate_group.has_perceptual_candidate:
            duplicate_type = "perceptual_candidate"
        else:
            duplicate_type = "singleton"
        expected_relation = (
            _has_shared_relation(records, duplicate_group.indices, "component_id")
            or _has_shared_relation(records, duplicate_group.indices, "pair_group_id")
        )
        requires_review = (
            index in exact_conflict_indices
            or (
                duplicate_group.has_perceptual_candidate
                and not expected_relation
            )
        )
        row.update({
            "v4_duplicate_group_id": duplicate_group.group_id,
            "v4_duplicate_group_type": duplicate_type,
            "v4_split_group_id": split_group.group_id,
            "v4_proposed_split": split_group.split,
            "v4_split_decision": split_group.decision,
            "v4_exclusion_reason": exclusion_reasons.get(index, ""),
            "v4_manual_review": "review" if requires_review else "",
        })
        output_records.append(row)

    review_queue: list[dict[str, Any]] = []
    for group in duplicate_groups:
        has_exact_conflict = any(
            index in exact_conflict_indices for index in group.indices
        )
        if not group.has_perceptual_candidate and not has_exact_conflict:
            continue
        members = [records[index] for index in group.indices]
        shares_component = _has_shared_relation(
            records, group.indices, "component_id"
        )
        shares_pair = _has_shared_relation(
            records, group.indices, "pair_group_id"
        )
        expected_relation = shares_component or shares_pair
        split = split_by_index[group.indices[0]].split
        if has_exact_conflict:
            classification = "exact_sha256_label_conflict"
            action = "manual_review; resolve labels before training"
        elif expected_relation:
            classification = "expected_component_or_pair_relation"
            action = "retain_related_samples; do_not_deduplicate"
        else:
            classification = "ambiguous_perceptual_candidate"
            action = "manual_review; retain_until_reviewed"
        review_queue.append({
            "group_id": group.group_id,
            "classification": classification,
            "record_ids": "|".join(sorted(str(row["record_id"]) for row in members)),
            "image_paths": "|".join(sorted(str(row.get("image_path", "")) for row in members)),
            "sources": "|".join(sorted({str(row.get("source", "")) for row in members})),
            "labels": "|".join(sorted({str(row.get("binary_label", "")) for row in members})),
            "categories": "|".join(sorted({
                str(row.get("detailed_category", "")) for row in members
            })),
            "hamming_distances": "|".join(map(str, group.hamming_distances)),
            "split": split,
            "action": action,
        })
    return output_records, sorted(review_queue, key=lambda row: row["group_id"])


def _count_rows(
    records: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
) -> list[dict[str, Any]]:
    counts = Counter(
        tuple(str(row.get(field, "")) for field in fields)
        for row in records
    )
    return [
        {**dict(zip(fields, key)), "count": value}
        for key, value in sorted(counts.items())
    ]


def build_audit_summary(
    input_path: Path,
    input_sha256: str,
    records: Sequence[Mapping[str, Any]],
    duplicate_groups: Sequence[DuplicateGroup],
    split_groups: Sequence[SplitGroup],
    v4_records: Sequence[Mapping[str, Any]],
    review_queue: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    inherited_duplicate_crossings = sum(
        len({str(records[index].get("proposed_split", "")) for index in group.indices}) > 1
        for group in duplicate_groups
    )
    inherited_combined_crossings = sum(
        len({str(records[index].get("proposed_split", "")) for index in group.indices}) > 1
        for group in split_groups
    )
    duplicate_original_crossings = sum(
        len({str(records[index].get("original_split", "")) for index in group.indices}) > 1
        for group in duplicate_groups
    )
    duplicate_crossings = sum(
        len({str(v4_records[index]["v4_proposed_split"]) for index in group.indices}) > 1
        for group in duplicate_groups
    )
    split_crossings = sum(
        len({str(v4_records[index]["v4_proposed_split"]) for index in group.indices}) > 1
        for group in split_groups
    )
    exact_groups = sum(group.has_exact_sha256_duplicate for group in duplicate_groups)
    perceptual_groups = sum(group.has_perceptual_candidate for group in duplicate_groups)
    moved_records = sum(
        str(before.get("proposed_split", "")) != str(after["v4_proposed_split"])
        for before, after in zip(records, v4_records)
    )
    return {
        "dataset_version": DATASET_VERSION,
        "status": "draft_not_frozen",
        "input_manifest": str(input_path),
        "input_manifest_sha256": input_sha256,
        "scope": {
            "input_scope": "curated Dataset v3 development-only manifest",
            "source_images_read": False,
            "test_or_holdout_records_read": False,
            "final_test_created": False,
        },
        "counts": {
            "records": len(records),
            "records_by_category_and_split": _count_rows(
                v4_records, ("detailed_category", "v4_proposed_split")
            ),
            "records_by_binary_label_and_split": _count_rows(
                v4_records, ("binary_label", "v4_proposed_split")
            ),
            "records_by_source_category_and_split": _count_rows(
                v4_records, ("source", "detailed_category", "v4_proposed_split")
            ),
            "records_by_audit_status": _count_rows(
                v4_records, ("audit_status",)
            ),
            "duplicate_groups": len(duplicate_groups),
            "exact_sha256_groups": exact_groups,
            "perceptual_candidate_groups": perceptual_groups,
            "review_queue_records": sum(
                len(str(row["record_ids"]).split("|"))
                for row in review_queue
            ),
            "excluded_records_with_reason": sum(
                bool(row["v4_exclusion_reason"]) for row in v4_records
            ),
        },
        "grouping": {
            "algorithm": (
                "SHA256 exact grouping plus 5-band pHash candidate generation; "
                "Hamming distance <= 4; union-find connected components"
            ),
            "hamming_limit": HAMMING_LIMIT,
            "ambiguous_candidates_removed": 0,
            "duplicate_groups_crossing_original_partitions": duplicate_original_crossings,
            "duplicate_groups_crossing_inherited_proposed_splits": inherited_duplicate_crossings,
            "combined_constraint_groups_crossing_inherited_proposed_splits": inherited_combined_crossings,
            "duplicate_groups_crossing_proposed_splits": duplicate_crossings,
            "combined_constraint_groups_crossing_proposed_splits": split_crossings,
            "records_moved_to_reconcile_groups": moved_records,
        },
        "split_provenance": {
            "method": "inherit v3 development assignment at combined-group level",
            "random_seed": "not_applicable; no random repartitioning performed",
            "source_split_seed": "unknown where absent from source manifests",
            "identity_disjointness_verified": False,
            "source_disjoint_evaluation_available": False,
        },
        "source_bias": {
            "dimensions": _count_rows(
                v4_records,
                ("source", "image_width", "image_height"),
            ),
            "formats": _count_rows(v4_records, ("source", "image_format")),
            "jpeg_quantization_signatures": _count_rows(
                v4_records, ("source", "jpeg_qtable_sha256")
            ),
            "color_mode": "not present in the input manifest",
            "face_presence_and_size": "not remeasured; source images were not opened",
            "compression_quality": (
                "JPEG quantization signatures are available, but a numeric "
                "quality score is not reliably inferable"
            ),
        },
        "metadata_gaps": {
            "identity": "unknown unless explicitly present in source manifest",
            "source_revision_and_license": "unknown where absent in source manifest",
            "final_test": "not inspected, created, or evaluated",
        },
    }


def build_markdown_report(summary: Mapping[str, Any]) -> str:
    counts = summary["counts"]
    grouping = summary["grouping"]
    return "\n".join([
        "# Dataset v4 Draft Audit",
        "",
        f"- Status: `{summary['status']}`",
        f"- Input manifest SHA256: `{summary['input_manifest_sha256']}`",
        f"- Records: {counts['records']}",
        f"- Exact SHA256 groups: {counts['exact_sha256_groups']}",
        f"- Perceptual candidate groups: {counts['perceptual_candidate_groups']}",
        f"- Manual review records: {counts['review_queue_records']}",
        f"- Candidate groups removed: {grouping['ambiguous_candidates_removed']}",
        f"- Duplicate split crossings: {grouping['duplicate_groups_crossing_proposed_splits']}",
        f"- Combined constraint split crossings: {grouping['combined_constraint_groups_crossing_proposed_splits']}",
        "",
        "This is a development-only draft. Identity disjointness and source-disjoint "
        "evaluation are not established. Perceptual candidates remain in the "
        "manifest and require review; related original/manipulated samples are retained.",
        "",
    ])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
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
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input manifest is missing fields: {sorted(missing)}")
        return list(reader)


def write_outputs(
    output_dir: Path,
    records: Sequence[Mapping[str, Any]],
    review_queue: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    manifest_fields = list(records[0].keys()) if records else []
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(records)
    with (output_dir / "review_queue.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(review_queue)
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        build_markdown_report(summary),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    input_path = args.input_manifest.resolve()
    output_dir = args.output_dir.resolve()
    if input_path != V3_MANIFEST.resolve():
        raise ValueError(
            "Only the verified development-only Dataset v3 manifest is allowed "
            "as input in this phase."
        )
    if output_dir != V4_OUTPUT.resolve():
        raise ValueError(
            "Output must be the dedicated data/dataset_v4_draft directory."
        )
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")

    records = read_manifest(input_path)
    validate_development_scope(records)
    duplicate_groups = group_duplicate_candidates(records)
    split_groups = assign_split_groups(records, duplicate_groups)
    v4_records, review_queue = build_v4_records(
        records, duplicate_groups, split_groups
    )
    summary = build_audit_summary(
        input_path,
        _sha256_file(input_path),
        records,
        duplicate_groups,
        split_groups,
        v4_records,
        review_queue,
    )
    if (
        summary["grouping"]["duplicate_groups_crossing_proposed_splits"]
        or summary["grouping"]["combined_constraint_groups_crossing_proposed_splits"]
    ):
        raise RuntimeError("Split validation failed; refusing to write the draft.")

    if args.write:
        write_outputs(output_dir, v4_records, review_queue, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
