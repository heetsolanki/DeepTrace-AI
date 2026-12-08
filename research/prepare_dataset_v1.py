"""Build a read-only audit and draft manifest from approved local splits.

This script reads source images in place and writes only new files under a
versioned draft directory. It never copies or modifies source images.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "dataset_v1_draft_v3"
MULTIGENERATOR_MANIFEST = ROOT / "data" / "multigenerator" / "manifest.csv"
FF_FRAMES_MANIFEST = (
    ROOT / "data" / "ff_c23_metadata" / "experiment7_frames.csv"
)
ALLOWED_SPLITS = {"train", "valid", "val"}
HAMMING_LIMIT = 4
UNKNOWN = "unknown"

MANIFEST_FIELDS = [
    "record_id",
    "image_path",
    "binary_label",
    "detailed_category",
    "original_dataset",
    "source",
    "generator_or_method",
    "identity_id",
    "video_id",
    "component_id",
    "frame_position",
    "frame_ordinal",
    "pair_group_id",
    "image_width",
    "image_height",
    "image_format",
    "file_size_bytes",
    "jpeg_qtable_sha256",
    "processing_pipeline",
    "original_split",
    "proposed_split",
    "duplicate_group_id",
    "duplicate_group_type",
    "near_duplicate_candidate_group_id",
    "sha256",
    "perceptual_hash",
    "source_revision",
    "license",
    "audit_status",
    "audit_issue",
    "metadata_warning",
    "duplicate_of_record_id",
]

SOURCE_DATASETS = {
    "ffhq": "Real-vs-Fake",
    "stylegan": "Real-vs-Fake",
    "wiki": "DeepFakeFace",
    "sd15_dff": "DeepFakeFace",
    "sd21_kaggle": "Stable Diffusion Face Dataset",
    "sdxl_hf": "8clabs/sdxl-faces",
}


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


def workspace_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError as error:
        raise ValueError(f"Image path is outside the workspace: {path}") from error


def resolve_source_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    workspace_relative(resolved)
    return resolved


def record_id(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:20]


def source_record(
    *,
    path_value: str,
    label: int,
    category: str,
    dataset: str,
    source: str,
    method: str,
    original_split: str,
    processing: str,
    video_id: str = UNKNOWN,
    component_id: str = UNKNOWN,
    frame_position: str = UNKNOWN,
    frame_ordinal: str = UNKNOWN,
    pair_group_id: str = UNKNOWN,
) -> dict[str, Any]:
    path = resolve_source_path(path_value)
    relative = workspace_relative(path)
    split = "development_validation" if original_split in {"valid", "val"} else "development_train"
    return {
        "record_id": record_id(relative),
        "image_path": relative,
        "_absolute_path": path,
        "binary_label": label,
        "detailed_category": category,
        "original_dataset": dataset,
        "source": source,
        "generator_or_method": method,
        "identity_id": UNKNOWN,
        "video_id": video_id,
        "component_id": component_id,
        "frame_position": frame_position,
        "frame_ordinal": frame_ordinal,
        "pair_group_id": pair_group_id,
        "image_width": "",
        "image_height": "",
        "image_format": UNKNOWN,
        "file_size_bytes": "",
        "jpeg_qtable_sha256": UNKNOWN,
        "processing_pipeline": processing,
        "original_split": original_split,
        "proposed_split": split,
        "duplicate_group_id": "",
        "duplicate_group_type": "",
        "near_duplicate_candidate_group_id": "",
        "sha256": "",
        "perceptual_hash": "",
        "source_revision": UNKNOWN,
        "license": UNKNOWN,
        "audit_status": "pending",
        "audit_issue": "",
        "metadata_warning": "",
        "duplicate_of_record_id": "",
        "_phash_int": None,
    }


def read_multigenerator_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with MULTIGENERATOR_MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            split = row["split"].strip().lower()
            if split not in ALLOWED_SPLITS:
                # Do not resolve, stat, hash, decode, or otherwise use test rows.
                continue
            source = row["source"].strip()
            label_name = row["label"].strip().lower()
            if label_name not in {"real", "fake"}:
                raise ValueError(f"Unexpected label in multigenerator manifest: {row}")
            if source not in SOURCE_DATASETS:
                raise ValueError(f"Unknown multigenerator source: {source}")
            label = 1 if label_name == "real" else 0
            records.append(source_record(
                path_value=row["original_path"],
                label=label,
                category="real" if label == 1 else "ai_generated",
                dataset=SOURCE_DATASETS[source],
                source=source,
                method=(
                    "not_applicable"
                    if label == 1
                    else row.get("generator", UNKNOWN) or UNKNOWN
                ),
                original_split=split,
                processing="source_image_unmodified",
            ))
    return records


def frame_ordinal(image_path: str) -> str:
    match = re.search(r"_frame(\d+)$", Path(image_path).stem, re.IGNORECASE)
    return match.group(1) if match else UNKNOWN


def ff_pair_group(
    source_video: str,
    component_id: str,
    image_path: str,
    category: str,
) -> str:
    ordinal = frame_ordinal(image_path)
    if ordinal == UNKNOWN:
        return UNKNOWN
    video_stem = Path(source_video).stem
    if category.lower() == "original":
        source_id = video_stem
    else:
        parts = video_stem.split("_")
        if len(parts) != 2 or set(parts) != set(component_id.split("_")):
            return UNKNOWN
        source_id = parts[0]
    return f"{component_id}:{source_id}:frame{int(ordinal):02d}"


def read_ff_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with FF_FRAMES_MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            split = row["split"].strip().lower()
            if split not in ALLOWED_SPLITS:
                continue
            category_name = row["category"].strip()
            label_name = row["label"].strip().upper()
            if label_name not in {"REAL", "FAKE"}:
                raise ValueError(f"Unexpected FF-C23 label: {row}")
            is_real = label_name == "REAL"
            if (category_name.lower() == "original") != is_real:
                raise ValueError(
                    "FF-C23 category/label conflict: "
                    f"{category_name} / {label_name}"
                )
            frame_path = row["image_path"]
            component_id = row["component_id"].strip() or UNKNOWN
            video_id = row["source_video"].strip() or UNKNOWN
            records.append(source_record(
                path_value=frame_path,
                label=1 if is_real else 0,
                category="real" if is_real else "ai_manipulated",
                dataset="FaceForensics++ C23",
                source=f"ff_c23_{category_name.lower()}",
                method="not_applicable" if is_real else category_name,
                original_split=split,
                processing="sampled_video_frame_max640_jpeg_q95",
                video_id=video_id,
                component_id=component_id,
                frame_position=row.get("frame_position", UNKNOWN),
                frame_ordinal=frame_ordinal(frame_path),
                pair_group_id=ff_pair_group(
                    video_id, component_id, frame_path, category_name
                ),
            ))
    return records


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(image: Image.Image) -> int:
    # 8x8 low-frequency DCT hash; source pixels are never changed on disk.
    size = 32
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (size, size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.float64)
    positions = np.arange(size)
    frequencies = np.arange(8)[:, None]
    basis = np.cos(
        np.pi * (2 * positions + 1) * frequencies / (2 * size)
    )
    basis[0, :] *= 1 / np.sqrt(2)
    basis *= np.sqrt(2 / size)
    low_frequency = basis @ pixels @ basis.T
    coefficients = low_frequency[:8, :8].flatten()[1:]
    median = float(np.median(coefficients))
    value = 0
    for coefficient in coefficients:
        value = (value << 1) | int(coefficient > median)
    return value


def jpeg_quantization_hash(image: Image.Image) -> str:
    quantization = getattr(image, "quantization", None)
    if not quantization:
        return UNKNOWN
    serialized = json.dumps(
        {str(key): values for key, values in sorted(quantization.items())},
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def audit_images(records: list[dict[str, Any]]) -> None:
    for row in records:
        path: Path = row["_absolute_path"]
        if not path.is_file():
            row["audit_status"] = "missing"
            row["audit_issue"] = "source_file_missing"
            continue
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                row["sha256"] = file_sha256(path)
                row["file_size_bytes"] = path.stat().st_size
                with Image.open(path) as image:
                    row["image_format"] = image.format or UNKNOWN
                    row["jpeg_qtable_sha256"] = jpeg_quantization_hash(image)
                    image.verify()
                with Image.open(path) as image:
                    oriented = ImageOps.exif_transpose(image)
                    oriented.load()
                    row["image_width"], row["image_height"] = oriented.size
                    row["_phash_int"] = perceptual_hash(oriented)
                    row["perceptual_hash"] = f"{row['_phash_int']:016x}"
                row["audit_status"] = "decoded"
            except (OSError, ValueError, SyntaxError) as error:
                row["audit_status"] = "decode_error"
                row["audit_issue"] = f"{type(error).__name__}: {error}"
            if captured:
                row["metadata_warning"] = " | ".join(
                    str(item.message) for item in captured
                )
                if not row["audit_issue"]:
                    row["audit_issue"] = (
                        "non_fatal_metadata_warning: "
                        + row["metadata_warning"]
                    )


def hash_segments(value: int) -> list[tuple[int, int]]:
    segments = [(0, 13), (13, 26), (26, 39), (39, 52), (52, 64)]
    return [
        (index, (value >> start) & ((1 << (end - start)) - 1))
        for index, (start, end) in enumerate(segments)
    ]


def group_duplicates(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid_indices = [
        index for index, row in enumerate(records)
        if row["audit_status"] == "decoded"
    ]
    duplicate_groups: dict[str, list[int]] = defaultdict(list)
    perceptual_to_indices: dict[int, list[int]] = defaultdict(list)
    for index in valid_indices:
        row = records[index]
        duplicate_groups[row["sha256"]].append(index)
        perceptual_to_indices[row["_phash_int"]].append(index)

    unique_hashes = sorted(perceptual_to_indices)
    bucket_members: dict[tuple[int, int], list[int]] = defaultdict(list)
    for hash_index, value in enumerate(unique_hashes):
        for segment in hash_segments(value):
            bucket_members[segment].append(hash_index)

    candidate_hash_pairs: set[tuple[int, int]] = set()
    for members in bucket_members.values():
        for offset, left in enumerate(members):
            for right in members[offset + 1:]:
                if left != right:
                    candidate_hash_pairs.add(
                        (min(left, right), max(left, right))
                    )

    near_pairs = 0
    near_findings = UnionFind(len(records))
    for left_hash_index, right_hash_index in candidate_hash_pairs:
        left_hash = unique_hashes[left_hash_index]
        right_hash = unique_hashes[right_hash_index]
        if (left_hash ^ right_hash).bit_count() > HAMMING_LIMIT:
            continue
        near_pairs += 1
        left_indices = perceptual_to_indices[left_hash]
        right_indices = perceptual_to_indices[right_hash]
        for left in left_indices:
            for right in right_indices:
                near_findings.union(left, right)

    near_members: dict[int, list[int]] = defaultdict(list)
    for index in valid_indices:
        near_members[near_findings.find(index)].append(index)

    exact_duplicate_groups = 0
    near_review_groups = 0
    conflicting_exact_groups = 0
    duplicate_cross_split_groups = 0
    for sha, indices in duplicate_groups.items():
        group_id = "dup_" + sha[:16]
        if len(indices) > 1:
            exact_duplicate_groups += 1
            labels_categories = {
                (records[index]["binary_label"], records[index]["detailed_category"])
                for index in indices
            }
            if len(labels_categories) > 1:
                conflicting_exact_groups += 1
            if len({records[index]["original_split"] for index in indices}) > 1:
                duplicate_cross_split_groups += 1
        for index in indices:
            records[index]["duplicate_group_id"] = group_id
            records[index]["duplicate_group_type"] = (
                "exact_duplicate" if len(indices) > 1 else "unique"
            )

    near_duplicate_cross_split_groups = 0
    for indices in near_members.values():
        if len(indices) < 2:
            continue
        near_review_groups += 1
        sorted_ids = sorted(records[index]["record_id"] for index in indices)
        candidate_id = "near_" + hashlib.sha256(
            "|".join(sorted_ids).encode("utf-8")
        ).hexdigest()[:16]
        if len({records[index]["original_split"] for index in indices}) > 1:
            near_duplicate_cross_split_groups += 1
        for index in indices:
            records[index]["near_duplicate_candidate_group_id"] = candidate_id

    # Canonicalize exact duplicates only. Perceptual matches remain candidates
    # for human review and are kept together in a single proposed partition.
    exact_redundant_records = 0
    for sha, indices in duplicate_groups.items():
        if len(indices) < 2:
            continue
        labels_categories = {
            (records[index]["binary_label"], records[index]["detailed_category"])
            for index in indices
        }
        if len(labels_categories) > 1:
            for index in indices:
                records[index]["audit_status"] = "exact_label_conflict"
                records[index]["audit_issue"] = "same_sha256_has_conflicting_labels_or_categories"
            continue
        canonical = min(indices, key=lambda index: records[index]["record_id"])
        for index in indices:
            if index != canonical:
                records[index]["audit_status"] = "exact_duplicate_noncanonical"
                records[index]["duplicate_of_record_id"] = records[canonical]["record_id"]
                exact_redundant_records += 1

    return {
        "exact_duplicate_groups": exact_duplicate_groups,
        "exact_duplicate_noncanonical_records": exact_redundant_records,
        "exact_label_conflict_groups": conflicting_exact_groups,
        "perceptual_candidate_groups": near_review_groups,
        "perceptual_candidate_hash_pairs": near_pairs,
        "perceptual_candidate_records": sum(
            bool(row["near_duplicate_candidate_group_id"]) for row in records
        ),
        "duplicate_groups_crossing_existing_split": duplicate_cross_split_groups,
        "perceptual_candidate_groups_crossing_existing_split": near_duplicate_cross_split_groups,
        "perceptual_hamming_threshold": HAMMING_LIMIT,
    }


def assign_grouped_splits(records: list[dict[str, Any]]) -> dict[str, int]:
    groups = UnionFind(len(records))
    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(records):
        if row["audit_status"] not in {
            "decoded", "exact_duplicate_noncanonical", "exact_label_conflict"
        }:
            continue
        for field in (
            "duplicate_group_id",
            "near_duplicate_candidate_group_id",
            "component_id",
            "pair_group_id",
        ):
            group_id = row.get(field, UNKNOWN)
            if not group_id or group_id == UNKNOWN:
                continue
            key = (field, group_id)
            # Keep the first record for each grouping key.
            if key not in seen:
                seen[key] = index
            else:
                groups.union(seen[key], index)

    members: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        if row["audit_status"] in {
            "decoded", "exact_duplicate_noncanonical", "exact_label_conflict"
        }:
            members[groups.find(index)].append(index)

    moved_to_validation = 0
    conflicts = 0
    for indices in members.values():
        existing = {records[index]["proposed_split"] for index in indices}
        proposed = (
            "development_validation"
            if "development_validation" in existing
            else "development_train"
        )
        if len(existing) > 1:
            conflicts += 1
            if proposed == "development_validation":
                moved_to_validation += sum(
                    records[index]["proposed_split"] != proposed
                    for index in indices
                )
        for index in indices:
            records[index]["proposed_split"] = proposed
    return {
        "split_groups_crossing_original_partition": conflicts,
        "records_moved_to_validation_to_keep_groups_together": moved_to_validation,
    }


def write_manifest(records: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def summarize(records: list[dict[str, Any]], duplicate_info: dict[str, Any],
              split_info: dict[str, Any]) -> dict[str, Any]:
    counts_by_source: Counter[tuple[str, str, str, str]] = Counter()
    counts_by_split_category: Counter[tuple[str, str]] = Counter()
    counts_by_class_split: Counter[tuple[str, str]] = Counter()
    formats_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    qtables_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    sizes_by_source: dict[str, list[int]] = defaultdict(list)
    dimensions_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    usable_statuses = {"decoded"}
    for row in records:
        if row["audit_status"] not in usable_statuses:
            continue
        source = f"{row['original_dataset']}::{row['source']}"
        category = row["detailed_category"]
        split = row["proposed_split"]
        counts_by_source[(source, category, split, row["audit_status"])] += 1
        counts_by_split_category[(split, category)] += 1
        counts_by_class_split[(split, str(row["binary_label"]))] += 1
        formats_by_source[source][row["image_format"]] += 1
        qtables_by_source[source][row["jpeg_qtable_sha256"]] += 1
        if row["file_size_bytes"] != "":
            sizes_by_source[source].append(int(row["file_size_bytes"]))
        dimensions_by_source[source][
            f"{row['image_width']}x{row['image_height']}"
        ] += 1

    components: dict[str, set[str]] = defaultdict(set)
    pairs: dict[str, set[int]] = defaultdict(set)
    duplicate_splits: dict[str, set[str]] = defaultdict(set)
    near_candidate_splits: dict[str, set[str]] = defaultdict(set)
    pair_splits: dict[str, set[str]] = defaultdict(set)
    for row in records:
        if row["proposed_split"].startswith("development_"):
            if row["component_id"] != UNKNOWN:
                components[row["component_id"]].add(row["proposed_split"])
            if row["pair_group_id"] != UNKNOWN:
                pairs[row["pair_group_id"]].add(int(row["binary_label"]))
                pair_splits[row["pair_group_id"]].add(row["proposed_split"])
            if row["duplicate_group_id"]:
                duplicate_splits[row["duplicate_group_id"]].add(row["proposed_split"])
            if row["near_duplicate_candidate_group_id"]:
                near_candidate_splits[row["near_duplicate_candidate_group_id"]].add(
                    row["proposed_split"]
                )

    ff_pairs = Counter()
    for row in records:
        if row["original_dataset"] == "FaceForensics++ C23" and row["pair_group_id"] != UNKNOWN:
            if row["audit_status"] in usable_statuses:
                ff_pairs[(row["pair_group_id"], row["binary_label"])] += 1
    pair_keys = {key for key, _label in ff_pairs}
    complete_pairs = sum(
        1 for key in pair_keys
        if ff_pairs[(key, 0)] and ff_pairs[(key, 1)]
    )

    compression_summary = {}
    for source, values in sizes_by_source.items():
        compression_summary[source] = {
            "median_file_size_bytes": int(statistics.median(values)),
            "formats": dict(sorted(formats_by_source[source].items())),
            "jpeg_quantization_signatures": dict(
                sorted(qtables_by_source[source].items())
            ),
            "common_dimensions": dict(
                dimensions_by_source[source].most_common(10)
            ),
        }

    return {
        "dataset_version": "dataset_v1_draft_v3",
        "status": "draft_not_frozen",
        "scope": {
            "inputs": [
                "multigenerator manifest rows whose split is train or valid",
                "FF-C23 sampled-frame manifest rows whose split is train or val",
            ],
            "excluded": [
                "all test-split image paths and pixels",
                "consumed DFF holdout",
                "12-image diagnostic",
                "independent benchmark images",
                "derived face crops",
                "alternate SD2.1 resolutions",
            ],
            "source_images_modified": False,
            "images_copied": False,
        },
        "counts": {
            "manifest_records": len(records),
            "decoded_records": sum(bool(row["sha256"]) for row in records),
            "missing_or_decode_error_records": sum(
                row["audit_status"] in {"missing", "decode_error"} for row in records
            ),
            "records_with_metadata_warnings": sum(
                bool(row["metadata_warning"]) for row in records
            ),
            "eligible_records_after_exact_dedup": sum(
                row["audit_status"] in usable_statuses for row in records
            ),
            "perceptual_review_records": sum(
                bool(row["near_duplicate_candidate_group_id"]) for row in records
            ),
            "exact_label_conflict_records": sum(
                row["audit_status"] == "exact_label_conflict" for row in records
            ),
            "exact_duplicate_noncanonical_records": sum(
                row["audit_status"] == "exact_duplicate_noncanonical" for row in records
            ),
        },
        "counts_by_source_category_split_and_status": [
            {
                "source": key[0],
                "detailed_category": key[1],
                "proposed_split": key[2],
                "audit_status": key[3],
                "count": value,
            }
            for key, value in sorted(counts_by_source.items())
        ],
        "counts_by_split_and_category": [
            {"proposed_split": split, "detailed_category": category, "count": value}
            for (split, category), value in sorted(counts_by_split_category.items())
        ],
        "binary_class_counts_by_split": [
            {"proposed_split": split, "binary_label": int(label), "count": value}
            for (split, label), value in sorted(counts_by_class_split.items())
        ],
        "source_image_characteristics": compression_summary,
        "leakage_checks": {
            **duplicate_info,
            **split_info,
            "component_ids_crossing_proposed_splits": sum(
                len(splits) > 1 for splits in components.values()
            ),
            "pair_groups_crossing_proposed_splits": sum(
                len(splits) > 1 for splits in pair_splits.values()
            ),
            "pair_groups_with_both_labels": complete_pairs,
            "duplicate_groups_crossing_proposed_splits": sum(
                len(splits) > 1 for splits in duplicate_splits.values()
            ),
            "perceptual_candidate_groups_crossing_proposed_splits": sum(
                len(splits) > 1 for splits in near_candidate_splits.values()
            ),
            "identity_ids_available": 0,
            "identity_disjointness_verified": False,
            "source_disjoint_balanced_evaluation_available": False,
        },
        "metadata_gaps": {
            "identity_id": "unknown for all included sources",
            "source_revision": "unknown where not recorded in existing manifests",
            "license": "unknown where not recorded in existing manifests",
            "ff_c23_native_video_dimensions": "unknown; recorded dimensions are exported frame dimensions",
            "generator_prompt_or_seed": "unknown",
        },
        "validation": {
            "binary_mapping": {"fake": 0, "real": 1},
            "detailed_categories": ["real", "ai_generated", "ai_manipulated"],
            "no_test_split_records_in_draft": all(
                row["original_split"] in ALLOWED_SPLITS for row in records
            ),
            "no_face_crop_paths_in_draft": all(
                "ff_c23_faces" not in row["image_path"].lower().replace("/", "\\")
                for row in records
            ),
            "all_usable_records_have_hash_and_dimensions": all(
                row["sha256"] and row["image_width"] and row["image_height"]
                for row in records if row["audit_status"] in usable_statuses
            ),
            "all_grouped_records_have_one_proposed_split": not any(
                len(splits) > 1 for splits in components.values()
            ) and not any(len(splits) > 1 for splits in pair_splits.values())
            and not any(len(splits) > 1 for splits in duplicate_splits.values())
            and not any(
                len(splits) > 1 for splits in near_candidate_splits.values()
            ),
        },
        "source_disjoint_evaluation": (
            "Not available from these inputs: real and fake sources are not crossed, "
            "and all candidate generator families have prior experiment exposure."
        ),
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing draft directory: {OUTPUT}"
        )
    if not MULTIGENERATOR_MANIFEST.is_file():
        raise FileNotFoundError(MULTIGENERATOR_MANIFEST)
    if not FF_FRAMES_MANIFEST.is_file():
        raise FileNotFoundError(FF_FRAMES_MANIFEST)

    records = read_multigenerator_records() + read_ff_records()
    if not records:
        raise RuntimeError("No approved train/validation records were found.")
    if len({row["record_id"] for row in records}) != len(records):
        raise ValueError("Duplicate record IDs found before image audit.")

    audit_images(records)
    duplicate_info = group_duplicates(records)
    split_info = assign_grouped_splits(records)

    summary = summarize(records, duplicate_info, split_info)
    required_checks = (
        summary["validation"]["no_test_split_records_in_draft"],
        summary["validation"]["no_face_crop_paths_in_draft"],
        summary["validation"]["all_usable_records_have_hash_and_dimensions"],
        summary["validation"]["all_grouped_records_have_one_proposed_split"],
    )
    if not all(required_checks):
        raise RuntimeError(
            "Draft manifest validation failed; no output directory was written."
        )

    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_manifest(records, OUTPUT / "manifest.csv")
    (OUTPUT / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    spec = {
        "dataset_version": "dataset_v1_draft_v3",
        "status": "draft_not_frozen",
        "binary_labels": {"fake": 0, "real": 1},
        "detailed_categories": {
            "real": "genuine camera-captured photographs or authentic video frames",
            "ai_generated": "fully synthetic images generated by AI",
            "ai_manipulated": "authentic photographs or video frames modified using AI",
        },
        "split_policy": (
            "Only existing train/validation records are read. Keep FF-C23 "
            "component, matched-pair, exact-duplicate, and perceptual-candidate "
            "groups within one draft partition. No final test partition is created."
        ),
        "processing_policy": (
            "Audit source files in place; do not alter or copy images. Future "
            "training preprocessing should apply the same RGB decode, aspect-ratio "
            "policy, resize, and randomized compression/resize augmentation across "
            "classes. This does not by itself remove source-label confounding."
        ),
        "unknown_metadata_policy": (
            "Missing identity, revision, license, prompt, or source-native "
            "resolution is recorded as 'unknown'; it is never inferred."
        ),
    }
    (OUTPUT / "dataset_spec.json").write_text(
        json.dumps(spec, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "output": str(OUTPUT),
        "records": summary["counts"],
        "leakage_checks": summary["leakage_checks"],
        "validation": summary["validation"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
