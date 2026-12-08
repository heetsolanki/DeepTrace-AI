import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from research.prepare_dataset_v4 import group_duplicate_candidates
from research.prepare_dataset_v4_freeze import (
    FreezePreparationError,
    REVIEW_DECISION_FIELDS,
    audit_split_integrity,
    filter_eligible_records,
    prepare_freeze,
    write_freeze_bundle,
)


def record(
    record_id,
    *,
    sha256=None,
    perceptual_hash="0000000000000000",
    label="0",
    category="ai_generated",
    source="source_a",
    original_split="train",
    split="development_train",
    audit_status="decoded",
    exclusion="",
    component_id="unknown",
    pair_group_id="unknown",
):
    return {
        "record_id": record_id,
        "image_path": f"images/{record_id}.jpg",
        "binary_label": label,
        "detailed_category": category,
        "source": source,
        "original_split": original_split,
        "proposed_split": split,
        "component_id": component_id,
        "pair_group_id": pair_group_id,
        "sha256": sha256 or hashlib.sha256(record_id.encode()).hexdigest(),
        "perceptual_hash": perceptual_hash,
        "audit_status": audit_status,
        "v4_duplicate_group_id": "",
        "v4_duplicate_group_type": "",
        "v4_proposed_split": split,
        "v4_exclusion_reason": exclusion,
        "v4_manual_review": "",
    }


def grouped_records(records):
    grouped = [dict(row) for row in records]
    for group in group_duplicate_candidates(grouped):
        if group.has_exact_sha256_duplicate and group.has_perceptual_candidate:
            group_type = "exact_and_perceptual_candidate"
        elif group.has_exact_sha256_duplicate:
            group_type = "exact_sha256"
        elif group.has_perceptual_candidate:
            group_type = "perceptual_candidate"
        else:
            group_type = "singleton"
        for index in group.indices:
            grouped[index]["v4_duplicate_group_id"] = group.group_id
            grouped[index]["v4_duplicate_group_type"] = group_type
            if group.has_perceptual_candidate:
                grouped[index]["v4_manual_review"] = "review"
    return grouped


def csv_bytes(rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def near_duplicate_fixture():
    rows = grouped_records([
        record("near-a", perceptual_hash="0000000000000000"),
        record(
            "near-b",
            perceptual_hash="0000000000000001",
            source="source_b",
        ),
    ])
    group_id = rows[0]["v4_duplicate_group_id"]
    record_ids = sorted(row["record_id"] for row in rows)
    queue = [{
        "group_id": group_id,
        "classification": "ambiguous_perceptual_candidate",
        "record_ids": "|".join(record_ids),
    }]
    decision = {
        "group_id": group_id,
        "sorted_record_ids": "|".join(record_ids),
        "disposition": "strong_near_duplicate",
        "action": "retain_keep_grouped_document",
        "rationale_code": "visual_near_duplicate",
        "review_source": "synthetic_prior_visual_review",
        "policy_version": "dataset_v4_review_policy_v1",
    }
    return rows, queue, [decision]


def prepare(rows, queue, decisions, **kwargs):
    return prepare_freeze(
        csv_bytes(rows),
        csv_bytes(queue),
        csv_bytes(decisions, REVIEW_DECISION_FIELDS),
        **kwargs,
    )


class DatasetV4FreezeFilteringTests(unittest.TestCase):
    def test_exact_duplicate_exclusion_and_canonical_retention(self):
        shared_sha = "a" * 64
        rows = grouped_records([
            record("canonical", sha256=shared_sha),
            record(
                "noncanonical",
                sha256=shared_sha,
                audit_status="exact_duplicate_noncanonical",
                exclusion="exact_sha256_duplicate_of:canonical",
            ),
        ])

        eligible, exclusions = filter_eligible_records(rows)

        self.assertEqual([row["record_id"] for row in eligible], ["canonical"])
        self.assertEqual(
            exclusions,
            {"exact_sha256_duplicate_of:canonical": 1},
        )

    def test_unexpected_exclusion_reason_is_rejected(self):
        rows = grouped_records([
            record("excluded", exclusion="manual_exclusion"),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "Unexpected exclusion"):
            filter_eligible_records(rows)

    def test_exact_duplicate_exclusion_without_canonical_is_rejected(self):
        rows = grouped_records([
            record(
                "orphan",
                exclusion="exact_sha256_duplicate_of:missing-canonical",
            ),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "no exact-hash canonical"):
            filter_eligible_records(rows)

    def test_missing_required_column_is_rejected(self):
        rows = grouped_records([record("a")])
        del rows[0]["v4_exclusion_reason"]

        with self.assertRaisesRegex(FreezePreparationError, "missing required columns"):
            filter_eligible_records(rows)

    def test_undecoded_record_without_exclusion_is_rejected(self):
        rows = grouped_records([
            record("undecoded", audit_status="decode_error"),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "Non-decoded"):
            filter_eligible_records(rows)

    def test_conflicting_exact_hash_labels_are_rejected(self):
        shared_sha = "b" * 64
        rows = grouped_records([
            record("real", sha256=shared_sha, label="1", category="real"),
            record(
                "fake",
                sha256=shared_sha,
                label="0",
                category="ai_manipulated",
            ),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "Conflicting labels"):
            filter_eligible_records(rows)

    def test_exact_duplicate_group_crossing_splits_is_rejected(self):
        shared_sha = "c" * 64
        rows = grouped_records([
            record("train", sha256=shared_sha, split="development_train"),
            record(
                "validation",
                sha256=shared_sha,
                split="development_validation",
            ),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "crosses v4 splits"):
            audit_split_integrity(rows)

    def test_perceptual_candidate_crossing_splits_is_rejected(self):
        rows = grouped_records([
            record(
                "near-train",
                perceptual_hash="0000000000000000",
                split="development_train",
            ),
            record(
                "near-validation",
                perceptual_hash="0000000000000001",
                source="source_b",
                split="development_validation",
            ),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "crosses v4 splits"):
            audit_split_integrity(rows)

    def test_ff_c23_component_and_pair_crossings_are_rejected(self):
        for field in ("component_id", "pair_group_id"):
            with self.subTest(field=field):
                kwargs_train = {field: "relation_1"}
                kwargs_validation = {field: "relation_1"}
                rows = grouped_records([
                    record(
                        f"{field}-train",
                        source="ff_c23_original",
                        perceptual_hash="0000000000000000",
                        split="development_train",
                        **kwargs_train,
                    ),
                    record(
                        f"{field}-validation",
                        source="ff_c23_faceswap",
                        perceptual_hash="ffffffffffffffff",
                        split="development_validation",
                        **kwargs_validation,
                    ),
                ])

                with self.assertRaisesRegex(
                    FreezePreparationError,
                    f"FF-C23 {field}",
                ):
                    audit_split_integrity(rows)

    def test_non_development_scope_is_rejected(self):
        rows = grouped_records([
            record("reserved", original_split="test"),
        ])

        with self.assertRaisesRegex(FreezePreparationError, "not development-only"):
            filter_eligible_records(rows)


class DatasetV4FreezeReviewTests(unittest.TestCase):
    def test_missing_review_decisions_block_preparation(self):
        rows, queue, _ = near_duplicate_fixture()

        with self.assertRaisesRegex(FreezePreparationError, "decisions are missing"):
            prepare_freeze(
                csv_bytes(rows),
                csv_bytes(queue),
                b"",
            )

    def test_header_only_review_decisions_block_preparation(self):
        rows, queue, _ = near_duplicate_fixture()
        empty_mapping = csv_bytes([], REVIEW_DECISION_FIELDS)

        with self.assertRaisesRegex(FreezePreparationError, "decisions are missing"):
            prepare_freeze(
                csv_bytes(rows),
                csv_bytes(queue),
                empty_mapping,
            )

    def test_incorrect_group_id_is_rejected(self):
        rows, queue, decisions = near_duplicate_fixture()
        decisions[0]["group_id"] = "v4dup_unknown"

        with self.assertRaisesRegex(FreezePreparationError, "mapping does not match"):
            prepare(rows, queue, decisions)

    def test_incorrect_record_mapping_is_rejected(self):
        rows, queue, decisions = near_duplicate_fixture()
        decisions[0]["sorted_record_ids"] = "near-a|not-near-b"

        with self.assertRaisesRegex(FreezePreparationError, "Incorrect record-ID mapping"):
            prepare(rows, queue, decisions)

    def test_unresolved_decision_blocks_preparation(self):
        rows, queue, decisions = near_duplicate_fixture()
        decisions[0].update({
            "disposition": "unresolved",
            "action": "block_freeze",
            "rationale_code": "pending_review",
        })

        with self.assertRaisesRegex(FreezePreparationError, "remains unresolved"):
            prepare(rows, queue, decisions)


class DatasetV4FreezeOutputTests(unittest.TestCase):
    def test_deterministic_output_for_equivalent_inputs(self):
        rows, queue, decisions = near_duplicate_fixture()

        first = prepare(rows, queue, decisions)
        second = prepare(rows, queue, decisions)
        reordered = prepare(list(reversed(rows)), queue, decisions)

        self.assertEqual(first.manifest_bytes, second.manifest_bytes)
        self.assertEqual(first.review_decisions_bytes, second.review_decisions_bytes)
        self.assertEqual(first.metadata_bytes, second.metadata_bytes)
        self.assertEqual(first.manifest_bytes, reordered.manifest_bytes)
        self.assertNotEqual(
            first.metadata["source_v4_manifest_sha256"],
            reordered.metadata["source_v4_manifest_sha256"],
        )
        self.assertEqual(
            first.metadata["frozen_manifest_sha256"],
            reordered.metadata["frozen_manifest_sha256"],
        )
        metadata = json.loads(first.metadata_bytes)
        self.assertEqual(metadata["record_counts"]["retained_records"], 2)
        self.assertNotIn("created_at", metadata)

    def test_existing_output_directory_is_not_modified(self):
        rows, queue, decisions = near_duplicate_fixture()
        preparation = prepare(rows, queue, decisions)
        with tempfile.TemporaryDirectory() as temporary_root:
            output_dir = Path(temporary_root) / "existing"
            output_dir.mkdir()
            sentinel = output_dir / "keep.txt"
            sentinel.write_text("unchanged", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                write_freeze_bundle(preparation, output_dir)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")

    def test_bundle_is_created_as_a_complete_directory(self):
        rows, queue, decisions = near_duplicate_fixture()
        preparation = prepare(rows, queue, decisions)
        with tempfile.TemporaryDirectory() as temporary_root:
            output_dir = Path(temporary_root) / "frozen"

            write_freeze_bundle(preparation, output_dir)

            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {
                    "manifest.csv",
                    "review_decisions.csv",
                    "freeze_metadata.json",
                },
            )
            metadata = json.loads(
                (output_dir / "freeze_metadata.json").read_text(encoding="utf-8")
            )
            manifest_hash = hashlib.sha256(
                (output_dir / "manifest.csv").read_bytes()
            ).hexdigest()
            self.assertEqual(metadata["frozen_manifest_sha256"], manifest_hash)

    def test_expected_counts_are_explicit_assertions(self):
        rows = grouped_records([record("a")])
        eligible, exclusions = filter_eligible_records(
            rows,
            expected_counts={"development_train": 1},
        )

        self.assertEqual(len(eligible), 1)
        self.assertEqual(exclusions, {})
        with self.assertRaisesRegex(FreezePreparationError, "do not match expected"):
            filter_eligible_records(
                rows,
                expected_counts={"development_train": 2},
            )


if __name__ == "__main__":
    unittest.main()
