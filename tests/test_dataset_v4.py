import hashlib
import unittest

from research.prepare_dataset_v4 import (
    assign_split_groups,
    build_v4_records,
    group_duplicate_candidates,
)


def record(
    record_id,
    *,
    sha256=None,
    perceptual_hash="0000000000000000",
    label="0",
    category="ai_generated",
    source="source_a",
    split="development_train",
    component_id="unknown",
    pair_group_id="unknown",
):
    return {
        "record_id": record_id,
        "image_path": f"images/{record_id}.jpg",
        "binary_label": label,
        "detailed_category": category,
        "source": source,
        "original_split": "train",
        "proposed_split": split,
        "component_id": component_id,
        "pair_group_id": pair_group_id,
        "sha256": sha256 or hashlib.sha256(record_id.encode("utf-8")).hexdigest(),
        "perceptual_hash": perceptual_hash,
        "audit_status": "decoded",
    }


def group_for(records, record_id):
    return next(
        group for group in group_duplicate_candidates(records)
        if record_id in {records[index]["record_id"] for index in group.indices}
    )


class DatasetV4GroupingTests(unittest.TestCase):
    def test_exact_sha256_duplicates_are_grouped(self):
        shared_sha = "a" * 64
        records = [
            record("a", sha256=shared_sha, perceptual_hash="0000000000000000"),
            record("b", sha256=shared_sha, perceptual_hash="ffffffffffffffff"),
        ]

        group = group_for(records, "a")

        self.assertEqual(len(group.indices), 2)
        self.assertTrue(group.has_exact_sha256_duplicate)

    def test_equal_perceptual_hash_with_different_sha_is_grouped(self):
        records = [
            record("a", perceptual_hash="0000000000000012"),
            record("b", perceptual_hash="0000000000000012"),
        ]

        group = group_for(records, "a")

        self.assertEqual(len(group.indices), 2)
        self.assertTrue(group.has_perceptual_candidate)
        self.assertFalse(group.has_exact_sha256_duplicate)

    def test_hamming_neighbors_form_transitive_component(self):
        records = [
            record("a", perceptual_hash="0000000000000000"),
            record("b", perceptual_hash="000000000000000f"),
            record("c", perceptual_hash="00000000000000ff"),
        ]

        groups = group_duplicate_candidates(records)
        candidate_groups = [group for group in groups if group.has_perceptual_candidate]

        self.assertEqual(len(candidate_groups), 1)
        self.assertEqual(len(candidate_groups[0].indices), 3)
        self.assertEqual(candidate_groups[0].hamming_distances, (4,))

    def test_nonmatching_hashes_remain_separate(self):
        records = [
            record("a", perceptual_hash="0000000000000000"),
            record("b", perceptual_hash="ffffffffffffffff"),
        ]

        groups = group_duplicate_candidates(records)

        self.assertEqual(len(groups), 2)
        self.assertTrue(all(not group.has_perceptual_candidate for group in groups))

    def test_real_manipulated_pair_is_retained_and_split_together(self):
        records = [
            record(
                "real",
                perceptual_hash="0000000000000000",
                label="1",
                category="real",
                source="ff_c23_original",
                split="development_validation",
                component_id="005_010",
                pair_group_id="pair_1",
            ),
            record(
                "fake",
                perceptual_hash="0000000000000001",
                label="0",
                category="ai_manipulated",
                source="ff_c23_faceswap",
                component_id="005_010",
                pair_group_id="pair_1",
            ),
        ]

        duplicate_groups = group_duplicate_candidates(records)
        split_groups = assign_split_groups(records, duplicate_groups)
        v4_records, review_queue = build_v4_records(
            records, duplicate_groups, split_groups
        )

        self.assertEqual(
            {row["v4_proposed_split"] for row in v4_records},
            {"development_validation"},
        )
        self.assertTrue(
            all(not row["v4_exclusion_reason"] for row in v4_records)
        )
        self.assertTrue(all(not row["v4_manual_review"] for row in v4_records))
        self.assertEqual(len(review_queue), 1)
        self.assertEqual(
            review_queue[0]["classification"],
            "expected_component_or_pair_relation",
        )
        self.assertIn("do_not_deduplicate", review_queue[0]["action"])

    def test_ambiguous_near_duplicate_is_queued_not_excluded(self):
        records = [
            record("a", perceptual_hash="0000000000000000"),
            record("b", perceptual_hash="0000000000000001", source="source_b"),
        ]
        duplicate_groups = group_duplicate_candidates(records)
        split_groups = assign_split_groups(records, duplicate_groups)
        v4_records, review_queue = build_v4_records(
            records, duplicate_groups, split_groups
        )

        self.assertEqual(len(review_queue), 1)
        self.assertEqual(
            review_queue[0]["classification"],
            "ambiguous_perceptual_candidate",
        )
        self.assertTrue(all(not row["v4_exclusion_reason"] for row in v4_records))
        self.assertTrue(all(row["v4_manual_review"] == "review" for row in v4_records))

    def test_exact_hash_label_conflict_is_flagged_for_manual_review(self):
        shared_sha = "b" * 64
        records = [
            record(
                "real",
                sha256=shared_sha,
                label="1",
                category="real",
                perceptual_hash="0000000000000000",
            ),
            record(
                "fake",
                sha256=shared_sha,
                label="0",
                category="ai_manipulated",
                perceptual_hash="ffffffffffffffff",
            ),
        ]
        duplicate_groups = group_duplicate_candidates(records)
        split_groups = assign_split_groups(records, duplicate_groups)
        v4_records, review_queue = build_v4_records(
            records, duplicate_groups, split_groups
        )

        self.assertTrue(all(row["v4_manual_review"] == "review" for row in v4_records))
        self.assertTrue(all(
            row["v4_exclusion_reason"] == "exact_sha256_label_conflict_manual_review"
            for row in v4_records
        ))
        self.assertEqual(
            review_queue[0]["classification"],
            "exact_sha256_label_conflict",
        )

    def test_group_ids_are_stable_when_input_order_changes(self):
        records = [
            record("a", perceptual_hash="0000000000000000"),
            record("b", perceptual_hash="0000000000000001"),
        ]

        first = {
            records[index]["record_id"]: group.group_id
            for group in group_duplicate_candidates(records)
            for index in group.indices
        }
        reversed_records = list(reversed(records))
        second = {
            reversed_records[index]["record_id"]: group.group_id
            for group in group_duplicate_candidates(reversed_records)
            for index in group.indices
        }

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
