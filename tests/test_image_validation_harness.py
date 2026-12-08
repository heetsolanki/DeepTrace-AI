import unittest

from research.testing.validate_image_backend import (
    grouped_metrics,
    metric_summary,
    normalized_manifest_path,
    select_stratified_sample,
    validation_pool,
)


class ImageValidationHarnessTests(unittest.TestCase):
    @staticmethod
    def make_record(record_id, source, label, sha256, **overrides):
        record = {
            "record_id": record_id,
            "source": source,
            "binary_label": str(label),
            "sha256": sha256,
            "video_id": "",
        }
        record.update(overrides)
        return record

    def test_stratified_sample_is_deterministic_balanced_and_video_grouped(self):
        records = [
            self.make_record("fake-a1", "ff_c23_deepfakes", 0, "sha-a", video_id="v1"),
            self.make_record("fake-a2", "ff_c23_deepfakes", 0, "sha-b", video_id="v1"),
            self.make_record("fake-b", "ff_c23_deepfakes", 0, "sha-c", video_id="v2"),
            self.make_record("real-a", "wiki", 1, "sha-d"),
            self.make_record("real-b", "wiki", 1, "sha-e"),
            self.make_record("real-c", "wiki", 1, "sha-f"),
        ]
        quotas = {"ff_c23_deepfakes": 2, "wiki": 2}

        selected = select_stratified_sample(records, quotas, seed=7)
        shuffled = select_stratified_sample(list(reversed(records)), quotas, seed=7)

        self.assertEqual(
            [row["record_id"] for row in selected],
            [row["record_id"] for row in shuffled],
        )
        self.assertEqual(
            sum(int(row["binary_label"]) == 0 for row in selected),
            2,
        )
        self.assertEqual(
            sum(int(row["binary_label"]) == 1 for row in selected),
            2,
        )
        chosen_videos = [
            row["video_id"]
            for row in selected
            if row["source"] == "ff_c23_deepfakes"
        ]
        self.assertEqual(len(chosen_videos), len(set(chosen_videos)))

    def test_video_group_metrics_aggregate_correlated_frame_probabilities(self):
        rows = [
            {
                "source": "ff_c23_deepfakes",
                "video_id": "video-a",
                "binary_label": 0,
                "prediction": 0,
                "fake_probability": 0.8,
            },
            {
                "source": "ff_c23_deepfakes",
                "video_id": "video-a",
                "binary_label": 0,
                "prediction": 0,
                "fake_probability": 0.6,
            },
            {
                "source": "ff_c23_original",
                "video_id": "video-a",
                "binary_label": 1,
                "prediction": 1,
                "fake_probability": 0.2,
            },
        ]

        result = grouped_metrics(
            rows,
            ("source", "video_id"),
            "prediction",
            "fake_probability",
        )

        self.assertEqual(result["n_groups"], 2)
        self.assertEqual(result["max_frames_per_group"], 2)
        self.assertEqual(result["accuracy"], 1.0)

    def test_video_group_metrics_reject_conflicting_labels(self):
        rows = [
            {
                "source": "ff_c23_deepfakes",
                "video_id": "video-a",
                "binary_label": 0,
                "prediction": 0,
                "fake_probability": 0.8,
            },
            {
                "source": "ff_c23_deepfakes",
                "video_id": "video-a",
                "binary_label": 1,
                "prediction": 1,
                "fake_probability": 0.2,
            },
        ]

        with self.assertRaisesRegex(ValueError, "Labels conflict"):
            grouped_metrics(
                rows,
                ("source", "video_id"),
                "prediction",
                "fake_probability",
            )

    def test_single_class_source_metrics_mark_unsupported_metrics_undefined(self):
        result = metric_summary(
            [
                {
                    "binary_label": 0,
                    "prediction": 1,
                    "fake_probability": 0.1,
                }
            ],
            "prediction",
            "fake_probability",
        )

        self.assertIsNone(result["balanced_accuracy"])
        self.assertIsNone(result["precision_fake"])
        self.assertEqual(result["recall_fake"], 0.0)
        self.assertEqual(result["f1_fake"], 0.0)
        self.assertIsNone(result["real_image_recall"])
        self.assertIsNone(result["roc_auc_fake"])

    def test_reserved_partition_path_is_rejected_before_file_access(self):
        path = "data/test/images/record.jpg"
        row = {
            "record_id": "reserved-record",
            "proposed_split": "development_validation",
            "v4_exclusion_reason": "",
            "audit_status": "decoded",
            "audit_issue": "",
            "metadata_warning": "",
            "binary_label": "1",
            "image_path": path,
            "image_format": "JPEG",
            "file_size_bytes": "10",
            "image_width": "10",
            "image_height": "10",
        }
        e9_paths = {
            "train": set(),
            "validation": {normalized_manifest_path(path)},
            "ff_validation_eligible": set(),
        }

        with self.assertRaisesRegex(ValueError, "Reserved-split path"):
            validation_pool([row], e9_paths)


if __name__ == "__main__":
    unittest.main()
