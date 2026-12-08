from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from research.train_experiment10 import (
    averaged_pair_loss,
    build_ordinal_pairs,
    margin_ranking_loss,
    verified_cached_records,
)


def frame_record(
    *,
    source_video,
    category,
    label,
    component_id="005_010",
    ordinal=1,
    position=100,
    crop_path="cached.png",
):
    video_stem = Path(source_video).stem
    return {
        "source_video": source_video,
        "category": category,
        "label": label,
        "component_id": component_id,
        "frame_position": position,
        "full_path": Path(f"{video_stem}_frame{ordinal:02d}.jpg"),
        "crop_path": Path(crop_path) if crop_path else None,
    }


class Experiment10TrainingTests(unittest.TestCase):
    def test_ordinal_pairing_uses_same_sample_when_absolute_positions_differ(self):
        records = [
            frame_record(
                source_video="original/005.mp4",
                category="original",
                label=1,
                position=181,
            ),
            frame_record(
                source_video="FaceSwap/005_010.mp4",
                category="FaceSwap",
                label=0,
                position=223,
            ),
        ]

        pairs, summary = build_ordinal_pairs(records)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["frame_ordinal"], 1)
        self.assertEqual(pairs[0]["category"], "FaceSwap")
        self.assertEqual(summary["pair_counts"], {"FaceSwap": 1})

    def test_ordinal_pairing_does_not_cross_components_or_use_second_source(self):
        records = [
            frame_record(
                source_video="original/005.mp4",
                category="original",
                label=1,
                component_id="005_011",
            ),
            frame_record(
                source_video="original/010.mp4",
                category="original",
                label=1,
            ),
            frame_record(
                source_video="FaceSwap/005_010.mp4",
                category="FaceSwap",
                label=0,
            ),
        ]

        pairs, summary = build_ordinal_pairs(records)

        self.assertEqual(pairs, [])
        self.assertEqual(
            summary["missing_original_by_category"],
            {"FaceSwap": 1},
        )

    def test_ordinal_pairing_reports_pairs_without_both_crop_views(self):
        records = [
            frame_record(
                source_video="original/005.mp4",
                category="original",
                label=1,
            ),
            frame_record(
                source_video="FaceSwap/005_010.mp4",
                category="FaceSwap",
                label=0,
                crop_path=None,
            ),
        ]

        pairs, summary = build_ordinal_pairs(records)

        self.assertEqual(pairs, [])
        self.assertEqual(
            summary["missing_crop_by_category"],
            {"FaceSwap": 1},
        )

    def test_missing_cached_crop_keeps_full_image_record(self):
        record = {
            "full_path": Path("uncached.jpg"),
            "source": "old_test",
            "label": 0,
        }

        with patch(
            "research.train_experiment10.e9.cache_path_for",
            return_value=Path("missing.png"),
        ):
            train_records, valid_records = verified_cached_records(
                [record], []
            )

        self.assertIsNone(train_records[0]["crop_path"])
        self.assertEqual(valid_records, [])

    def test_pair_losses_are_averaged_without_doubling_the_coefficient(self):
        full_loss = torch.tensor(2.0)
        crop_loss = torch.tensor(4.0)

        self.assertEqual(averaged_pair_loss(full_loss, crop_loss).item(), 3.0)

    def test_margin_ranking_direction_rewards_fake_score_above_real_score(self):
        loss = nn.MarginRankingLoss(margin=0.5)
        fake_logits = torch.tensor([[2.0, 0.0]])
        real_logits = torch.tensor([[0.0, 2.0]])

        correct_order = margin_ranking_loss(fake_logits, real_logits, loss)
        reversed_order = margin_ranking_loss(real_logits, fake_logits, loss)

        self.assertEqual(correct_order.item(), 0.0)
        self.assertGreater(reversed_order.item(), correct_order.item())
