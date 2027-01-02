"""Tests for Experiment 15. They use small synthetic images and no real data."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.nn import functional as nnF
from torchvision import models

from research.generalization.pairs import check_pairs, make_pairs
from research.generalization.tests.test_logo import add_config, make_project
from research.generalization.training import (
    logo_data, pair_data, prepare_cache, score_modern, score_pairs, train_logo, train_pairs,
)
from research.generalization.training.logo_data import GEN, REPO_ROOT, ProtocolError

CPU = torch.device("cpu")
quiet = lambda *_, **__: None


def real_config():
    return json.loads((REPO_ROOT / GEN / "configs" / "exp15.json").read_text())


def photo(size=(300, 340), seed=0):
    pixels = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(2))


class FrozenInputs(unittest.TestCase):
    def setUp(self):
        self.config, _ = pair_data.load_exp15(REPO_ROOT)
        self.protocol, self.first = logo_data.load_protocol(REPO_ROOT)
        self.rows = pair_data.load_eval_rows(REPO_ROOT, self.config)

    def test_pairs_come_from_real_training_and_validation_photos_only(self):
        for partition, size in (("train", 3300), ("val", 300)):
            rows = pair_data.pair_sources(self.first, partition)
            self.assertEqual(len(rows), size)
            self.assertEqual({r["source"] for r in rows}, {"ffhq", "wiki"})
        with self.assertRaises(ProtocolError):
            pair_data.pair_sources(self.first, "eval")

    def test_evaluation_shares_nothing_with_the_pairs(self):
        used = [r for p in ("train", "val") for r in pair_data.pair_sources(self.first, p)]
        for key in ("sha256", "group_id", "path"):
            self.assertFalse({r[key] for r in used} & {r[key] for r in self.rows})

    def test_only_sdxl_and_diagnostics_return_from_version_1(self):
        old = {r["sha256"] for r in self.first}
        again = {r["source"] for r in self.rows if r["sha256"] in old}
        self.assertEqual(again, {"sdxl", "sd15_kaggle", "sdxl_kaggle", "ff_original"})

    def test_control_never_trained_on_the_generator_it_is_scored_on(self):
        folds = {g: f for f, g in self.protocol["folds"].items()}
        for generator in score_pairs.GENERATORS:
            train, val = logo_data.fold_rows(self.protocol, self.first, folds[generator])
            used = {r["sha256"] for r in train + val}
            evaluated = {r["sha256"] for r in self.rows
                         if r["source"] == generator or r["source"] in score_pairs.REALS}
            self.assertFalse(used & evaluated, generator)

    def test_approved_settings_match_the_proposal(self):
        proposal = json.loads((REPO_ROOT / GEN / "configs" / "exp15_proposed.json").read_text())
        changed = {k for k in proposal if proposal[k] != self.config.get(k)}
        self.assertEqual(changed, {"status", "pairs", "checkpoint_selection"})


class PairImages(unittest.TestCase):
    def test_recipe_is_fixed_and_within_limits(self):
        for source, edge, low, high in (("ffhq", 256, 224, 248), ("wiki", 640, 224, 512), ("wiki", 225, 224, 224)):
            for index in range(200):
                row = {"sha256": str(index), "width": edge, "height": edge + 40, "source": source}
                size, quality = pair_data.pair_recipe(row, 1)
                self.assertEqual((size, quality), pair_data.pair_recipe(row, 1))
                self.assertTrue(low <= size <= high and size % 8 == 0 and 75 <= quality <= 95)

    def test_small_photos_are_still_resampled(self):
        image = photo((224, 260))
        base = pair_data.base_image(image, 224)
        self.assertEqual(base.size, (224, 224))
        self.assertFalse(np.array_equal(np.asarray(base), np.asarray(pair_data.centre_square(image))))

    def test_both_images_in_a_pair_get_the_same_random_changes(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            data = pair_data.encode(photo((300, 300)), 90)
            for kind in ("real", "fake"):
                path = pair_data.pair_path(root, kind, "x")
                path.parent.mkdir(parents=True)
                path.write_bytes(data)
            augmentation = {"horizontal_flip": 0.5,
                            "color_jitter": {"brightness": 0.3, "contrast": 0.3, "saturation": 0.3}}
            for variant in pair_data.VARIANTS:
                dataset = pair_data.TrainingPairs(root, [{"sha256": "x"}], variant, augmentation)
                torch.manual_seed(0)
                seen = [dataset[0] for _ in range(6)]
                self.assertTrue(all(torch.equal(real, fake) for real, fake in seen))
                self.assertFalse(all(torch.equal(seen[0][0], real) for real, _ in seen[1:]))

    def test_views_have_the_expected_shape_for_any_photo(self):
        for size in ((224, 224), (90, 120), (900, 500)):
            for stress in score_pairs.STRESSES:
                image = pair_data.stress(photo(size), stress)
                self.assertEqual(tuple(pair_data.whole_view(image).shape), (1, 3, 224, 224))
                self.assertEqual(tuple(pair_data.crop_view(image).shape), (5, 3, 224, 224))

    def test_sideways_phone_photos_are_turned_upright(self):
        with tempfile.TemporaryDirectory() as name:
            image, exif = photo((300, 300)), Image.Exif()
            exif[274] = 6
            image.save(Path(name) / "a.png", exif=exif)
            image.transpose(Image.Transpose.ROTATE_270).save(Path(name) / "b.png")
            dataset = pair_data.ScoredImages(
                [Path(name) / "a.png", Path(name) / "b.png"], pair_data.whole_view)
            self.assertTrue(torch.equal(dataset[0], dataset[1]))

    def test_crops_keep_full_resolution(self):
        image = photo((600, 600))
        square = pair_data.open_jpeg(pair_data.encode(image, 90))
        expected = pair_data.to_tensor(square.crop((0, 0, 224, 224)))
        self.assertTrue(torch.equal(pair_data.crop_view(image)[0], expected))


class Decisions(unittest.TestCase):
    def verdict(self, **changes):
        values = dict(
            control={"sd15": 0.60, "sdxl": 0.72}, candidate={"sd15": 0.80, "sdxl": 0.82},
            floors={"sd15": 0.60, "sdxl": 0.73}, interval=[0.1, 0.2], specificity=0.9, jpeg_drop=0.05)
        values.update(changes)
        return score_pairs.apply_limits(real_config()["success_limits"], **values)["experiment_15_succeeds"]

    def test_limits(self):
        self.assertTrue(self.verdict())
        self.assertFalse(self.verdict(candidate={"sd15": 0.65, "sdxl": 0.75}))
        self.assertFalse(self.verdict(interval=[-0.01, 0.3]))
        self.assertFalse(self.verdict(candidate={"sd15": 0.95, "sdxl": 0.725}))
        self.assertFalse(self.verdict(specificity=0.84))
        self.assertFalse(self.verdict(jpeg_drop=0.11))

    def test_validation_loss_matches_cross_entropy(self):
        logits = torch.randn(40, 2, dtype=torch.float64)
        margin = (logits[:, 0] - logits[:, 1]).numpy()
        labels = torch.tensor([0] * 20 + [1] * 20)
        self.assertAlmostEqual(train_pairs.validation_loss(margin[:20], margin[20:]),
                               float(nnF.cross_entropy(logits, labels)), places=10)

    def test_interval_is_centred_on_a_known_gain(self):
        rng = np.random.default_rng(0)
        rows = [{"group_id": f"{s}{i}", "source": s} for s in ("ffhq", "wiki", "sd15", "sdxl") for i in range(150)]
        fake = np.array([r["source"] in score_pairs.TARGETS for r in rows])
        noise = rng.normal(size=600)
        control = {g: {1: noise, 2: noise} for g in score_pairs.TARGETS}
        better = {1: noise + 2 * fake, 2: noise + 2 * fake}
        low, high = score_pairs.gain_interval(rows, control, better, [1, 2], 300, 1)
        self.assertTrue(0.2 < low < high < 0.6)
        same = score_pairs.gain_interval(rows, control, {1: noise, 2: noise}, [1, 2], 300, 1)
        self.assertEqual(same, [0.0, 0.0])

    def test_modern_summary_counts(self):
        groups = {"gemini": ["a", "b"], "real": ["c", "d", "e"]}
        table = score_modern.summarise(groups, {"m": (np.array([0.9, 0.1, 0.2, 0.6, np.nan]), 0.5)})
        self.assertEqual(table["m"]["gemini"]["caught"], [1, 2])
        self.assertEqual(table["m"]["real_photos_wrongly_flagged"], [1, 2])


class EndToEnd(unittest.TestCase):
    def prepare(self, root):
        digest = make_project(root)
        for name in train_pairs.CODE_FILES:
            shutil.copy(REPO_ROOT / GEN / "training" / name, root / GEN / "training" / name)
        add_config(root, "13", digest)
        path = root / GEN / "configs" / "exp13.json"
        control = json.loads(path.read_text())
        control.update(seeds=[101], epochs=1, folds=["A", "B", "D"])
        path.write_text(json.dumps(control))
        rows = logo_data.read_rows(root / GEN / "manifests" / "logo_manifest_v1.csv")
        for row in rows:
            row.update(width=48, height=40)
        rows = [dict(r, partition="eval2" if r["partition"] == "eval" else r["partition"])
                for r in rows if r["partition"] in {"eval", "diagnostic"} and r["source"] != "sd21"]
        manifest = root / GEN / "manifests" / "eval_manifest_v2.csv"
        logo_data.write_rows(manifest, rows)
        logo_data.write_json(root / GEN / "manifests" / "eval_manifest_v2.report.json", {
            "single_statistic_floor": {g: {"auc": 0.6} for g in score_pairs.GENERATORS}})
        config = real_config()
        config.update(seeds=[101], epochs=1, pairs_per_batch=4,
                      eval_manifest_sha256=logo_data.sha256_file(manifest),
                      bootstrap={"replicates": 50, "seed": 1})
        logo_data.write_json(root / GEN / "configs" / "exp15.json", config)
        # The version 1 test list has no sizes; the pair recipe needs them.
        protocol_path = root / GEN / "configs" / "logo_protocol_v1.json"
        first = root / GEN / "manifests" / "logo_manifest_v1.csv"
        sized = [dict(r, width=48, height=40) for r in logo_data.read_rows(first)]
        first.unlink()
        logo_data.write_rows(first, sized)
        protocol = json.loads(protocol_path.read_text())
        protocol["manifest_sha256"] = logo_data.sha256_file(first)
        protocol_path.write_text(json.dumps(protocol))

    def test_full_sequence(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.prepare(root)
            with self.assertRaises(FileNotFoundError):
                pair_data.load_pairs(root, "train")
            with self.assertRaises(ProtocolError):
                train_pairs.require_pair_check(root)
            make_pairs.make(root, lambda im: im.filter(ImageFilter.GaussianBlur(3)), {}, log=quiet)
            with self.assertRaises(FileExistsError):
                make_pairs.make(root, lambda im: im, {}, log=quiet)

            report = check_pairs.check(root)
            self.assertFalse(report["passed"])  # a blurred copy is an obvious shortcut
            self.assertIn("whole/bytes_per_pixel", report["outside_range"])
            with self.assertRaisesRegex(ProtocolError, "failed"):
                train_pairs.require_pair_check(root)
            path = root / GEN / "results" / "exp15" / "pair_check.json"
            path.write_text(json.dumps(dict(report, passed=True)))
            pairs_sha = train_pairs.require_pair_check(root)

            torch.manual_seed(0)
            imagenet = (models.efficientnet_b0(weights=None).state_dict(), {"file": "t", "sha256": "t"})
            config, sha = pair_data.load_exp15(root)
            with self.assertRaises(ProtocolError):
                train_pairs.require_preflight(root, sha, pairs_sha)
            result = train_pairs.preflight(root, config, sha, imagenet, CPU, pairs_sha, log=quiet)
            self.assertTrue(result["passed"])
            train_pairs.require_preflight(root, sha, pairs_sha)

            with self.assertRaises(ProtocolError):
                score_pairs.score_all(root, CPU, log=quiet)
            for variant in pair_data.VARIANTS:
                train_pairs.run_and_save(root, config, sha, variant, 101, imagenet, CPU, "c", {}, pairs_sha, log=quiet)
            with self.assertRaises(FileExistsError):
                train_pairs.run_and_save(root, config, sha, "15A", 101, imagenet, CPU, "c", {}, pairs_sha, log=quiet)

            prepare_cache.prepare(root, workers=2)
            control, control_sha = train_logo.load_config(root, "13")
            protocol, rows = logo_data.load_protocol(root)
            for fold in control["folds"]:
                train_logo.run_and_save(root, "13", control, control_sha, protocol, rows, fold, 101,
                                        imagenet, CPU, "c", {})
            summary = score_pairs.score_all(root, CPU, log=quiet)
            self.assertEqual(len(summary["verdict"]["checks"]), 4)
            self.assertEqual(set(summary["results"]), {"13", "15A", "15B"})
            with self.assertRaises(FileExistsError):
                score_pairs.score_all(root, CPU, log=quiet)

            row = pair_data.load_pairs(root, "train")[0]
            pair_data.pair_path(root, "fake", row["sha256"]).write_bytes(b"changed")
            with self.assertRaises(ProtocolError):
                pair_data.load_pairs(root, "train")


if __name__ == "__main__":
    unittest.main()
