"""Tests for the LOGO runs. They use small synthetic images and no real data."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import models

from research.generalization.tools.logo_common import equalise
from research.generalization.training import (
    compare_logo, logo_data, metrics, prepare_cache, score_logo, train_logo,
)
from research.generalization.training.logo_data import GEN, REPO_ROOT, ProtocolError

CPU = torch.device("cpu")
CONFIG_DIR = REPO_ROOT / GEN / "configs"
SOURCES = {
    "stylegan": "stylegan", "sd15": "sd15", "sd21": "sd21", "sdxl": "sdxl",
    "ffhq": "camera", "wiki": "camera", "sd15_kaggle": "sd15",
    "sdxl_kaggle": "sdxl", "ff_original": "camera",
}


def make_project(root):
    """A small copy of the project layout with random images."""
    rng = np.random.default_rng(0)
    for folder in ("configs", "manifests", "results", "training"):
        (root / GEN / folder).mkdir(parents=True)
    for name in train_logo.TRAINING_FILES:
        shutil.copy(REPO_ROOT / GEN / "training" / name, root / GEN / "training" / name)
    rows = []
    for source, generator in SOURCES.items():
        real = generator == "camera"
        if source in {"sd15_kaggle", "sdxl_kaggle", "ff_original"}:
            sizes = {"diagnostic": 4}
        elif real:
            sizes = {"train": 6, "val": 6, "eval": 8}
        else:
            sizes = {"train": 4, "val": 4, "eval": 6}
        for partition, size in sizes.items():
            for index in range(size):
                pixels = rng.integers(0, 120, (40, 48, 3)) + (0 if real else 110)
                path = root / "data" / f"{source}_{partition}_{index}.png"
                path.parent.mkdir(exist_ok=True)
                Image.fromarray(pixels.astype(np.uint8)).save(path)
                digest = logo_data.sha256_file(path)
                paired = source in {"wiki", "sd15"}
                rows.append({
                    "image_id": f"{source}_{digest[:12]}",
                    "path": path.relative_to(root).as_posix(), "sha256": digest,
                    "label": "real" if real else "fake", "binary_label": int(real),
                    "source": source, "generator": generator, "partition": partition,
                    "group_id": f"person_{partition}_{index}" if paired else digest[:16],
                })
    manifest = root / GEN / "manifests" / "logo_manifest_v1.csv"
    logo_data.write_rows(manifest, rows)
    digest = logo_data.sha256_file(manifest)
    protocol = json.loads((CONFIG_DIR / "logo_protocol_v1.json").read_text())
    protocol["manifest_sha256"] = digest
    protocol["bootstrap"]["replicates"] = 200
    logo_data.write_json(root / GEN / "configs" / "logo_protocol_v1.json", protocol)
    return digest


def add_config(root, experiment, digest):
    name = "exp13.json" if experiment == "13" else "exp14_proposed.json"
    config = json.loads((CONFIG_DIR / name).read_text())
    config.update(
        status="approved", manifest_sha256=digest, epochs=2, batch_size=6, seeds=[101, 202],
    )
    logo_data.write_json(root / GEN / "configs" / f"exp{experiment}.json", config)


class FrozenFiles(unittest.TestCase):
    def test_real_protocol_loads_and_every_fold_is_clean(self):
        protocol, rows = logo_data.load_protocol(REPO_ROOT)
        self.assertEqual(len(rows), 11600)
        for fold, hidden in protocol["folds"].items():
            train, val = logo_data.fold_rows(protocol, rows, fold)
            self.assertEqual((len(train), len(val)), (6600, 600))
            self.assertNotIn(hidden, {r["generator"] for r in train + val})

    def test_no_diagnostic_or_evaluation_image_is_used_for_training(self):
        protocol, rows = logo_data.load_protocol(REPO_ROOT)
        held = {r["sha256"] for r in rows if r["partition"] in {"eval", "diagnostic"}}
        for fold in protocol["folds"]:
            train, val = logo_data.fold_rows(protocol, rows, fold)
            self.assertFalse(held & {r["sha256"] for r in train + val})

    def test_experiment_13_is_approved_and_14_matches_except_for_layers(self):
        config, _ = train_logo.load_config(REPO_ROOT, "13")
        other = json.loads((CONFIG_DIR / "exp14_proposed.json").read_text())
        ignore = {"experiment", "status", "approved", "learning_rates", "frozen"}
        self.assertEqual(
            {k: v for k, v in config.items() if k not in ignore},
            {k: v for k, v in other.items() if k not in ignore},
        )


class Guards(unittest.TestCase):
    def setUp(self):
        self.protocol, self.rows = logo_data.load_protocol(REPO_ROOT)
        self.train, self.val = logo_data.fold_rows(self.protocol, self.rows, "B")

    def test_hidden_generator_is_rejected(self):
        for source in ("sd15", "sd15_kaggle"):
            leaked = dict(next(r for r in self.rows if r["source"] == source), partition="train")
            swapped = next(r for r in self.train if r["label"] == "fake")
            train = [leaked if r is swapped else r for r in self.train]
            with self.assertRaisesRegex(ProtocolError, "Hidden generator"):
                logo_data.assert_fold_is_clean(self.protocol, train, self.val, "B")
            val = [leaked if r is self.val[0] else r for r in self.val]
            with self.assertRaisesRegex(ProtocolError, "Hidden generator"):
                logo_data.assert_fold_is_clean(self.protocol, self.train, val, "B")

    def test_shared_group_is_rejected(self):
        val = [dict(self.val[0], group_id=self.train[0]["group_id"])] + self.val[1:]
        with self.assertRaisesRegex(ProtocolError, "group_id"):
            logo_data.assert_fold_is_clean(self.protocol, self.train, val, "B")

    def test_unapproved_or_missing_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / GEN / "configs"
            folder.mkdir(parents=True)
            with self.assertRaises(ProtocolError):
                train_logo.load_config(name, "14")
            shutil.copy(CONFIG_DIR / "exp14_proposed.json", folder / "exp14.json")
            with self.assertRaises(ProtocolError):
                train_logo.load_config(name, "14")

    def test_uncommitted_code_is_rejected(self):
        with mock.patch.object(train_logo, "git", return_value=" M file.py"):
            with self.assertRaises(ProtocolError):
                train_logo.require_committed_code(REPO_ROOT)


class ModelSetup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = models.efficientnet_b0(weights=None).state_dict()

    def config(self, experiment):
        name = "exp13.json" if experiment == "13" else "exp14_proposed.json"
        return json.loads((CONFIG_DIR / name).read_text())

    def test_experiment_13_trains_only_the_last_blocks(self):
        model, groups = train_logo.build_model(self.config("13"), self.state)
        trained = {n.split(".block")[0][:10] for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trained, {"features.7", "features.8", "classifier"})
        self.assertEqual([g["lr"] for g in groups], [1e-4, 1e-4, 1e-3])

    def test_experiment_14_trains_everything_once(self):
        model, groups = train_logo.build_model(self.config("14"), self.state)
        listed = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(sorted(listed), sorted(id(p) for p in model.parameters()))

    def test_batchnorm_statistics_stay_frozen(self):
        model, _ = train_logo.build_model(self.config("14"), self.state)
        before = {k: v.clone() for k, v in model.state_dict().items() if "running" in k}
        train_logo.set_training_mode(model)
        model(torch.randn(2, 3, 224, 224))
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))

    def test_schedule_warms_up_then_decays(self):
        factors = [train_logo.rate_factor(s, 10, 120, 0.01) for s in range(121)]
        self.assertAlmostEqual(factors[0], 0.1)
        self.assertAlmostEqual(factors[9], 1.0)
        self.assertAlmostEqual(factors[120], 0.01)
        self.assertEqual(factors[10:], sorted(factors[10:], reverse=True))


class Measurement(unittest.TestCase):
    def test_threshold_never_exceeds_the_false_positive_limit(self):
        rng = np.random.default_rng(1)
        for values in (rng.normal(size=300), rng.integers(0, 4, 300).astype(float)):
            self.assertLessEqual((values >= metrics.threshold_at_fpr(values)).mean(), 0.05)
        values = rng.normal(size=300)
        self.assertEqual((values >= metrics.threshold_at_fpr(values)).sum(), 15)

    def test_weighted_auc_matches_repeated_images_and_ties(self):
        rng = np.random.default_rng(2)
        scores = rng.integers(0, 8, 60).astype(float)
        fake = np.arange(60) < 25
        weights = rng.integers(0, 4, (5, 60)).astype(float)
        result = metrics.weighted_auc(scores, fake, weights)
        for row, value in zip(weights.astype(int), result):
            expected = roc_auc_score(np.repeat(fake, row), np.repeat(scores, row))
            self.assertAlmostEqual(value, expected, places=12)

    def test_fake_is_the_positive_class(self):
        result = metrics.full_metrics([2.0, 1.0, -1.0], [-2.0, -3.0, 3.0], 0.0)
        self.assertEqual(result["confusion_true_fake_real_by_pred_fake_real"], [[2, 1], [1, 2]])
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["specificity"], 2 / 3)

    def test_equalised_images_match_the_step_0_diagnostics(self):
        pixels = np.random.default_rng(3).integers(0, 255, (300, 410, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        for bottleneck in (None, 160):
            expected, size = equalise(image, bottleneck=bottleneck)
            data = logo_data.equalised_jpeg(image, bottleneck)
            self.assertEqual(len(data), size)
            with Image.open(__import__("io").BytesIO(data)) as actual:
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_paired_people_are_resampled_together(self):
        rows = [{"group_id": f"p{i}", "source": s} for i in range(20) for s in ("wiki", "sd15")]
        rows += [{"group_id": f"f{i}", "source": "ffhq"} for i in range(30)]
        weights = compare_logo.cluster_weights(rows, 50, np.random.default_rng(4))
        np.testing.assert_array_equal(weights[:, 0:40:2], weights[:, 1:40:2])
        self.assertTrue((weights[:, 40:].sum(axis=1) == 30).all())

    def test_limits(self):
        def summary(hidden, known, frames):
            fold = {"hidden_generator": "x", "hidden_auc_mean": hidden,
                    "ff_original_specificity_mean": frames}
            view = {"macro_hidden_auc": hidden, "macro_known_auc": known, "folds": {"A": fold}}
            return {"views": {"eq224": view, "eq_strict": view}}
        limits = json.loads((CONFIG_DIR / "logo_protocol_v1.json").read_text())["success_limits"]
        base = summary(0.70, 0.95, 0.90)
        def verdict(other, interval):
            return compare_logo.apply_limits(limits, base, other, interval)["experiment_14_succeeds"]
        self.assertTrue(verdict(summary(0.80, 0.95, 0.90), (0.05, 0.15)))
        self.assertFalse(verdict(summary(0.80, 0.95, 0.90), (-0.01, 0.2)))
        self.assertFalse(verdict(summary(0.73, 0.95, 0.90), (0.01, 0.05)))
        self.assertFalse(verdict(summary(0.80, 0.90, 0.90), (0.05, 0.15)))
        self.assertFalse(verdict(summary(0.80, 0.95, 0.80), (0.05, 0.15)))


class EndToEnd(unittest.TestCase):
    def test_full_sequence_on_synthetic_images(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            digest = make_project(root)
            for experiment in ("13", "14"):
                add_config(root, experiment, digest)
            with self.assertRaises(FileNotFoundError):
                logo_data.load_cache_index(root, "eq224")
            prepare_cache.prepare(root, workers=2)
            with self.assertRaises(FileExistsError):
                prepare_cache.prepare(root, workers=2)

            torch.manual_seed(0)
            state = models.efficientnet_b0(weights=None).state_dict()
            imagenet = (state, {"file": "test", "sha256": "test"})
            protocol, rows = logo_data.load_protocol(root)
            for experiment in ("13", "14"):
                config, sha = train_logo.load_config(root, experiment)
                with self.assertRaises(ProtocolError):
                    train_logo.require_preflight(root, experiment, sha, "test")
                report = train_logo.preflight(
                    root, experiment, config, sha, protocol, rows, imagenet, CPU)
                self.assertTrue(report["passed"])
                self.assertEqual(report["largest_repeat_score_difference"], 0.0)
                train_logo.require_preflight(root, experiment, sha, "test")
                with self.assertRaises(ProtocolError):
                    score_logo.score_experiment(root, experiment, CPU, log=lambda *_: None)
                for seed in config["seeds"]:
                    for fold in config["folds"]:
                        train_logo.run_and_save(
                            root, experiment, config, sha, protocol, rows, fold, seed,
                            imagenet, CPU, "commit", {})
                with self.assertRaises(FileExistsError):
                    train_logo.run_and_save(
                        root, experiment, config, sha, protocol, rows, "A", 101,
                        imagenet, CPU, "commit", {})
                summary = score_logo.score_experiment(root, experiment, CPU, log=lambda *_: None)
                self.assertEqual(summary["runs"], 8)

            _, checkpoint = train_logo.paths_for(root, "13", "A", 101)
            saved = torch.load(checkpoint, weights_only=True)["model_state_dict"]
            for key, value in saved.items():
                if key.split(".")[1] in "0123456" and key.startswith("features"):
                    self.assertTrue(torch.equal(value, state[key]), key)
            self.assertFalse(torch.equal(saved["features.8.0.weight"], state["features.8.0.weight"]))

            result = compare_logo.compare(root)
            low, high = result["interval_95"]
            self.assertLessEqual(low, high)
            self.assertEqual(len(result["checks"]), 5)

            row = next(r for r in rows if r["partition"] == "train")
            logo_data.cache_file(root, "eq224", row).write_bytes(b"changed")
            with self.assertRaises(ProtocolError):
                logo_data.verify_cache(root, "eq224", [row])

    def test_production_service_can_load_a_fold_checkpoint(self):
        from backend.services.inference import DeepfakeDetector

        with tempfile.TemporaryDirectory() as name:
            config = json.loads((CONFIG_DIR / "exp13.json").read_text())
            model, _ = train_logo.build_model(config, models.efficientnet_b0(weights=None).state_dict())
            path = Path(name) / "model.pth"
            torch.save({"model_state_dict": model.state_dict(),
                        "class_to_idx": logo_data.CLASS_TO_IDX}, path)
            result = DeepfakeDetector(path).predict(Image.new("RGB", (64, 64)))
            self.assertIn(result["prediction"], {"fake", "real"})


if __name__ == "__main__":
    unittest.main()
