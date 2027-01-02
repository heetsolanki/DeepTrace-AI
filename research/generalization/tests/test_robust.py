"""Tests for Experiment 16 and its runner. They use synthetic images only."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import models

from research.generalization import run_16
from research.generalization.pairs import make_pairs
from research.generalization.tests.test_pairs import EndToEnd as PairsEndToEnd, photo
from research.generalization.training import logo_data, pair_data, robust, train_pairs
from research.generalization.training.logo_data import GEN, REPO_ROOT, ProtocolError

CPU = torch.device("cpu")
quiet = lambda *_, **__: None


class FrozenInputs(unittest.TestCase):
    def setUp(self):
        self.config, _ = robust.load_config(REPO_ROOT)
        path = REPO_ROOT / GEN / "manifests" / "eval_manifest_v3.csv"
        self.assertEqual(logo_data.sha256_file(path), self.config["eval_manifest_sha256"])
        self.rows = logo_data.read_rows(path)

    def test_every_evaluation_image_is_new(self):
        folder = REPO_ROOT / GEN / "manifests"
        earlier = logo_data.read_rows(folder / "logo_manifest_v1.csv") + logo_data.read_rows(folder / "eval_manifest_v2.csv")
        for key in ("sha256", "path", "group_id"):
            self.assertFalse({r[key] for r in earlier} & {r[key] for r in self.rows}, key)
        self.assertEqual(len({r["sha256"] for r in self.rows}), 3800)

    def test_only_the_processing_differs_from_experiment_15(self):
        before, _ = pair_data.load_exp15(REPO_ROOT)
        for key in ("learning_rates", "epochs", "seeds", "schedule", "optimizer", "frozen",
                    "pairs_per_batch", "gradient_clip_norm", "loss", "dropout"):
            self.assertEqual(before[key], self.config[key], key)


class Processing(unittest.TestCase):
    def settings(self):
        return robust.load_config(REPO_ROOT)[0]["augmentation"]

    def test_both_images_get_the_same_processing(self):
        with tempfile.TemporaryDirectory() as name:
            root, data = Path(name), pair_data.encode(photo((320, 320)), 90)
            for kind in ("real", "fake"):
                path = pair_data.pair_path(root, kind, "x")
                path.parent.mkdir(parents=True)
                path.write_bytes(data)
            dataset = robust.ProcessedPairs(root, [{"sha256": "x"}], "16", self.settings())
            torch.manual_seed(0)
            seen = [dataset[0] for _ in range(20)]
            self.assertTrue(all(torch.equal(real, fake) for real, fake in seen))
            self.assertGreater(len({float(real.sum()) for real, _ in seen}), 15)

    def test_choices_stay_within_limits(self):
        settings = self.settings()["pair_processing"]
        torch.manual_seed(1)
        drawn = [robust.draw_processing(settings) for _ in range(400)]
        for key, low, high in (("scale", 0.5, 1.0), ("blur", 0.2, 1.5), ("quality", 30, 95)):
            values = [d[key] for d in drawn if d[key] is not None]
            self.assertTrue(values and low <= min(values) and max(values) <= high)
            self.assertLess(len(values), 400)
        self.assertEqual({d["format"] for d in drawn}, {"JPEG", "WEBP"})

    def test_result_always_fits_a_crop(self):
        for size in (224, 240, 512):
            choice = {"scale": 0.5, "blur": 1.0, "format": "WEBP", "quality": 30}
            result = robust.process(photo((size, size)), choice)
            self.assertGreaterEqual(result.width, 224)
            self.assertEqual(result.mode, "RGB")
        self.assertEqual(tuple(robust.processed_view(photo((250, 400))).shape), (5, 3, 224, 224))


class Limits(unittest.TestCase):
    def test_each_limit_can_fail(self):
        limits = robust.load_config(REPO_ROOT)[0]["success_limits"]

        def result(frames=0.9, photos=0.95, half=0.75, clean=0.92, jpeg=0.90):
            per = lambda value: {"sd15": value, "sdxl_kaggle": value}
            return {"auc": {"none": per(clean), "jpeg75": per(jpeg), "half": per(half)},
                    "clean_auc": clean, "frames_kept": frames, "photos_kept": photos}

        def verdict(**changes):
            return robust.apply_limits(limits, result(), result(**changes))["experiment_16_succeeds"]

        self.assertTrue(verdict())
        for change in ({"frames": 0.84}, {"photos": 0.89}, {"half": 0.69}, {"clean": 0.86, "jpeg": 0.86}, {"jpeg": 0.80}):
            self.assertFalse(verdict(**change), change)


class Runner(unittest.TestCase):
    def test_commit_touches_only_the_research_folder_on_its_own_branch(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            def git(*args):
                return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
            git("init", "-b", "main")
            git("config", "user.email", "t@example.com")
            git("config", "user.name", "t")
            (root / "app.py").write_text("1")
            git("add", ".")
            git("commit", "-m", "start")
            (root / "app.py").write_text("2")
            (root / run_16.FOLDER).mkdir(parents=True)
            (root / run_16.FOLDER / "a.txt").write_text("a")
            with mock.patch.multiple(run_16, ROOT=root, say=quiet):
                run_16.commit("one")
                run_16.commit("nothing new")
                self.assertEqual(git("branch", "--show-current"), run_16.BRANCH)
                self.assertEqual(git("show", "--name-only", "--format=", "HEAD"), f"{run_16.FOLDER}/a.txt")
                self.assertEqual(git("rev-list", "--count", "HEAD"), "2")
                self.assertIn("app.py", git("status", "--porcelain"))
                git("add", "app.py")
                with self.assertRaises(SystemExit):
                    run_16.commit("must stop")

    def test_a_failed_step_stops_everything(self):
        import sys
        with mock.patch.object(run_16, "say", quiet):
            run_16.run("fine", [sys.executable, "-c", "print('ok')"])
            with self.assertRaises(SystemExit):
                run_16.run("broken", [sys.executable, "-c", "raise SystemExit(3)"])


class EndToEnd(unittest.TestCase):
    def test_full_sequence(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            PairsEndToEnd().prepare(root)
            shutil.copy(REPO_ROOT / GEN / "training" / "robust.py", root / GEN / "training" / "robust.py")
            make_pairs.make(root, lambda im: im.filter(ImageFilter.GaussianBlur(3)), {}, log=quiet)
            torch.manual_seed(0)
            imagenet = (models.efficientnet_b0(weights=None).state_dict(), {"file": "t", "sha256": "t"})
            earlier, earlier_sha = pair_data.load_exp15(root)
            train_pairs.run_and_save(root, earlier, earlier_sha, "15B", 101, imagenet, CPU, "c", {}, "p", log=quiet)

            rng, rows = np.random.default_rng(0), []
            for source in ("ffhq", "wiki", "sd15", "sdxl_kaggle", "video_frame"):
                for index in range(5):
                    path = root / "data" / f"{source}_new{index}.png"
                    Image.fromarray(rng.integers(0, 255, (260, 300, 3), dtype=np.uint8)).save(path)
                    rows.append({"image_id": path.stem, "path": path.relative_to(root).as_posix(),
                                 "sha256": logo_data.sha256_file(path), "source": source})
            manifest = root / GEN / "manifests" / "eval_manifest_v3.csv"
            logo_data.write_rows(manifest, rows)
            config = json.loads((REPO_ROOT / GEN / "configs" / "exp16.json").read_text())
            config.update(seeds=[101], epochs=1, pairs_per_batch=4,
                          eval_manifest_sha256=logo_data.sha256_file(manifest))
            logo_data.write_json(root / GEN / "configs" / "exp16.json", config)

            config, sha = robust.load_config(root)
            self.assertIsNone(robust.latest_preflight(root, sha, "p"))
            self.assertTrue(robust.preflight(root, config, sha, imagenet, CPU, "p", log=quiet)["passed"])
            self.assertIsNotNone(robust.latest_preflight(root, sha, "p"))
            with self.assertRaises(ProtocolError):
                robust.score(root, CPU, log=quiet)
            robust.paths_for(root, 101)[0].mkdir(parents=True)  # as if interrupted earlier
            robust.train_seed(root, config, sha, 101, imagenet, CPU, "c", {}, "p", log=quiet)
            self.assertEqual(len(list(robust.results(root).glob("seed_101.incomplete_*"))), 1)
            summary = robust.score(root, CPU, log=quiet)
            self.assertEqual(len(summary["verdict"]["checks"]), 5)
            with mock.patch("builtins.print"):
                robust.show(summary)
            with self.assertRaises(FileExistsError):
                robust.score(root, CPU, log=quiet)


if __name__ == "__main__":
    unittest.main()
