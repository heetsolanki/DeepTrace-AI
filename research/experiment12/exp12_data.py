"""Experiment 12A training dataset, video-aware balanced sampler, symmetric
augmentations, and training configuration builder.

Does NOT execute optimizer steps or training. All functions enforce partition
isolation so exp12_sealed_eval, Face2Face, NeuralTextures, validation splits,
and historical test benchmarks can never leak into training batches.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

from backend.services.inference import CLASS_TO_IDX, EXPERIMENT9_MODEL_PATH
from backend.services.preprocessor import preprocess_image
from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    compute_sha256,
)

ROOT = Path(__file__).resolve().parents[2]

SEED = 42
TRAIN_PARTITION = "exp12_train"
VAL_PARTITION = "exp12_val"
SEALED_EVAL_PARTITION = "exp12_sealed_eval"
UNFAMILIAR_METHODS = frozenset({"Face2Face", "NeuralTextures"})
ALLOWED_TRAIN_VAL_FF_METHODS = frozenset(
    {"original", "Deepfakes", "FaceShifter", "FaceSwap"}
)

# Symmetric training-only augmentation bounds for Experiment 12A (Section 8)
EXP12_AUGMENTATION_CONFIG = {
    "jpeg": {"probability": 0.35, "quality_inclusive": [35, 95]},
    "bilinear_down_then_up": {"probability": 0.35, "scale_uniform": [0.45, 0.95]},
    "gaussian_blur": {"probability": 0.15, "radius_uniform": [0.2, 0.8]},
    "horizontal_flip": {"probability": 0.50},
    "color_jitter": {
        "probability": 0.50,
        "brightness": 0.05,
        "contrast": 0.05,
        "saturation": 0.03,
    },
    "crop_geometry_preserved": True,
    "validation_and_eval_augmented": False,
}

# Provisional Experiment 12A training configuration (Section 9)
EXP12A_TRAIN_CONFIG_TEMPLATE = {
    "experiment": "12A",
    "architecture": "EfficientNet-B0",
    "initialization_checkpoint": "models/efficientnet_b0_experiment9_best.pth",
    "initialization_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
    "class_to_idx": {"fake": 0, "real": 1},
    "input_resolution": "224x224",
    "preprocessing": "RGB, bilinear resize to 224x224, ImageNet normalization",
    "trainable_layers": "features[-3:] and classifier; features[:-3] frozen",
    "frozen_batchnorm_running_stats": True,
    "batch_size": 32,
    "optimizer": "AdamW",
    "feature_lr": 1e-5,
    "classifier_lr": 5e-5,
    "weight_decay": 1e-4,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "label_smoothing": 0.05,
    "scheduler": "CosineAnnealingLR",
    "scheduler_params": {"T_max": 10, "eta_min": 1e-6},
    "max_epochs": 10,
    "early_stopping_patience": 3,
    "mixed_precision": True,
    "seed": SEED,
    "epoch_sampling": {
        "ff_real_draws_per_epoch": 864,
        "ff_fake_draws_per_epoch": 864,
        "legacy_real_draws_per_epoch": 432,
        "legacy_fake_draws_per_epoch": 432,
        "total_samples_per_epoch": 2592,
        "batches_per_epoch": 81,
        "video_to_legacy_ratio": "2:1",
        "ff_real_unique_video_coverage_per_epoch": 1.0,
        "ff_real_mean_frames_per_video_per_epoch": round(864 / 426, 3),
        "ff_fake_method_balance": {"Deepfakes": 288, "FaceShifter": 288, "FaceSwap": 288},
    },
    "augmentation": EXP12_AUGMENTATION_CONFIG,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class Exp12CropRecord:
    path: Path
    label: int
    domain: str  # "ff_video" or "legacy_image"
    source: str  # manipulation method for FF++, generator/source for legacy images
    video_id: str = ""
    component_id: str = ""
    frame_index: int | None = None
    sha256: str = ""


class Exp12FaceAugmentation:
    """Symmetric training-only image degradations and photometric jitter."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        config: dict[str, Any] = EXP12_AUGMENTATION_CONFIG,
    ) -> None:
        self.config = config
        self._rng = random.Random(seed) if seed is not None else random

    def __call__(self, image: Image.Image) -> Image.Image:
        rng = self._rng
        rgb = image.convert("RGB")

        jpeg_cfg = self.config["jpeg"]
        if rng.random() < float(jpeg_cfg["probability"]):
            q_lo, q_hi = jpeg_cfg["quality_inclusive"]
            quality = rng.randint(int(q_lo), int(q_hi))
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            with Image.open(buf) as compressed:
                rgb = compressed.convert("RGB")

        scale_cfg = self.config["bilinear_down_then_up"]
        if rng.random() < float(scale_cfg["probability"]):
            s_lo, s_hi = scale_cfg["scale_uniform"]
            scale = rng.uniform(float(s_lo), float(s_hi))
            orig_size = rgb.size
            small = (
                max(1, round(orig_size[0] * scale)),
                max(1, round(orig_size[1] * scale)),
            )
            rgb = rgb.resize(small, Image.Resampling.BILINEAR).resize(
                orig_size, Image.Resampling.BILINEAR
            )

        blur_cfg = self.config["gaussian_blur"]
        if rng.random() < float(blur_cfg["probability"]):
            r_lo, r_hi = blur_cfg["radius_uniform"]
            rgb = rgb.filter(ImageFilter.GaussianBlur(rng.uniform(float(r_lo), float(r_hi))))

        flip_cfg = self.config["horizontal_flip"]
        if rng.random() < float(flip_cfg["probability"]):
            rgb = ImageOps.mirror(rgb)

        jit_cfg = self.config["color_jitter"]
        if rng.random() < float(jit_cfg["probability"]):
            for enh_cls, mag in (
                (ImageEnhance.Brightness, float(jit_cfg["brightness"])),
                (ImageEnhance.Contrast, float(jit_cfg["contrast"])),
                (ImageEnhance.Color, float(jit_cfg["saturation"])),
            ):
                if mag > 0:
                    factor = rng.uniform(max(0.0, 1.0 - mag), 1.0 + mag)
                    rgb = enh_cls(rgb).enhance(factor)

        return rgb


class Exp12FaceCropsDataset(Dataset):
    """Lazy-loading face-crop dataset outputting EfficientNet-B0 RGB tensors."""

    def __init__(
        self,
        records: list[Exp12CropRecord],
        *,
        augment: bool = False,
        seed: int | None = None,
    ) -> None:
        self.records = list(records)
        self.augment_enabled = bool(augment)
        self.augment = Exp12FaceAugmentation(seed=seed) if self.augment_enabled else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rec = self.records[index]
        require(rec.label in (0, 1), f"Invalid binary label {rec.label!r} for {rec.path}")
        with Image.open(rec.path) as img:
            rgb = img.convert("RGB")
        if self.augment is not None:
            rgb = self.augment(rgb)
        return preprocess_image(rgb), rec.label


def _sample_video_round_robin(
    records_by_video: dict[str, list[int]],
    target_draws: int,
    rng: random.Random,
) -> list[int]:
    """Cycle through every unique video once before repeating any video."""
    require(len(records_by_video) > 0, "Empty video pool for round-robin sampling.")
    pools = {vid: list(idxs) for vid, idxs in sorted(records_by_video.items())}
    total_available = sum(len(idxs) for idxs in pools.values())
    require(
        total_available >= target_draws,
        f"Requested {target_draws} distinct frames, only {total_available} available.",
    )
    for idxs in pools.values():
        rng.shuffle(idxs)

    picked: list[int] = []
    while len(picked) < target_draws:
        active_videos = [vid for vid, idxs in pools.items() if idxs]
        rng.shuffle(active_videos)
        needed = target_draws - len(picked)
        for vid in active_videos[:needed]:
            picked.append(pools[vid].pop())
    return picked


def _sample_balanced_subgroups(
    indices_by_group: dict[str, list[int]],
    target_draws: int,
    rng: random.Random,
    *,
    video_grouped_records: list[Exp12CropRecord] | None = None,
) -> list[int]:
    """Allocate draws evenly across methods/sources, using video round-robin when given."""
    groups = sorted(indices_by_group)
    require(len(groups) > 0, "No subgroups available to sample.")
    base_quota, remainder = divmod(target_draws, len(groups))
    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)

    selected: list[int] = []
    for pos, group_name in enumerate(shuffled_groups):
        quota = base_quota + (1 if pos < remainder else 0)
        group_idxs = list(indices_by_group[group_name])
        require(
            len(group_idxs) >= quota,
            f"Subgroup {group_name} has {len(group_idxs)} crops (< {quota}).",
        )
        if video_grouped_records is not None:
            by_vid: dict[str, list[int]] = defaultdict(list)
            for idx in group_idxs:
                vid = video_grouped_records[idx].video_id or str(idx)
                by_vid[vid].append(idx)
            selected.extend(_sample_video_round_robin(by_vid, quota, rng))
        else:
            rng.shuffle(group_idxs)
            selected.extend(group_idxs[:quota])
    return selected


def build_exp12_epoch_indices(
    records: list[Exp12CropRecord],
    epoch: int,
    *,
    seed: int = SEED,
    ff_per_class: int = 864,
    legacy_per_class: int = 432,
) -> tuple[list[int], dict[str, Any]]:
    """Build deterministic, class-balanced, video-level epoch indices."""
    require(epoch >= 0, f"Epoch must be >= 0, got {epoch}")
    rng = random.Random(seed + epoch)

    ff_real_by_vid: dict[str, list[int]] = defaultdict(list)
    ff_fake_by_method: dict[str, list[int]] = defaultdict(list)
    legacy_by_label_source: dict[int, dict[str, list[int]]] = {
        0: defaultdict(list),
        1: defaultdict(list),
    }

    for idx, rec in enumerate(records):
        require(
            rec.source not in UNFAMILIAR_METHODS,
            f"Forbidden unfamiliar method {rec.source!r} in training records.",
        )
        if rec.domain == "ff_video":
            require(bool(rec.video_id), f"Missing video_id for FF record {rec.path}")
            if rec.label == CLASS_TO_IDX["real"]:
                ff_real_by_vid[rec.video_id].append(idx)
            elif rec.label == CLASS_TO_IDX["fake"]:
                ff_fake_by_method[rec.source].append(idx)
            else:
                raise ValueError(f"Invalid label {rec.label}")
        elif rec.domain == "legacy_image":
            legacy_by_label_source[rec.label][rec.source].append(idx)
        else:
            raise ValueError(f"Unknown crop domain: {rec.domain!r}")

    picked: list[int] = []
    if ff_per_class > 0:
        picked.extend(_sample_video_round_robin(ff_real_by_vid, ff_per_class, rng))
        picked.extend(
            _sample_balanced_subgroups(
                ff_fake_by_method,
                ff_per_class,
                rng,
                video_grouped_records=records,
            )
        )

    if legacy_per_class > 0:
        for lbl in (0, 1):
            picked.extend(
                _sample_balanced_subgroups(
                    legacy_by_label_source[lbl],
                    legacy_per_class,
                    rng,
                    video_grouped_records=None,
                )
            )

    rng.shuffle(picked)

    # Summarize exact deterministic epoch coverage
    ff_real_videos = Counter()
    ff_fake_videos = Counter()
    domain_label_counts = Counter()
    source_counts = Counter()
    for idx in picked:
        rec = records[idx]
        domain_label_counts[(rec.domain, rec.label)] += 1
        source_counts[rec.source] += 1
        if rec.domain == "ff_video":
            if rec.label == CLASS_TO_IDX["real"]:
                ff_real_videos[rec.video_id] += 1
            else:
                ff_fake_videos[rec.video_id] += 1

    summary = {
        "epoch": epoch,
        "seed": seed,
        "total_samples": len(picked),
        "unique_samples": len(set(picked)),
        "domain_label_counts": {
            f"{dom}:{lbl}": cnt for (dom, lbl), cnt in sorted(domain_label_counts.items())
        },
        "source_counts": dict(sorted(source_counts.items())),
        "unique_ff_real_videos_drawn": len(ff_real_videos),
        "max_frames_per_ff_real_video": max(ff_real_videos.values(), default=0),
        "unique_ff_fake_videos_drawn": len(ff_fake_videos),
        "max_frames_per_ff_fake_video": max(ff_fake_videos.values(), default=0),
    }
    return picked, summary


class Exp12CyclicEpochSampler:
    """Deterministic stateful cyclic sampler guaranteeing full video and frame
    rotation across epochs without coupon-collector gaps.

    Within each FF++ method (original, Deepfakes, FaceShifter, FaceSwap):
    - A persistent shuffled queue of unique videos drains completely before
      any video starts a new round (so 288/426 fake videos per method per epoch
      guarantees 100% unique manipulated-video coverage by Epoch 1 = 1.48 epochs).
    - Each video maintains its own persistent shuffled frame queue so no frame
      repeats until that video's entire extracted frame pool has been visited.
    Within each legacy image source:
    - A persistent shuffled crop queue drains completely before repeating.
    """

    def __init__(
        self,
        records: list[Exp12CropRecord],
        *,
        seed: int = SEED,
        ff_per_class: int = 864,
        legacy_per_class: int = 432,
    ) -> None:
        self.records = list(records)
        self.seed = int(seed)
        self.ff_per_class = int(ff_per_class)
        self.legacy_per_class = int(legacy_per_class)
        self._rng = random.Random(self.seed)

        self._ff_by_label_method_vid: dict[tuple[int, str], dict[str, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._legacy_by_label_source: dict[int, dict[str, list[int]]] = {
            0: defaultdict(list),
            1: defaultdict(list),
        }

        for idx, rec in enumerate(self.records):
            require(
                rec.source not in UNFAMILIAR_METHODS,
                f"Forbidden unfamiliar method {rec.source!r} in training records.",
            )
            if rec.domain == "ff_video":
                require(bool(rec.video_id), f"Missing video_id for FF record {rec.path}")
                self._ff_by_label_method_vid[(rec.label, rec.source)][rec.video_id].append(idx)
            elif rec.domain == "legacy_image":
                self._legacy_by_label_source[rec.label][rec.source].append(idx)
            else:
                raise ValueError(f"Unknown crop domain: {rec.domain!r}")

        # Persistent shuffled queues
        self._video_queues: dict[tuple[int, str], list[str]] = {}
        self._frame_queues: dict[tuple[int, str, str], list[int]] = {}
        self._legacy_queues: dict[tuple[int, str], list[int]] = {}

        for key, vid_map in sorted(self._ff_by_label_method_vid.items()):
            vids = sorted(vid_map)
            self._rng.shuffle(vids)
            self._video_queues[key] = vids
            for vid in sorted(vid_map):
                frames = list(vid_map[vid])
                self._rng.shuffle(frames)
                self._frame_queues[(key[0], key[1], vid)] = frames

        for lbl in (0, 1):
            for src, idxs in sorted(self._legacy_by_label_source[lbl].items()):
                pool = list(idxs)
                self._rng.shuffle(pool)
                self._legacy_queues[(lbl, src)] = pool

        # Pool totals
        self._ff_real_videos_total = sum(
            len(vmap) for (lbl, _), vmap in self._ff_by_label_method_vid.items() if lbl == 1
        )
        self._ff_fake_videos_total = sum(
            len(vmap) for (lbl, _), vmap in self._ff_by_label_method_vid.items() if lbl == 0
        )
        self._ff_fake_method_totals = {
            method: len(vmap)
            for (lbl, method), vmap in sorted(self._ff_by_label_method_vid.items())
            if lbl == 0
        }
        self._ff_frames_total = sum(
            len(idxs)
            for vmap in self._ff_by_label_method_vid.values()
            for idxs in vmap.values()
        )
        self._legacy_crops_total = sum(
            len(idxs)
            for smap in self._legacy_by_label_source.values()
            for idxs in smap.values()
        )

        # Cumulative exposure state
        self._cum_ff_real_videos: set[str] = set()
        self._cum_ff_fake_videos: set[str] = set()
        self._cum_ff_fake_by_method: dict[str, set[str]] = defaultdict(set)
        self._cum_ff_frames: set[int] = set()
        self._cum_legacy_crops: set[int] = set()
        self._cum_all_indices: set[int] = set()
        self._cum_total_draws = 0
        self._cum_repeats = 0
        self._next_epoch = 0

    def _pop_frame(self, key: tuple[int, str], vid: str, *, forbid: set[int]) -> int:
        fkey = (key[0], key[1], vid)
        pool = self._frame_queues[fkey]
        all_frames = self._ff_by_label_method_vid[key][vid]
        if not pool:
            refill = list(all_frames)
            self._rng.shuffle(refill)
            self._frame_queues[fkey] = refill
            pool = refill
        # Prefer a frame not already drawn in this epoch whenever available
        for pos in range(len(pool) - 1, -1, -1):
            if pool[pos] not in forbid:
                return pool.pop(pos)
        return pool.pop()

    def _draw_ff_group(
        self, key: tuple[int, str], quota: int, *, epoch_seen_frames: set[int]
    ) -> list[int]:
        vid_map = self._ff_by_label_method_vid[key]
        all_vids = sorted(vid_map)
        require(len(all_vids) > 0, f"Empty FF video group: {key}")
        drawn: list[int] = []
        queue = self._video_queues[key]

        # Track videos drawn in the current pass within this epoch so partial refills
        # never duplicate a video within a single round if avoidable.
        used_this_round: set[str] = set()
        while len(drawn) < quota:
            if not queue:
                refill = list(all_vids)
                self._rng.shuffle(refill)
                # Put videos NOT yet used in the current round at the end (popped first)
                if len(used_this_round) < len(all_vids):
                    unseen = [v for v in refill if v not in used_this_round]
                    seen = [v for v in refill if v in used_this_round]
                    refill = seen + unseen
                else:
                    used_this_round.clear()
                queue = refill
                self._video_queues[key] = queue

            # Pop next video; avoid repeating inside the current quota slice when possible
            pick_pos = len(queue) - 1
            if len(used_this_round) < len(all_vids) and queue[pick_pos] in used_this_round:
                for p in range(len(queue) - 1, -1, -1):
                    if queue[p] not in used_this_round:
                        pick_pos = p
                        break
            vid = queue.pop(pick_pos)
            used_this_round.add(vid)
            frame_idx = self._pop_frame(key, vid, forbid=epoch_seen_frames)
            epoch_seen_frames.add(frame_idx)
            drawn.append(frame_idx)
        return drawn

    def _draw_legacy_source(
        self, key: tuple[int, str], quota: int, *, epoch_seen: set[int]
    ) -> list[int]:
        all_idxs = self._legacy_by_label_source[key[0]][key[1]]
        require(len(all_idxs) > 0, f"Empty legacy source group: {key}")
        drawn: list[int] = []
        queue = self._legacy_queues[key]
        while len(drawn) < quota:
            if not queue:
                refill = list(all_idxs)
                self._rng.shuffle(refill)
                queue = refill
                self._legacy_queues[key] = queue
            pick_pos = len(queue) - 1
            if len(epoch_seen) < len(self.records) and queue[pick_pos] in epoch_seen:
                for p in range(len(queue) - 1, -1, -1):
                    if queue[p] not in epoch_seen:
                        pick_pos = p
                        break
            idx = queue.pop(pick_pos)
            epoch_seen.add(idx)
            drawn.append(idx)
        return drawn

    def sample_epoch(self, epoch: int | None = None) -> tuple[list[int], dict[str, Any]]:
        ep = self._next_epoch if epoch is None else int(epoch)
        require(ep == self._next_epoch, f"Expected sequential epoch {self._next_epoch}, got {ep}")
        self._next_epoch += 1

        picked: list[int] = []
        epoch_seen: set[int] = set()

        if self.ff_per_class > 0:
            for lbl in (1, 0):
                keys = sorted(k for k in self._ff_by_label_method_vid if k[0] == lbl)
                require(len(keys) > 0, f"No FF groups found for label {lbl}")
                base_q, rem = divmod(self.ff_per_class, len(keys))
                order = list(keys)
                self._rng.shuffle(order)
                for pos, key in enumerate(order):
                    quota = base_q + (1 if pos < rem else 0)
                    picked.extend(
                        self._draw_ff_group(key, quota, epoch_seen_frames=epoch_seen)
                    )

        if self.legacy_per_class > 0:
            for lbl in (0, 1):
                sources = sorted(self._legacy_by_label_source[lbl])
                require(len(sources) > 0, f"No legacy sources found for label {lbl}")
                base_q, rem = divmod(self.legacy_per_class, len(sources))
                order = list(sources)
                self._rng.shuffle(order)
                for pos, src in enumerate(order):
                    quota = base_q + (1 if pos < rem else 0)
                    picked.extend(
                        self._draw_legacy_source((lbl, src), quota, epoch_seen=epoch_seen)
                    )

        self._rng.shuffle(picked)

        # Exact per-epoch and cumulative coverage accounting
        ff_real_vids: Counter[str] = Counter()
        ff_fake_vids: Counter[str] = Counter()
        ff_fake_by_method: dict[str, set[str]] = defaultdict(set)
        ff_frames_ep: set[int] = set()
        legacy_ep: set[int] = set()
        domain_label_counts: Counter[tuple[str, int]] = Counter()
        source_counts: Counter[str] = Counter()
        ep_repeats = 0
        cum_repeats_new = 0
        seen_in_ep_check: set[int] = set()

        for idx in picked:
            if idx in seen_in_ep_check:
                ep_repeats += 1
            seen_in_ep_check.add(idx)
            if idx in self._cum_all_indices:
                cum_repeats_new += 1
            self._cum_all_indices.add(idx)

            rec = self.records[idx]
            domain_label_counts[(rec.domain, rec.label)] += 1
            source_counts[rec.source] += 1
            if rec.domain == "ff_video":
                ff_frames_ep.add(idx)
                self._cum_ff_frames.add(idx)
                if rec.label == CLASS_TO_IDX["real"]:
                    ff_real_vids[rec.video_id] += 1
                    self._cum_ff_real_videos.add(rec.video_id)
                else:
                    ff_fake_vids[rec.video_id] += 1
                    ff_fake_by_method[rec.source].add(rec.video_id)
                    self._cum_ff_fake_videos.add(rec.video_id)
                    self._cum_ff_fake_by_method[rec.source].add(rec.video_id)
            else:
                legacy_ep.add(idx)
                self._cum_legacy_crops.add(idx)

        self._cum_total_draws += len(picked)
        self._cum_repeats += cum_repeats_new

        stats = {
            "epoch": ep,
            "seed": self.seed,
            "total_samples": len(picked),
            "unique_samples_in_epoch": len(seen_in_ep_check),
            "repeated_samples_in_epoch": ep_repeats,
            "repeated_samples_vs_prior_epochs": cum_repeats_new,
            "cumulative_total_draws": self._cum_total_draws,
            "cumulative_unique_samples": len(self._cum_all_indices),
            "cumulative_repeated_draws": self._cum_repeats,
            "domain_label_counts": {
                f"{dom}:{lbl}": cnt for (dom, lbl), cnt in sorted(domain_label_counts.items())
            },
            "source_counts": dict(sorted(source_counts.items())),
            "unique_ff_real_videos_in_epoch": len(ff_real_vids),
            "max_frames_per_ff_real_video": max(ff_real_vids.values(), default=0),
            "cumulative_unique_ff_real_videos": len(self._cum_ff_real_videos),
            "ff_real_videos_total": self._ff_real_videos_total,
            "unique_ff_fake_videos_in_epoch": len(ff_fake_vids),
            "max_frames_per_ff_fake_video": max(ff_fake_vids.values(), default=0),
            "unique_ff_fake_by_method_in_epoch": {
                m: len(s) for m, s in sorted(ff_fake_by_method.items())
            },
            "cumulative_unique_ff_fake_videos": len(self._cum_ff_fake_videos),
            "cumulative_unique_ff_fake_by_method": {
                m: len(s) for m, s in sorted(self._cum_ff_fake_by_method.items())
            },
            "ff_fake_videos_total": self._ff_fake_videos_total,
            "ff_fake_method_totals": self._ff_fake_method_totals,
            "unique_ff_frames_in_epoch": len(ff_frames_ep),
            "cumulative_unique_ff_frames": len(self._cum_ff_frames),
            "ff_frames_total": self._ff_frames_total,
            "unique_legacy_crops_in_epoch": len(legacy_ep),
            "cumulative_unique_legacy_crops": len(self._cum_legacy_crops),
            "legacy_crops_total": self._legacy_crops_total,
        }
        return picked, stats


def load_verified_exp12_inputs(
    *,
    repo_root: Path = ROOT,
    include_legacy_train: bool = True,
    verify_file_hashes: bool = True,
) -> tuple[dict[str, list[Exp12CropRecord]], dict[str, dict[str, dict[str, str]]], dict[str, Any]]:
    """Load verified Phase 7C FF++ manifests (+ approved legacy crops) with strict leakage guards."""
    man7b = repo_root / "research" / "experiment12" / "manifests"
    sealed_rows = read_csv_rows(man7b / "ff_c23_exp12_sealed_eval.csv")
    sealed_videos = {r["video_id"] for r in sealed_rows}
    sealed_components = {r["component_id"] for r in sealed_rows}
    sealed_shas = {r["actual_sha256"] for r in sealed_rows if r.get("actual_sha256")}

    img_reg_rows = read_csv_rows(man7b / "exp12_image_regression_cohort.csv")
    img_reg_shas = {r["sha256"] for r in img_reg_rows}
    img_reg_paths = {Path(r["local_relative_path"]).as_posix().lower() for r in img_reg_rows}

    records: dict[str, list[Exp12CropRecord]] = {"ff_train": [], "ff_val": []}
    videos: dict[str, dict[str, dict[str, str]]] = {}
    comp_sets: dict[str, set[str]] = {}
    video_sha_sets: dict[str, set[str]] = {}
    crop_sha_sets: dict[str, set[str]] = {}

    for split_key, partition in (("ff_train", TRAIN_PARTITION), ("ff_val", VAL_PARTITION)):
        v_rows = read_csv_rows(man7b / f"ff_c23_{partition}_videos.csv")
        f_rows = read_csv_rows(man7b / f"ff_c23_{partition}_frames.csv")

        v_map = {r["video_id"]: r for r in v_rows}
        require(len(v_map) == len(v_rows), f"Duplicate video_id in {partition} videos manifest.")
        videos[split_key] = v_map
        comp_sets[split_key] = {r["component_id"] for r in v_rows}
        video_sha_sets[split_key] = {r["source_sha256"] for r in v_rows}
        crop_sha_sets[split_key] = set()

        require(not comp_sets[split_key] & sealed_components, f"{partition} leaks sealed components.")
        require(not set(v_map) & sealed_videos, f"{partition} leaks sealed videos.")
        require(not video_sha_sets[split_key] & sealed_shas, f"{partition} leaks sealed video SHA.")
        for r in v_rows:
            require(r["split"] == partition, f"Unexpected split {r['split']!r} in {partition}")
            require(
                r["manipulation_method"] in ALLOWED_TRAIN_VAL_FF_METHODS,
                f"Forbidden method {r['manipulation_method']!r} in {partition}",
            )
            require(
                int(r["binary_label"]) == CLASS_TO_IDX[r["label_name"]],
                f"Label mismatch for {r['video_id']}",
            )

        for f in f_rows:
            vid = f["video_id"]
            v = v_map[vid]
            require(f["split"] == partition and f["component_id"] == v["component_id"], vid)
            require(f["manipulation_method"] in ALLOWED_TRAIN_VAL_FF_METHODS, vid)
            if f["crop_status"] != "detected":
                require(not f["crop_relative_path"], f"Unexpected crop path for non-detected frame {f['record_id']}")
                continue
            crop_abs = repo_root / f["crop_relative_path"]
            require(crop_abs.is_file(), f"Missing crop file: {crop_abs}")
            if verify_file_hashes:
                require(
                    compute_sha256(crop_abs) == f["crop_sha256"],
                    f"Crop SHA-256 mismatch: {crop_abs}",
                )
            crop_sha_sets[split_key].add(f["crop_sha256"])
            records[split_key].append(
                Exp12CropRecord(
                    path=crop_abs,
                    label=int(f["binary_label"]),
                    domain="ff_video",
                    source=f["manipulation_method"],
                    video_id=vid,
                    component_id=f["component_id"],
                    frame_index=int(f["frame_index"]),
                    sha256=f["crop_sha256"],
                )
            )

    require(not comp_sets["ff_train"] & comp_sets["ff_val"], "Component overlap between ff_train and ff_val.")
    require(not video_sha_sets["ff_train"] & video_sha_sets["ff_val"], "Video SHA overlap between ff_train and ff_val.")
    require(not crop_sha_sets["ff_train"] & crop_sha_sets["ff_val"], "Crop SHA overlap between ff_train and ff_val.")

    if include_legacy_train:
        mg_rows = read_csv_rows(
            repo_root / "research" / "experiment11" / "manifests" / "multigenerator_exp11_crop_refs.csv"
        )
        records["legacy_train"] = []
        records["legacy_valid"] = []
        leg_img_shas: dict[str, set[str]] = {"legacy_train": set(), "legacy_valid": set()}
        leg_crop_shas: dict[str, set[str]] = {"legacy_train": set(), "legacy_valid": set()}

        for r in mg_rows:
            eff = r["effective_split"]
            if r["excluded_overlap_or_duplicate"] == "True" or eff == "excluded":
                continue
            require(eff in ("legacy_train", "legacy_valid"), f"Unexpected legacy split: {eff!r}")
            img_rel_lower = Path(r["image_relative_path"]).as_posix().lower()
            require(img_rel_lower not in img_reg_paths, f"Regression image path in legacy refs: {img_rel_lower}")
            require(r["image_sha256"] not in img_reg_shas, f"Regression image SHA in legacy refs: {r['image_sha256']}")
            leg_img_shas[eff].add(r["image_sha256"])

            if r["crop_status"] == "no_face":
                continue
            crop_abs = repo_root / r["crop_relative_path"]
            require(crop_abs.is_file(), f"Missing legacy crop: {crop_abs}")
            if verify_file_hashes:
                require(compute_sha256(crop_abs) == r["crop_sha256"], f"Legacy crop SHA mismatch: {crop_abs}")
            leg_crop_shas[eff].add(r["crop_sha256"])
            records[eff].append(
                Exp12CropRecord(
                    path=crop_abs,
                    label=int(r["binary_label"]),
                    domain="legacy_image",
                    source=r["source"],
                    sha256=r["crop_sha256"],
                )
            )

        require(
            not leg_img_shas["legacy_train"] & leg_img_shas["legacy_valid"],
            "Legacy train/valid image SHA overlap.",
        )
        require(
            not leg_crop_shas["legacy_train"] & leg_crop_shas["legacy_valid"],
            "Legacy train/valid crop SHA overlap.",
        )

    audit = {
        "ff_train_components": len(comp_sets["ff_train"]),
        "ff_val_components": len(comp_sets["ff_val"]),
        "ff_train_videos": len(videos["ff_train"]),
        "ff_val_videos": len(videos["ff_val"]),
        "ff_train_usable_crops": len(records["ff_train"]),
        "ff_val_usable_crops": len(records["ff_val"]),
        "legacy_train_usable_crops": len(records.get("legacy_train", [])),
        "legacy_valid_usable_crops": len(records.get("legacy_valid", [])),
        "sealed_eval_components_isolated": len(sealed_components),
        "image_regression_images_isolated": len(img_reg_rows),
        "component_overlap_train_val": 0,
        "component_overlap_with_sealed_eval": 0,
    }
    return records, videos, audit


def build_exp12a_model_and_optimizer(
    *,
    checkpoint_path: Path = EXPERIMENT9_MODEL_PATH,
    device: torch.device | str = "cpu",
    config: dict[str, Any] = EXP12A_TRAIN_CONFIG_TEMPLATE,
) -> tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, nn.Module]:
    """Instantiate EfficientNet-B0 initialized from Experiment 9 without stepping."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(
        isinstance(ckpt, dict) and ckpt.get("class_to_idx") == CLASS_TO_IDX,
        f"Unexpected class mapping in checkpoint {checkpoint_path}: {ckpt.get('class_to_idx') if isinstance(ckpt, dict) else type(ckpt)}",
    )
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(CLASS_TO_IDX))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    # Freeze features[:-3]; keep last 3 feature blocks and classifier trainable.
    for param in model.parameters():
        param.requires_grad = False
    for block in model.features[-3:]:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    model = model.to(device)
    freeze_feature_batchnorm_stats(model)

    feature_params = [p for p in model.features[-3:].parameters() if p.requires_grad]
    classifier_params = [p for p in model.classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": feature_params, "lr": float(config["feature_lr"])},
            {"params": classifier_params, "lr": float(config["classifier_lr"])},
        ],
        weight_decay=float(config["weight_decay"]),
        betas=tuple(config["betas"]),
        eps=float(config["eps"]),
    )
    sched_cfg = config["scheduler_params"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(sched_cfg["T_max"]),
        eta_min=float(sched_cfg["eta_min"]),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(config["label_smoothing"]))
    return model, optimizer, scheduler, criterion


def freeze_feature_batchnorm_stats(model: nn.Module) -> None:
    """Keep feature BatchNorm running_mean / running_var frozen during training."""
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
