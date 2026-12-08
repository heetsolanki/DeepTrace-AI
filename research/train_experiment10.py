import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models

from research import train_experiment9 as e9


ROOT = e9.ROOT
SEED = 42
EPOCHS = 6
BATCH_SIZE = e9.BATCH_SIZE
PAIR_BATCH_SIZE = e9.PAIR_BATCH_SIZE
PAIR_WEIGHT = e9.PAIR_WEIGHT
PAIR_MARGIN = e9.PAIR_MARGIN
DEVICE = e9.DEVICE
CLASS_TO_IDX = e9.CLASS_TO_IDX

START_MODEL = ROOT / "models" / "efficientnet_b0_experiment9_best.pth"
BEST_MODEL = ROOT / "models" / "efficientnet_b0_experiment10_best.pth"
HISTORY = ROOT / "research" / "experiment10_history.csv"
EVALUATION = ROOT / "research" / "experiment10_evaluation.json"

OLD_FULL_MIN = 0.87
FF_FULL_BACC_MIN = 0.5579
FF_FULL_FAKE_RECALL_MIN = 0.6833
FF_FULL_REAL_RECALL_MIN = 0.3825
FF_CROP_BACC_MIN = 0.6899
OLD_FULL_BACC_MIN = 0.8699
EARLY_STOPPING_PATIENCE = 2
MIN_DELTA = 0.001


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def frame_ordinal(path):
    match = re.search(r"_frame(\d+)$", Path(path).stem, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Missing sampled frame ordinal in {path}")
    return int(match.group(1))


def build_ordinal_pairs(ff_records):
    originals = {}
    manipulated = []
    for row in ff_records:
        video_id = Path(row["source_video"]).stem
        ordinal = frame_ordinal(row["full_path"])
        if row["category"] == "original":
            key = (row["component_id"], ordinal, video_id)
            if key in originals:
                raise ValueError(f"Duplicate original FF-C23 frame key: {key}")
            originals[key] = row
        else:
            parts = video_id.split("_")
            component_ids = row["component_id"].split("_")
            if len(parts) != 2 or set(parts) != set(component_ids):
                raise ValueError(
                    "Manipulated source video does not match its "
                    f"component: {row['source_video']} / "
                    f"{row['component_id']}"
                )
            if row["label"] != CLASS_TO_IDX["fake"]:
                raise ValueError(
                    f"Manipulated FF-C23 record has wrong label: {row}"
                )
            manipulated.append((parts[0], ordinal, row))

    pairs = []
    missing_original = Counter()
    missing_crop = Counter()
    for source_id, ordinal, fake_row in manipulated:
        key = (fake_row["component_id"], ordinal, source_id)
        real_row = originals.get(key)
        if real_row is None:
            missing_original[fake_row["category"]] += 1
            continue
        if real_row["label"] != CLASS_TO_IDX["real"]:
            raise ValueError(f"Matched FF-C23 original has wrong label: {key}")
        if fake_row["crop_path"] is None or real_row["crop_path"] is None:
            missing_crop[fake_row["category"]] += 1
            continue
        pairs.append({
            "fake_full_path": fake_row["full_path"],
            "real_full_path": real_row["full_path"],
            "fake_crop_path": fake_row["crop_path"],
            "real_crop_path": real_row["crop_path"],
            "category": fake_row["category"],
            "component_id": fake_row["component_id"],
            "frame_ordinal": ordinal,
        })

    return pairs, {
        "pair_counts": dict(sorted(Counter(p["category"] for p in pairs).items())),
        "missing_original_by_category": dict(sorted(missing_original.items())),
        "missing_crop_by_category": dict(sorted(missing_crop.items())),
        "total": len(pairs),
    }


class PairViewDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        row = self.pairs[index]
        tensors = []
        for key in (
            "fake_full_path",
            "real_full_path",
            "fake_crop_path",
            "real_crop_path",
        ):
            with Image.open(row[key]) as image:
                tensors.append(e9.VALID_TRANSFORM(image.convert("RGB")))
        return (*tensors, row["category"])


def averaged_pair_loss(full_loss, crop_loss):
    return 0.5 * (full_loss + crop_loss)


def margin_ranking_loss(fake_logits, real_logits, loss_function):
    fake_scores = fake_logits.float()[:, 0] - fake_logits.float()[:, 1]
    real_scores = real_logits.float()[:, 0] - real_logits.float()[:, 1]
    targets = torch.ones_like(fake_scores)
    return loss_function(fake_scores, real_scores, targets)


def metric_bundle(labels, predictions, fake_probabilities):
    if not labels:
        raise ValueError("Cannot calculate metrics for an empty split.")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[0, 1],
        zero_division=0,
    )
    both_classes = len(set(labels)) == 2
    return {
        "n": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predictions))
            if both_classes else None
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=[0, 1],
                average="macro",
                zero_division=0,
            )
        ),
        "fake_precision": float(precision[0]),
        "fake_recall": float(recall[0]),
        "fake_f1": float(class_f1[0]),
        "real_precision": float(precision[1]),
        "real_recall": float(recall[1]),
        "real_f1": float(class_f1[1]),
        "roc_auc_fake": (
            float(roc_auc_score(np.asarray(labels) == 0, fake_probabilities))
            if both_classes else None
        ),
        "confusion_matrix_true_fake_real_pred_fake_real": matrix.tolist(),
    }


def grouped_metrics(records, indices, labels, predictions, fake_probabilities):
    groups = defaultdict(list)
    for index in indices:
        groups[records[index]["source"]].append(index)
    return {
        source: metric_bundle(
            [labels[i] for i in source_indices],
            [predictions[i] for i in source_indices],
            [fake_probabilities[i] for i in source_indices],
        )
        for source, source_indices in sorted(groups.items())
    }


def run_validation(model, loader, valid_records, pair_loader):
    model.eval()
    full_labels, full_predictions, full_probabilities = [], [], []
    full_sources = []
    crop_labels, crop_predictions, crop_probabilities = [], [], []
    crop_sources = []
    full_loss_sum = crop_loss_sum = 0.0
    full_loss_count = crop_loss_count = 0
    offset = 0

    with torch.inference_mode():
        for full_views, crop_views, labels, crop_mask in loader:
            batch_records = valid_records[offset:offset + len(labels)]
            offset += len(labels)
            labels_device = labels.to(DEVICE)
            full_views = full_views.to(DEVICE)
            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                full_logits = model(full_views)
                full_loss_sum += nn.functional.cross_entropy(
                    full_logits, labels_device, reduction="sum"
                ).item()
            full_loss_count += len(labels)
            full_labels.extend(labels.tolist())
            full_predictions.extend(full_logits.argmax(1).cpu().tolist())
            full_probabilities.extend(
                torch.softmax(full_logits.float(), dim=1)[:, 0].cpu().tolist()
            )
            full_sources.extend(row["source"] for row in batch_records)

            mask = crop_mask.bool()
            if mask.any():
                crop_views = crop_views[mask].to(DEVICE)
                crop_labels_batch = labels[mask].to(DEVICE)
                with torch.autocast(
                    device_type=DEVICE.type,
                    enabled=(DEVICE.type == "cuda"),
                ):
                    crop_logits = model(crop_views)
                    crop_loss_sum += nn.functional.cross_entropy(
                        crop_logits, crop_labels_batch, reduction="sum"
                    ).item()
                crop_loss_count += int(mask.sum())
                crop_labels.extend(labels[mask].tolist())
                crop_predictions.extend(crop_logits.argmax(1).cpu().tolist())
                crop_probabilities.extend(
                    torch.softmax(crop_logits.float(), dim=1)[:, 0]
                    .cpu().tolist()
                )
                crop_sources.extend(
                    batch_records[i]["source"]
                    for i in mask.nonzero(as_tuple=True)[0].tolist()
                )

    if offset != len(valid_records):
        raise RuntimeError("Validation loader and records are misaligned.")

    ranking = nn.MarginRankingLoss(margin=PAIR_MARGIN)
    pair_loss_full_sum = pair_loss_crop_sum = 0.0
    pair_rank_full_correct = pair_rank_crop_correct = 0
    pair_count = 0
    per_category = defaultdict(lambda: {"full_correct": 0, "crop_correct": 0, "n": 0})

    with torch.inference_mode():
        for fake_full, real_full, fake_crop, real_crop, categories in pair_loader:
            fake_full = fake_full.to(DEVICE)
            real_full = real_full.to(DEVICE)
            fake_crop = fake_crop.to(DEVICE)
            real_crop = real_crop.to(DEVICE)
            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                fake_full_logits = model(fake_full)
                real_full_logits = model(real_full)
                fake_crop_logits = model(fake_crop)
                real_crop_logits = model(real_crop)
                full_loss = margin_ranking_loss(
                    fake_full_logits, real_full_logits, ranking
                )
                crop_loss = margin_ranking_loss(
                    fake_crop_logits, real_crop_logits, ranking
                )
            count = len(categories)
            pair_loss_full_sum += full_loss.item() * count
            pair_loss_crop_sum += crop_loss.item() * count
            full_fake_scores = fake_full_logits[:, 0] - fake_full_logits[:, 1]
            full_real_scores = real_full_logits[:, 0] - real_full_logits[:, 1]
            crop_fake_scores = fake_crop_logits[:, 0] - fake_crop_logits[:, 1]
            crop_real_scores = real_crop_logits[:, 0] - real_crop_logits[:, 1]
            full_correct = (full_fake_scores > full_real_scores).cpu().tolist()
            crop_correct = (crop_fake_scores > crop_real_scores).cpu().tolist()
            pair_rank_full_correct += sum(full_correct)
            pair_rank_crop_correct += sum(crop_correct)
            pair_count += count
            for category, f_ok, c_ok in zip(categories, full_correct, crop_correct):
                per_category[category]["full_correct"] += int(f_ok)
                per_category[category]["crop_correct"] += int(c_ok)
                per_category[category]["n"] += 1

    full_indices = list(range(len(valid_records)))
    crop_indices = [
        i for i, row in enumerate(valid_records)
        if row["crop_path"] is not None
    ]

    full_metrics = metric_bundle(
        full_labels, full_predictions, full_probabilities
    )
    crop_metrics = metric_bundle(
        crop_labels, crop_predictions, crop_probabilities
    )
    full_sources_metrics = grouped_metrics(
        valid_records,
        full_indices,
        full_labels,
        full_predictions,
        full_probabilities,
    )
    crop_sources_metrics = grouped_metrics(
        [valid_records[i] for i in crop_indices],
        list(range(len(crop_indices))),
        crop_labels,
        crop_predictions,
        crop_probabilities,
    )

    def domain_metrics(view_records, labels, predictions, probabilities, prefix):
        selected = [
            i for i, row in enumerate(view_records)
            if row["source"].startswith(prefix)
        ]
        return metric_bundle(
            [labels[i] for i in selected],
            [predictions[i] for i in selected],
            [probabilities[i] for i in selected],
        )

    return {
        "full": full_metrics,
        "crop": crop_metrics,
        "full_ff": domain_metrics(
            valid_records, full_labels, full_predictions,
            full_probabilities, "ff_"
        ),
        "full_old": domain_metrics(
            valid_records, full_labels, full_predictions,
            full_probabilities, "old_"
        ),
        "crop_ff": domain_metrics(
            [valid_records[i] for i in crop_indices],
            crop_labels, crop_predictions, crop_probabilities, "ff_"
        ),
        "crop_old": domain_metrics(
            [valid_records[i] for i in crop_indices],
            crop_labels, crop_predictions, crop_probabilities, "old_"
        ),
        "per_source_full": full_sources_metrics,
        "per_source_crop": crop_sources_metrics,
        "crop_coverage": len(crop_labels) / len(full_labels),
        "validation_classification_loss": 0.5 * (
            full_loss_sum / full_loss_count
            + crop_loss_sum / crop_loss_count
        ),
        "validation_pair_loss_full": pair_loss_full_sum / pair_count,
        "validation_pair_loss_crop": pair_loss_crop_sum / pair_count,
        "validation_pair_loss": 0.5 * (
            pair_loss_full_sum / pair_count
            + pair_loss_crop_sum / pair_count
        ),
        "validation_pair_ranking_accuracy_full": (
            pair_rank_full_correct / pair_count
        ),
        "validation_pair_ranking_accuracy_crop": (
            pair_rank_crop_correct / pair_count
        ),
        "validation_pair_ranking_by_category": {
            category: {
                "n": values["n"],
                "full_accuracy": values["full_correct"] / values["n"],
                "crop_accuracy": values["crop_correct"] / values["n"],
            }
            for category, values in sorted(per_category.items())
        },
        "validation_loss": (
            0.5 * (
                full_loss_sum / full_loss_count
                + crop_loss_sum / crop_loss_count
            )
            + PAIR_WEIGHT * 0.5 * (
                pair_loss_full_sum / pair_count
                + pair_loss_crop_sum / pair_count
            )
        ),
    }


def acceptance_result(metrics):
    return {
        "ff_full_bacc_at_least_55_79_percent": (
            metrics["full_ff"]["balanced_accuracy"] >= FF_FULL_BACC_MIN
        ),
        "ff_full_fake_recall_at_least_68_33_percent": (
            metrics["full_ff"]["fake_recall"] >= FF_FULL_FAKE_RECALL_MIN
        ),
        "ff_full_real_recall_at_least_38_25_percent": (
            metrics["full_ff"]["real_recall"] >= FF_FULL_REAL_RECALL_MIN
        ),
        "ff_crop_bacc_at_least_68_99_percent": (
            metrics["crop_ff"]["balanced_accuracy"] >= FF_CROP_BACC_MIN
        ),
        "multigenerator_full_bacc_at_least_86_99_percent": (
            metrics["full_old"]["balanced_accuracy"] >= OLD_FULL_BACC_MIN
        ),
    }


def selection_score(metrics):
    if (
        metrics["full_old"]["balanced_accuracy"] < OLD_FULL_MIN
        or metrics["crop_ff"]["balanced_accuracy"] < FF_CROP_BACC_MIN
    ):
        return -1.0
    return metrics["full_ff"]["balanced_accuracy"]


def verified_cached_records(train_records, valid_records):
    crop_paths = {}
    missing_by_source = Counter()
    for row in train_records + valid_records:
        key = e9.resolved_key(row["full_path"])
        if key in crop_paths:
            continue
        cache_path = e9.cache_path_for(row["full_path"])
        if cache_path.is_file():
            crop_paths[key] = cache_path
        else:
            crop_paths[key] = None
            missing_by_source[row["source"]] += 1
    if missing_by_source:
        print(
            "Existing Experiment 9 crops unavailable; omitting crop views "
            "while retaining full-image records:",
            dict(sorted(missing_by_source.items())),
        )
    return (
        e9.attach_crop_paths(train_records, crop_paths),
        e9.attach_crop_paths(valid_records, crop_paths),
    )


def load_model():
    checkpoint = torch.load(
        START_MODEL,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("class_to_idx") != CLASS_TO_IDX:
        raise ValueError(
            f"Unexpected E9 class mapping: {checkpoint.get('class_to_idx')}"
        )
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASS_TO_IDX),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    return model.to(DEVICE)


def prepare_data():
    train_old = e9.read_old_records("train")
    valid_old = e9.read_old_records("valid")
    train_ff = e9.read_ff_records("train")
    valid_ff = e9.read_ff_records("val")
    train_records = train_old + train_ff
    valid_records = e9.remove_validation_content_overlap(
        train_records,
        valid_old + valid_ff,
    )
    train_records, valid_records = verified_cached_records(
        train_records, valid_records
    )
    train_ff = [
        row for row in train_records
        if row["source"].startswith("ff_")
    ]
    valid_ff = [
        row for row in valid_records
        if row["source"].startswith("ff_")
    ]
    train_pairs, train_pair_summary = build_ordinal_pairs(train_ff)
    valid_pairs, valid_pair_summary = build_ordinal_pairs(valid_ff)
    if not train_pairs or not valid_pairs:
        raise RuntimeError(
            "Experiment 10 requires matched pairs in both training and "
            "validation splits."
        )
    return (
        train_records,
        valid_records,
        train_pairs,
        valid_pairs,
        train_pair_summary,
        valid_pair_summary,
    )


def make_loaders(train_records, valid_records, train_pairs, valid_pairs):
    train_dataset = e9.DualViewDataset(
        train_records, e9.TRAIN_TRANSFORM
    )
    valid_dataset = e9.DualViewDataset(
        valid_records, e9.VALID_TRANSFORM
    )
    source_counts = Counter(
        (row["label"], row["source"]) for row in train_records
    )
    class_sources = defaultdict(set)
    for label, source in source_counts:
        class_sources[label].add(source)
    sample_weights = [
        1.0
        / len(class_sources[row["label"]])
        / source_counts[(row["label"], row["source"])]
        for row in train_records
    ]
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(train_records),
            replacement=True,
        ),
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    pair_counts = Counter(pair["category"] for pair in train_pairs)
    pair_weights = [
        1.0 / pair_counts[pair["category"]]
        for pair in train_pairs
    ]
    train_pair_loader = DataLoader(
        PairViewDataset(train_pairs),
        batch_size=PAIR_BATCH_SIZE,
        sampler=WeightedRandomSampler(
            weights=torch.DoubleTensor(pair_weights),
            num_samples=len(train_pairs),
            replacement=True,
        ),
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    valid_pair_loader = DataLoader(
        PairViewDataset(valid_pairs),
        batch_size=PAIR_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    return train_loader, valid_loader, train_pair_loader, valid_pair_loader


def train_step(model, optimizer, scaler, classification_loss, ranking_loss, batch, pair_batch):
    full_views, crop_views, labels, crop_mask = batch
    fake_full, real_full, fake_crop, real_crop, _categories = pair_batch
    full_views = full_views.to(DEVICE)
    crop_views = crop_views.to(DEVICE)
    labels = labels.to(DEVICE)
    crop_mask = crop_mask.bool()
    fake_full = fake_full.to(DEVICE)
    real_full = real_full.to(DEVICE)
    fake_crop = fake_crop.to(DEVICE)
    real_crop = real_crop.to(DEVICE)

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=DEVICE.type,
        enabled=(DEVICE.type == "cuda"),
    ):
        full_logits = model(full_views)
        loss_full = classification_loss(full_logits, labels)
        if crop_mask.any():
            crop_logits = model(crop_views[crop_mask])
            crop_labels = labels[crop_mask]
            loss_crop = classification_loss(crop_logits, crop_labels)
            classification = 0.5 * (loss_full + loss_crop)
            correct = (
                (full_logits.argmax(1) == labels).sum().item()
                + (crop_logits.argmax(1) == crop_labels).sum().item()
            )
            view_count = labels.numel() + crop_labels.numel()
        else:
            classification = loss_full
            correct = (full_logits.argmax(1) == labels).sum().item()
            view_count = labels.numel()

        fake_full_logits = model(fake_full)
        real_full_logits = model(real_full)
        fake_crop_logits = model(fake_crop)
        real_crop_logits = model(real_crop)
        pair_loss_full = margin_ranking_loss(
            fake_full_logits, real_full_logits, ranking_loss
        )
        pair_loss_crop = margin_ranking_loss(
            fake_crop_logits, real_crop_logits, ranking_loss
        )
        pair_loss = averaged_pair_loss(pair_loss_full, pair_loss_crop)
        total_loss = classification + PAIR_WEIGHT * pair_loss

    scaler.scale(total_loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return {
        "loss": float(total_loss.detach()),
        "classification_loss": float(classification.detach()),
        "pair_loss": float(pair_loss.detach()),
        "pair_loss_full": float(pair_loss_full.detach()),
        "pair_loss_crop": float(pair_loss_crop.detach()),
        "correct": correct,
        "view_count": view_count,
    }


def make_history_row(epoch, train_metrics, validation):
    row = {
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_classification_loss": train_metrics["classification_loss"],
        "train_pair_loss": train_metrics["pair_loss"],
        "train_pair_loss_full": train_metrics["pair_loss_full"],
        "train_pair_loss_crop": train_metrics["pair_loss_crop"],
        "train_dual_view_accuracy": train_metrics["accuracy"],
        "validation_loss": validation["validation_loss"],
        "validation_classification_loss": (
            validation["validation_classification_loss"]
        ),
        "validation_pair_loss": validation["validation_pair_loss"],
        "valid_full_accuracy": validation["full"]["accuracy"],
        "valid_full_balanced_accuracy": (
            validation["full"]["balanced_accuracy"]
        ),
        "valid_full_macro_f1": validation["full"]["macro_f1"],
        "valid_full_roc_auc_fake": validation["full"]["roc_auc_fake"],
        "valid_full_ff_balanced_accuracy": (
            validation["full_ff"]["balanced_accuracy"]
        ),
        "valid_full_ff_fake_recall": validation["full_ff"]["fake_recall"],
        "valid_full_ff_real_recall": validation["full_ff"]["real_recall"],
        "valid_full_old_balanced_accuracy": (
            validation["full_old"]["balanced_accuracy"]
        ),
        "valid_crop_accuracy": validation["crop"]["accuracy"],
        "valid_crop_balanced_accuracy": (
            validation["crop"]["balanced_accuracy"]
        ),
        "valid_crop_macro_f1": validation["crop"]["macro_f1"],
        "valid_crop_roc_auc_fake": validation["crop"]["roc_auc_fake"],
        "valid_crop_ff_balanced_accuracy": (
            validation["crop_ff"]["balanced_accuracy"]
        ),
        "valid_crop_old_balanced_accuracy": (
            validation["crop_old"]["balanced_accuracy"]
        ),
        "valid_crop_coverage": validation["crop_coverage"],
        "valid_pair_ranking_accuracy_full": (
            validation["validation_pair_ranking_accuracy_full"]
        ),
        "valid_pair_ranking_accuracy_crop": (
            validation["validation_pair_ranking_accuracy_crop"]
        ),
    }
    for view in ("full", "crop"):
        for source, metrics in validation[f"per_source_{view}"].items():
            row[f"valid_{view}_{source}_accuracy"] = metrics["accuracy"]
            row[f"valid_{view}_{source}_fake_recall"] = metrics["fake_recall"]
            row[f"valid_{view}_{source}_real_recall"] = metrics["real_recall"]
    return row


def write_history(rows):
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row
    ))
    with HISTORY.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_smoke_test(model, optimizer, scaler, loaders, pair_summary):
    train_loader, _, train_pair_loader, _ = loaders
    model.train()
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize(DEVICE)
    started = time.perf_counter()
    pair_iterator = iter(train_pair_loader)
    metrics = []
    for index, batch in enumerate(train_loader):
        try:
            pair_batch = next(pair_iterator)
        except StopIteration:
            pair_iterator = iter(train_pair_loader)
            pair_batch = next(pair_iterator)
        metrics.append(
            train_step(
                model,
                optimizer,
                scaler,
                nn.CrossEntropyLoss(),
                nn.MarginRankingLoss(margin=PAIR_MARGIN),
                batch,
                pair_batch,
            )
        )
        if index == 1:
            break
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - started
    peak_memory = (
        torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)
        if DEVICE.type == "cuda" else None
    )
    print(json.dumps({
        "status": "smoke_test_passed",
        "device": str(DEVICE),
        "steps": len(metrics),
        "mean_step_seconds": elapsed / max(len(metrics), 1),
        "peak_cuda_memory_gib": peak_memory,
        "pair_summary": pair_summary,
        "mean_loss": float(np.mean([m["loss"] for m in metrics])),
        "pair_loss_averaging": "0.5 * (full_rank_loss + crop_rank_loss)",
        "checkpoint_written": False,
    }, indent=2))


def train(model, optimizer, scaler, loaders, records, pair_summaries):
    if any(path.exists() for path in (BEST_MODEL, HISTORY, EVALUATION)):
        raise FileExistsError(
            "Experiment 10 outputs already exist; refusing to overwrite them."
        )
    train_loader, valid_loader, train_pair_loader, valid_pair_loader = loaders
    history = []
    best_score = -1.0
    best_metrics = None
    best_epoch = None
    epochs_without_improvement = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        totals = Counter()
        pair_iterator = iter(train_pair_loader)
        for batch in train_loader:
            try:
                pair_batch = next(pair_iterator)
            except StopIteration:
                pair_iterator = iter(train_pair_loader)
                pair_batch = next(pair_iterator)
            step = train_step(
                model,
                optimizer,
                scaler,
                nn.CrossEntropyLoss(),
                nn.MarginRankingLoss(margin=PAIR_MARGIN),
                batch,
                pair_batch,
            )
            batch_size = len(batch[2])
            for key in (
                "loss",
                "classification_loss",
                "pair_loss",
                "pair_loss_full",
                "pair_loss_crop",
            ):
                totals[key] += step[key] * batch_size
            totals["correct"] += step["correct"]
            totals["view_count"] += step["view_count"]
        train_metrics = {
            key: totals[key] / len(records["train"])
            for key in (
                "loss",
                "classification_loss",
                "pair_loss",
                "pair_loss_full",
                "pair_loss_crop",
            )
        }
        train_metrics["accuracy"] = (
            totals["correct"] / totals["view_count"]
        )
        validation = run_validation(
            model,
            valid_loader,
            records["valid"],
            valid_pair_loader,
        )
        score = selection_score(validation)
        row = make_history_row(epoch, train_metrics, validation)
        row["selection_score"] = score
        history.append(row)
        write_history(history)
        print(
            f"Epoch {epoch}/{EPOCHS}: "
            f"train_loss={train_metrics['loss']:.4f}, "
            f"val_loss={validation['validation_loss']:.4f}, "
            f"FF_full_BAcc={validation['full_ff']['balanced_accuracy']:.2%}, "
            f"FF_full_real_recall={validation['full_ff']['real_recall']:.2%}, "
            f"FF_crop_BAcc={validation['crop_ff']['balanced_accuracy']:.2%}, "
            f"old_full_BAcc={validation['full_old']['balanced_accuracy']:.2%}, "
            f"score={score:.4f}"
        )

        if score > best_score + MIN_DELTA:
            best_score = score
            best_metrics = validation
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_to_idx": CLASS_TO_IDX,
                "epoch": epoch,
                "parent_checkpoint": str(START_MODEL.relative_to(ROOT)),
                "pair_alignment": "component_first_source_sampled_frame_ordinal",
                "pair_loss_views": ["full_frame", "current_yunet_crop"],
                "pair_loss_average": 0.5,
                "pair_weight": PAIR_WEIGHT,
                "pair_margin": PAIR_MARGIN,
                "seed": SEED,
                "selection_score": float(score),
                "validation_metrics": validation,
            }, BEST_MODEL)
        elif best_score >= 0:
            epochs_without_improvement += 1
        if (
            best_score >= 0
            and epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        ):
            print("Early stopping: validation selection score did not improve.")
            break

    payload = {
        "experiment": 10,
        "class_to_idx": CLASS_TO_IDX,
        "checkpoint": str(BEST_MODEL.relative_to(ROOT)) if best_epoch else None,
        "selected_epoch": best_epoch,
        "selection_rule": (
            "Maximize FF-C23 full-frame balanced accuracy, subject to "
            "FF-C23 crop BAcc >= 0.6899 and multigenerator full BAcc >= 0.87."
        ),
        "acceptance_criteria": {
            "ff_full_bacc_min": FF_FULL_BACC_MIN,
            "ff_full_fake_recall_min": FF_FULL_FAKE_RECALL_MIN,
            "ff_full_real_recall_min": FF_FULL_REAL_RECALL_MIN,
            "ff_crop_bacc_min": FF_CROP_BACC_MIN,
            "multigenerator_full_bacc_min": OLD_FULL_BACC_MIN,
        },
        "acceptance_checks": (
            acceptance_result(best_metrics) if best_metrics else None
        ),
        "accepted": (
            all(acceptance_result(best_metrics).values())
            if best_metrics else False
        ),
        "pair_summaries": pair_summaries,
        "validation_metrics": best_metrics,
        "validation_limitations": (
            "The E9 development validation set was previously used for "
            "E9 checkpoint selection and is not an independent final test."
        ),
    }
    with EVALUATION.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    if best_epoch is None:
        raise RuntimeError(
            "No checkpoint met the validation guardrails; E9 remains unchanged."
        )
    print(f"Experiment 10 checkpoint saved: {BEST_MODEL}")
    print(f"Experiment 10 evaluation saved: {EVALUATION}")


def main():
    parser = argparse.ArgumentParser(
        description="Train Experiment 10 with corrected paired-view supervision."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run two optimizer steps without writing model or history files.",
    )
    mode.add_argument(
        "--train",
        action="store_true",
        help="Run the full Experiment 10 training job.",
    )
    args = parser.parse_args()

    seed_everything(SEED)
    (
        train_records,
        valid_records,
        train_pairs,
        valid_pairs,
        train_pair_summary,
        valid_pair_summary,
    ) = prepare_data()
    loaders = make_loaders(
        train_records, valid_records, train_pairs, valid_pairs
    )
    model = load_model()
    optimizer = torch.optim.AdamW([
        {
            "params": [
                parameter for parameter in model.features.parameters()
                if parameter.requires_grad
            ],
            "lr": 2e-6,
        },
        {
            "params": model.classifier.parameters(),
            "lr": 2e-5,
        },
    ])
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda"),
    )
    print(f"Device: {DEVICE}")
    print(f"Training records: {len(train_records)}")
    print(f"Validation records: {len(valid_records)}")
    print(f"Train pair summary: {train_pair_summary}")
    print(f"Validation pair summary: {valid_pair_summary}")

    if args.smoke_test:
        run_smoke_test(
            model,
            optimizer,
            scaler,
            loaders,
            train_pair_summary,
        )
        return
    train(
        model,
        optimizer,
        scaler,
        loaders,
        {"train": train_records, "valid": valid_records},
        {
            "train": train_pair_summary,
            "validation": valid_pair_summary,
        },
    )


if __name__ == "__main__":
    main()
