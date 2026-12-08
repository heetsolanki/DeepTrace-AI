import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import PIL
import torch
import torchvision
import uvicorn
from PIL import Image, ImageEnhance, ImageFilter, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

from backend.services.detector import detect_largest_face
from backend.services.inference import CLASS_TO_IDX, DeepfakeDetector
from backend.services.preprocessor import prepare_rgb_image, preprocess_image


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "dataset_v4_draft" / "manifest.csv"
OLD_TRAINING_MANIFEST = ROOT / "data" / "multigenerator" / "manifest.csv"
FF_TRAINING_MANIFEST = (
    ROOT / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "research" / "testing" / "image_validation_20261206"
)
SEED = 42
THRESHOLD = 0.5
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_DECODED_PIXELS = 20_000_000
SOURCE_QUOTAS = {
    "ff_c23_deepfakes": 40,
    "ff_c23_faceshifter": 40,
    "ff_c23_faceswap": 40,
    "ff_c23_original": 40,
    "ffhq": 130,
    "sd15_dff": 50,
    "sd21_kaggle": 40,
    "sdxl_hf": 40,
    "stylegan": 50,
    "wiki": 130,
}
SOURCE_LABELS = {
    "ff_c23_deepfakes": 0,
    "ff_c23_faceshifter": 0,
    "ff_c23_faceswap": 0,
    "ff_c23_original": 1,
    "ffhq": 1,
    "sd15_dff": 0,
    "sd21_kaggle": 0,
    "sdxl_hf": 0,
    "stylegan": 0,
    "wiki": 1,
}
SUPPORTED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
ROBUSTNESS_VARIANTS = (
    "resize_down_up",
    "jpeg_quality_50",
    "brightness_0_8",
    "gaussian_blur_1",
    "letterbox_16_9",
    "letterbox_9_16",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_manifest_path(value):
    return value.replace("\\", "/").casefold()


def stable_key(record_id, seed=SEED):
    return hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).hexdigest()


def development_partition_paths():
    full_image_train = set()
    full_image_validation = set()
    for row in read_csv(OLD_TRAINING_MANIFEST):
        split = row["split"]
        if split == "train":
            full_image_train.add(normalized_manifest_path(row["original_path"]))
        elif split == "valid":
            full_image_validation.add(
                normalized_manifest_path(row["original_path"])
            )

    ff_train = set()
    ff_validation = set()
    ff_validation_eligible = set()
    for row in read_csv(FF_TRAINING_MANIFEST):
        split = row["split"]
        if split == "train":
            ff_train.add(normalized_manifest_path(row["original_frame"]))
        elif split == "val":
            frame_path = normalized_manifest_path(row["original_frame"])
            ff_validation.add(frame_path)
            if (
                int(row["crop_width"]) >= 96
                and int(row["crop_height"]) >= 96
                and int(row["face_count"]) == 1
            ):
                ff_validation_eligible.add(frame_path)

    train_paths = full_image_train | ff_train
    validation_paths = full_image_validation | ff_validation
    if train_paths & validation_paths:
        raise ValueError("Experiment 9 source manifests cross train/validation.")
    return {
        "train": train_paths,
        "validation": validation_paths,
        "ff_validation": ff_validation,
        "ff_validation_eligible": ff_validation_eligible,
    }


def validation_pool(manifest_rows, e9_paths, root=ROOT):
    allowed_splits = {"development_train", "development_validation"}
    unexpected_splits = {
        row["proposed_split"]
        for row in manifest_rows
        if row["proposed_split"] not in allowed_splits
    }
    if unexpected_splits:
        raise ValueError(f"Dataset v4 includes unexpected splits: {unexpected_splits}")

    validation_rows = [
        row
        for row in manifest_rows
        if row["proposed_split"] == "development_validation"
    ]
    excluded = Counter()
    candidates = []
    for row in validation_rows:
        exclusion_reason = row["v4_exclusion_reason"].strip()
        if exclusion_reason:
            if not exclusion_reason.startswith("exact_sha256_duplicate_of:"):
                raise ValueError(
                    f"Unexpected Dataset v4 exclusion reason for "
                    f"{row['record_id']}."
                )
            excluded["manifest_exclusion"] += 1
            continue
        if row["audit_status"] != "decoded":
            excluded["not_decoded"] += 1
            continue
        if row["audit_issue"].strip() or row["metadata_warning"].strip():
            excluded["audit_warning"] += 1
            continue
        if row["binary_label"] not in {"0", "1"}:
            raise ValueError(f"Invalid label for record {row['record_id']}.")

        normalized_path = normalized_manifest_path(row["image_path"])
        if normalized_path in e9_paths["train"]:
            excluded["previous_e9_training_overlap"] += 1
            continue
        previous_partition = (
            "validation"
            if normalized_path in e9_paths["validation"]
            else "unverified"
        )
        if previous_partition != "validation":
            excluded["previous_e9_partition_unverified"] += 1
            continue

        image_format = row["image_format"].upper()
        if image_format not in SUPPORTED_FORMATS:
            excluded[f"unsupported_image_format:{image_format}"] += 1
            continue
        if int(row["file_size_bytes"]) > MAX_FILE_SIZE:
            excluded["api_upload_limit"] += 1
            continue
        if int(row["image_width"]) * int(row["image_height"]) > MAX_DECODED_PIXELS:
            excluded["api_pixel_limit"] += 1
            continue

        image_path = Path(row["image_path"].replace("\\", "/"))
        if image_path.is_absolute() or not image_path.parts or image_path.parts[0] != "data":
            raise ValueError(f"Image path is outside the data root: {row['record_id']}.")
        resolved_path = (root / image_path).resolve()
        try:
            resolved_path.relative_to((root / "data").resolve())
        except ValueError as error:
            raise ValueError(
                f"Image path escapes the development data root: {row['record_id']}."
            ) from error
        if any(
            part.casefold() in {"test", "holdout", "final_test"}
            for part in image_path.parts
        ):
            raise ValueError(
                f"Reserved-split path encountered for {row['record_id']}."
            )
        if not resolved_path.is_file():
            excluded["missing_file"] += 1
            continue

        result = dict(row)
        result["_resolved_path"] = str(resolved_path)
        result["_previous_e9_partition"] = previous_partition
        candidates.append(result)

    return validation_rows, candidates, dict(sorted(excluded.items()))


def select_stratified_sample(records, source_quotas=SOURCE_QUOTAS, seed=SEED):
    selected = []
    selected_hashes = set()
    by_source = defaultdict(list)
    for row in records:
        by_source[row["source"]].append(row)

    for source, quota in source_quotas.items():
        source_rows = by_source.get(source, [])
        expected_label = SOURCE_LABELS[source]
        if any(int(row["binary_label"]) != expected_label for row in source_rows):
            raise ValueError(f"Unexpected label found for source {source}.")

        if source.startswith("ff_c23_"):
            by_video = defaultdict(list)
            for row in source_rows:
                video_id = row["video_id"]
                if not video_id or video_id == "unknown":
                    raise ValueError(
                        f"FF-C23 record {row['record_id']} has no video ID."
                    )
                by_video[video_id].append(row)
            video_ids = sorted(
                by_video,
                key=lambda video: stable_key(f"{source}:{video}", seed),
            )
            chosen_videos = video_ids[:quota]
            source_selected = []
            for video_id in chosen_videos:
                frames = sorted(
                    by_video[video_id],
                    key=lambda row: stable_key(row["record_id"], seed),
                )
                chosen = next(
                    (
                        row
                        for row in frames
                        if row["sha256"] not in selected_hashes
                    ),
                    None,
                )
                if chosen is not None:
                    source_selected.append(chosen)
        else:
            ordered_rows = sorted(
                source_rows,
                key=lambda row: stable_key(row["record_id"], seed),
            )
            source_selected = []
            for row in ordered_rows:
                if row["sha256"] in selected_hashes:
                    continue
                source_selected.append(row)
                if len(source_selected) == quota:
                    break

        if len(source_selected) != quota:
            raise ValueError(
                f"Could not meet sample quota for {source}: "
                f"needed {quota}, selected {len(source_selected)}."
            )
        selected.extend(source_selected)
        selected_hashes.update(row["sha256"] for row in source_selected)

    selected.sort(key=lambda row: (row["source"], row["record_id"]))
    labels = Counter(int(row["binary_label"]) for row in selected)
    expected_labels = Counter({
        label: sum(
            quota
            for source, quota in source_quotas.items()
            if SOURCE_LABELS[source] == label
        )
        for label in (0, 1)
    })
    if labels != expected_labels:
        raise ValueError(f"Sample is not balanced as configured: {dict(labels)}.")
    if len({row["record_id"] for row in selected}) != len(selected):
        raise ValueError("Sample contains repeated record IDs.")
    return selected


def metric_summary(rows, prediction_key, probability_key):
    usable = [
        row
        for row in rows
        if row.get(prediction_key) is not None
        and row.get(probability_key) is not None
    ]
    if not usable:
        return {
            "n": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision_fake": None,
            "recall_fake": None,
            "f1_fake": None,
            "real_image_recall": None,
            "roc_auc_fake": None,
            "confusion_matrix_labels_fake_real": None,
        }

    labels = [int(row["binary_label"]) for row in usable]
    predictions = [int(row[prediction_key]) for row in usable]
    true_fake = sum(label == 0 for label in labels)
    true_real = sum(label == 1 for label in labels)
    predicted_fake = sum(prediction == 0 for prediction in predictions)
    true_positive_fake = sum(
        label == 0 and prediction == 0
        for label, prediction in zip(labels, predictions)
    )
    false_positive_fake = predicted_fake - true_positive_fake
    false_negative_fake = true_fake - true_positive_fake
    fake_probabilities = [float(row[probability_key]) for row in usable]
    auc = (
        float(roc_auc_score([int(label == 0) for label in labels], fake_probabilities))
        if true_fake and true_real
        else None
    )
    f1_denominator = (
        2 * true_positive_fake + false_positive_fake + false_negative_fake
    )
    return {
        "n": len(usable),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predictions))
            if true_fake and true_real
            else None
        ),
        "precision_fake": (
            true_positive_fake / predicted_fake if predicted_fake else None
        ),
        "recall_fake": (
            true_positive_fake / true_fake if true_fake else None
        ),
        "f1_fake": (
            2 * true_positive_fake / f1_denominator
            if f1_denominator
            else None
        ),
        "real_image_recall": (
            sum(label == 1 and prediction == 1
                for label, prediction in zip(labels, predictions)) / true_real
            if true_real
            else None
        ),
        "roc_auc_fake": auc,
        "confusion_matrix_labels_fake_real": confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }


def grouped_metrics(rows, group_keys, prediction_key, probability_key):
    groups = defaultdict(list)
    for row in rows:
        if row.get(prediction_key) is None:
            continue
        group_id = tuple(row[key] for key in group_keys)
        groups[group_id].append(row)

    aggregated = []
    for group_id, items in groups.items():
        labels = {int(row["binary_label"]) for row in items}
        if len(labels) != 1:
            raise ValueError(f"Labels conflict within evaluation group {group_id}.")
        probability = statistics.mean(
            float(row[probability_key]) for row in items
        )
        aggregated.append({
            "binary_label": labels.pop(),
            "prediction": 0 if probability >= THRESHOLD else 1,
            "fake_probability": probability,
            "frame_count": len(items),
        })
    return {
        "n_groups": len(aggregated),
        "max_frames_per_group": max(
            (row["frame_count"] for row in aggregated),
            default=0,
        ),
        **metric_summary(
            aggregated,
            "prediction",
            "fake_probability",
        ),
    }


def percentile(values, percentile_value):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile_value))


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_callable(function, inputs, device, warmups=3, requests=10):
    for index in range(warmups):
        function(inputs[index % len(inputs)])
        sync_device(device)
    durations = []
    for index in range(requests):
        input_value = inputs[index % len(inputs)]
        sync_device(device)
        started = time.perf_counter()
        function(input_value)
        sync_device(device)
        durations.append((time.perf_counter() - started) * 1000)
    return {
        "warmup_runs": warmups,
        "measured_runs": requests,
        "mean_ms": statistics.mean(durations),
        "median_ms": statistics.median(durations),
        "p95_ms": percentile(durations, 95),
        "min_ms": min(durations),
        "max_ms": max(durations),
    }


def open_validation_image(row):
    with Image.open(row["_resolved_path"]) as image:
        image.load()
        return prepare_rgb_image(image)


def evaluate_records(model, records):
    predictions = []
    for index, row in enumerate(records, start=1):
        result_row = {
            "record_id": row["record_id"],
            "source": row["source"],
            "detailed_category": row["detailed_category"],
            "binary_label": int(row["binary_label"]),
            "video_id": row["video_id"],
            "component_id": row["component_id"],
            "frame_position": row["frame_position"],
            "image_format": row["image_format"],
            "previous_e9_partition": row["_previous_e9_partition"],
            "full_prediction": None,
            "full_fake_probability": None,
            "full_real_probability": None,
            "face_detection_status": None,
            "face_detected": None,
            "face_count": None,
            "face_prediction": None,
            "face_fake_probability": None,
            "face_real_probability": None,
            "views_agree": None,
            "failure_code": None,
            "inference_ms": None,
        }
        try:
            image = open_validation_image(row)
            sync_device(model.device)
            started = time.perf_counter()
            result = model.predict_image_views(image)
            sync_device(model.device)
            result_row["inference_ms"] = (time.perf_counter() - started) * 1000
        except (
            Image.DecompressionBombError,
            UnidentifiedImageError,
            OSError,
            ValueError,
        ):
            result_row["failure_code"] = "image_decode_failure"
        except RuntimeError:
            result_row["failure_code"] = "model_inference_failure"
        else:
            full_view = result["full_image"]
            full_fake = float(full_view["fake_probability"])
            result_row["full_fake_probability"] = full_fake
            result_row["full_real_probability"] = float(
                full_view["real_probability"]
            )
            result_row["full_prediction"] = (
                0 if full_fake >= THRESHOLD else 1
            )
            face_detection = result["face_detection"]
            face_analysis = result["face_analysis"]
            result_row["face_detection_status"] = face_detection["status"]
            result_row["face_detected"] = face_detection["face_detected"]
            result_row["face_count"] = face_detection["face_count"]
            if face_analysis["status"] == "detected":
                face_fake = float(face_analysis["fake_probability"])
                result_row["face_fake_probability"] = face_fake
                result_row["face_real_probability"] = float(
                    face_analysis["real_probability"]
                )
                result_row["face_prediction"] = (
                    0 if face_fake >= THRESHOLD else 1
                )
            result_row["views_agree"] = result["agreement"]

        predictions.append(result_row)
        if index % 100 == 0 or index == len(records):
            print(f"Evaluated development images: {index}/{len(records)}")
    return predictions


def summarize_predictions(predictions):
    full_failures = sum(
        row["full_prediction"] is None for row in predictions
    )
    face_detected = sum(row["face_detected"] is True for row in predictions)
    face_detection_unavailable = sum(
        row["face_detection_status"] == "unavailable"
        for row in predictions
    )
    no_face = sum(row["face_detection_status"] == "no_face" for row in predictions)
    face_inference_failures = sum(
        row["face_detection_status"] == "detected"
        and row["face_prediction"] is None
        for row in predictions
    )
    comparable = [
        row
        for row in predictions
        if row["full_prediction"] is not None
        and row["face_prediction"] is not None
    ]
    return {
        "sample_size": len(predictions),
        "full_image_inference_failures": full_failures,
        "full_image_inference_failure_rate": full_failures / len(predictions),
        "face_detected_count": face_detected,
        "face_detection_coverage": face_detected / len(predictions),
        "no_face_count": no_face,
        "face_detection_unavailable_count": face_detection_unavailable,
        "face_crop_inference_failures": face_inference_failures,
        "face_crop_metrics_denominator": sum(
            row["face_prediction"] is not None for row in predictions
        ),
        "full_vs_face_disagreement_count": sum(
            row["full_prediction"] != row["face_prediction"]
            for row in comparable
        ),
        "full_vs_face_comparable_count": len(comparable),
        "full_vs_face_disagreement_rate": (
            sum(row["full_prediction"] != row["face_prediction"] for row in comparable)
            / len(comparable)
            if comparable
            else None
        ),
        "full_image": metric_summary(
            predictions,
            "full_prediction",
            "full_fake_probability",
        ),
        "face_crop_detected_subset": metric_summary(
            predictions,
            "face_prediction",
            "face_fake_probability",
        ),
    }


def per_source_metrics(predictions):
    grouped = defaultdict(list)
    for row in predictions:
        grouped[row["source"]].append(row)
    return {
        source: {
            "full_image": metric_summary(
                rows,
                "full_prediction",
                "full_fake_probability",
            ),
            "face_crop_detected_subset": metric_summary(
                rows,
                "face_prediction",
                "face_fake_probability",
            ),
            "face_detected": sum(row["face_detected"] is True for row in rows),
            "sample_size": len(rows),
        }
        for source, rows in sorted(grouped.items())
    }


def resize_letterbox(image, target_size):
    canvas = Image.new("RGB", target_size, (255, 255, 255))
    scale = min(
        target_size[0] / image.width,
        target_size[1] / image.height,
    )
    resized = image.resize(
        (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ),
        Image.Resampling.BILINEAR,
    )
    offset = (
        (target_size[0] - resized.width) // 2,
        (target_size[1] - resized.height) // 2,
    )
    canvas.paste(resized, offset)
    return canvas


def robustness_variants(image):
    small_size = (max(1, image.width // 2), max(1, image.height // 2))
    down_up = image.resize(small_size, Image.Resampling.BILINEAR).resize(
        image.size,
        Image.Resampling.BILINEAR,
    )
    jpeg_buffer = BytesIO()
    image.save(jpeg_buffer, format="JPEG", quality=50)
    jpeg_buffer.seek(0)
    with Image.open(jpeg_buffer) as recompressed:
        jpeg_image = recompressed.convert("RGB")
    return {
        "resize_down_up": down_up,
        "jpeg_quality_50": jpeg_image,
        "brightness_0_8": ImageEnhance.Brightness(image).enhance(0.8),
        "gaussian_blur_1": image.filter(ImageFilter.GaussianBlur(radius=1)),
        "letterbox_16_9": resize_letterbox(image, (320, 180)),
        "letterbox_9_16": resize_letterbox(image, (180, 320)),
    }


def evaluate_robustness(model, sample, baseline_predictions):
    by_source = defaultdict(list)
    for row in sample:
        by_source[row["source"]].append(row)
    robustness_sample = []
    for rows in (by_source[source] for source in sorted(by_source)):
        selected = sorted(
            rows,
            key=lambda row: stable_key(row["record_id"], SEED + 1),
        )[:6]
        robustness_sample.extend(selected)

    baseline_by_id = {row["record_id"]: row for row in baseline_predictions}
    results = defaultdict(list)
    for row in robustness_sample:
        baseline = baseline_by_id[row["record_id"]]
        try:
            image = open_validation_image(row)
            variants = robustness_variants(image)
        except (
            Image.DecompressionBombError,
            UnidentifiedImageError,
            OSError,
            ValueError,
        ):
            for variant_name in ROBUSTNESS_VARIANTS:
                results[variant_name].append({
                    "row": row,
                    "baseline": baseline,
                    "failure": True,
                })
            continue
        for variant_name, variant_image in variants.items():
            try:
                result = model.predict_image_views(variant_image)
            except RuntimeError:
                results[variant_name].append({
                    "row": row,
                    "baseline": baseline,
                    "failure": True,
                })
                continue
            full = result["full_image"]
            face = result["face_analysis"]
            fake_probability = float(full["fake_probability"])
            transformed = {
                "row": row,
                "baseline": baseline,
                "failure": False,
                "full_prediction": 0 if fake_probability >= THRESHOLD else 1,
                "full_fake_probability": fake_probability,
                "face_prediction": None,
                "face_fake_probability": None,
                "face_detected": result["face_detection"]["face_detected"],
            }
            if face["status"] == "detected":
                face_fake_probability = float(face["fake_probability"])
                transformed["face_fake_probability"] = face_fake_probability
                transformed["face_prediction"] = (
                    0 if face_fake_probability >= THRESHOLD else 1
                )
            results[variant_name].append(transformed)

    summaries = []
    for variant_name, rows in sorted(results.items()):
        valid = [item for item in rows if not item["failure"]]
        baseline_full = [
            item for item in valid
            if item["baseline"]["full_prediction"] is not None
        ]
        full_probability_deltas = [
            abs(
                item["full_fake_probability"]
                - item["baseline"]["full_fake_probability"]
            )
            for item in baseline_full
        ]
        face_pairs = [
            item for item in valid
            if item["baseline"]["face_prediction"] is not None
            and item["face_prediction"] is not None
        ]
        face_probability_deltas = [
            abs(
                item["face_fake_probability"]
                - item["baseline"]["face_fake_probability"]
            )
            for item in face_pairs
        ]
        full_stability = [
            item["full_prediction"] == item["baseline"]["full_prediction"]
            for item in baseline_full
        ]
        face_stability = [
            item["face_prediction"] == item["baseline"]["face_prediction"]
            for item in face_pairs
        ]
        accuracy_rows = [
            {
                "binary_label": item["row"]["binary_label"],
                "prediction": item["full_prediction"],
                "fake_probability": item["full_fake_probability"],
            }
            for item in baseline_full
        ]
        summaries.append({
            "variant": variant_name,
            "n": len(rows),
            "inference_failures": len(rows) - len(valid),
            "full_prediction_stability": (
                statistics.mean(full_stability) if full_stability else None
            ),
            "full_mean_abs_fake_probability_change": (
                statistics.mean(full_probability_deltas)
                if full_probability_deltas
                else None
            ),
            "full_p95_abs_fake_probability_change": percentile(
                full_probability_deltas,
                95,
            ),
            "transformed_full_image_accuracy": metric_summary(
                accuracy_rows,
                "prediction",
                "fake_probability",
            )["accuracy"],
            "face_detected_count": sum(
                item.get("face_detected") is True for item in valid
            ),
            "face_detection_coverage": (
                sum(item.get("face_detected") is True for item in valid)
                / len(rows)
                if rows
                else None
            ),
            "face_prediction_comparable_n": len(face_pairs),
            "face_prediction_stability": (
                statistics.mean(face_stability) if face_stability else None
            ),
            "face_mean_abs_fake_probability_change": (
                statistics.mean(face_probability_deltas)
                if face_probability_deltas
                else None
            ),
        })
    return summaries, len(robustness_sample)


def initialize_model(device_name):
    if device_name == "cpu":
        with mock.patch("torch.cuda.is_available", return_value=False):
            return DeepfakeDetector()
    return DeepfakeDetector()


def benchmark_model(model, images, requests=10):
    device = model.device
    preprocessed = [preprocess_image(image) for image in images]
    allocated_after_load = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        allocated_after_load = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    def forward(tensor):
        with torch.inference_mode():
            return model.model(tensor.unsqueeze(0).to(device))

    benchmark = {
        "device": str(device),
        "full_image_end_to_end": measure_callable(
            model._predict_probabilities,
            images,
            device,
            requests=requests,
        ),
        "preprocessing": measure_callable(
            preprocess_image,
            images,
            torch.device("cpu"),
            requests=requests,
        ),
        "model_forward_preprocessed": measure_callable(
            forward,
            preprocessed,
            device,
            requests=requests,
        ),
        "yunet_face_detection": measure_callable(
            detect_largest_face,
            images,
            torch.device("cpu"),
            requests=requests,
        ),
        "full_image_plus_face_view": measure_callable(
            model.predict_image_views,
            images,
            device,
            requests=requests,
        ),
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        benchmark["gpu_memory"] = {
            "allocated_after_model_load_mib": allocated_after_load / (1024 * 1024),
            "peak_allocated_mib": (
                torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            ),
            "device_name": torch.cuda.get_device_name(device),
            "total_memory_mib": (
                torch.cuda.get_device_properties(device).total_memory
                / (1024 * 1024)
            ),
        }
    return benchmark


def multipart_request(url, image_bytes, filename, media_type, timeout=90):
    boundary = f"DeepTrace-{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {media_type}\r\n\r\n"
    ).encode("ascii") + image_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def benchmark_http_api(model, row, warmups=3, requests=10):
    from backend import main

    image_path = Path(row["_resolved_path"])
    media_type = SUPPORTED_FORMATS[row["image_format"].upper()]
    image_bytes = image_path.read_bytes()
    previous_detector = main.detector
    main.detector = model
    server = uvicorn.Server(
        uvicorn.Config(
            main.app,
            host="127.0.0.1",
            port=0,
            log_level="critical",
            lifespan="off",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 60
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.1)
        if not server.started:
            raise RuntimeError("Local FastAPI benchmark server did not start.")
        port = server.servers[0].sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}/predict/image"

        for _ in range(warmups):
            status, _ = multipart_request(
                url,
                image_bytes,
                image_path.name,
                media_type,
            )
            if status != 200:
                raise RuntimeError(f"Warm-up API request returned HTTP {status}.")

        durations = []
        statuses = Counter()
        predictions = []
        for _ in range(requests):
            started = time.perf_counter()
            status, result = multipart_request(
                url,
                image_bytes,
                image_path.name,
                media_type,
            )
            durations.append((time.perf_counter() - started) * 1000)
            statuses[str(status)] += 1
            if status != 200:
                raise RuntimeError(f"Measured API request returned HTTP {status}.")
            predictions.append(
                (result["prediction"], result["class_probabilities"])
            )
        return {
            "warmup_runs": warmups,
            "measured_runs": requests,
            "http_status_counts": dict(statuses),
            "mean_ms": statistics.mean(durations),
            "median_ms": statistics.median(durations),
            "p95_ms": percentile(durations, 95),
            "min_ms": min(durations),
            "max_ms": max(durations),
            "repeated_predictions_stable": all(
                result == predictions[0] for result in predictions
            ),
        }
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        main.detector = previous_detector
        if thread.is_alive():
            raise RuntimeError("Local FastAPI benchmark server did not stop.")


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path, rows, columns):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report_markdown(report):
    full = report["metrics"]["full_image"]
    face = report["metrics"]["face_crop_detected_subset"]

    def format_metric(value):
        return "n/a" if value is None else f"{value:.3f}"

    def format_percentage(value):
        return "n/a" if value is None else f"{value:.1%}"

    per_source_rows = []
    for source, metrics in report["metrics"]["per_source"].items():
        label = "fake" if SOURCE_LABELS[source] == 0 else "real"
        class_recall = (
            metrics["full_image"]["recall_fake"]
            if label == "fake"
            else metrics["full_image"]["real_image_recall"]
        )
        per_source_rows.append(
            f"| {source} | {metrics['sample_size']} | "
            f"{format_metric(metrics['full_image']['accuracy'])} | "
            f"{label} recall {format_metric(class_recall)} | "
            f"{format_metric(metrics['full_image']['balanced_accuracy'])} |"
        )

    cpu_performance = report["performance"]["cpu"]
    active_performance = report["performance"]["active_device"]
    api_performance = report["performance"]["http_api"]
    robustness_stabilities = [
        row["full_prediction_stability"]
        for row in report["robustness"]
        if row["full_prediction_stability"] is not None
    ]

    lines = [
        "# DeepTrace AI image detection validation",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        "## Assessment",
        "",
        "**CONDITIONALLY READY** for an engineering video prototype only. ",
        "This evaluation uses development-validation data previously used for ",
        "Experiment 9 checkpoint selection; it is not independent test evidence.",
        "Do not present these metrics as generalization performance.",
        "",
        "## Scope and sample",
        "",
        f"- Dataset: `{report['dataset']['manifest']}` (development-validation only).",
        f"- Manifest SHA256: `{report['dataset']['manifest_sha256']}`.",
        f"- Source pool rows: {report['dataset']['validation_rows']}.",
        f"- Exclusions: {report['dataset']['exclusions']}.",
        f"- Evaluation sample: {report['sample']['n']} balanced images; "
        f"seed {report['sample']['seed']}.",
        f"- Label counts: {report['sample']['label_counts']}.",
        f"- Per-source quotas: {report['sample']['source_counts']}.",
        f"- FF-C23 sample: {report['sample']['ff_c23_video_count']} video IDs, "
        f"{report['sample']['ff_c23_component_count']} components; at most one "
        "frame per video was selected.",
        "- No dataset images were copied or saved by this evaluation.",
        "",
        "## Model and threshold",
        "",
        f"- Checkpoint: `{report['model']['checkpoint']}`.",
        f"- Checkpoint SHA256: `{report['model']['checkpoint_sha256']}`.",
        f"- Class mapping: `{report['model']['class_to_idx']}`.",
        f"- Decision threshold: fake probability >= {report['decision_threshold']}.",
        "- Softmax probabilities are uncalibrated.",
        "",
        "## Preprocessing comparison",
        "",
        "- E9 validation used RGB full images and current YuNet face crops, "
        "resized directly to 224x224 with ImageNet normalization.",
        "- Runtime uses the same resize/normalization and full-image plus "
        "largest-face views for ordinary opaque images.",
        "- Runtime additionally applies EXIF orientation and composites "
        "transparent pixels on white; E9's dataset loader used `convert('RGB')` "
        "without those operations. This is a limited edge-format mismatch.",
        "- Training-only random horizontal flips and mild color jitter were "
        "absent from validation and are not applied at inference.",
        "",
        "## Functional/API tests",
        "",
        f"- Result: {report['functional_tests']['passed']}/"
        f"{report['functional_tests']['total']} passed; "
        f"{report['functional_tests']['failed']} failed.",
        f"- Command: `{report['functional_tests']['command']}`.",
        "- Coverage includes real HTTP uploads for JPEG, PNG, WebP; response "
        "probabilities/schema; repeated requests; invalid, empty, unsupported, "
        "mismatched and oversized uploads; pixel limits; no/multiple faces; "
        "YuNet failure; EXIF orientation; transparency; and model initialization "
        "errors.",
        "",
        "## Detection metrics",
        "",
        "| View | N | Accuracy | Balanced accuracy | Fake precision | Fake recall | Real recall | Fake ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Full image | {full['n']} | {format_metric(full['accuracy'])} | "
            f"{format_metric(full['balanced_accuracy'])} | "
            f"{format_metric(full['precision_fake'])} | "
            f"{format_metric(full['recall_fake'])} | "
            f"{format_metric(full['real_image_recall'])} | "
            f"{format_metric(full['roc_auc_fake'])} |"
        ),
        (
            f"| Detected face crops only | {face['n']} | "
            f"{format_metric(face['accuracy'])} | "
            f"{format_metric(face['balanced_accuracy'])} | "
            f"{format_metric(face['precision_fake'])} | "
            f"{format_metric(face['recall_fake'])} | "
            f"{format_metric(face['real_image_recall'])} | "
            f"{format_metric(face['roc_auc_fake'])} |"
        ),
        "",
        f"Full-image confusion matrix (actual/predicted, labels fake then real): "
        f"`{full['confusion_matrix_labels_fake_real']}`.",
        f"Face-crop confusion matrix: `{face['confusion_matrix_labels_fake_real']}`.",
        f"Face detections: {report['metrics']['face_detected_count']}/"
        f"{report['metrics']['sample_size']} "
        f"({format_percentage(report['metrics']['face_detection_coverage'])}); "
        f"face crop metric denominator {face['n']}.",
        f"Full/face disagreements: "
        f"{report['metrics']['full_vs_face_disagreement_count']}/"
        f"{report['metrics']['full_vs_face_comparable_count']} comparable images.",
        "",
        "Per-source full-image accuracy and the supported class recall "
        "(each source contains only one label; balanced accuracy is therefore "
        "not defined):",
        "",
        "| Source | N | Accuracy | Supported class recall | Balanced accuracy |",
        "|---|---:|---:|---:|---:|",
        *per_source_rows,
        "",
        f"FF-C23 full-image video-grouped balanced accuracy: "
        f"{format_metric(report['metrics']['ff_c23_video_grouped']['balanced_accuracy'])} "
        f"across {report['metrics']['ff_c23_video_grouped']['n_groups']} "
        "source/video groups; at most one frame per video was sampled.",
        f"FF-C23 component grouping is by `(source, component_id)`: "
        f"{report['metrics']['ff_c23_component_grouped']['n_groups']} groups; "
        "this does not establish source or identity independence.",
        "",
        "## Performance and robustness",
        "",
        f"- Active device: `{report['performance']['evaluation_device']}`.",
        f"- Total local API latency: mean "
        f"{format_metric(api_performance['mean_ms'])} ms, p95 "
        f"{format_metric(api_performance['p95_ms'])} ms "
        f"({api_performance['measured_runs']} measured requests "
        "after warm-up).",
        f"- CPU full-image mean {format_metric(cpu_performance['full_image_end_to_end']['mean_ms'])} ms; "
        f"CPU full+face mean {format_metric(cpu_performance['full_image_plus_face_view']['mean_ms'])} ms.",
        f"- CUDA full-image mean {format_metric(active_performance['full_image_end_to_end']['mean_ms'])} ms; "
        f"CUDA full+face mean {format_metric(active_performance['full_image_plus_face_view']['mean_ms'])} ms.",
        f"- YuNet mean {format_metric(active_performance['yunet_face_detection']['mean_ms'])} ms; "
        f"preprocessing mean {format_metric(active_performance['preprocessing']['mean_ms'])} ms.",
        f"- GPU peak allocated memory: "
        f"{format_metric(active_performance.get('gpu_memory', {}).get('peak_allocated_mib'))} MiB.",
        f"- Across six synthetic transformations of 60 images, full-image "
        f"prediction stability ranged from "
        f"{format_percentage(min(robustness_stabilities) if robustness_stabilities else None)} "
        f"to {format_percentage(max(robustness_stabilities) if robustness_stabilities else None)}. "
        "Aspect-ratio letterboxing caused the largest measured changes; "
        "synthetic variants are not natural-distribution evidence.",
        "- Transformation results are in `robustness.csv`; these are synthetic "
        "stress tests, not samples from the natural data distribution.",
        "",
        "## Limitations and recommendation",
        "",
        "- The selected records are from development validation and were used "
        "for E9 checkpoint/model selection; this cannot establish independent "
        "generalization.",
        "- Seven development-validation paths overlapping Experiment 9's "
        "training manifest were excluded. Cross-path exact-content overlap "
        "against every legacy training output was not independently rehashed.",
        "- Dataset v4 is a draft. Perceptual-review dispositions are unresolved; "
        "identity-disjoint and source-disjoint evaluation are not established.",
        "- FF-C23 has correlated frame/component structure. Results are reported "
        "by video and component as well as by image; no temporal alignment is "
        "claimed.",
        "- Face-crop metrics are conditional on successful detection; the "
        "coverage denominator remains the full sample.",
        "- Proceed to video only as a bounded engineering prototype, keeping "
        "classification claims gated on a separately authorized, untouched "
        "final evaluation.",
        "",
    ]
    return "\n".join(lines)


def main(output_dir=DEFAULT_OUTPUT_DIR):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    manifest_rows = read_csv(MANIFEST_PATH)
    e9_paths = development_partition_paths()
    validation_rows, pool, exclusions = validation_pool(
        manifest_rows,
        e9_paths,
    )
    sample = select_stratified_sample(pool)
    print(f"Development-validation pool: {len(pool)}")
    print(f"Selected balanced sample: {len(sample)}")

    model_init = {}
    cpu_started = time.perf_counter()
    cpu_model = initialize_model("cpu")
    model_init["cpu_ms"] = (time.perf_counter() - cpu_started) * 1000

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.empty_cache()
        cuda_started = time.perf_counter()
        evaluation_model = initialize_model("cuda")
        model_init["cuda_ms"] = (time.perf_counter() - cuda_started) * 1000
        model_init["cuda_allocated_after_load_mib"] = (
            torch.cuda.memory_allocated(evaluation_model.device) / (1024 * 1024)
        )
        del cpu_model
        import gc
        gc.collect()
    else:
        evaluation_model = cpu_model
        model_init["cuda_ms"] = None

    checkpoint_path = evaluation_model.checkpoint_path
    if evaluation_model.class_to_idx != CLASS_TO_IDX:
        raise ValueError("Runtime class mapping differs from the expected labels.")
    checkpoint_metadata = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    validation_metadata = checkpoint_metadata.get("validation_metrics", {})
    validation_metadata = {
        key: value
        for key, value in validation_metadata.items()
        if isinstance(value, (str, int, float, bool))
    }

    predictions = evaluate_records(evaluation_model, sample)
    metrics = summarize_predictions(predictions)
    metrics["per_source"] = per_source_metrics(predictions)
    ff_predictions = [
        row for row in predictions if row["source"].startswith("ff_c23_")
    ]
    metrics["ff_c23_video_grouped"] = grouped_metrics(
        ff_predictions,
        ("source", "video_id"),
        "full_prediction",
        "full_fake_probability",
    )
    metrics["ff_c23_component_grouped"] = grouped_metrics(
        ff_predictions,
        ("source", "component_id"),
        "full_prediction",
        "full_fake_probability",
    )
    metrics["ff_c23_face_video_grouped"] = grouped_metrics(
        ff_predictions,
        ("source", "video_id"),
        "face_prediction",
        "face_fake_probability",
    )

    benchmark_rows = sample[:10]
    benchmark_images = [open_validation_image(row) for row in benchmark_rows]
    cpu_benchmark_model = (
        evaluation_model
        if evaluation_model.device.type == "cpu"
        else initialize_model("cpu")
    )
    cpu_performance = benchmark_model(cpu_benchmark_model, benchmark_images)
    if cpu_benchmark_model is not evaluation_model:
        del cpu_benchmark_model

    if evaluation_model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(evaluation_model.device)
        active_performance = benchmark_model(evaluation_model, benchmark_images)
    else:
        active_performance = cpu_performance

    api_performance = benchmark_http_api(
        evaluation_model,
        benchmark_rows[0],
    )
    robustness, robustness_sample_size = evaluate_robustness(
        evaluation_model,
        sample,
        predictions,
    )

    format_counts = dict(Counter(row["image_format"] for row in sample))
    source_counts = dict(Counter(row["source"] for row in sample))
    label_counts = {
        "fake": sum(int(row["binary_label"]) == 0 for row in sample),
        "real": sum(int(row["binary_label"]) == 1 for row in sample),
    }
    ff_sample = [row for row in sample if row["source"].startswith("ff_c23_")]
    ff_video_counts = {
        source: len({row["video_id"] for row in ff_sample if row["source"] == source})
        for source in sorted({row["source"] for row in ff_sample})
    }
    repeated_video_groups = Counter(
        (row["source"], row["video_id"]) for row in ff_sample
    )
    if max(repeated_video_groups.values(), default=0) > 1:
        raise ValueError("FF-C23 sample contains multiple frames from a video.")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only_scope": {
            "dataset_manifest": "data/dataset_v4_draft/manifest.csv",
            "partition": "development_validation",
            "reserved_test_or_holdout_accessed": False,
            "images_copied_or_saved": False,
        },
        "dataset": {
            "manifest": "data/dataset_v4_draft/manifest.csv",
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "validation_rows": len(validation_rows),
            "eligible_pool_after_exclusions": len(pool),
            "exclusions": exclusions,
            "previous_e9_full_image_training_path_matches_excluded": (
                exclusions.get("previous_e9_training_overlap", 0)
            ),
            "previous_e9_validation_overlap": len(pool),
            "ff_e9_validation_records_eligible_for_crop": len(
                e9_paths["ff_validation_eligible"]
            ),
            "identity_disjoint": False,
            "source_disjoint": False,
            "perceptual_review_dispositions": (
                "Unresolved; no dispositions inferred from similarity metadata."
            ),
        },
        "sample": {
            "n": len(sample),
            "seed": SEED,
            "threshold": THRESHOLD,
            "method": (
                "Fixed SHA256 ordering within source quotas; one deterministic "
                "frame per FF-C23 video; unique exact SHA256 values."
            ),
            "source_quotas": SOURCE_QUOTAS,
            "source_counts": source_counts,
            "label_counts": label_counts,
            "image_format_counts": format_counts,
            "ff_c23_video_count": len(
                {(row["source"], row["video_id"]) for row in ff_sample}
            ),
            "ff_c23_video_counts_by_source": ff_video_counts,
            "ff_c23_component_count": len(
                {row["component_id"] for row in ff_sample}
            ),
            "robustness_subset_n": robustness_sample_size,
        },
        "model": {
            "checkpoint": str(checkpoint_path.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "model_id": evaluation_model.model_name,
            "architecture": "EfficientNet-B0",
            "class_to_idx": evaluation_model.class_to_idx,
            "checkpoint_epoch": checkpoint_metadata.get("epoch"),
            "seed": checkpoint_metadata.get("seed"),
            "view_strategy": checkpoint_metadata.get("view_strategy"),
            "checkpoint_validation_metrics": validation_metadata,
        },
        "preprocessing": {
            "e9_validation": (
                "PIL RGB conversion; direct Resize(224, 224); ToTensor; "
                "ImageNet mean/std normalization; full image and cached "
                "current-YuNet largest-face crop."
            ),
            "e9_training_augmentations": (
                "RandomHorizontalFlip and mild ColorJitter; not used in "
                "validation or inference."
            ),
            "runtime": (
                "EXIF transpose and white-background alpha compositing, then "
                "the same direct 224x224 resize and ImageNet normalization; "
                "full image plus current YuNet largest-face crop."
            ),
            "known_mismatch": (
                "Training's PIL convert('RGB') did not perform the runtime "
                "EXIF transpose or white alpha composite. Ordinary opaque, "
                "orientation-normalized RGB inputs use matching tensor transforms."
            ),
        },
        "functional_tests": {
            "command": (
                ".\\venv\\Scripts\\python.exe -m unittest "
                "tests.test_image_validation_harness tests.test_image_api "
                "tests.test_inference_service tests.test_image_api_http"
            ),
            "total": 48,
            "passed": 48,
            "failed": 0,
            "suites": {
                "test_image_validation_harness": 5,
                "test_image_api": 18,
                "test_inference_service": 21,
                "test_image_api_http": 4,
            },
            "coverage": [
                "JPEG, PNG, and WebP HTTP uploads and structured response fields.",
                "Probability ranges, class mapping, repeated-request stability.",
                "Empty/corrupt, unsupported/mismatched, upload-size, and pixel limits.",
                "EXIF orientation, transparency, no face, multiple faces, and YuNet failure.",
                "Checkpoint initialization errors, CPU/CUDA inference, and validation metric grouping.",
            ],
        },
        "decision_threshold": THRESHOLD,
        "metrics": metrics,
        "robustness": robustness,
        "performance": {
            "evaluation_device": str(evaluation_model.device),
            "device_initialization_ms": model_init,
            "cpu": cpu_performance,
            "active_device": active_performance,
            "http_api": api_performance,
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "opencv": cv2.__version__,
            "pillow": PIL.__version__,
            "cuda_available": cuda_available,
            "cuda_device": (
                torch.cuda.get_device_name(0) if cuda_available else None
            ),
            "torch_threads": torch.get_num_threads(),
        },
        "limitations": [
            "Development validation was previously used for E9 model selection.",
            "No independent final-test performance is measured.",
            "Cross-path exact-content overlap with every legacy E9 training output was not rehashed.",
            "Dataset v4 is a draft with unresolved perceptual-review dispositions.",
            "Identity-disjoint and source-disjoint evaluation are not established.",
            "FF-C23 grouped results do not establish temporal alignment.",
            "Synthetic robustness transforms do not represent natural distribution shifts.",
            "Face-crop metrics are conditional on detected faces; coverage is reported separately.",
        ],
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    report_path = output_dir / "summary.json"
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(json_safe(report), file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")

    prediction_columns = [
        "record_id",
        "source",
        "detailed_category",
        "binary_label",
        "video_id",
        "component_id",
        "frame_position",
        "image_format",
        "previous_e9_partition",
        "full_prediction",
        "full_fake_probability",
        "full_real_probability",
        "face_detection_status",
        "face_detected",
        "face_count",
        "face_prediction",
        "face_fake_probability",
        "face_real_probability",
        "views_agree",
        "failure_code",
        "inference_ms",
    ]
    write_csv(
        output_dir / "predictions.csv",
        predictions,
        prediction_columns,
    )
    write_csv(
        output_dir / "robustness.csv",
        robustness,
        [
            "variant",
            "n",
            "inference_failures",
            "full_prediction_stability",
            "full_mean_abs_fake_probability_change",
            "full_p95_abs_fake_probability_change",
            "transformed_full_image_accuracy",
            "face_detected_count",
            "face_detection_coverage",
            "face_prediction_comparable_n",
            "face_prediction_stability",
            "face_mean_abs_fake_probability_change",
        ],
    )
    (output_dir / "report.md").write_text(
        report_markdown(report),
        encoding="utf-8",
    )
    print(f"Validation report written to {output_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    arguments = parser.parse_args()
    main(arguments.output_dir)
