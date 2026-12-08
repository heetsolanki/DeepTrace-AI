"""Replay the saved December 6 development sample and check E9 input parity."""

import json
import os
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

from backend.services.detector import detect_largest_face, extract_face
from backend.services.inference import DeepfakeDetector
from backend.services.preprocessor import preprocess_image
from research.testing import validate_image_backend as validation
from research.train_experiment9 import VALID_TRANSFORM, cache_path_for


def compare_ff_inputs(sample):
    counts = Counter()
    for row in sample:
        if not row["source"].startswith("ff_c23_"):
            continue
        path = Path(row["_resolved_path"])
        with Image.open(path) as image:
            training_tensor = VALID_TRANSFORM(image.convert("RGB"))
            runtime_tensor = preprocess_image(image)
            detection = detect_largest_face(image)
        counts["frames"] += 1
        counts["equal_full_tensors"] += int(torch.equal(training_tensor, runtime_tensor))
        counts["multiple_faces"] += int(detection.face_count > 1)
        if detection.face is None:
            continue
        face_bytes = detection.face.tobytes()
        runtime_size = detection.face.size
        legacy = extract_face(path)
        counts["equal_opencv_crops"] += int(
            legacy is not None and legacy.size == runtime_size and legacy.tobytes() == face_bytes
        )
        cached_path = cache_path_for(path)
        if cached_path.is_file():
            counts["cached_crops"] += 1
            with Image.open(cached_path) as cached:
                counts["equal_cached_crops"] += int(
                    cached.size == runtime_size and cached.convert("RGB").tobytes() == face_bytes
                )
    return dict(counts)


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    archive = validation.DEFAULT_OUTPUT_DIR
    baseline = json.loads((archive / "summary.json").read_text(encoding="utf-8"))
    saved = validation.read_csv(archive / "predictions.csv")
    if validation.sha256_file(validation.MANIFEST_PATH) != baseline["dataset"]["manifest_sha256"]:
        raise ValueError("Development manifest differs from the baseline.")
    _, pool, _ = validation.validation_pool(
        validation.read_csv(validation.MANIFEST_PATH), validation.development_partition_paths()
    )
    sample = validation.select_stratified_sample(pool)
    if [row["record_id"] for row in sample] != [row["record_id"] for row in saved]:
        raise ValueError("Selected records differ from the baseline.")
    model = DeepfakeDetector()
    if validation.sha256_file(model.checkpoint_path) != baseline["model"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the baseline.")

    report = {"ff_input_parity": compare_ff_inputs(sample)}
    predictions = validation.evaluate_records(model, sample)
    metrics = validation.summarize_predictions(predictions)
    report["metrics"] = metrics
    ff = [r for r in predictions if r["source"].startswith("ff_c23_")]
    for view in ("full", "face"):
        key = f"{view}_prediction"
        score = f"{view}_fake_probability"
        report[f"ff_video_{view}"] = validation.grouped_metrics(ff, ("source", "video_id"), key, score)
        report[f"changed_{view}_labels"] = sum(
            (None if old[key] == "" else int(old[key])) != new[key]
            for old, new in zip(saved, predictions)
        )
        report[f"max_paired_{view}_score_difference"] = max(
            (abs(float(old[score]) - new[score]) for old, new in zip(saved, predictions)
             if old[score] != "" and new[score] is not None), default=None
        )
    benchmark_images = [validation.open_validation_image(row) for row in sample[:10]]
    devices = [model] if model.device.type == "cpu" else [validation.initialize_model("cpu"), model]
    for detector in devices:
        report[f"{detector.device}_full_plus_face"] = validation.measure_callable(
            detector.predict_image_views, benchmark_images, detector.device
        )
    report["http"] = validation.benchmark_http_api(model, sample[0])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
