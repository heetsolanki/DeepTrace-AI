import csv
import hashlib
import json
import sys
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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import extract_face
from backend.services.inference import DeepfakeDetector
from backend.services.preprocessor import preprocess_image


HOLDOUT = ROOT / "research" / "experiment9_holdout_manifest.csv"
CHECKPOINTS = {
    "E8": ROOT / "models" / "efficientnet_b0_experiment8_best.pth",
    "E9": ROOT / "models" / "efficientnet_b0_experiment9_best.pth",
}
PREDICTIONS_OUTPUT = ROOT / "research" / "experiment9_final_test_predictions.csv"
SUMMARY_OUTPUT = ROOT / "research" / "experiment9_final_test_summary.json"
BATCH_SIZE = 24


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_holdout():
    rows = []
    seen_keys = set()
    with HOLDOUT.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            key = row["pair_key"]
            if key in seen_keys:
                raise ValueError(f"Duplicate holdout pair key: {key}")
            seen_keys.add(key)

            real_path = ROOT / row["real_path"]
            fake_path = ROOT / row["fake_path"]
            if not real_path.is_file() or not fake_path.is_file():
                raise FileNotFoundError(
                    f"Missing holdout pair: {real_path} / {fake_path}"
                )
            if sha256(real_path) != row["real_sha256"]:
                raise ValueError(f"Real-image hash mismatch: {real_path}")
            if sha256(fake_path) != row["fake_sha256"]:
                raise ValueError(f"Fake-image hash mismatch: {fake_path}")
            rows.extend([
                {
                    "pair_key": key,
                    "path": real_path,
                    "label": 1,
                    "identity_id": row["identity_id"],
                },
                {
                    "pair_key": key,
                    "path": fake_path,
                    "label": 0,
                    "identity_id": row["identity_id"],
                },
            ])
    if not rows:
        raise RuntimeError("The Experiment 9 holdout is empty.")
    return rows


def predict_batch(model, device, tensors):
    if not tensors:
        return []
    images = torch.stack(tensors).to(device)
    with torch.inference_mode():
        logits = model(images)
        return torch.softmax(logits.float(), dim=1)[:, 0].cpu().tolist()


def calculate_metrics(records, fake_probabilities, detected=None):
    if detected is None:
        selected = list(range(len(records)))
    else:
        selected = [
            index for index, value in enumerate(detected)
            if value
        ]
    labels = np.asarray(
        [records[index]["label"] for index in selected],
        dtype=int,
    )
    probabilities = np.asarray(
        [fake_probabilities[index] for index in selected],
        dtype=float,
    )
    predictions = np.where(probabilities >= 0.5, 0, 1)
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[0, 1],
        zero_division=0,
    )
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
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
        "roc_auc_fake": float(roc_auc_score(labels == 0, probabilities)),
        "fake_precision": float(precision[0]),
        "fake_recall": float(recall[0]),
        "fake_f1": float(class_f1[0]),
        "real_precision": float(precision[1]),
        "real_recall": float(recall[1]),
        "real_f1": float(class_f1[1]),
        "confusion_rows_true_fake_real_cols_pred_fake_real": (
            confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
        ),
    }


def paired_ranking(records, probabilities, detected=None):
    indices = {}
    for index, row in enumerate(records):
        indices.setdefault(row["pair_key"], {})[row["label"]] = index

    comparisons = []
    for pair in indices.values():
        if 0 not in pair or 1 not in pair:
            raise RuntimeError("Incomplete real/fake pair in holdout.")
        fake_index = pair[0]
        real_index = pair[1]
        if detected is not None and not (
            detected[fake_index] and detected[real_index]
        ):
            continue
        comparisons.append(
            probabilities[fake_index] > probabilities[real_index]
        )
    if not comparisons:
        return {"n_pairs": 0, "ranking_accuracy": None}
    return {
        "n_pairs": len(comparisons),
        "ranking_accuracy": float(np.mean(comparisons)),
    }


def main():
    if PREDICTIONS_OUTPUT.exists() or SUMMARY_OUTPUT.exists():
        raise FileExistsError(
            "Final-test results already exist; refusing to rerun this "
            "one-time evaluation."
        )
    for checkpoint in CHECKPOINTS.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    records = read_holdout()
    detectors = {
        name: DeepfakeDetector(model_path=path)
        for name, path in CHECKPOINTS.items()
    }
    results = {
        name: {"full": [], "crop": []}
        for name in detectors
    }
    face_detected = []
    decode_error_count = 0

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]
        full_tensors = []
        crop_tensors = []
        crop_indices = []

        for offset, row in enumerate(batch):
            with Image.open(row["path"]) as image:
                full_tensors.append(preprocess_image(image.convert("RGB")))

            try:
                face = extract_face(row["path"])
            except ValueError as error:
                if not str(error).startswith("Could not read image:"):
                    raise
                decode_error_count += 1
                face = None
            if face is not None:
                crop_indices.append(offset)
                crop_tensors.append(preprocess_image(face))

        batch_detection = [False] * len(batch)
        for index in crop_indices:
            batch_detection[index] = True
        face_detected.extend(batch_detection)

        for name, detector in detectors.items():
            results[name]["full"].extend(
                predict_batch(
                    detector.model,
                    detector.device,
                    full_tensors,
                )
            )
            crop_probabilities = predict_batch(
                detector.model,
                detector.device,
                crop_tensors,
            )
            aligned = [None] * len(batch)
            for index, probability in zip(
                crop_indices, crop_probabilities
            ):
                aligned[index] = probability
            results[name]["crop"].extend(aligned)

        if start % 240 == 0:
            print(f"Evaluated {min(start + len(batch), len(records))}/{len(records)}")

    coverage = sum(face_detected) / len(face_detected)
    summary = {
        "holdout_pairs": len(records) // 2,
        "holdout_images": len(records),
        "class_mapping": {"fake": 0, "real": 1},
        "threshold": 0.5,
        "holdout_manifest_sha256": sha256(HOLDOUT),
        "checkpoint_sha256": {
            name: sha256(path)
            for name, path in CHECKPOINTS.items()
        },
        "yunet_detection_count": int(sum(face_detected)),
        "yunet_detection_coverage": float(coverage),
        "yunet_decode_error_count": decode_error_count,
        "models": {},
        "test_protocol": (
            "One-time final evaluation on 1,000 DFF identity-paired "
            "samples excluded from existing train/validation/test manifests; "
            "not an unseen-source benchmark."
        ),
    }

    for name in detectors:
        full_probabilities = results[name]["full"]
        crop_probabilities = results[name]["crop"]
        summary["models"][name] = {
            "full_image": calculate_metrics(records, full_probabilities),
            "yunet_crop_detected_subset": calculate_metrics(
                records,
                crop_probabilities,
                face_detected,
            ),
            "full_image_pair_ranking": paired_ranking(
                records,
                full_probabilities,
            ),
            "yunet_crop_pair_ranking": paired_ranking(
                records,
                crop_probabilities,
                face_detected,
            ),
        }

    with PREDICTIONS_OUTPUT.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fieldnames = [
            "pair_key",
            "identity_id",
            "image_path",
            "true_label",
            "face_detected",
            "e8_full_p_fake",
            "e8_crop_p_fake",
            "e9_full_p_fake",
            "e9_crop_p_fake",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(records):
            writer.writerow({
                "pair_key": row["pair_key"],
                "identity_id": row["identity_id"],
                "image_path": row["path"].relative_to(ROOT).as_posix(),
                "true_label": row["label"],
                "face_detected": face_detected[index],
                "e8_full_p_fake": results["E8"]["full"][index],
                "e8_crop_p_fake": results["E8"]["crop"][index],
                "e9_full_p_fake": results["E9"]["full"][index],
                "e9_crop_p_fake": results["E9"]["crop"][index],
            })

    with SUMMARY_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")

    print("\nYuNet detection coverage:", f"{coverage:.2%}")
    for name, model_metrics in summary["models"].items():
        print(f"\n{name}")
        for view in ("full_image", "yunet_crop_detected_subset"):
            metrics = model_metrics[view]
            print(
                f"{view}: n={metrics['n']} "
                f"accuracy={metrics['accuracy']:.2%} "
                f"BAcc={metrics['balanced_accuracy']:.2%} "
                f"macro-F1={metrics['macro_f1']:.4f}"
            )
        print(
            "Full-image pair ranking:",
            model_metrics["full_image_pair_ranking"],
        )
        print(
            "YuNet-crop pair ranking:",
            model_metrics["yunet_crop_pair_ranking"],
        )
    print("\nPredictions:", PREDICTIONS_OUTPUT)
    print("Summary:", SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
