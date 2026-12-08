import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.detector import extract_face
from backend.services.inference import DeepfakeDetector
from backend.services.preprocessor import preprocess_image


OUTPUT_DIR = Path(__file__).resolve().parent
LABEL_MANIFEST = OUTPUT_DIR / "diagnostic_labels.csv"
PREDICTIONS_OUTPUT = OUTPUT_DIR / "predictions.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "summary.json"
CLASS_TO_IDX = {"fake": 0, "real": 1}
CHECKPOINTS = {
    "E8": ROOT / "models" / "efficientnet_b0_experiment8_best.pth",
    "E9": ROOT / "models" / "efficientnet_b0_experiment9_best.pth",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest():
    rows = []
    seen_paths = set()
    with LABEL_MANIFEST.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            image_path = (ROOT / row["image_path"]).resolve()
            evidence_path = (ROOT / row["label_evidence_path"]).resolve()
            if ROOT not in image_path.parents or ROOT not in evidence_path.parents:
                raise ValueError("Manifest path escapes the repository root.")
            if image_path in seen_paths:
                raise ValueError(f"Duplicate diagnostic image: {image_path}")
            seen_paths.add(image_path)
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if not evidence_path.is_file():
                raise FileNotFoundError(evidence_path)

            label = row["label"]
            if label not in CLASS_TO_IDX:
                raise ValueError(f"Unknown label for {image_path}: {label}")
            if int(row["label_index"]) != CLASS_TO_IDX[label]:
                raise ValueError(f"Class index mismatch for {image_path}")
            if evidence_path.parent.name != label:
                raise ValueError(
                    f"Evidence class directory does not match {label}: "
                    f"{evidence_path}"
                )

            image_hash = sha256(image_path)
            if image_hash != row["image_sha256"]:
                raise ValueError(f"Image hash mismatch: {image_path}")
            if sha256(evidence_path) != image_hash:
                raise ValueError(
                    f"Label evidence is not byte-identical: {evidence_path}"
                )

            rows.append({
                **row,
                "path": image_path,
                "label": label,
                "label_index": CLASS_TO_IDX[label],
                "label_uncertain": row["label_uncertain"].lower() == "true",
            })

    if not rows:
        raise RuntimeError("The diagnostic label manifest is empty.")
    return rows


def predict(detector, tensor):
    batch = tensor.unsqueeze(0).to(detector.device)
    with torch.inference_mode():
        logits = detector.model(batch)
        probabilities = torch.softmax(logits.float(), dim=1)[0]
    fake_probability = float(probabilities[CLASS_TO_IDX["fake"]].cpu())
    predicted_index = int(probabilities.argmax().item())
    predicted_label = next(
        name for name, index in CLASS_TO_IDX.items()
        if index == predicted_index
    )
    return {
        "fake_probability": fake_probability,
        "prediction": predicted_label,
    }


def compare_predictions(e8, e9):
    if e8 is None or e9 is None:
        return "not_comparable"
    if e8["correct"] and not e9["correct"]:
        return "regressed"
    if e9["correct"] and not e8["correct"]:
        return "improved"
    return "unchanged_both_correct" if e8["correct"] else "unchanged_both_wrong"


def calculate_metrics(rows, view):
    evaluated = [
        row for row in rows
        if not row["label_uncertain"] and row[view] is not None
    ]
    if not evaluated:
        return {
            "n": 0,
            "correct": 0,
            "accuracy": None,
            "balanced_accuracy": None,
        }

    labels = [row["label_index"] for row in evaluated]
    predictions = [
        CLASS_TO_IDX[row[view]["prediction"]] for row in evaluated
    ]
    return {
        "n": len(evaluated),
        "correct": int(sum(
            actual == predicted
            for actual, predicted in zip(labels, predictions)
        )),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
    }


def comparison_counts(rows, view):
    counts = {
        "improved": 0,
        "regressed": 0,
        "unchanged_both_correct": 0,
        "unchanged_both_wrong": 0,
        "not_comparable": 0,
    }
    for row in rows:
        if row["label_uncertain"]:
            continue
        counts[row[f"{view}_comparison"]] += 1
    return counts


def main():
    for path in (PREDICTIONS_OUTPUT, SUMMARY_OUTPUT):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite diagnostic output: {path}"
            )
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    rows = read_manifest()
    detectors = {
        name: DeepfakeDetector(model_path=path)
        for name, path in CHECKPOINTS.items()
    }

    for row in rows:
        row["file_sha256"] = row["image_sha256"]

        with Image.open(row["path"]) as image:
            full_tensor = preprocess_image(image.convert("RGB"))

        face = extract_face(row["path"])
        row["face_detected"] = face is not None
        row["crop_width"] = face.width if face is not None else None
        row["crop_height"] = face.height if face is not None else None
        crop_tensor = preprocess_image(face) if face is not None else None

        for name, detector in detectors.items():
            for view, tensor in (
                ("full", full_tensor),
                ("crop", crop_tensor),
            ):
                result = predict(detector, tensor) if tensor is not None else None
                if result is not None:
                    result["correct"] = (
                        result["prediction"] == row["label"]
                        if not row["label_uncertain"]
                        else None
                    )
                row[f"{name}_{view}"] = result

        row["full_comparison"] = compare_predictions(
            row["E8_full"], row["E9_full"]
        )
        row["crop_comparison"] = compare_predictions(
            row["E8_crop"], row["E9_crop"]
        )
        print(
            f"{row['path'].name}: full E8={row['E8_full']['prediction']} "
            f"E9={row['E9_full']['prediction']}; "
            f"crop={'detected' if row['face_detected'] else 'not detected'}"
        )

    detected_count = sum(row["face_detected"] for row in rows)
    summary = {
        "diagnostic_only": True,
        "sample_count": len(rows),
        "class_mapping": CLASS_TO_IDX,
        "threshold": 0.5,
        "uncertain_labels": [
            row["image_path"] for row in rows if row["label_uncertain"]
        ],
        "labels_verified_by": (
            "Each inference_tests image has an exact SHA-256 match to its "
            "label_evidence_path under data/external_test/fake or /real."
        ),
        "checkpoints": {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256(path),
                "loaded_successfully": True,
                "architecture": "torchvision EfficientNet-B0",
            }
            for name, path in CHECKPOINTS.items()
        },
        "preprocessing": {
            "direct": "RGB conversion; resize to 224x224; ImageNet normalization.",
            "crop": (
                "Current backend YuNet extraction once per image; the same "
                "crop tensor is evaluated by both checkpoints; then resize "
                "to 224x224 and ImageNet normalization."
            ),
            "face_detection_coverage": {
                "detected": int(detected_count),
                "total": len(rows),
                "fraction": float(detected_count / len(rows)),
            },
        },
        "metrics": {
            name: {
                "full_image": calculate_metrics(rows, f"{name}_full"),
                "yunet_crop_detected_subset": calculate_metrics(
                    rows, f"{name}_crop"
                ),
            }
            for name in CHECKPOINTS
        },
        "e9_vs_e8": {
            "full_image": comparison_counts(rows, "full"),
            "yunet_crop": comparison_counts(rows, "crop"),
        },
        "interpretation_note": (
            "Twelve manually collected examples form a small diagnostic "
            "regression set, not an independent evaluation or basis for "
            "threshold tuning, checkpoint selection, or fine-tuning."
        ),
    }

    fields = [
        "image_path",
        "image_sha256",
        "label",
        "label_evidence_path",
        "label_uncertain",
        "face_detected",
        "crop_width",
        "crop_height",
        "e8_full_fake_probability",
        "e8_full_prediction",
        "e8_full_correct",
        "e9_full_fake_probability",
        "e9_full_prediction",
        "e9_full_correct",
        "full_comparison",
        "e8_crop_fake_probability",
        "e8_crop_prediction",
        "e8_crop_correct",
        "e9_crop_fake_probability",
        "e9_crop_prediction",
        "e9_crop_correct",
        "crop_comparison",
    ]
    with PREDICTIONS_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = {
                "image_path": row["image_path"],
                "image_sha256": row["file_sha256"],
                "label": row["label"],
                "label_evidence_path": row["label_evidence_path"],
                "label_uncertain": row["label_uncertain"],
                "face_detected": row["face_detected"],
                "crop_width": row["crop_width"],
                "crop_height": row["crop_height"],
                "full_comparison": row["full_comparison"],
                "crop_comparison": row["crop_comparison"],
            }
            for model_name in CHECKPOINTS:
                for view in ("full", "crop"):
                    result = row[f"{model_name}_{view}"]
                    prefix = f"{model_name.lower()}_{view}"
                    output[f"{prefix}_fake_probability"] = (
                        result["fake_probability"] if result else ""
                    )
                    output[f"{prefix}_prediction"] = (
                        result["prediction"] if result else ""
                    )
                    output[f"{prefix}_correct"] = (
                        result["correct"]
                        if result and result["correct"] is not None
                        else ""
                    )
            writer.writerow(output)

    with SUMMARY_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")

    print("\nDiagnostic summary:")
    print(json.dumps(summary["metrics"], indent=2))
    print("Predictions:", PREDICTIONS_OUTPUT)
    print("Summary:", SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
