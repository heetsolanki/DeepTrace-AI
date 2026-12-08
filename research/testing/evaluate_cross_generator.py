"""Evaluate pinned E9 on reviewed manual files and optional local intake."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from backend.services.inference import CLASS_TO_IDX, EXPERIMENT9_MODEL_PATH, DeepfakeDetector
from backend.services.preprocessor import prepare_rgb_image
from research.prepare_dataset_v1 import perceptual_hash
from research.prepare_dataset_v4 import group_duplicate_candidates
from research.testing import validate_image_backend as baseline


ASSETS = Path(__file__).parent / "cross_generator"
INTAKE = baseline.ROOT / "data" / "cross_generator"
MANUAL = baseline.ROOT / "data" / "inference_tests"
SPLITS = {"train", "validation", "diagnostic", "final_test"}
LABELS = {"authentic": "real", "generated": "fake", "edited": "fake"}
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected = (ASSETS / "manifest_template.csv").read_text().strip().split(",")
        if reader.fieldnames != expected:
            raise ValueError(f"Unexpected manifest header in {path}")
        rows = []
        for index, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row {index} in {path}")
            rows.append({key: value.strip() for key, value in row.items()})
        return rows


def relative_path(row):
    path = Path(row["image_path"])
    if path.anchor or ".." in path.parts or path.suffix.lower() not in FORMATS:
        raise ValueError(f"Invalid relative image path: {path}")
    # One basename per split prevents inadvertently importing another data tree.
    expected = 1 if row["split"] == "manual_diagnostic" else 2
    if len(path.parts) != expected or (expected == 2 and path.parts[0] != row["split"]):
        raise ValueError(f"Path does not match split: {path}")
    return path


def checked_path(row):
    path = relative_path(row)
    if row["split"] == "final_test":
        raise ValueError("Final-test files are sealed")
    root = MANUAL if row["split"] == "manual_diagnostic" else INTAKE
    target = (root / path).resolve()
    if target != root / path:
        raise ValueError(f"Redirected input path: {path}")
    return target


def inspect_image(path):
    with path.open("rb") as file:
        data = file.read(baseline.MAX_FILE_SIZE + 1)
    if len(data) > baseline.MAX_FILE_SIZE:
        raise ValueError(f"Image exceeds API byte limit: {path}")
    with Image.open(BytesIO(data)) as image:
        if image.format != FORMATS[path.suffix.lower()] or image.width * image.height > baseline.MAX_DECODED_PIXELS:
            raise ValueError(f"Image format or dimensions unsuitable for API: {path}")
        rgb = prepare_rgb_image(image)
    return rgb, hashlib.sha256(data).hexdigest(), f"{perceptual_hash(rgb):016x}"


def validate_partitions(rows):
    owners = {}
    file_hashes = set()
    for row in rows:
        relative_path(row)
        if row["split"] not in SPLITS | {"manual_diagnostic"} or LABELS.get(row["kind"]) != row["label"]:
            raise ValueError(f"Invalid split, kind or label: {row['image_path']}")
        if not all(row[k] for k in ("source", "provenance_ref", "group_id", "content_category")):
            raise ValueError(f"Missing provenance, source, group or category: {row['image_path']}")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]) or not re.fullmatch("[0-9a-f]{16}", row["perceptual_hash"]):
            raise ValueError(f"Invalid fingerprints: {row['image_path']}")
        if row["sha256"] in file_hashes:
            raise ValueError(f"Duplicate file content: {row['image_path']}")
        file_hashes.add(row["sha256"])
        for field in ("group_id", "prompt"):
            key = (field, " ".join(row[field].casefold().split()))
            if key[1] and owners.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"{field} crosses splits: {row['image_path']}")

    records = [dict(row, record_id=row["image_path"].casefold()) for row in rows]
    for group in group_duplicate_candidates(records):
        if len({rows[i]["split"] for i in group.indices}) > 1:
            raise ValueError(f"Near-duplicate crosses splits: {rows[group.indices[0]]['image_path']}")


def view_metrics(rows, view):
    prediction, score = f"{view}_prediction", f"{view}_fake_probability"
    metrics = baseline.metric_summary(rows, prediction, score)
    metrics["fake_scores_by_actual_class"] = {}
    for label, index in CLASS_TO_IDX.items():
        scores = [r[score] for r in rows if r["binary_label"] == index and r[score] is not None]
        metrics["fake_scores_by_actual_class"][label] = {
            "n": len(scores),
            "min_q1_median_q3_max": np.percentile(scores, [0, 25, 50, 75, 100]).tolist() if scores else None,
        }
    return metrics


def summary(rows):
    comparable = [r for r in rows if r["face_prediction"] is not None]
    return {
        "n": len(rows),
        "faces": len(comparable),
        "unavailable": sum(r["face_detection_status"] == "unavailable" for r in rows),
        "disagreements": sum(r["full_prediction"] != r["face_prediction"] for r in comparable),
        "full": view_metrics(rows, "full"),
        "face": view_metrics(rows, "face"),
    }


def cohort(rows):
    by_source = defaultdict(list)
    for row in rows:
        by_source[f"{row['source']} ({row['kind']})"].append(row)
    return {
        "generated_vs_authentic": summary([r for r in rows if r["kind"] != "edited"]),
        "fully_generated_target_counts": {
            source: sum(r["source"] == source and r["kind"] == "generated" for r in rows)
            for source in ("ChatGPT", "Gemini")
        },
        "by_source_and_kind": {src: summary(group) for src, group in sorted(by_source.items())},
    }


def archived_comparison():
    rows = []
    for row in baseline.read_csv(baseline.DEFAULT_OUTPUT_DIR / "predictions.csv"):
        if row["source"].startswith("ff_c23_"):
            continue
        row["binary_label"] = int(row["binary_label"])
        row["kind"] = "authentic" if row["binary_label"] == CLASS_TO_IDX["real"] else "generated"
        for view in ("full", "face"):
            for suffix, cast in (("prediction", int), ("fake_probability", float)):
                key = f"{view}_{suffix}"
                row[key] = cast(row[key]) if row[key] else None
        rows.append(row)
    return cohort(rows)


def evaluate(rows, model):
    scored = defaultdict(list)
    for row in rows:
        if row["split"] == "final_test":
            continue
        image, sha, phash = inspect_image(checked_path(row))
        if (sha, phash) != (row["sha256"], row["perceptual_hash"]):
            raise ValueError(f"Fingerprint mismatch: {row['image_path']}")
        if row["split"] == "train":
            continue
        result = model.predict_image_views(image)
        item = {key: row[key] for key in ("image_path", "source", "kind", "group_id", "sha256")}
        item["binary_label"] = CLASS_TO_IDX[row["label"]]
        item["face_detection_status"] = result["face_detection"]["status"]
        for view, key in (("full", "full_image"), ("face", "face_analysis")):
            item[f"{view}_prediction"] = CLASS_TO_IDX.get(result[key]["prediction"])
            item[f"{view}_fake_probability"] = result[key]["fake_probability"]
        scored[row["split"]].append(item)
    return {split: {"metrics": cohort(group), "predictions": group} for split, group in scored.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake", action="store_true", help="Include data/cross_generator/manifest.csv")
    parser.add_argument("--fingerprint", metavar="SPLIT/FILENAME", help="Print local intake hashes only")
    args = parser.parse_args()
    if args.fingerprint:
        split = Path(args.fingerprint).parts[0]
        if split not in SPLITS - {"final_test"}:
            parser.error("Fingerprint only diagnostic, train or validation intake files")
        _, sha, phash = inspect_image(checked_path({"image_path": args.fingerprint, "split": split}))
        print(f"sha256,perceptual_hash\n{sha},{phash}")
        return

    rows = read_manifest(ASSETS / "manual_manifest.csv")
    if args.intake:
        intake = read_manifest(INTAKE / "manifest.csv")
        if any(row["split"] not in SPLITS for row in intake):
            raise ValueError("Intake cannot declare an original manual diagnostic")
        legacy_hashes = {r["sha256"] for r in baseline.read_csv(baseline.MANIFEST_PATH)}
        if any(row["sha256"] in legacy_hashes for row in intake):
            raise ValueError("Intake duplicates an existing development-manifest file")
        rows.extend(intake)
    validate_partitions(rows)
    checkpoint_hash = baseline.sha256_file(EXPERIMENT9_MODEL_PATH)
    archived = json.loads((baseline.DEFAULT_OUTPUT_DIR / "summary.json").read_text())
    if checkpoint_hash != archived["model"]["checkpoint_sha256"]:
        raise ValueError("E9 checkpoint differs from archived comparison")
    with redirect_stdout(sys.stderr):
        model = DeepfakeDetector(EXPERIMENT9_MODEL_PATH)
    counts = Counter(row["split"] for row in rows)
    print(json.dumps({
        "checkpoint_sha256": checkpoint_hash, "device": str(model.device),
        "partition_counts": {s: counts[s] for s in sorted(SPLITS | {"manual_diagnostic"})},
        "archived_development_validation": archived_comparison(),
        "fresh_inference": evaluate(rows, model),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
