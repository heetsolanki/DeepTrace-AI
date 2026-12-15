import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pytest
import torch

from backend.services.inference import DeepfakeDetector
from backend.services.preprocessor import preprocess_image
from backend.services.video_inference import aggregate_video_predictions
from research.experiment11 import exp11a_data as data
from research.experiment11 import train_exp11a as run


def test_preflight_rejects_manifest_substitution_and_frozen_artifact_drift(tmp_path):
    report = {"ready_for_experiment_11a_training": True,
              "manifests": {k: {"sha256": "wrong"} for k in data.EXPECTED_MANIFESTS}}
    path = tmp_path / "research/experiment11/results/phase4b1_data_prep_report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report))
    with patch.object(data.prep, "verify_immutable_artifacts", return_value={}):
        with pytest.raises(ValueError, match="Unexpected training manifest"):
            data.load_inputs(tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    protected = {"fixture": (path.relative_to(tmp_path).as_posix(), digest)}
    assert data.prep.verify_immutable_artifacts(tmp_path, artifact_hashes=protected)["fixture"]["verified"]
    path.write_text("modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        data.prep.verify_immutable_artifacts(tmp_path, artifact_hashes=protected)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.verified(path, digest)


def test_domain_class_balanced_video_cycles_without_replacement():
    records = []
    for label in [0, 1]:
        for video in range(3):
            records.extend([data.Crop(Path("unused"), label, "ff", f"{label}/{video}")] * 4)
        records.extend([data.Crop(Path("unused"), label, "legacy")] * 14)
    ids = data.epoch_indices(records, 1, per_cell=6)
    assert ids == data.epoch_indices(records, 1, per_cell=6)
    assert ids != data.epoch_indices(records, 2, per_cell=6)
    assert len(set(ids)) == len(ids) == 24
    assert set(Counter((records[i].source, records[i].label) for i in ids).values()) == {6}
    assert set(Counter(records[i].video for i in ids if records[i].video).values()) == {2}


def test_face_dataset_and_training_only_augmentations_keep_labels(tmp_path):
    path = tmp_path / "face.png"
    img = Image.new("RGB", (100, 80), (120, 65, 23))
    img.save(path)
    records = [data.Crop(path, label, "fixture") for label in (0, 1)]
    train, val = data.FaceCrops(records, augment=True), data.FaceCrops(records)
    assert val.augment is None
    with patch("random.random", return_value=0.0):
        for i in (0, 1):
            tensor, label = train[i]
            assert label == i and tensor.shape == (3, 224, 224) and torch.isfinite(tensor).all()
            assert torch.equal(val[i][0], preprocess_image(img))


def test_video_decisions_match_production_at_threshold_and_coverage_boundaries():
    videos, records, scores = {}, [], []
    for vid, label, values in [("fake", 0, [0.5]), ("real", 1, [0.49999]),
                               ("below_coverage", 0, [0.9])]:
        decoded = 5 if vid == "below_coverage" else 4
        videos[vid] = {"manipulation_method": vid, "binary_label": label, "frames_decoded": decoded}
        for score in values:
            records.append(data.Crop(Path("dummy"), label, vid, vid))
            scores.append(score)
        frames = [{"fake_probability": 0.1, "face_detected": s is not None, "face_fake_probability": s}
                  for s in values + [None] * (decoded - len(values))]
        verdict = aggregate_video_predictions(frames)["verdict"]
        assert verdict == {"fake": "POTENTIALLY_MANIPULATED", "real": "LIKELY_AUTHENTIC",
                           "below_coverage": "INCONCLUSIVE"}[vid]
    metrics = run.video_metrics(videos, records, scores)
    assert metrics["decision_coverage"] == 2 / 3
    assert metrics["confusion_matrix_true_fake_real_pred_fake_real"] == [[1, 0], [0, 1]]
    assert metrics["roc_auc_fake"] == metrics["balanced_accuracy"] == metrics["macro_f1"] == 1.0
    assert metrics["per_method_recall"]["below_coverage"]["recall"] == 0


def test_selection_gates_tiebreaks_and_patience():
    def rank(fake=0.65, real=0.65, old=0.78, auc=0.70):
        return run.selection({"exp11_ff_val": {"fake_recall": fake, "real_recall": real, "roc_auc_fake": auc,
                                               "balanced_accuracy": (fake + real) / 2},
                              "exp11_old_crop_val": {"balanced_accuracy": old}})
    assert rank()[0]
    assert not rank(fake=0.649)[0] and not rank(real=0.649)[0] and not rank(old=0.779)[0]
    assert rank() > rank(fake=0.99, real=0.90, old=0.77)
    assert rank(auc=0.71) > rank() and rank(real=0.66) > rank(auc=0.90)
    assert not run.early_stop(4, 2) and run.early_stop(5, 2)
    assert not run.early_stop(5, 4)


def test_checkpoint_metadata_and_strict_production_compatibility(tmp_path):
    config = run.CONFIG | {"parent_sha256": "a" * 64, "software_versions": {"torch": str(torch.__version__)},
                           "manifest_sha256": {"ff_c23_train_frames": data.TRAIN_SHA}}
    model = run.e10.load_model()
    assert all(not p.requires_grad for block in model.features[:-2] for p in block.parameters())
    assert all(p.requires_grad for block in model.features[-2:] for p in block.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    payload = run.checkpoint_metadata(config, 2, {"fixture": 1})
    path = tmp_path / "fixture.pth"
    torch.save(payload | {"model_state_dict": model.state_dict()}, path)
    assert payload["epoch"] == 2 and payload["training_config"] == config
    assert payload["augmentation"] == data.AUGMENTATION and payload["seed"] == 42
    assert payload["parent_sha256"] == config["parent_sha256"]
    assert payload["manifest_sha256"]["ff_c23_train_frames"] == data.TRAIN_SHA
    loaded = DeepfakeDetector(path)
    assert loaded.class_to_idx == {"fake": 0, "real": 1}
    assert not loaded.model.training
    assert torch.equal(loaded.model.classifier[1].weight, model.classifier[1].weight)
