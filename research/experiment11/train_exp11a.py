"""Run once from the repository root with python -m research.experiment11.train_exp11a."""
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import platform
import time

import PIL
import cv2
import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from research import train_experiment10 as e10
from research.experiment11 import prepare_exp11_data as prep
from research.experiment11.exp11a_data import AUGMENTATION, ROOT, FaceCrops, epoch_indices, load_inputs, require

OUT = ROOT / "research/experiment11/results/exp11a"
ACCEPTED = ROOT / "models/efficientnet_b0_experiment11_best.pth"
CONFIG = {
    "experiment": "11A", "seed": 42, "max_epochs": 10, "patience": 3, "batch_size": 16,
    "trainable": "features[-2:] and existing classifier; feature BatchNorm running statistics frozen",
    "architecture": "torchvision EfficientNet-B0, original dropout and two-class linear classifier",
    "class_to_idx": {"fake": 0, "real": 1}, "parent_checkpoint": e10.START_MODEL.relative_to(ROOT).as_posix(),
    "optimizer": "AdamW", "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
    "feature_lr": 2e-6, "classifier_lr": 2e-5, "scheduler": None, "loss": "face-crop cross entropy",
    "sampler": "480 draws per domain and class per epoch; shuffled video cycles, distinct crops within epoch",
    "draws_per_domain_class": 480, "augmentation_in_order": AUGMENTATION,
    "preprocessing": "RGB, bilinear resize to 224x224, production ImageNet normalization",
    "threshold": 0.50, "min_face_coverage": 0.25, "ff_val_frames_per_video": 16,
    "selection": "Eligible epochs first, then video balanced accuracy, then fake-positive-class ROC-AUC; retain earlier exact tie",
    "min_fake_recall": 0.65, "min_real_recall": 0.65, "min_legacy_balanced_accuracy": 0.78,
    "early_stopping": "Stop after three consecutive epochs without a strict improvement in selection rank",
    "validation": "float32, no augmentation, video metrics on decided clips and decision coverage on all clips",
    "monitor": "Once on selected weights after selection; excluded from training and model selection",
}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def loader(records, *, augment=False, sampler=None):
    return DataLoader(FaceCrops(records, augment), batch_size=CONFIG["batch_size"], sampler=sampler,
                      num_workers=0, pin_memory=e10.DEVICE.type == "cuda")


@torch.inference_mode()
def predict(model, batches):
    model.eval()
    scores = []
    for x, _ in batches:
        logits = model(x.to(e10.DEVICE, non_blocking=True))
        scores.extend(logits.float().softmax(1)[:, 0].cpu().tolist())
    require(all(0 <= x <= 1 for x in scores), "Non-finite face score")
    return scores


def video_metrics(videos, records, scores):
    # The production verdict uses only face scores and decoded-frame coverage.
    by_video = defaultdict(list)
    for r, score in zip(records, scores, strict=True):
        by_video[r.video].append(score)
    labels, predictions, means = [], [], []
    correct, total = Counter(), Counter()
    for vid, row in videos.items():
        method = row.get("manipulation_method") or row["source_subset"]
        total[method] += 1
        faces = by_video[vid]
        if not faces or len(faces) / int(row["frames_decoded"]) < CONFIG["min_face_coverage"]:
            continue
        score = sum(faces) / len(faces)
        prediction = 0 if score >= CONFIG["threshold"] else 1
        label = int(row["binary_label"])
        means.append(score)
        predictions.append(prediction)
        labels.append(label)
        correct[method] += int(label == prediction)
    require(set(labels) == {0, 1}, "Insufficient class coverage for checkpoint selection")
    stats = e10.metric_bundle(labels, predictions, means)
    stats.update(total_videos=len(videos), decided=len(labels), decision_coverage=len(labels) / len(videos),
                 per_method_recall={m: {"correct": correct[m], "total": n, "recall": correct[m] / n}
                                    for m, n in sorted(total.items())})
    return stats


def validate(model, crops, videos, batches):
    ff = video_metrics(videos["ff_val"], crops["ff_val"], predict(model, batches["ff_val"]))
    scores = predict(model, batches["legacy_valid"])
    legacy = e10.metric_bundle([r.label for r in crops["legacy_valid"]],
                               [0 if s >= 0.5 else 1 for s in scores], scores)
    return {"exp11_ff_val": ff, "exp11_old_crop_val": legacy}


def selection(metrics):
    ff = metrics["exp11_ff_val"]
    legacy = metrics["exp11_old_crop_val"]["balanced_accuracy"]
    eligible = (ff["fake_recall"] >= CONFIG["min_fake_recall"] and ff["real_recall"] >= CONFIG["min_real_recall"]
                and legacy >= CONFIG["min_legacy_balanced_accuracy"])
    return eligible, ff["balanced_accuracy"], ff["roc_auc_fake"]


def early_stop(epoch, best_epoch):
    return epoch - best_epoch >= CONFIG["patience"]


def checkpoint_metadata(config, epoch, metrics):
    return {"epoch": epoch, "class_to_idx": config["class_to_idx"], "architecture": config["architecture"],
            "parent_sha256": config["parent_sha256"], "seed": config["seed"], "training_config": config,
            "manifest_sha256": config["manifest_sha256"], "augmentation": AUGMENTATION,
            "software_versions": config["software_versions"], "validation_metrics": metrics}


def train_one_epoch(model, optimizer, scaler, batches):
    model.train()
    for m in model.features.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    loss_sum = 0.0
    count = 0
    for x, y in batches:
        x, y = x.to(e10.DEVICE, non_blocking=True), y.to(e10.DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(e10.DEVICE.type, enabled=scaler.is_enabled()):
            loss = nn.functional.cross_entropy(model(x), y)
        require(torch.isfinite(loss).item(), "Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * len(y)
        count += len(y)
    return loss_sum / count


def protected_hashes():
    paths = [ROOT / "research/experiment10_history.csv",
             *sorted((ROOT / "research/video_evaluation/results").glob("*"))]
    return {p.relative_to(ROOT).as_posix(): prep.compute_sha256(p) for p in paths if p.is_file()}


def write_report(out, audit, provenance, parent, metrics, monitor):
    ff = metrics["exp11_ff_val"]
    legacy = metrics["exp11_old_crop_val"]
    status = "Accepted" if provenance["accepted"] else "Diagnostic only"
    report = [
        "# Experiment 11A development results", "",
        f"**{status}.** Epoch {provenance['epoch']} was selected from {provenance['epochs_completed']} epochs. "
        "The acceptance criteria required at least 65% recall for each video class and 78% legacy crop balanced accuracy.",
        "", f"The epoch loop, including development validation, took {provenance['training_and_validation_seconds']:.1f} seconds. "
        f"Peak allocated GPU tensor memory was {provenance['peak_gpu_mib']:.1f} MiB." if provenance["peak_gpu_mib"] is not None
        else f"The CPU epoch loop took {provenance['training_and_validation_seconds']:.1f} seconds.",
        "", "## Same-split comparison", "",
        "| Development metric | Experiment 9 parent | Experiment 11A |", "|---|---:|---:|",
    ]
    for k, name in [("balanced_accuracy", "FF video balanced accuracy"), ("accuracy", "Accuracy"),
                    ("fake_recall", "Fake recall"), ("real_recall", "Real recall"),
                    ("roc_auc_fake", "ROC-AUC"), ("macro_f1", "Macro-F1"), ("decision_coverage", "Decision coverage")]:
        report.append(f"| {name} | {parent['exp11_ff_val'][k]:.4f} | {ff[k]:.4f} |")
    report.extend([f"| Legacy crop balanced accuracy | {parent['exp11_old_crop_val']['balanced_accuracy']:.4f} | {legacy['balanced_accuracy']:.4f} |",
                   "", "The two checkpoints used the same unaugmented crops and video decision rule. "
                   f"{audit['parent_training_eligible_ff_val_videos']} of the 160 development videos had frames eligible "
                   "for Experiment 9 training. This limits conclusions about transfer to unseen videos.",
                   "", "## Epochs", "",
                   "| Epoch | Loss | FF balanced accuracy | Fake recall | Real recall | ROC-AUC | Legacy balanced accuracy |",
                   "|---:|---:|---:|---:|---:|---:|---:|"])
    with (out / "training_history.csv").open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            values = [r["epoch"]] + [f"{float(r[k]):.4f}" for k in (
                "train_loss", "balanced_accuracy", "fake_recall", "real_recall", "roc_auc_fake", "legacy_balanced_accuracy")]
            report.append("| " + " | ".join(values) + " |")
    report.extend(["", "## Data and protocol", "",
                   "Adaptation used 7,667 face crops from 640 FF-C23 videos in 80 components, plus 11,885 legacy crops. "
                   "Validation used 2,560 face crops from 160 FF-C23 videos in 20 disjoint components and 1,589 legacy crops.",
                   "Each epoch drew 480 examples per class from each domain. Within FF-C23, shuffled video cycles "
                   "gave each video a turn before sampling another frame. The history records actual counts by source and class.",
                   "", "Only the last two EfficientNet-B0 feature blocks and the existing classifier were trainable. "
                   "Feature BatchNorm running statistics stayed frozen. The objective was face-crop cross-entropy with AdamW, "
                   "feature LR 2e-6 and classifier LR 2e-5, batch 16 and seed 42.",
                   "", "Validation averaged face fake probabilities across up to 16 cached crops per video. "
                   "The decision threshold was 0.50 and minimum face coverage was 0.25.",
                   "", "## Supplementary development monitor", "",
                   f"The selected weights decided {monitor['decided']} of 75 videos in one evaluation after selection. "
                   f"Balanced accuracy was {monitor['balanced_accuracy']:.2%}, fake recall {monitor['fake_recall']:.2%}, "
                   f"real recall {monitor['real_recall']:.2%} and ROC-AUC {monitor['roc_auc_fake']:.4f}. "
                   "The monitor covers three identities. Cross-corpus portrait identity independence is unverified.",
                   "", "All seven manifest hashes passed preflight. Protected artifacts matched their hashes after training. "
                   "Both historical test sets were excluded.",
                   "", f"Checkpoint SHA-256 is `{provenance['sha256']}`. Full augmentation ranges and software versions are in "
                   "[the configuration](config.json). The [validation metrics](validation_metrics.json) include per-method recall "
                   "and confusion matrices."])
    (out / "training_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def run():
    if ACCEPTED.exists() or OUT.exists():
        raise FileExistsError("Experiment 11A outputs already exist")
    crops, videos, audit = load_inputs()
    initial_hashes = protected_hashes()
    OUT.mkdir(exist_ok=False)
    write_json(OUT / "preflight.json", audit | {"additional_protected_sha256": initial_hashes})
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    e10.seed_everything(CONFIG["seed"])
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    cuda = e10.DEVICE.type == "cuda"
    config = CONFIG | {
        "parent_sha256": audit["protected"]["experiment9_checkpoint"]["sha256"],
        "manifest_sha256": audit["manifest_sha256"], "device": str(e10.DEVICE), "cuda_amp": cuda,
        "gpu": torch.cuda.get_device_name() if cuda else None, "deterministic_algorithms": True,
        "software_versions": dict(python=platform.python_version(), torch=str(torch.__version__),
                                  torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                                  cudnn=torch.backends.cudnn.version(), pillow=PIL.__version__,
                                  opencv=cv2.__version__, sklearn=sklearn.__version__),
    }
    write_json(OUT / "config.json", config)
    print("Preflight passed. Device:", config["gpu"] or config["device"], flush=True)
    model = e10.load_model()
    train = crops["ff_train"] + crops["legacy_train"]
    batches = {key: loader(crops[key]) for key in ("ff_val", "legacy_valid")}
    parent = validate(model, crops, videos, batches)
    write_json(OUT / "parent_validation.json", parent)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": config["feature_lr"]},
        {"params": model.classifier.parameters(), "lr": config["classifier_lr"]},
    ], weight_decay=config["weight_decay"], betas=tuple(config["betas"]), eps=config["eps"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    history, best_rank, best_epoch = [], None, 0
    best = OUT / "candidate.pth"
    start = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        t0 = time.perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        indices = epoch_indices(train, epoch, config["draws_per_domain_class"])
        loss = train_one_epoch(model, optimizer, scaler, loader(train, augment=True, sampler=indices))
        metrics = validate(model, crops, videos, batches)
        rank = selection(metrics)
        if best_rank is None or rank > best_rank:
            best_rank, best_epoch = rank, epoch
            pending = best.with_suffix(".tmp")
            torch.save(checkpoint_metadata(config, epoch, metrics) | {"model_state_dict": model.state_dict()}, pending)
            os.replace(pending, best)
        ff = metrics["exp11_ff_val"]
        source_counts = Counter(f"{train[i].source}/{train[i].label}" for i in indices)
        row = dict(epoch=epoch, train_loss=loss, feature_lr=optimizer.param_groups[0]["lr"],
                   classifier_lr=optimizer.param_groups[1]["lr"], draws=len(indices),
                   unique_ff_videos=len({train[i].video for i in indices if train[i].video}),
                   fake_draws=sum(train[i].label == 0 for i in indices),
                   real_draws=sum(train[i].label == 1 for i in indices),
                   source_class_counts=json.dumps(dict(sorted(source_counts.items()))),
                   seconds=time.perf_counter() - t0, peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
                   eligible=rank[0], legacy_balanced_accuracy=metrics["exp11_old_crop_val"]["balanced_accuracy"],
                   **{k: ff[k] for k in ("balanced_accuracy", "accuracy", "real_recall", "fake_recall",
                                         "roc_auc_fake", "macro_f1", "decision_coverage")},
                   per_method_recall=json.dumps(ff["per_method_recall"]))
        history.append(row)
        with (OUT / "training_history.csv").open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        print(f"Epoch {epoch}: loss={loss:.4f}, rank={rank}, legacy={row['legacy_balanced_accuracy']:.4f}", flush=True)
        if early_stop(epoch, best_epoch):
            break
    duration = time.perf_counter() - start
    selected = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"], strict=True)
    dest = ACCEPTED if best_rank[0] else OUT / "efficientnet_b0_experiment11_diagnostic.pth"
    # Create the public name only after selection, and fail if it already exists.
    os.link(best, dest)
    best.unlink()
    metrics = selected["validation_metrics"]
    provenance = dict(checkpoint=dest.relative_to(ROOT).as_posix(), sha256=prep.compute_sha256(dest),
                      parent_sha256=config["parent_sha256"], epoch=best_epoch, accepted=best_rank[0],
                      epochs_completed=len(history), training_and_validation_seconds=duration,
                      peak_gpu_mib=max((r["peak_gpu_mib"] or 0) for r in history) if cuda else None,
                      stop_reason="patience" if early_stop(len(history), best_epoch) else "epoch_limit")
    write_json(OUT / "checkpoint_provenance.json", provenance)
    monitor = video_metrics(videos["monitor"], crops["monitor"], predict(model, loader(crops["monitor"])))
    write_json(OUT / "validation_metrics.json", metrics | {"celeb_dev_monitor": monitor})
    ff = metrics["exp11_ff_val"]
    write_json(OUT / "confusion_matrix.json", {"rows_true_columns_predicted": ["fake", "real"],
               "exp11_ff_val": ff["confusion_matrix_true_fake_real_pred_fake_real"]})
    write_json(OUT / "per_method_recall.json", ff["per_method_recall"])
    require(prep.verify_immutable_artifacts() == audit["protected"] and protected_hashes() == initial_hashes,
            "Protected artifacts changed during run")
    write_report(OUT, audit, provenance, parent, metrics, monitor)
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    try:
        run()
    except torch.OutOfMemoryError as exc:
        if OUT.is_dir():
            write_json(OUT / "oom.json", {"status": "aborted", "reason": str(exc), "batch_size": CONFIG["batch_size"]})
        raise
