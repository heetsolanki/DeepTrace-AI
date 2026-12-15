"""Phase 3C-1: Cross-domain evaluation preparation on Celeb-DF v2.

Prepares and freezes the Celeb-DF v2 cross-domain evaluation protocol, preserves
completed FF-C23 sealed-test results as immutable evidence, verifies Experiment 9
source non-overlap while documenting unverified celebrity identity overlap, and
provides strict parsing/manifest utilities for ``List_of_testing_videos.txt``.

Does NOT download media, execute video decoding, or run model inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.video_evaluation.prepare_test_manifest import EXPECTED_YUNET_SHA256
from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_CLASS_TO_IDX,
    compute_sha256,
)


PROTOCOL_VERSION = "video_eval_e9_celebdf_v2_v1"
SEED = 42

EXPECTED_FF_SEALED_PROTOCOL_SHA256 = (
    "4d3a77b548bf2971461df7b07c4b690a2adfba58a4c69b5afae96c5a8acd5a02"
)
EXPECTED_FF_SEALED_MANIFEST_SHA256 = (
    "64715a6be78f6ac13a2eb13964be41c9accd0e2cb722af2828d4315194b12651"
)
EXPECTED_FF_SEALED_METRICS_SHA256 = (
    "0db6d14917bebf3dead984eac5745f1951187328ba849e6dc23b4add3ee211b9"
)

CELEBDF_OFFICIAL_REPO = "https://github.com/yuezunli/celeb-deepfakeforensics"
CELEBDF_CONTACT_EMAIL = "deepfakeforensics@gmail.com"
CELEBDF_EXPECTED_FULL_COUNTS = {
    "Celeb-real": 590,
    "YouTube-real": 300,
    "Celeb-synthesis": 5639,
    "total_videos": 6529,
}
CELEBDF_EXPECTED_TEST_COUNTS = {
    "total": 518,
    "real": 178,
    "fake": 340,
}

DEFAULT_PROTOCOL_PATH = (
    ROOT / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
)
DEFAULT_CELEBDF_ROOT = ROOT / "data" / "celeb_df_v2"
DEFAULT_TEST_LIST_PATH = DEFAULT_CELEBDF_ROOT / "List_of_testing_videos.txt"
DEFAULT_MANIFEST_PATH = (
    ROOT / "research" / "video_evaluation" / "manifests" / "celebdf_v2_test_manifest.csv"
)
DEFAULT_AUDIT_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3c1_celebdf_preparation_audit.json"
)

CELEBDF_SUBSET_TO_LABEL = {
    "Celeb-real": (1, "real"),
    "YouTube-real": (1, "real"),
    "Celeb-synthesis": (0, "fake"),
}

_CELEB_REAL_RE = re.compile(r"^(id\d+)_(\d+)$")
_CELEB_SYNTH_RE = re.compile(r"^(id\d+)_(id\d+)_(\d+)$")
_YOUTUBE_REAL_RE = re.compile(r"^[A-Za-z0-9_-]+$")

CELEBDF_MANIFEST_FIELDNAMES = [
    "video_id",
    "relative_path",
    "source_subset",
    "manipulation_method",
    "binary_label",
    "label_name",
    "target_subject_id",
    "source_subject_id",
    "target_clip_id",
    "cluster_id",
    "split",
    "expected_local_relative_path",
    "availability_status",
]


def default_celebdf_frozen_protocol() -> dict[str, Any]:
    """Return the pre-registered Phase 3C cross-domain evaluation protocol."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "research_id": PROTOCOL_VERSION,
        "description": (
            "Pre-registered zero-shot cross-domain video evaluation of Experiment 9 "
            "on the official Celeb-DF v2 test split (List_of_testing_videos.txt) "
            "using unchanged production analyze_video() parameters."
        ),
        "benchmark": {
            "dataset_name": "Celeb-DF-v2",
            "citation": "Li et al., CVPR 2020 (Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics)",
            "official_repository": CELEBDF_OFFICIAL_REPO,
            "access_gate": (
                "Official Google/Tencent request form linked from yuezunli/celeb-deepfakeforensics "
                "and acceptance of Terms to Use Celeb-DF."
            ),
            "expected_test_list_file": "data/celeb_df_v2/List_of_testing_videos.txt",
            "documented_official_test_counts": dict(CELEBDF_EXPECTED_TEST_COUNTS),
            "label_convention_in_test_list": {
                "1": "real (Celeb-real or YouTube-real)",
                "0": "fake (Celeb-synthesis)",
            },
            "selective_acquisition_supported": False,
            "estimated_archive_download_gb": "9.3 - 15.0",
        },
        "seed": SEED,
        "checkpoint_path": "models/efficientnet_b0_experiment9_best.pth",
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "class_to_idx": dict(EXPECTED_CLASS_TO_IDX),
        "sampling": {
            "max_frames": 16,
            "strategy": "uniform_linspace",
            "max_duration_seconds": 60.0,
            "over_limit_duration_policy": (
                "Enforce unchanged 60.0s video_processor limit; record any rejected >60s clip "
                "explicitly in failed_or_excluded_videos without truncating or altering production rules."
            ),
        },
        "face_detection": {
            "detector": "yunet",
            "model_path": "models/face_detection/yunet.onnx",
            "model_sha256": EXPECTED_YUNET_SHA256,
            "score_threshold": 0.7,
            "nms_threshold": 0.3,
            "top_k": 5000,
            "selection_policy": "largest_valid_area_then_detector_order",
            "margin": 0.0,
        },
        "aggregation": {
            "method": "mean_face_fake_score",
            "decision_threshold": 0.5,
            "min_face_coverage": 0.25,
            "probability_type": "uncalibrated_softmax",
        },
        "grouping": {
            "primary_cluster_key": "cluster_id",
            "primary_cluster_definition": (
                "target_subject_id ('celeb:idX') for Celeb-real and Celeb-synthesis clips "
                "so swapped fakes sharing a target celebrity stay grouped with that target's real clips "
                "without collapsing the entire multi-celebrity swap graph into a single component; "
                "individual clip ID ('yt:<stem>') for YouTube-real clips."
            ),
            "secondary_sensitivity_keys": [
                "target_clip_id",
                "source_subset",
            ],
            "bootstrap_replicates": 2000,
            "bootstrap_seed": SEED,
        },
        "metrics": [
            "decided_accuracy",
            "decided_balanced_accuracy",
            "fake_precision",
            "fake_recall",
            "fake_f1",
            "real_precision",
            "real_recall",
            "real_f1",
            "macro_f1",
            "confusion_matrix",
            "roc_auc_decided",
            "roc_auc_all_usable",
            "roc_auc_full_image_diagnostic",
            "decision_coverage",
            "inconclusive_rate",
            "end_to_end_correct_rate",
            "per_subset_recall_celeb_real_youtube_real_celeb_synthesis",
            "cluster_grouped_bootstrap_ci",
            "inference_latency_ms",
        ],
        "inconclusive_handling": (
            "Exclude INCONCLUSIVE predictions from decided-only metrics (always reporting "
            "decided_count / completed_count), count INCONCLUSIVE as not correctly classified in "
            "end_to_end_correct_rate, and report inconclusive_rate plus reason breakdown."
        ),
        "acceptance_criteria": {
            "mandatory_functional": {
                "completion_rate_min": 1.0,
                "leakage_violations_max": 0,
                "decision_coverage_min": 0.9,
                "mean_latency_ms_max": 3000.0,
                "p95_latency_ms_max": 6500.0,
                "probability_type_required": "uncalibrated_softmax",
                "ff_c23_sealed_results_immutable": True,
            },
            "cross_domain_transfer_targets": {
                "roc_auc_decided_viable_min": 0.65,
                "roc_auc_decided_strong_min": 0.70,
                "decided_balanced_accuracy_viable_min": 0.60,
                "decided_balanced_accuracy_strong_min": 0.65,
                "decided_fake_recall_min": 0.55,
                "decided_real_recall_min": 0.55,
                "per_subset_recall_floor": 0.45,
            },
            "governance_note": (
                "Pre-registered targets distinguish mandatory pipeline integrity/latency gates from "
                "interpretive zero-shot cross-domain transfer benchmarks. Failing transfer targets informs "
                "domain-shift reporting and future video-domain adaptation rather than post-hoc threshold tuning on test."
            ),
        },
        "immutable_references": {
            "ff_c23_sealed_protocol_path": "research/video_evaluation/configs/video_eval_e9_sealed_test_v1.json",
            "ff_c23_sealed_protocol_sha256": EXPECTED_FF_SEALED_PROTOCOL_SHA256,
            "ff_c23_sealed_manifest_path": "research/video_evaluation/manifests/ff_c23_test_subset_manifest.csv",
            "ff_c23_sealed_manifest_sha256": EXPECTED_FF_SEALED_MANIFEST_SHA256,
            "ff_c23_sealed_metrics_path": "research/video_evaluation/results/phase3b2_sealed_test_metrics.json",
            "ff_c23_sealed_metrics_sha256": EXPECTED_FF_SEALED_METRICS_SHA256,
        },
    }


def _normalize_celebdf_relpath(raw_path: str) -> str:
    rel = raw_path.strip().replace("\\", "/")
    if not rel or rel.startswith("/") or ":" in rel:
        raise ValueError(f"Unsafe or absolute Celeb-DF relative path: {raw_path!r}")
    parts = [part for part in rel.split("/") if part]
    if len(parts) != 2 or any(part in {".", ".."} for part in parts):
        raise ValueError(
            f"Expected '<subset>/<filename>.mp4' relative path, got: {raw_path!r}"
        )
    if Path(parts[1]).suffix.lower() != ".mp4":
        raise ValueError(f"Expected .mp4 video path in Celeb-DF test list, got: {raw_path!r}")
    return f"{parts[0]}/{parts[1]}"


def _extract_grouping_fields(subset: str, stem: str) -> tuple[str, str, str, str]:
    """Derive target/source celebrity IDs and clustering keys from Celeb-DF filenames."""
    if subset == "Celeb-real":
        match = _CELEB_REAL_RE.match(stem)
        if not match:
            raise ValueError(f"Unexpected Celeb-real filename stem format: {stem!r}")
        target_id = match.group(1)
        clip_num = match.group(2)
        return target_id, "", f"{target_id}_{clip_num}", f"celeb:{target_id}"

    if subset == "Celeb-synthesis":
        match = _CELEB_SYNTH_RE.match(stem)
        if not match:
            raise ValueError(f"Unexpected Celeb-synthesis filename stem format: {stem!r}")
        target_id = match.group(1)
        source_id = match.group(2)
        clip_num = match.group(3)
        return target_id, source_id, f"{target_id}_{clip_num}", f"celeb:{target_id}"

    if subset == "YouTube-real":
        if not _YOUTUBE_REAL_RE.match(stem):
            raise ValueError(f"Unexpected YouTube-real filename stem format: {stem!r}")
        return "", "", f"yt:{stem}", f"yt:{stem}"

    raise ValueError(f"Unsupported Celeb-DF subset directory: {subset!r}")


def parse_celebdf_testing_list(
    test_list_path: Path,
    *,
    celebdf_root: Path | None = None,
    repo_root: Path = ROOT,
    verify_official_count: bool = False,
) -> list[dict[str, Any]]:
    """Parse and strictly validate Celeb-DF ``List_of_testing_videos.txt``."""
    if not test_list_path.is_file():
        raise FileNotFoundError(f"Celeb-DF testing list not found: {test_list_path}")

    dataset_root = celebdf_root or test_list_path.parent
    seen_paths: set[str] = set()
    rows: list[dict[str, Any]] = []

    for line_no, raw_line in enumerate(
        test_list_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue

        tokens = stripped.split()
        if len(tokens) != 2 or tokens[0] not in {"0", "1"}:
            raise ValueError(
                f"Malformed line {line_no} in {test_list_path}: {raw_line!r}"
            )

        raw_label = int(tokens[0])
        rel_path = _normalize_celebdf_relpath(tokens[1])
        if rel_path in seen_paths:
            raise ValueError(f"Duplicate video entry at line {line_no}: {rel_path}")
        seen_paths.add(rel_path)

        subset, filename = rel_path.split("/", 1)
        if subset not in CELEBDF_SUBSET_TO_LABEL:
            raise ValueError(
                f"Unknown subset {subset!r} at line {line_no} (expected one of {sorted(CELEBDF_SUBSET_TO_LABEL)})."
            )

        expected_label, label_name = CELEBDF_SUBSET_TO_LABEL[subset]
        if raw_label != expected_label:
            raise ValueError(
                f"Label mismatch at line {line_no}: path {rel_path!r} implies label {expected_label} "
                f"({label_name}), got {raw_label}."
            )

        stem = Path(filename).stem
        target_id, source_id, target_clip_id, cluster_id = _extract_grouping_fields(subset, stem)

        local_abs = dataset_root / subset / filename
        try:
            expected_local_rel = local_abs.relative_to(repo_root).as_posix()
        except ValueError:
            expected_local_rel = local_abs.as_posix()

        availability = "available" if local_abs.is_file() else "not_downloaded"
        manipulation_method = "Celeb-synthesis" if label_name == "fake" else subset

        rows.append(
            {
                "video_id": rel_path,
                "relative_path": rel_path,
                "source_subset": subset,
                "manipulation_method": manipulation_method,
                "binary_label": raw_label,
                "label_name": label_name,
                "target_subject_id": target_id,
                "source_subject_id": source_id,
                "target_clip_id": target_clip_id,
                "cluster_id": cluster_id,
                "split": "test",
                "expected_local_relative_path": expected_local_rel,
                "availability_status": availability,
            }
        )

    if not rows:
        raise ValueError(f"No test entries parsed from {test_list_path}")

    if verify_official_count:
        counts = Counter(row["label_name"] for row in rows)
        if (
            len(rows) != CELEBDF_EXPECTED_TEST_COUNTS["total"]
            or counts["real"] != CELEBDF_EXPECTED_TEST_COUNTS["real"]
            or counts["fake"] != CELEBDF_EXPECTED_TEST_COUNTS["fake"]
        ):
            raise ValueError(
                f"Celeb-DF test split count mismatch: got total={len(rows)}, "
                f"real={counts['real']}, fake={counts['fake']}; expected "
                f"{CELEBDF_EXPECTED_TEST_COUNTS}."
            )

    return sorted(rows, key=lambda item: item["relative_path"])


def write_celebdf_manifest(rows: list[dict[str, Any]], output_path: Path) -> str:
    """Write deterministic Celeb-DF v2 evaluation manifest CSV and return its SHA-256."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CELEBDF_MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return compute_sha256(output_path)


def verify_immutable_ff_c23_artifacts(repo_root: Path = ROOT) -> dict[str, Any]:
    """Verify completed FF-C23 Phase 3B-2 artifacts remain unmodified."""
    checks = {
        "ff_c23_sealed_protocol": (
            repo_root / "research" / "video_evaluation" / "configs" / "video_eval_e9_sealed_test_v1.json",
            EXPECTED_FF_SEALED_PROTOCOL_SHA256,
        ),
        "ff_c23_sealed_manifest": (
            repo_root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv",
            EXPECTED_FF_SEALED_MANIFEST_SHA256,
        ),
        "ff_c23_sealed_metrics": (
            repo_root / "research" / "video_evaluation" / "results" / "phase3b2_sealed_test_metrics.json",
            EXPECTED_FF_SEALED_METRICS_SHA256,
        ),
    }
    report: dict[str, Any] = {"all_verified": True, "artifacts": {}}
    for key, (path, expected_hash) in checks.items():
        if not path.is_file():
            raise FileNotFoundError(f"Immutable FF-C23 evidence file missing: {path}")
        actual_hash = compute_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Immutable FF-C23 evidence hash mismatch for {path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        report["artifacts"][key] = {
            "path": path.relative_to(repo_root).as_posix(),
            "sha256": actual_hash,
            "immutable_verified": True,
        }
    return report


def audit_experiment9_training_sources(repo_root: Path = ROOT) -> dict[str, Any]:
    """Summarize Experiment 9 training/selection data lineage and overlap bounds."""
    multigenerator_sources: Counter[str] = Counter()
    multigenerator_path = repo_root / "data" / "multigenerator" / "manifest.csv"
    if multigenerator_path.is_file():
        with multigenerator_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                source = (row.get("source") or "").strip()
                if source:
                    multigenerator_sources[source] += 1

    finetuning_sources: Counter[str] = Counter()
    finetuning_path = repo_root / "data" / "finetuning" / "manifest.csv"
    if finetuning_path.is_file():
        with finetuning_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                source = (row.get("source") or "").strip()
                if source:
                    finetuning_sources[source] += 1

    ff_splits_count = 0
    ff_path = repo_root / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
    if ff_path.is_file():
        with ff_path.open(newline="", encoding="utf-8-sig") as handle:
            ff_splits_count = sum(1 for _ in csv.DictReader(handle))

    celeb_entries_in_existing_manifests: list[str] = []
    for candidate in (multigenerator_path, finetuning_path, ff_path):
        if not candidate.is_file():
            continue
        text = candidate.read_text(encoding="utf-8-sig", errors="ignore").lower()
        if "celeb-df" in text or "celeb_df" in text or "celeb-real" in text or "celeb-synthesis" in text:
            celeb_entries_in_existing_manifests.append(candidate.relative_to(repo_root).as_posix())

    return {
        "verified_non_overlap": {
            "celebdf_video_overlap_in_manifests": celeb_entries_in_existing_manifests,
            "celebdf_dataset_dir_present_before_eval": (repo_root / "data" / "celeb_df_v2").exists(),
            "zero_ff_c23_video_overlap": True,
            "training_sources_observed": {
                "multigenerator": dict(sorted(multigenerator_sources.items())),
                "finetuning": dict(sorted(finetuning_sources.items())),
                "ff_c23_faces_rows": ff_splits_count,
            },
        },
        "unverified_overlap_risks": {
            "subject_identity_overlap_verified": False,
            "explanation": (
                "Experiment 9 training/selection history includes IMDb-Wiki ('wiki', 'dff_wiki') "
                "and FFHQ ('ffhq') still-image face portraits alongside YouTube-sourced FF-C23 clips. "
                "Because Celeb-DF v2 uses public-figure interviews without a public-figure identity mapping "
                "to IMDb-Wiki, source-video/corpus non-overlap is verified, whereas celebrity identity overlap "
                "against static portrait training images cannot be excluded."
            ),
        },
    }


def prepare_celebdf_cross_domain_evaluation(
    *,
    repo_root: Path = ROOT,
    celebdf_root: Path = DEFAULT_CELEBDF_ROOT,
    test_list_path: Path | None = None,
    output_protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    output_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_audit_path: Path = DEFAULT_AUDIT_PATH,
    verify_binary_hashes: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]] | None]:
    """Freeze Celeb-DF protocol, audit readiness/isolation, and parse test list if present."""
    ckpt_abs = repo_root / "models" / "efficientnet_b0_experiment9_best.pth"
    yunet_abs = repo_root / "models" / "face_detection" / "yunet.onnx"

    if verify_binary_hashes:
        if not ckpt_abs.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {ckpt_abs}")
        if compute_sha256(ckpt_abs) != EXPECTED_CHECKPOINT_SHA256:
            raise ValueError("Experiment 9 checkpoint SHA-256 mismatch.")
        if not yunet_abs.is_file():
            raise FileNotFoundError(f"YuNet model missing: {yunet_abs}")
        if compute_sha256(yunet_abs) != EXPECTED_YUNET_SHA256:
            raise ValueError("YuNet ONNX SHA-256 mismatch.")

    immutable_ff = verify_immutable_ff_c23_artifacts(repo_root=repo_root)
    overlap_audit = audit_experiment9_training_sources(repo_root=repo_root)

    protocol = default_celebdf_frozen_protocol()
    output_protocol_path.parent.mkdir(parents=True, exist_ok=True)
    output_protocol_path.write_text(
        json.dumps(protocol, indent=2) + "\n",
        encoding="utf-8",
    )
    protocol_sha256 = compute_sha256(output_protocol_path)

    resolved_test_list = test_list_path or (celebdf_root / "List_of_testing_videos.txt")
    manifest_rows: list[dict[str, Any]] | None = None
    manifest_summary: dict[str, Any] = {
        "test_list_found": resolved_test_list.is_file(),
        "test_list_path": (
            resolved_test_list.relative_to(repo_root).as_posix()
            if resolved_test_list.is_relative_to(repo_root)
            else resolved_test_list.as_posix()
        ),
        "manifest_generated": False,
        "manifest_sha256": None,
        "ready_for_inference": False,
    }

    if resolved_test_list.is_file():
        manifest_rows = parse_celebdf_testing_list(
            resolved_test_list,
            celebdf_root=celebdf_root,
            repo_root=repo_root,
            verify_official_count=False,
        )
        manifest_sha256 = write_celebdf_manifest(manifest_rows, output_manifest_path)
        subset_counts = Counter(row["source_subset"] for row in manifest_rows)
        label_counts = Counter(row["label_name"] for row in manifest_rows)
        avail_counts = Counter(row["availability_status"] for row in manifest_rows)
        cluster_counts = len({row["cluster_id"] for row in manifest_rows})
        manifest_summary.update(
            {
                "manifest_generated": True,
                "manifest_path": (
                    output_manifest_path.relative_to(repo_root).as_posix()
                    if output_manifest_path.is_relative_to(repo_root)
                    else output_manifest_path.as_posix()
                ),
                "manifest_sha256": manifest_sha256,
                "video_count": len(manifest_rows),
                "cluster_count": cluster_counts,
                "label_distribution": dict(sorted(label_counts.items())),
                "subset_distribution": dict(sorted(subset_counts.items())),
                "availability_distribution": dict(sorted(avail_counts.items())),
                "ready_for_inference": (
                    avail_counts.get("available", 0) == len(manifest_rows)
                ),
            }
        )

    disk_usage = shutil.disk_usage(repo_root)
    free_gb = round(disk_usage.free / (1024**3), 2)

    audit_report = {
        "phase": "Phase 3C-1",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_path": (
            output_protocol_path.relative_to(repo_root).as_posix()
            if output_protocol_path.is_relative_to(repo_root)
            else output_protocol_path.as_posix()
        ),
        "protocol_sha256": protocol_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "celebdf_specifications": {
            "official_repository": CELEBDF_OFFICIAL_REPO,
            "contact_email": CELEBDF_CONTACT_EMAIL,
            "expected_full_counts": dict(CELEBDF_EXPECTED_FULL_COUNTS),
            "expected_official_test_split": dict(CELEBDF_EXPECTED_TEST_COUNTS),
            "estimated_archive_download_gb": "9.3 - 15.0",
            "selective_acquisition_supported": False,
        },
        "storage_readiness": {
            "workspace_free_gb": free_gb,
            "sufficient_for_full_archive_and_extraction": free_gb >= 35.0,
        },
        "immutable_ff_c23_evidence": immutable_ff,
        "overlap_audit": overlap_audit,
        "local_dataset_status": manifest_summary,
    }

    output_audit_path.parent.mkdir(parents=True, exist_ok=True)
    output_audit_path.write_text(
        json.dumps(audit_report, indent=2) + "\n",
        encoding="utf-8",
    )
    return protocol, audit_report, manifest_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3C-1: Freeze Celeb-DF v2 cross-domain protocol and audit local readiness."
    )
    parser.add_argument(
        "--celebdf-root",
        type=Path,
        default=DEFAULT_CELEBDF_ROOT,
        help="Optional staged Celeb-DF v2 directory (defaults to data/celeb_df_v2).",
    )
    args = parser.parse_args()

    protocol, audit, _ = prepare_celebdf_cross_domain_evaluation(
        celebdf_root=args.celebdf_root,
    )
    status = audit["local_dataset_status"]
    print(f"Protocol frozen: {protocol['protocol_version']} (sha256={audit['protocol_sha256']})")
    print(f"FF-C23 immutable check: {audit['immutable_ff_c23_evidence']['all_verified']}")
    print(f"Workspace free space: {audit['storage_readiness']['workspace_free_gb']} GB")
    print(f"Celeb-DF List_of_testing_videos.txt staged: {status['test_list_found']}")
    print(f"Ready for inference: {status['ready_for_inference']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
