"""Phase 3C-2A: Celeb-DF v2 archive inspection, selective test-split extraction,
and OpenCV/checksum metadata validation.

Inspects ``data/celeb_df_v2/Celeb-DF-v2.zip`` without extracting the full
~9.5 GB corpus, verifies ``List_of_testing_videos.txt`` (518 official test
videos: 178 real / 340 fake), selectively extracts only ``List_of_testing_videos.txt``
and those 518 videos, computes SHA-256 checksums, validates OpenCV metadata and
the 60-second processing limit, and verifies all frozen protocols, model hashes,
and FF-C23 sealed-test evidence remain unmodified.

Does NOT download data, execute model inference, or alter any frozen splits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any
import zipfile
import zlib

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.video_processor import (
    MAX_VIDEO_DURATION,
    VideoDurationError,
    VideoProcessingError,
    get_video_metadata,
)
from research.video_evaluation.prepare_celebdf_eval import (
    CELEBDF_EXPECTED_TEST_COUNTS,
    DEFAULT_CELEBDF_ROOT,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_PROTOCOL_PATH,
    audit_experiment9_training_sources,
    parse_celebdf_testing_list,
    verify_immutable_ff_c23_artifacts,
    write_celebdf_manifest,
)
from research.video_evaluation.prepare_test_manifest import EXPECTED_YUNET_SHA256
from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    compute_sha256,
)


EXPECTED_CELEBDF_PROTOCOL_SHA256 = (
    "8225686cdd500648c4cd6cd0ab8730e1bd4d8b350de4e5d94d3fb8987312c8ec"
)
DEFAULT_ARCHIVE_NAME = "Celeb-DF-v2.zip"
DEFAULT_INVENTORY_PATH = (
    ROOT / "data" / "video_evaluation" / "manifests" / "celebdf_v2_acquisition_inventory.json"
)
DEFAULT_REPORT_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3c2a_extraction_report.json"
)
EXTRACT_CHUNK_BYTES = 1024 * 1024


def find_celebdf_archives(celebdf_root: Path = DEFAULT_CELEBDF_ROOT) -> list[Path]:
    """Locate .zip archives placed inside data/celeb_df_v2/."""
    if not celebdf_root.is_dir():
        raise FileNotFoundError(f"Celeb-DF directory not found: {celebdf_root}")
    archives = sorted(p for p in celebdf_root.glob("*.zip") if p.is_file())
    if not archives:
        raise FileNotFoundError(f"No .zip archives found in {celebdf_root}")
    return archives


def _read_unrestricted_opencv_metadata(video_path: Path) -> dict[str, Any] | None:
    """Read raw OpenCV header metadata without failing on >60s durations."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(float(capture.get(cv2.CAP_PROP_FRAME_COUNT))))
        width = int(round(float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))))
        height = int(round(float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        if fps <= 0 or frame_count <= 0 or width < 1 or height < 1:
            return None
        duration = round(frame_count / fps, 3)
        return {
            "fps": round(fps, 4),
            "frame_count": frame_count,
            "duration_seconds": duration,
            "width": width,
            "height": height,
        }
    finally:
        capture.release()


def _verify_frozen_protocols_and_models(
    *,
    repo_root: Path = ROOT,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    verify_binary_hashes: bool = True,
) -> dict[str, Any]:
    """Verify FF-C23 immutable evidence, Celeb-DF frozen protocol, and models."""
    immutable_ff = verify_immutable_ff_c23_artifacts(repo_root=repo_root)

    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Celeb-DF protocol not found: {protocol_path}")
    celeb_proto_sha = compute_sha256(protocol_path)
    if celeb_proto_sha != EXPECTED_CELEBDF_PROTOCOL_SHA256:
        raise ValueError(
            f"Frozen Celeb-DF protocol modified unexpectedly: "
            f"expected {EXPECTED_CELEBDF_PROTOCOL_SHA256}, got {celeb_proto_sha}"
        )

    ckpt_sha = None
    yunet_sha = None
    if verify_binary_hashes:
        ckpt_path = repo_root / "models" / "efficientnet_b0_experiment9_best.pth"
        yunet_path = repo_root / "models" / "face_detection" / "yunet.onnx"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Experiment 9 checkpoint missing: {ckpt_path}")
        if not yunet_path.is_file():
            raise FileNotFoundError(f"YuNet model missing: {yunet_path}")
        ckpt_sha = compute_sha256(ckpt_path)
        if ckpt_sha != EXPECTED_CHECKPOINT_SHA256:
            raise ValueError(
                f"Experiment 9 checkpoint SHA-256 mismatch: {ckpt_sha}"
            )
        yunet_sha = compute_sha256(yunet_path)
        if yunet_sha != EXPECTED_YUNET_SHA256:
            raise ValueError(f"YuNet ONNX SHA-256 mismatch: {yunet_sha}")

    return {
        "immutable_ff_c23": immutable_ff,
        "celebdf_protocol_path": (
            protocol_path.relative_to(repo_root).as_posix()
            if protocol_path.is_relative_to(repo_root)
            else protocol_path.as_posix()
        ),
        "celebdf_protocol_sha256": celeb_proto_sha,
        "celebdf_protocol_unchanged": True,
        "checkpoint_sha256": ckpt_sha,
        "yunet_sha256": yunet_sha,
    }


def inspect_celebdf_archive(
    archive_path: Path,
    *,
    celebdf_root: Path = DEFAULT_CELEBDF_ROOT,
    repo_root: Path = ROOT,
    verify_official_count: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], bytes]:
    """Inspect ZIP contents without full extraction and verify official test split."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Celeb-DF archive not found: {archive_path}")

    zip_size_bytes = archive_path.stat().st_size
    top_level_counts: Counter[str] = Counter()
    mp4_by_top_level: Counter[str] = Counter()

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        by_name: dict[str, zipfile.ZipInfo] = {}
        total_uncompressed_bytes = 0
        test_list_member: zipfile.ZipInfo | None = None

        for info in infos:
            normalized = info.filename.replace("\\", "/").lstrip("/")
            if not normalized:
                continue
            top = normalized.split("/")[0]
            top_level_counts[top] += 1
            if not info.is_dir():
                total_uncompressed_bytes += info.file_size
                by_name[normalized] = info
                if normalized.lower().endswith(".mp4"):
                    mp4_by_top_level[top] += 1
            if normalized == "List_of_testing_videos.txt":
                test_list_member = info

        staged_test_list = celebdf_root / "List_of_testing_videos.txt"
        if test_list_member is not None:
            test_list_bytes = zf.read(test_list_member)
            test_list_source = f"archive:{archive_path.name}!List_of_testing_videos.txt"
        elif staged_test_list.is_file():
            test_list_bytes = staged_test_list.read_bytes()
            test_list_source = f"staged:{staged_test_list.as_posix()}"
        else:
            raise FileNotFoundError(
                "List_of_testing_videos.txt was not found inside the ZIP archive or celebdf_root."
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_list = Path(tmp) / "List_of_testing_videos.txt"
            tmp_list.write_bytes(test_list_bytes)
            parsed_rows = parse_celebdf_testing_list(
                tmp_list,
                celebdf_root=celebdf_root,
                repo_root=repo_root,
                verify_official_count=verify_official_count,
            )

        missing_from_archive: list[str] = []
        selected_uncompressed_bytes = len(test_list_bytes)
        for row in parsed_rows:
            rel_path = row["relative_path"]
            member = by_name.get(rel_path)
            if member is None:
                missing_from_archive.append(rel_path)
            else:
                selected_uncompressed_bytes += member.file_size
                row["_zip_size"] = member.file_size
                row["_zip_crc"] = member.CRC

    if missing_from_archive:
        raise FileNotFoundError(
            f"{len(missing_from_archive)} official test videos missing from {archive_path.name}: "
            f"{missing_from_archive[:5]}"
        )

    subset_counts = Counter(row["source_subset"] for row in parsed_rows)
    label_counts = Counter(row["label_name"] for row in parsed_rows)
    free_bytes = shutil.disk_usage(celebdf_root).free

    inspection = {
        "archive_filename": archive_path.name,
        "archive_size_bytes": zip_size_bytes,
        "archive_size_mb": round(zip_size_bytes / (1024**2), 2),
        "archive_size_gb": round(zip_size_bytes / (1024**3), 3),
        "archive_total_entries": len(infos),
        "archive_total_uncompressed_gb": round(total_uncompressed_bytes / (1024**3), 3),
        "archive_top_level_entry_counts": dict(sorted(top_level_counts.items())),
        "archive_mp4_counts": dict(sorted(mp4_by_top_level.items())),
        "test_list_source": test_list_source,
        "test_list_sha256": hashlib.sha256(test_list_bytes).hexdigest(),
        "test_list_video_count": len(parsed_rows),
        "test_list_label_distribution": dict(sorted(label_counts.items())),
        "test_list_subset_distribution": dict(sorted(subset_counts.items())),
        "missing_from_archive_count": 0,
        "selected_uncompressed_bytes": selected_uncompressed_bytes,
        "selected_uncompressed_mb": round(selected_uncompressed_bytes / (1024**2), 2),
        "selected_uncompressed_gb": round(selected_uncompressed_bytes / (1024**3), 3),
        "workspace_free_gb": round(free_bytes / (1024**3), 2),
        "sufficient_disk_for_selective_extraction": free_bytes >= selected_uncompressed_bytes * 1.25,
    }
    return inspection, parsed_rows, test_list_bytes


def _write_bytes_atomic(dest_path: Path, data: bytes) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest_path.parent,
        prefix=".extract_",
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
        tmp_file.write(data)
    try:
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _compute_file_crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(EXTRACT_CHUNK_BYTES), b""):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def extract_official_test_subset(
    archive_path: Path,
    parsed_rows: list[dict[str, Any]],
    test_list_bytes: bytes,
    *,
    celebdf_root: Path = DEFAULT_CELEBDF_ROOT,
) -> dict[str, int]:
    """Selectively extract List_of_testing_videos.txt and only the test videos."""
    test_list_dest = celebdf_root / "List_of_testing_videos.txt"
    _write_bytes_atomic(test_list_dest, test_list_bytes)

    extracted_count = 0
    reused_existing_count = 0

    with zipfile.ZipFile(archive_path, "r") as zf:
        for row in parsed_rows:
            rel_path = row["relative_path"]
            dest_path = celebdf_root / rel_path
            expected_size = int(row["_zip_size"])
            expected_crc = int(row["_zip_crc"]) & 0xFFFFFFFF

            if (
                dest_path.is_file()
                and dest_path.stat().st_size == expected_size
                and _compute_file_crc32(dest_path) == expected_crc
            ):
                reused_existing_count += 1
                row["availability_status"] = "available"
                continue

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(rel_path, "r") as src_stream:
                with tempfile.NamedTemporaryFile(
                    dir=dest_path.parent,
                    prefix=f".{dest_path.stem}_",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    crc = 0
                    written = 0
                    while True:
                        chunk = src_stream.read(EXTRACT_CHUNK_BYTES)
                        if not chunk:
                            break
                        tmp_file.write(chunk)
                        written += len(chunk)
                        crc = zlib.crc32(chunk, crc)
                crc &= 0xFFFFFFFF

            if written != expected_size or crc != expected_crc:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Archive CRC/size check failed extracting {rel_path}: "
                    f"size {written}/{expected_size}, crc {crc:#x}/{expected_crc:#x}"
                )
            os.replace(tmp_path, dest_path)
            extracted_count += 1
            row["availability_status"] = "available"

    return {
        "extracted_new": extracted_count,
        "reused_existing": reused_existing_count,
        "total_ready": extracted_count + reused_existing_count,
    }


def validate_extracted_celebdf_videos(
    parsed_rows: list[dict[str, Any]],
    *,
    celebdf_root: Path = DEFAULT_CELEBDF_ROOT,
) -> dict[str, Any]:
    """Validate SHA-256, duplicates, OpenCV metadata, and 60s compatibility."""
    inventory_entries: list[dict[str, Any]] = []
    sha_to_videos: dict[str, list[str]] = defaultdict(list)

    missing_videos: list[str] = []
    corrupt_videos: list[dict[str, str]] = []
    duration_exceeded_videos: list[dict[str, Any]] = []
    total_bytes = 0
    durations: list[float] = []
    frame_counts: list[int] = []

    for row in parsed_rows:
        rel_path = row["relative_path"]
        video_path = celebdf_root / rel_path
        if not video_path.is_file():
            missing_videos.append(rel_path)
            continue

        file_size = video_path.stat().st_size
        if file_size <= 0:
            corrupt_videos.append({"video_id": rel_path, "error": "Zero-byte video file."})
            continue

        file_sha = compute_sha256(video_path)
        sha_to_videos[file_sha].append(rel_path)
        total_bytes += file_size

        compatible_60s = True
        meta_dict: dict[str, Any] | None = None
        try:
            meta = get_video_metadata(video_path)
            meta_dict = {
                "fps": round(meta.fps, 4),
                "frame_count": meta.frame_count,
                "duration_seconds": round(meta.duration_seconds, 3),
                "width": meta.width,
                "height": meta.height,
            }
        except VideoDurationError as error:
            compatible_60s = False
            meta_dict = _read_unrestricted_opencv_metadata(video_path)
            duration_exceeded_videos.append(
                {
                    "video_id": rel_path,
                    "source_subset": row["source_subset"],
                    "label_name": row["label_name"],
                    "duration_seconds": (
                        meta_dict["duration_seconds"] if meta_dict else None
                    ),
                    "frame_count": meta_dict["frame_count"] if meta_dict else None,
                    "reason": str(error),
                }
            )
        except VideoProcessingError as error:
            corrupt_videos.append({"video_id": rel_path, "error": str(error)})
            continue

        if meta_dict is not None:
            durations.append(float(meta_dict["duration_seconds"]))
            frame_counts.append(int(meta_dict["frame_count"]))

        inventory_entries.append(
            {
                "video_id": rel_path,
                "source_subset": row["source_subset"],
                "label_name": row["label_name"],
                "binary_label": row["binary_label"],
                "cluster_id": row["cluster_id"],
                "file_size_bytes": file_size,
                "sha256": file_sha,
                "zip_crc32": int(row.get("_zip_crc", 0)),
                "compatible_with_60s_limit": compatible_60s,
                "metadata": meta_dict,
            }
        )

    duplicate_sha_groups = {
        sha: vids for sha, vids in sha_to_videos.items() if len(vids) > 1
    }

    return {
        "verified_count": len(inventory_entries),
        "missing_count": len(missing_videos),
        "missing_videos": missing_videos,
        "corrupt_count": len(corrupt_videos),
        "corrupt_videos": corrupt_videos,
        "duration_exceeded_60s_count": len(duration_exceeded_videos),
        "duration_exceeded_60s_videos": duration_exceeded_videos,
        "duplicate_content_group_count": len(duplicate_sha_groups),
        "duplicate_content_groups": duplicate_sha_groups,
        "total_extracted_bytes": total_bytes,
        "total_extracted_mb": round(total_bytes / (1024**2), 2),
        "total_extracted_gb": round(total_bytes / (1024**3), 3),
        "duration_summary_seconds": {
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
            "mean": round(sum(durations) / len(durations), 3) if durations else None,
        },
        "frame_count_summary": {
            "min": min(frame_counts) if frame_counts else None,
            "max": max(frame_counts) if frame_counts else None,
            "mean": round(sum(frame_counts) / len(frame_counts), 2) if frame_counts else None,
        },
        "inventory": inventory_entries,
    }


def run_celebdf_extraction_and_verification(
    *,
    repo_root: Path = ROOT,
    celebdf_root: Path = DEFAULT_CELEBDF_ROOT,
    archive_path: Path | None = None,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    manifest_output_path: Path = DEFAULT_MANIFEST_PATH,
    inventory_output_path: Path = DEFAULT_INVENTORY_PATH,
    report_output_path: Path = DEFAULT_REPORT_PATH,
    verify_official_count: bool = True,
    verify_binary_hashes: bool = True,
) -> dict[str, Any]:
    """Run Phase 3C-2A inspection, selective extraction, and full validation."""
    immutable_check = _verify_frozen_protocols_and_models(
        repo_root=repo_root,
        protocol_path=protocol_path,
        verify_binary_hashes=verify_binary_hashes,
    )
    overlap_audit = audit_experiment9_training_sources(repo_root=repo_root)

    if archive_path is None:
        archives = find_celebdf_archives(celebdf_root)
        target_archive = archives[0]
        discovered_archives = [
            {
                "filename": arch.name,
                "size_bytes": arch.stat().st_size,
                "size_gb": round(arch.stat().st_size / (1024**3), 3),
            }
            for arch in archives
        ]
    else:
        target_archive = archive_path
        discovered_archives = [
            {
                "filename": target_archive.name,
                "size_bytes": target_archive.stat().st_size,
                "size_gb": round(target_archive.stat().st_size / (1024**3), 3),
            }
        ]

    inspection, parsed_rows, test_list_bytes = inspect_celebdf_archive(
        target_archive,
        celebdf_root=celebdf_root,
        repo_root=repo_root,
        verify_official_count=verify_official_count,
    )

    if not inspection["sufficient_disk_for_selective_extraction"]:
        raise RuntimeError(
            f"Insufficient free disk space ({inspection['workspace_free_gb']} GB) "
            f"for selective extraction ({inspection['selected_uncompressed_gb']} GB)."
        )

    extraction_stats = extract_official_test_subset(
        target_archive,
        parsed_rows,
        test_list_bytes,
        celebdf_root=celebdf_root,
    )

    # Strip temporary zip keys before writing CSV manifest
    clean_rows = [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in parsed_rows
    ]
    manifest_sha256 = write_celebdf_manifest(clean_rows, manifest_output_path)

    validation = validate_extracted_celebdf_videos(parsed_rows, celebdf_root=celebdf_root)

    inventory_payload = {
        "phase": "Phase 3C-2A",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_filename": target_archive.name,
        "test_list_sha256": inspection["test_list_sha256"],
        "manifest_path": (
            manifest_output_path.relative_to(repo_root).as_posix()
            if manifest_output_path.is_relative_to(repo_root)
            else manifest_output_path.as_posix()
        ),
        "manifest_sha256": manifest_sha256,
        "video_count": validation["verified_count"],
        "inventory": validation["inventory"],
    }
    inventory_output_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_output_path.write_text(
        json.dumps(inventory_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    inventory_sha256 = compute_sha256(inventory_output_path)

    ready_for_phase_3c2b = (
        validation["verified_count"] == len(clean_rows)
        and validation["missing_count"] == 0
        and validation["corrupt_count"] == 0
        and immutable_check["celebdf_protocol_unchanged"]
        and immutable_check["immutable_ff_c23"]["all_verified"]
    )

    summary_validation = {k: v for k, v in validation.items() if k != "inventory"}
    report = {
        "phase": "Phase 3C-2A",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "discovered_archives": discovered_archives,
        "archive_inspection": inspection,
        "extraction_stats": extraction_stats,
        "manifest": {
            "path": (
                manifest_output_path.relative_to(repo_root).as_posix()
                if manifest_output_path.is_relative_to(repo_root)
                else manifest_output_path.as_posix()
            ),
            "sha256": manifest_sha256,
            "row_count": len(clean_rows),
            "cluster_count": len({row["cluster_id"] for row in clean_rows}),
        },
        "inventory_path": (
            inventory_output_path.relative_to(repo_root).as_posix()
            if inventory_output_path.is_relative_to(repo_root)
            else inventory_output_path.as_posix()
        ),
        "inventory_sha256": inventory_sha256,
        "validation": summary_validation,
        "immutable_checks": immutable_check,
        "overlap_audit": overlap_audit,
        "max_video_duration_limit_seconds": MAX_VIDEO_DURATION,
        "ready_for_phase_3c2b": ready_for_phase_3c2b,
    }
    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3C-2A: Inspect Celeb-DF v2 archive and extract official test split."
    )
    parser.add_argument(
        "--celebdf-root",
        type=Path,
        default=DEFAULT_CELEBDF_ROOT,
        help="Directory holding Celeb-DF-v2.zip (defaults to data/celeb_df_v2).",
    )
    args = parser.parse_args()

    report = run_celebdf_extraction_and_verification(celebdf_root=args.celebdf_root)
    insp = report["archive_inspection"]
    ext = report["extraction_stats"]
    val = report["validation"]
    print(f"Archive: {insp['archive_filename']} ({insp['archive_size_gb']} GB)")
    print(f"Official test list verified: {insp['test_list_video_count']} videos ({insp['test_list_label_distribution']})")
    print(f"Extracted new: {ext['extracted_new']}, Reused: {ext['reused_existing']}")
    print(
        f"Verified: {val['verified_count']}/{insp['test_list_video_count']} | "
        f"Missing: {val['missing_count']} | Corrupt: {val['corrupt_count']} | "
        f">60s: {val['duration_exceeded_60s_count']} | Duplicate groups: {val['duplicate_content_group_count']}"
    )
    print(f"Extracted size: {val['total_extracted_mb']} MB ({val['total_extracted_gb']} GB)")
    print(f"Ready for Phase 3C-2B: {report['ready_for_phase_3c2b']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
