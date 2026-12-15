"""Phase 3B-1: Authorization-gated acquisition and metadata verification of the
frozen FF-C23 sealed test subset (240 videos / 30 components) using the staged
official FaceForensics++ download script.

Strictly avoids model inference, frame extraction for evaluation, Kaggle
mirrors, credential/URL logging, or modifying the frozen manifest and protocol.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.video_processor import (
    MAX_VIDEO_DURATION,
    VideoProcessingError,
    get_video_metadata,
)
from research.video_evaluation.prepare_test_manifest import (
    PROTOCOL_VERSION,
    TEST_MANIFEST_FIELDNAMES,
    validate_test_manifest_and_protocol,
)
from research.video_evaluation.prepare_val_manifest import (
    compute_sha256,
    load_original_ff_labels,
    read_csv_rows,
)


DEFAULT_MANIFEST_PATH = (
    ROOT / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
)
DEFAULT_PROTOCOL_PATH = (
    ROOT / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
)
DEFAULT_OFFICIAL_SCRIPT_PATH = (
    ROOT / "data" / "ff_c23_metadata" / "download-FaceForensics.py"
)
DEFAULT_INVENTORY_PATH = (
    ROOT / "data" / "video_evaluation" / "manifests" / "ff_c23_test_acquisition_inventory.json"
)
DEFAULT_DOWNLOAD_LOG_PATH = (
    ROOT / "data" / "video_evaluation" / "manifests" / "ff_c23_test_download_log.csv"
)
DEFAULT_REPORT_PATH = (
    ROOT / "research" / "video_evaluation" / "results" / "phase3b1_acquisition_report.json"
)

OFFICIAL_SOURCE_LABEL = "official_faceforensics_v3"
SUPPORTED_SERVERS = ("EU", "EU2", "CA")
MAX_RETRIES = 3
MAX_CONSECUTIVE_FAILURES = 5
SIZE_TOLERANCE_RATIO = 0.90
DOWNLOAD_CHUNK_BYTES = 64 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60.0

ACCESS_PROCEDURE_MESSAGE = (
    "FaceForensics++ dataset authorization has not been confirmed. "
    "Re-run with --confirm-ff-authorization only after confirming approval "
    "under the official FaceForensics++ Terms of Use."
)


class AuthorizationRequiredError(PermissionError):
    """Raised when dataset download is attempted without explicit authorization."""


def verify_frozen_artifacts(
    *,
    repo_root: Path = ROOT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    splits_csv: Path | None = None,
    original_csv_dir: Path | None = None,
    verify_binary_hashes: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    """Verify frozen manifest, protocol, model hashes, and split isolation."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen test manifest not found: {manifest_path}")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen protocol not found: {protocol_path}")

    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != TEST_MANIFEST_FIELDNAMES:
            raise ValueError(
                f"Unexpected frozen manifest columns: {reader.fieldnames}"
            )
        manifest_rows = list(reader)

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    splits_csv = splits_csv or (
        repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
    )
    original_csv_dir = original_csv_dir or (
        repo_root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
    )

    splits_rows = read_csv_rows(splits_csv)
    original_labels = load_original_ff_labels(original_csv_dir)

    validation = validate_test_manifest_and_protocol(
        manifest_rows,
        protocol,
        manifest_path=manifest_path,
        splits_rows=splits_rows,
        original_labels=original_labels,
        repo_root=repo_root,
        verify_binary_hashes=verify_binary_hashes,
    )
    if not validation["passed"]:
        raise ValueError(
            "Frozen Phase 3A artifact verification failed: "
            + "; ".join(validation["issues"])
        )

    return manifest_rows, protocol, validation


def load_official_downloader_spec(
    script_path: Path = DEFAULT_OFFICIAL_SCRIPT_PATH,
    *,
    server: str = "EU",
) -> tuple[str, dict[str, str]]:
    """
    Load the base URL and dataset path mapping from the locally staged official
    download-FaceForensics.py script without logging or persisting URLs.
    """
    if server not in SUPPORTED_SERVERS:
        raise ValueError(f"Unsupported official FF++ server {server!r}; choose from {SUPPORTED_SERVERS}.")
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Official FaceForensics++ download script not found: {script_path}"
        )

    spec = importlib.util.spec_from_file_location("ff_official_downloader", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load official download script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    original_argv = sys.argv
    try:
        sys.argv = [str(script_path), str(script_path.parent), "--server", server]
        parsed = module.parse_args()
    finally:
        sys.argv = original_argv

    base_url = str(parsed.base_url).rstrip("/") + "/"
    datasets_map = dict(module.DATASETS)
    return base_url, datasets_map


def build_official_relative_video_path(
    manipulation_method: str,
    source_video_id: str,
    datasets_map: dict[str, str],
) -> str:
    """Build the official FF++ c23 relative video path for a single manifest item."""
    dataset_subpath = datasets_map.get(manipulation_method)
    if not dataset_subpath:
        raise ValueError(
            f"Manipulation method {manipulation_method!r} missing from official DATASETS mapping."
        )
    return f"{dataset_subpath.strip('/')}/c23/videos/{source_video_id}.mp4"


def _is_size_valid(path: Path | None, expected_mb: float) -> bool:
    if path is None or not path.is_file():
        return False
    actual_bytes = path.stat().st_size
    if actual_bytes <= 0:
        return False
    expected_bytes = float(expected_mb) * 1024.0 * 1024.0
    return actual_bytes >= expected_bytes * SIZE_TOLERANCE_RATIO


def _stream_official_video(
    url: str,
    target_path: Path,
    *,
    timeout_seconds: float = DOWNLOAD_TIMEOUT_SECONDS,
) -> None:
    """Download a single video atomically without leaking the access URL on error."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=target_path.parent,
            prefix=".ff_dl_",
            suffix=".mp4.part",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
                while True:
                    chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
            tmp_file.flush()
        os.replace(tmp_path, target_path)
        tmp_path = None
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} while retrieving video.") from None
    except urllib.error.URLError as error:
        raise RuntimeError(f"Network error while retrieving video: {error.reason}") from None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _append_download_log(
    log_path: Path,
    video_id: str,
    status: str,
    message: str = "",
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["timestamp_utc", "video_id", "status", "message"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            video_id,
            status,
            message,
        ])


def download_test_subset(
    manifest_rows: list[dict[str, str]],
    *,
    repo_root: Path = ROOT,
    official_script_path: Path = DEFAULT_OFFICIAL_SCRIPT_PATH,
    download_log_path: Path = DEFAULT_DOWNLOAD_LOG_PATH,
    authorization_confirmed: bool = False,
    server: str = "EU",
    downloader_fn: Callable[[str, Path], None] | None = None,
    max_retries: int = MAX_RETRIES,
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
    retry_delay_seconds: float = 3.0,
) -> dict[str, Any]:
    """
    Selectively download only the frozen 240 test videos from the official FF++
    distribution after explicit authorization confirmation.
    """
    if not authorization_confirmed:
        raise AuthorizationRequiredError(ACCESS_PROCEDURE_MESSAGE)

    if downloader_fn is None:
        base_url, datasets_map = load_official_downloader_spec(
            official_script_path,
            server=server,
        )

        def official_fetch(remote_rel_path: str, dest_path: Path) -> None:
            _stream_official_video(base_url + remote_rel_path, dest_path)

        fetch_fn = official_fetch
    else:
        datasets_map = {
            "original": "original_sequences/youtube",
            "Deepfakes": "manipulated_sequences/Deepfakes",
            "FaceShifter": "manipulated_sequences/FaceShifter",
            "FaceSwap": "manipulated_sequences/FaceSwap",
        }
        fetch_fn = downloader_fn

    downloaded_count = 0
    skipped_existing_count = 0
    failed_videos: list[dict[str, str]] = []
    consecutive_failures = 0
    aborted_early = False

    for index, row in enumerate(manifest_rows, start=1):
        video_id = row["video_id"]
        method = row["manipulation_method"]
        source_video_id = row["source_video_id"]
        expected_mb = float(row["expected_file_size_mb"])
        target_path = repo_root / row["expected_local_relative_path"]

        if target_path.is_file() and _is_size_valid(target_path, expected_mb):
            try:
                get_video_metadata(target_path)
                skipped_existing_count += 1
                consecutive_failures = 0
                _append_download_log(download_log_path, video_id, "SKIPPED", "Already verified")
                continue
            except VideoProcessingError:
                target_path.unlink(missing_ok=True)

        remote_rel_path = build_official_relative_video_path(
            method, source_video_id, datasets_map
        )

        success = False
        last_error = ""
        for attempt in range(1, max_retries + 1):
            try:
                fetch_fn(remote_rel_path, target_path)
                if not _is_size_valid(target_path, expected_mb):
                    raise RuntimeError("Downloaded video file missing or below expected size.")
                get_video_metadata(target_path)
                downloaded_count += 1
                consecutive_failures = 0
                _append_download_log(download_log_path, video_id, "SUCCESS")
                success = True
                break
            except Exception as error:
                target_path.unlink(missing_ok=True)
                last_error = str(error)
                if attempt < max_retries and retry_delay_seconds > 0:
                    time.sleep(retry_delay_seconds * attempt)

        if not success:
            consecutive_failures += 1
            _append_download_log(download_log_path, video_id, "FAILED", last_error)
            failed_videos.append({"video_id": video_id, "error": last_error})
            if consecutive_failures >= max_consecutive_failures:
                aborted_early = True
                print(
                    f"Stopping early after {consecutive_failures} consecutive download failures."
                )
                break

        if index % 20 == 0 or index == len(manifest_rows):
            print(
                f"[{index}/{len(manifest_rows)}] "
                f"downloaded={downloaded_count} skipped={skipped_existing_count} "
                f"failed={len(failed_videos)}"
            )

    return {
        "source": OFFICIAL_SOURCE_LABEL,
        "server": server,
        "downloaded_count": downloaded_count,
        "skipped_existing_count": skipped_existing_count,
        "failed_count": len(failed_videos),
        "failed_videos": failed_videos,
        "aborted_early": aborted_early,
    }


def validate_downloaded_videos(
    manifest_rows: list[dict[str, str]],
    *,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    """
    Validate existence, nonzero size, filename/source matching, SHA-256, duplicates,
    and OpenCV metadata readability (no frame decoding for model inference).
    """
    inventory_entries: list[dict[str, Any]] = []
    sha_to_videos: dict[str, list[str]] = defaultdict(list)

    missing_videos: list[str] = []
    invalid_videos: list[dict[str, str]] = []
    frame_count_deviations: list[dict[str, Any]] = []
    component_valid_counts: Counter[str] = Counter()
    total_bytes = 0

    for row in manifest_rows:
        video_id = row["video_id"]
        rel_path = row["expected_local_relative_path"].replace("\\", "/")
        abs_path = repo_root / rel_path
        expected_filename = Path(video_id).name
        expected_frames = int(row["expected_frame_count"])
        component_id = row["component_id"]

        if Path(rel_path).name != expected_filename or Path(rel_path).stem != row["source_video_id"]:
            invalid_videos.append({
                "video_id": video_id,
                "reason": "Filename/source_video_id mismatch against manifest.",
            })
            continue

        if not abs_path.is_file():
            missing_videos.append(video_id)
            inventory_entries.append({
                "video_id": video_id,
                "component_id": component_id,
                "manipulation_method": row["manipulation_method"],
                "binary_label": int(row["binary_label"]),
                "relative_path": rel_path,
                "file_exists": False,
                "file_size_bytes": 0,
                "sha256": None,
                "metadata_valid": False,
                "validation_error": "missing_file",
            })
            continue

        size_bytes = abs_path.stat().st_size
        if size_bytes <= 0:
            invalid_videos.append({"video_id": video_id, "reason": "Zero-byte file."})
            inventory_entries.append({
                "video_id": video_id,
                "component_id": component_id,
                "manipulation_method": row["manipulation_method"],
                "binary_label": int(row["binary_label"]),
                "relative_path": rel_path,
                "file_exists": True,
                "file_size_bytes": 0,
                "sha256": None,
                "metadata_valid": False,
                "validation_error": "empty_file",
            })
            continue

        total_bytes += size_bytes
        sha256_hex = compute_sha256(abs_path)
        sha_to_videos[sha256_hex].append(video_id)

        try:
            meta = get_video_metadata(abs_path)
        except VideoProcessingError as error:
            invalid_videos.append({"video_id": video_id, "reason": str(error)})
            inventory_entries.append({
                "video_id": video_id,
                "component_id": component_id,
                "manipulation_method": row["manipulation_method"],
                "binary_label": int(row["binary_label"]),
                "relative_path": rel_path,
                "file_exists": True,
                "file_size_bytes": size_bytes,
                "sha256": sha256_hex,
                "metadata_valid": False,
                "validation_error": str(error),
            })
            continue

        frame_delta = meta.frame_count - expected_frames
        if frame_delta != 0:
            frame_count_deviations.append({
                "video_id": video_id,
                "expected_frame_count": expected_frames,
                "actual_frame_count": meta.frame_count,
                "delta": frame_delta,
            })

        component_valid_counts[component_id] += 1
        inventory_entries.append({
            "video_id": video_id,
            "component_id": component_id,
            "manipulation_method": row["manipulation_method"],
            "binary_label": int(row["binary_label"]),
            "relative_path": rel_path,
            "file_exists": True,
            "file_size_bytes": size_bytes,
            "sha256": sha256_hex,
            "metadata_valid": True,
            "fps": meta.fps,
            "frame_count": meta.frame_count,
            "expected_frame_count": expected_frames,
            "frame_count_delta": frame_delta,
            "duration_seconds": meta.duration_seconds,
            "within_60s_limit": meta.duration_seconds <= MAX_VIDEO_DURATION,
            "width": meta.width,
            "height": meta.height,
            "validation_error": None,
        })

    duplicate_sha256 = {
        digest: vids
        for digest, vids in sha_to_videos.items()
        if len(vids) > 1
    }

    valid_entries = [e for e in inventory_entries if e["metadata_valid"]]
    class_dist = dict(sorted(Counter(
        "real" if e["binary_label"] == 1 else "fake" for e in valid_entries
    ).items()))
    method_dist = dict(sorted(Counter(
        e["manipulation_method"] for e in valid_entries
    ).items()))
    expected_components = sorted({r["component_id"] for r in manifest_rows})
    complete_verified_components = [
        c for c in expected_components if component_valid_counts[c] == 8
    ]

    all_passed = (
        len(valid_entries) == len(manifest_rows)
        and not missing_videos
        and not invalid_videos
        and not duplicate_sha256
        and len(complete_verified_components) == len(expected_components)
    )

    return {
        "all_verified": all_passed,
        "expected_videos": len(manifest_rows),
        "verified_valid_videos": len(valid_entries),
        "missing_count": len(missing_videos),
        "missing_videos": missing_videos,
        "invalid_count": len(invalid_videos),
        "invalid_videos": invalid_videos,
        "duplicate_sha256_groups": duplicate_sha256,
        "total_storage_bytes": total_bytes,
        "total_storage_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "verified_class_distribution": class_dist,
        "verified_method_distribution": method_dist,
        "expected_components": len(expected_components),
        "complete_verified_components": len(complete_verified_components),
        "frame_count_deviations_count": len(frame_count_deviations),
        "frame_count_deviations": frame_count_deviations,
        "inventory": inventory_entries,
    }


def run_acquisition_workflow(
    *,
    repo_root: Path = ROOT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    official_script_path: Path = DEFAULT_OFFICIAL_SCRIPT_PATH,
    inventory_path: Path = DEFAULT_INVENTORY_PATH,
    download_log_path: Path = DEFAULT_DOWNLOAD_LOG_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    splits_csv: Path | None = None,
    original_csv_dir: Path | None = None,
    authorization_confirmed: bool = False,
    verify_only: bool = False,
    verify_binary_hashes: bool = True,
    server: str = "EU",
    downloader_fn: Callable[[str, Path], None] | None = None,
    retry_delay_seconds: float = 3.0,
) -> dict[str, Any]:
    """Run frozen preflight, optional official download, and metadata verification."""
    manifest_rows, protocol, frozen_validation = verify_frozen_artifacts(
        repo_root=repo_root,
        manifest_path=manifest_path,
        protocol_path=protocol_path,
        splits_csv=splits_csv,
        original_csv_dir=original_csv_dir,
        verify_binary_hashes=verify_binary_hashes,
    )

    download_summary = None
    if not verify_only:
        download_summary = download_test_subset(
            manifest_rows,
            repo_root=repo_root,
            official_script_path=official_script_path,
            download_log_path=download_log_path,
            authorization_confirmed=authorization_confirmed,
            server=server,
            downloader_fn=downloader_fn,
            retry_delay_seconds=retry_delay_seconds,
        )

    verification = validate_downloaded_videos(manifest_rows, repo_root=repo_root)

    inventory_payload = {
        "protocol_version": protocol["protocol_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": frozen_validation["manifest_sha256"],
        "inventory": verification["inventory"],
    }
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.write_text(
        json.dumps(inventory_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    report_payload = {
        "protocol_version": protocol["protocol_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": OFFICIAL_SOURCE_LABEL,
        "authorization_confirmed": authorization_confirmed,
        "verify_only": verify_only,
        "frozen_validation": frozen_validation,
        "download_summary": download_summary,
        "verification_summary": {
            k: v for k, v in verification.items() if k != "inventory"
        },
        "inventory_path": (
            inventory_path.relative_to(repo_root).as_posix()
            if inventory_path.is_relative_to(repo_root)
            else str(inventory_path)
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3B-1: Acquire and verify the frozen 240-video FF-C23 test subset."
    )
    parser.add_argument(
        "--confirm-ff-authorization",
        action="store_true",
        help="Confirm explicit FaceForensics++ research Terms of Use authorization before downloading.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify frozen artifacts and any locally staged test files without downloading.",
    )
    parser.add_argument(
        "--server",
        choices=SUPPORTED_SERVERS,
        default="EU",
        help="Official FaceForensics++ server mirror choice.",
    )
    args = parser.parse_args()

    try:
        report = run_acquisition_workflow(
            authorization_confirmed=args.confirm_ff_authorization,
            verify_only=args.verify_only,
            server=args.server,
        )
    except AuthorizationRequiredError as error:
        print(f"STOPPED: {error}")
        return 2

    vs = report["verification_summary"]
    print(
        f"Verified videos: {vs['verified_valid_videos']}/{vs['expected_videos']} | "
        f"Missing: {vs['missing_count']} | Invalid: {vs['invalid_count']} | "
        f"Storage: {vs['total_storage_mb']} MB"
    )
    return 0 if vs["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
