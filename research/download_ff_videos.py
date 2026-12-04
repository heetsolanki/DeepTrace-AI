
from pathlib import Path
import csv
import time
import zipfile

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "xdxd003/ff-c23"
MANIFEST = Path(
    "data/ff_c23_metadata/experiment7_download_manifest.csv"
)
OUTPUT = Path("data/ff_c23_videos")
LOG = Path("data/ff_c23_metadata/experiment7_download_log.csv")

MAX_RETRIES = 3

api = KaggleApi()
api.authenticate()

df = pd.read_csv(MANIFEST)
OUTPUT.mkdir(parents=True, exist_ok=True)

if not LOG.exists():
    with LOG.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_path", "status", "message"])

def log_result(path, status, message=""):
    with LOG.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([path, status, message])

def locate_download(filename):
    basename = Path(filename).name

    candidates = [
        OUTPUT / filename,
        OUTPUT / basename,
        OUTPUT / (basename + ".zip"),
    ]

    return next(
        (p for p in candidates if p.exists()),
        None,
    )

def verify_file(path, expected_mb):
    if path is None:
        return False

    if path.suffix.lower() == ".zip":
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None

    actual_bytes = path.stat().st_size
    expected_bytes = float(expected_mb) * 1024 * 1024

    # Metadata sizes are rounded, so allow tolerance.
    return actual_bytes >= expected_bytes * 0.90

total = len(df)

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("FF-C23 Video Downloader")
print("=" * 60)
print("Videos to process:", total)

for index, row in enumerate(df.itertuples(index=False), start=1):
    remote_path = row.kaggle_path
    relative_path = row.file_path

    existing = locate_download(remote_path)

    if verify_file(existing, row.file_size_mb):
        print(f"[{index}/{total}] SKIP {relative_path}")
        continue

    success = False

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(
                f"[{index}/{total}] Downloading "
                f"{relative_path} (attempt {attempt})"
            )

            api.dataset_download_file(
                DATASET,
                file_name=remote_path,
                path=str(OUTPUT),
                force=True,
                quiet=True,
            )

            downloaded = locate_download(remote_path)

            if not verify_file(downloaded, row.file_size_mb):
                raise RuntimeError(
                    "Downloaded file missing or incomplete"
                )

            log_result(relative_path, "SUCCESS")
            success = True
            break

        except Exception as exc:
            print("  Error:", exc)

            if attempt < MAX_RETRIES:
                time.sleep(3 * attempt)
            else:
                log_result(
                    relative_path,
                    "FAILED",
                    str(exc),
                )

    if not success:
        print("  FAILED after retries")

print("\nDownload process finished.")
print("Log:", LOG)
