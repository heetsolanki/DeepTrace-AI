"""Check the frozen LOGO manifest. Exits with an error if any check fails."""

import argparse
import json
import sys
from collections import Counter

import numpy as np

from logo_common import MANIFEST_DIR, PHASH_LIMIT, ROOT, read_csv, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-files", action="store_true", help="do not re-hash images")
    args = parser.parse_args()
    manifest = MANIFEST_DIR / "logo_manifest_v1.csv"
    opened_file = MANIFEST_DIR / "opened_test_images_v1.csv"
    report = json.loads((MANIFEST_DIR / "logo_manifest_v1.report.json").read_text(encoding="utf-8"))
    rows = read_csv(manifest.relative_to(ROOT))
    opened = read_csv(opened_file.relative_to(ROOT))
    checks = {
        "manifest_hash": sha256_file(manifest) == report["manifest_sha256"],
        "opened_list_hash": sha256_file(opened_file) == report["opened_list_sha256"],
        "unique_paths": len({r["path"] for r in rows}) == len(rows),
        "unique_content": len({r["sha256"] for r in rows}) == len(rows),
        "label_mapping": all((r["label"] == "fake") == (r["binary_label"] == "0") for r in rows),
    }
    opened_hashes = {r["sha256"] for r in opened if r["sha256"]}
    opened_paths = {r["path"] for r in opened}
    checks["no_opened_test_image"] = not any(
        r["path"] in opened_paths or r["sha256"] in opened_hashes for r in rows
    )
    partitions = {}
    for row in rows:
        partitions.setdefault(row["group_id"], set()).add(row["partition"])
    checks["groups_stay_in_one_partition"] = all(len(v) == 1 for v in partitions.values())
    counts = Counter((r["source"], r["partition"]) for r in rows)
    checks["expected_counts"] = all(
        counts[(source, part)] == size
        for source, parts in report["sizes"].items() for part, size in parts.items()
    )
    values = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    closest = 64
    for index in range(len(values) - 1):
        delta = np.bitwise_xor(values[index + 1:], values[index])
        bits = np.unpackbits(delta.view(np.uint8)).reshape(-1, 64).sum(axis=1)
        closest = min(closest, int(bits.min()))
    checks["no_near_duplicates"] = closest > PHASH_LIMIT
    if not args.skip_files:
        checks["image_files_unchanged"] = all(
            sha256_file(ROOT / r["path"]) == r["sha256"] for r in rows
        )
    for name, passed in checks.items():
        print("PASS" if passed else "FAIL", name)
    print("Closest perceptual distance:", closest)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
