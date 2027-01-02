"""Build the version 3 evaluation list for Experiment 16. Trains nothing.

New photos and fakes, plus one authentic frame from each of 400 videos that no
image experiment has used. Frames are saved in data/generalization/frames_v3/.

    python research/generalization/tools/build_manifest_v3.py --cache C:/temp/logo.jsonl
"""

import argparse
import json
from collections import Counter

import cv2

from build_logo_manifests import NearIndex, opened_test_images, person, scan
from build_manifest_v2 import ordered
from logo_common import (
    DFF, KAGGLE, MANIFEST_DIR, ROOT, RVF, WIKI, describe, list_images, read_csv,
    sha256_file, write_csv,
)

FRAMES = "data/generalization/frames_v3"
SIZES = {"ffhq": 600, "wiki": 600, "sd15": 1100, "sdxl_kaggle": 1100, "video_frame": 400}
REAL = {"ffhq", "wiki", "video_frame"}


def extract_frames(count):
    videos = sorted(
        row["relative_path"]
        for row in read_csv("research/experiment12/manifests/ff_c23_exp12_train_videos.csv")
        if row["manipulation_method"] == "original"
    )
    (ROOT / FRAMES).mkdir(parents=True, exist_ok=True)
    frames = []
    for video in ordered("video3", videos):
        if len(frames) == count:
            break
        target = f"{FRAMES}/{video.rsplit('/', 1)[1][:-4]}.jpg"
        if not (ROOT / target).exists():
            capture = cv2.VideoCapture(str(ROOT / video))
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
            good, frame = capture.read()
            capture.release()
            if not good:
                continue
            cv2.imwrite(str(ROOT / target), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append(target)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()
    output = MANIFEST_DIR / "eval_manifest_v3.csv"
    report_path = MANIFEST_DIR / "eval_manifest_v3.report.json"
    if report_path.exists():
        raise FileExistsError(f"{output} is frozen and is not replaced.")
    earlier = [
        row for name in ("logo_manifest_v1.csv", "eval_manifest_v2.csv")
        for row in read_csv(f"research/generalization/manifests/{name}")
    ]
    opened = opened_test_images()
    closed = set(opened) | {row["path"] for row in earlier}
    people = {person(p) for p in closed if p.startswith((WIKI, DFF))}
    fresh = ordered("dff3", [p[len(WIKI) + 1:] for p in list_images(WIKI) if person(p) not in people])
    candidates = {
        "wiki": [f"{WIKI}/{key}" for key in fresh[:1000]],
        "sd15": [f"{DFF}/{key}" for key in fresh[1000:2700]],
        "ffhq": ordered("ffhq3", [p for p in list_images(f"{RVF}/valid/real") if p not in closed])[:800],
        "sdxl_kaggle": ordered("sdxl3", [p for p in list_images(f"{KAGGLE}/1024") if p not in closed])[:1400],
    }
    cache = scan(sorted(set(opened) | {p for c in candidates.values() for p in c}), args.cache)
    candidates["video_frame"] = extract_frames(SIZES["video_frame"])
    cache.update({path: describe(path) for path in candidates["video_frame"]})

    index, hashes = NearIndex(), set()
    for path in opened:
        if "phash" in cache[path]:
            index.add(cache[path]["phash"], "opened")
            hashes.add(cache[path]["sha256"])
    for row in earlier:
        hashes.add(row["sha256"])
        if "phash" in row:
            index.add(row["phash"], "version1")
    known = {row["path"]: row for row in cache.values()}
    for row in earlier:
        if "phash" not in row and "phash" in known.get(row["path"], {}):
            index.add(known[row["path"]]["phash"], "version2")

    rejected, chosen = Counter(), []
    for source, size in SIZES.items():
        taken = 0
        for path in candidates[source]:
            if taken == size:
                break
            row = cache[path]
            reason = None
            if "phash" not in row or row["format"] not in {"JPEG", "PNG", "WEBP"}:
                reason = "unreadable_or_container"
            elif min(row["width"], row["height"]) < 224:
                reason = "too_small"
            elif row["sha256"] in hashes:
                reason = "exact_duplicate"
            elif source != "video_frame":  # one frame per video is already distinct
                near = index.hit(row["phash"])
                reason = "monochrome" if row["monochrome"] else f"near_{near}" if near else None
            if reason:
                rejected[f"{source}/{reason}"] += 1
                continue
            taken += 1
            index.add(row["phash"], "selected")
            hashes.add(row["sha256"])
            chosen.append({
                "image_id": f"{source}_{row['sha256'][:12]}", "path": path, "sha256": row["sha256"],
                "label": "real" if source in REAL else "fake", "binary_label": int(source in REAL),
                "source": source, "partition": "eval3",
                "group_id": f"person_{person(path)}" if source in {"wiki", "sd15"} else row["sha256"][:16],
                "width": row["width"], "height": row["height"], "bytes": row["bytes"],
            })
        if taken < size and source != "video_frame" or taken < 380:
            raise RuntimeError(f"{source}: only {taken} eligible images")
    chosen.sort(key=lambda r: (r["source"], r["image_id"]))
    write_csv(output, chosen, list(chosen[0]))
    report = {
        "images": len(chosen), "counts": dict(Counter(r["source"] for r in chosen)),
        "rejected": dict(sorted(rejected.items())), "manifest_sha256": sha256_file(output),
    }
    with report_path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
