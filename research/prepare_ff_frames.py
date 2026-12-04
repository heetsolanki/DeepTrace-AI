
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image

SOURCE = Path(
    "data/ff_c23_metadata/experiment7_download_manifest.csv"
)
VIDEO_ROOT = Path("data/ff_c23_videos")
OUTPUT = Path("data/ff_c23_frames")
MANIFEST = Path(
    "data/ff_c23_metadata/experiment7_frames.csv"
)

FRAMES_PER_VIDEO = 5
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)
records = []
failed = []

for index, row in enumerate(df.itertuples(index=False), 1):
    relative_path = Path(row.file_path)

    possible_paths = [
        VIDEO_ROOT / relative_path,
        VIDEO_ROOT / "FaceForensics++_C23" / relative_path,
        VIDEO_ROOT / relative_path.name,
    ]

    video = next(
        (path for path in possible_paths if path.is_file()),
        None,
    )

    if video is None:
        failed.append((row.file_path, "File missing"))
        continue

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        failed.append((row.file_path, "Cannot open video"))
        cap.release()
        continue

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if frame_count < FRAMES_PER_VIDEO:
        failed.append((row.file_path, "Too few frames"))
        cap.release()
        continue

    # Avoid the first and last 10% of each video.
    positions = np.linspace(
        int(frame_count * 0.10),
        int(frame_count * 0.90),
        FRAMES_PER_VIDEO,
        dtype=int,
    )

    category = row.category
    split = row.split
    stem = relative_path.stem

    folder = OUTPUT / split / category
    folder.mkdir(parents=True, exist_ok=True)

    for frame_index, position in enumerate(positions):
        output_file = folder / (
            f"{stem}_frame{frame_index:02d}.jpg"
        )

        if not output_file.exists():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            success, frame = cap.read()

            if not success or frame is None:
                failed.append(
                    (row.file_path, f"Frame {position} failed")
                )
                continue

            # Save at a reasonable resolution while
            # preserving the original aspect ratio.
            height, width = frame.shape[:2]
            max_side = 640

            if max(height, width) > max_side:
                scale = max_side / max(height, width)
                frame = cv2.resize(
                    frame,
                    (
                        round(width * scale),
                        round(height * scale),
                    ),
                    interpolation=cv2.INTER_AREA,
                )

            if not cv2.imwrite(
                str(output_file),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            ):
                failed.append(
                    (row.file_path, "Image save failed")
                )
                continue

        records.append({
            "image_path": str(output_file),
            "source_video": row.file_path,
            "category": category,
            "label": row.label,
            "split": split,
            "component_id": row.component_id,
            "frame_position": int(position),
        })

    cap.release()

    if index % 50 == 0:
        print(f"Processed {index}/{len(df)} videos")

manifest = pd.DataFrame(records)
manifest.to_csv(MANIFEST, index=False)

print("\n" + "=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("Frame Extraction Summary")
print("=" * 60)

print("\nFrames extracted:", len(manifest))
print("Failures:", len(failed))
print("Manifest:", MANIFEST)

if not manifest.empty:
    print("\nFrames per split/category:")
    print(
        pd.crosstab(
            manifest["split"],
            manifest["category"]
        ).to_string()
    )

if failed:
    print("\nFirst 20 failures:")
    for item in failed[:20]:
        print(item)

# ============================================================
# EXPERIMENT 7 - BATCH FACE EXTRACTION
# ============================================================

FACE_MODEL = Path("models/face_detection/yunet.onnx")
FACE_OUTPUT = Path("data/ff_c23_faces")
FACE_MANIFEST = Path(
    "data/ff_c23_metadata/experiment7_faces.csv"
)

FACE_MARGIN = 0.30
DETECTION_THRESHOLD = 0.80

FACE_OUTPUT.mkdir(parents=True, exist_ok=True)

detector = cv2.FaceDetectorYN_create(
    str(FACE_MODEL),
    "",
    (320, 320),
    DETECTION_THRESHOLD,
    0.3,
    5000,
)

frame_df = pd.read_csv(MANIFEST)

face_records = []
detection_failures = []
multiple_faces = 0

for index, row in enumerate(
    frame_df.itertuples(index=False), 1
):
    image_path = Path(row.image_path)

    image = cv2.imread(str(image_path))

    if image is None:
        detection_failures.append(
            (str(image_path), "Image unreadable")
        )
        continue

    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        detection_failures.append(
            (str(image_path), "No face detected")
        )
        continue

    if len(faces) > 1:
        multiple_faces += 1

    # Highest-confidence detection.
    face = max(faces, key=lambda f: f[-1])

    x, y, w, h = map(float, face[:4])

    # Expand bounding box consistently.
    margin_x = w * FACE_MARGIN
    margin_y = h * FACE_MARGIN

    x1 = max(0, int(x - margin_x))
    y1 = max(0, int(y - margin_y))
    x2 = min(width, int(x + w + margin_x))
    y2 = min(height, int(y + h + margin_y))

    if x2 <= x1 or y2 <= y1:
        detection_failures.append(
            (str(image_path), "Invalid crop")
        )
        continue

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        detection_failures.append(
            (str(image_path), "Empty crop")
        )
        continue

    output_folder = (
        FACE_OUTPUT / row.split / row.category
    )
    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_folder / image_path.name

    if not output_path.exists():
        saved = cv2.imwrite(
            str(output_path),
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if not saved:
            detection_failures.append(
                (str(image_path), "Save failed")
            )
            continue

    face_records.append({
        "image_path": str(output_path),
        "original_frame": str(image_path),
        "source_video": row.source_video,
        "category": row.category,
        "label": row.label,
        "split": row.split,
        "component_id": row.component_id,
        "frame_position": row.frame_position,
        "detection_score": float(face[-1]),
        "face_count": len(faces),
        "crop_width": x2 - x1,
        "crop_height": y2 - y1,
    })

    if index % 200 == 0:
        print(
            f"Processed {index}/{len(frame_df)} frames"
        )

face_df = pd.DataFrame(face_records)
face_df.to_csv(FACE_MANIFEST, index=False)

print("\n" + "=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("Face Extraction Summary")
print("=" * 60)

print("Input frames:", len(frame_df))
print("Successful face crops:", len(face_df))
print("Detection failures:", len(detection_failures))
print("Frames with multiple faces:", multiple_faces)
print("Face manifest:", FACE_MANIFEST)

if not face_df.empty:
    print("\nFaces per split/category:")
    print(
        pd.crosstab(
            face_df["split"],
            face_df["category"],
        ).to_string()
    )

if detection_failures:
    print("\nFirst 20 failures:")
    for item in detection_failures[:20]:
        print(item)
