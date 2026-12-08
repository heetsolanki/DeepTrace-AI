
from pathlib import Path
from backend.services.detector import extract_face

INPUT_DIR = Path("data/inference_tests")
OUTPUT_DIR = Path("data/debug_face_crops")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".webp"}

for image_path in sorted(INPUT_DIR.iterdir()):
    if image_path.suffix.lower() not in extensions:
        continue

    try:
        face = extract_face(image_path)

        if face is None:
            print(f"[NO FACE] {image_path.name}")
            continue

        output_path = OUTPUT_DIR / f"{image_path.stem}_face.png"
        face.save(output_path)

        print(
            f"[SAVED] {image_path.name} "
            f"-> {face.width}x{face.height}"
        )

    except Exception as error:
        print(f"[ERROR] {image_path.name}: {error}")

print(f"\nFace crops saved to: {OUTPUT_DIR}")
