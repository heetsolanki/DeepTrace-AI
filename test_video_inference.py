
from backend.services.inference import DeepfakeDetector
from backend.services.video_inference import (
    predict_video_frames,
    aggregate_video_predictions,
)


video_path = input("Enter video path: ").strip().strip('"')

print("\nLoading Experiment 9...")
detector = DeepfakeDetector()

print("\nAnalyzing video frames...")
results = predict_video_frames(video_path, detector)

print("\nFrame Predictions")
print("-" * 65)


for frame in results:
    face_score = frame["face_fake_probability"]

    face_score_text = (
        f"{face_score:.4f}"
        if face_score is not None
        else "N/A"
    )

    print(
        f"Frame {frame['frame_index']:>3} | "
        f"Full: {frame['fake_probability']:.4f} | "
        f"Face: {face_score_text:>6} | "
        f"Detected: {frame['face_detected']}"
    )


print(f"\nTotal frames analyzed: {len(results)}")

summary = aggregate_video_predictions(results)

print("\nVideo Analysis Summary")
print("-" * 40)

for key, value in summary.items():
    print(f"{key}: {value}")
