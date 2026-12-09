
from backend.services.video_processor import extract_video_frames

video_path = input("Enter video path: ").strip().strip('"')

try:
    frames = extract_video_frames(video_path)

    print(f"\nSuccessfully extracted {len(frames)} frames")

    for index, image in frames:
        print(
            f"Frame {index}: "
            f"{image.width}x{image.height}, "
            f"Mode: {image.mode}"
        )

except (ValueError, OSError) as error:
    print(f"Error: {error}")
