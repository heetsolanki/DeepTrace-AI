
from backend.services.video_processor import get_video_metadata

video_path = input("Enter video file path: ").strip().strip('"')

try:
    metadata = get_video_metadata(video_path)

    print("\nVideo Metadata")
    print("--------------------")
    print(f"FPS: {metadata.fps}")
    print(f"Frames: {metadata.frame_count}")
    print(f"Duration: {metadata.duration_seconds}s")
    print(f"Resolution: {metadata.width}x{metadata.height}")

except (ValueError, OSError) as error:
    print(f"Error: {error}")
