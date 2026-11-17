
import cv2
import json
from pathlib import Path
import mcp_server as server

VIDEO_ID = "596f481b5fdd4d1abe21f400fb09a7d8.mov"
INTERVAL = 0.5

video_path = Path("../uploads") / VIDEO_ID
results_dir = Path("../video_results") / Path(VIDEO_ID).stem
tracking_path = results_dir / "detections.json"
frames_dir = Path("../training_data/images")

frames_dir.mkdir(parents=True, exist_ok=True)

if not video_path.is_file() or not tracking_path.is_file():
    raise FileNotFoundError("Video or ByteTrack results missing")

tracking_frames = json.loads(tracking_path.read_text())

cap = cv2.VideoCapture(str(video_path))
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if not cap.isOpened() or fps <= 0 or not tracking_frames:
    raise RuntimeError("Invalid video or tracking data")

snapshots = []
total = int(((frame_count - 1) / fps) / INTERVAL) + 1

try:
    for i in range(total):
        timestamp = i * INTERVAL
        frame_index = round(timestamp * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            print(f"Could not read frame at {timestamp:.1f}s")
            continue

        image_path = frames_dir / (
            f"video646_{frame_index:05d}.jpg"
        )

        if not cv2.imwrite(str(image_path), frame):
            raise RuntimeError("Could not save extracted frame")

        print(f"\nAnalyzing {timestamp:.1f}s ({i+1}/{total})", flush=True)

        result = server.analyze_environment(
            trigger_yolo=True,
            image_source=image_path.name,
            run_llm_maritime=False
        )

        # Reuse tracking data from the full video.
        tracked = min(
            tracking_frames,
            key=lambda f: abs(f["timestamp_s"] - timestamp)
        )

        result["video_timestamp_s"] = timestamp
        result["video_frame_index"] = frame_index
        result["stages"]["llm_maritime"] = {
            "status": "success",
            "source": "existing_video_tracking",
            "timestamp_s": tracked["timestamp_s"],
            "detection_count": len(tracked["detections"]),
            "detections": tracked["detections"]
        }

        snapshots.append(result)

        # Save after every frame to preserve progress.
        output = results_dir / "pipeline_snapshots.json"
        output.write_text(
            json.dumps(snapshots, indent=2, default=str)
        )

        print(
            f"Navigability: {result.get('navigability')} | "
            f"RF-DETR: {result['stages']['rfdetr'].get('detection_count')} | "
            f"YOLO: {result['stages'].get('yolo', {}).get('detection_count')} | "
            f"Tracked: {len(tracked['detections'])}",
            flush=True
        )
finally:
    cap.release()

print(f"\nDONE! Analyzed {len(snapshots)} snapshots.")
print(f"Results saved: {output}")
