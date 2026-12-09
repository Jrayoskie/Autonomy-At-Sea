"""Frame-by-frame perception for an uploaded video.

Generalizes video_frame_analysis.py: works for any video, cleans up its
temporary frames, and saves each moment's segmentation and YOLO images so
the dashboard can show them while the video plays.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import cv2

import mcp_server as server

PROJECT_DIR = Path(__file__).resolve().parent.parent      # mcp_auto_sail_test/
# capture_environment() only reads images from its source folders,
# so each frame is written here briefly while it's analyzed
FRAME_INPUT_DIR = PROJECT_DIR / "training_data" / "images"
# Where segmentation and YOLO save their result images
OUTPUT_DIR = PROJECT_DIR / "output"

def _newest_output_image(frame_stem: str, overlay: bool) -> Optional[Path]:
    """Find the image segmentation (overlay=True) or YOLO (overlay=False) saved for this frame."""
    pattern = f"{frame_stem}_*_overlay.jpg" if overlay else f"{frame_stem}_*.jpg"
    matches = [p for p in OUTPUT_DIR.glob(pattern) if overlay or not p.stem.endswith("_overlay")]
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


def analyze_video_frames(video_path, results_dir, interval_s: float = 0.5,
                         on_progress: Optional[Callable[[int, int], None]] = None) -> list:
    """Run the perception pipeline on one frame every `interval_s` seconds.

    Saves pipeline_snapshots.json and frames/<index>_<segmentation|yolo>.jpg in results_dir.
    If results_dir has LLM-Maritime's detections.json for the whole video, each snapshot
    gets the tracking result closest to its timestamp.
    on_progress(done, total) is called after each frame.
    """
    video_path = Path(video_path)
    results_dir = Path(results_dir)
    frames_dir = results_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    FRAME_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    tracking_path = results_dir / "detections.json"
    tracking_frames = json.loads(tracking_path.read_text()) if tracking_path.is_file() else []

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError(f"Could not read video: {video_path.name}")

    total = int(((frame_count - 1) / fps) / interval_s) + 1
    snapshots = []
    try:
        for i in range(total):
            timestamp = i * interval_s
            frame_index = round(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                continue

            # Write the frame where capture_environment can find it, analyze it, then remove it
            frame_stem = f"{video_path.stem}_f{frame_index:05d}"
            frame_path = FRAME_INPUT_DIR / f"{frame_stem}.jpg"
            cv2.imwrite(str(frame_path), frame)
            try:
                result = server.analyze_environment(
                    trigger_yolo=True,
                    image_source=frame_path.name,
                    run_llm_maritime=False,   # tracking comes from the whole-video run instead
                )
            finally:
                frame_path.unlink(missing_ok=True)

            # Keep this moment's result images with the video's results
            images = {}
            for kind, overlay in (("segmentation", True), ("yolo", False)):
                source = _newest_output_image(frame_stem, overlay)
                if source:
                    dest = frames_dir / f"{i:04d}_{kind}.jpg"
                    shutil.copy2(source, dest)
                    images[kind] = dest.name

            snapshot = {
                "index": i,
                "video_timestamp_s": timestamp,
                "video_frame_index": frame_index,
                "images": images,
                **result,
            }

            # Attach the whole-video tracking result closest to this moment
            if tracking_frames and "stages" in snapshot:
                tracked = min(tracking_frames,
                              key=lambda f: abs(f.get("timestamp_s", 0) - timestamp))
                snapshot["stages"]["llm_maritime"] = {
                    "status": "success",
                    "source": "video_tracking",
                    "timestamp_s": tracked.get("timestamp_s"),
                    "detection_count": len(tracked.get("detections", [])),
                    "frames": [tracked],
                    "detections": tracked.get("detections", []),
                }

            snapshots.append(snapshot)
            # Save after every frame, so partial results survive a crash
            (results_dir / "pipeline_snapshots.json").write_text(
                json.dumps(snapshots, indent=2, default=str))
            if on_progress:
                on_progress(i + 1, total)
    finally:
        cap.release()

    return snapshots


def make_browser_playable(source, dest) -> None:
    """Re-encode a video as H.264, which every browser can play.

    predict.py writes MPEG-4 Part 2 ('mp4v'), which Chrome, Safari and
    Firefox can't play, so the dashboard's video player stays at 0:00.
    """
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-y",
            "-i", str(source),
            "-map", "0:v:0",
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "ffmpeg exited without an error message"
        raise RuntimeError(f"Could not convert video {Path(source).name}: {detail[-2000:]}")


def build_segmentation_video(frames_dir: Path, dest: Path, interval_s: float = 0.5) -> None:
    """Build an MP4 from the per-frame water segmentation overlays."""
    frames_dir = Path(frames_dir)
    dest = Path(dest)
    frames = sorted(frames_dir.glob("*_segmentation.jpg"))
    if not frames:
        raise RuntimeError("No segmentation frames were produced")

    dest.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / interval_s

    with tempfile.TemporaryDirectory(prefix="segmentation-video-") as temp_name:
        temp_dir = Path(temp_name)
        for index, frame in enumerate(frames):
            shutil.copy2(frame, temp_dir / f"{index:06d}.jpg")

        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-nostdin",
                "-y",
                "-framerate", str(fps),
                "-i", str(temp_dir / "%06d.jpg"),
                "-an",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-movflags", "+faststart",
                str(dest),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    if result.returncode != 0:
        detail = result.stderr.strip() or "ffmpeg exited without an error message"
        raise RuntimeError(f"Could not build segmentation video: {detail[-2000:]}")
