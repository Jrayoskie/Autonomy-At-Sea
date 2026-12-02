from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

# Project paths
PROJECT = Path(__file__).resolve().parents[2]

DEFAULT_VIDEO_ID = "596f481b5fdd4d1abe21f400fb09a7d8"

DEFAULT_SOURCE = (
    PROJECT.parent
    / "LLM-Maritime-Autonomy"
    / "test_videos"
    / "AdobeStock_646071138_Video_4K_Preview.mov"
)

# Model names and bounding-box colors (OpenCV uses BGR)
MODELS = [
    ("yolo", "MCP YOLO", (0, 0, 255)),             # Red
    ("llm_maritime", "LLM-Maritime", (0, 180, 0)), # Green
    ("rfdetr", "RF-DETR", (255, 0, 0)),            # Blue
]


def xyxy(detection):
    bbox = detection.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if not all(math.isfinite(float(v)) for v in bbox):
        return None
    return tuple(int(round(v)) for v in bbox)


def overlap_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def load_snapshot(path, second):
    with path.open() as file:
        data = json.load(file)

    snapshots = data["snapshots"] if isinstance(data, dict) else data

    if not snapshots:
        raise ValueError("No snapshots found")

    return min(
        snapshots,
        key=lambda snap: abs(
            float(snap["video_timestamp_s"]) - second
        ),
    )


def read_exact_frame(video, snapshot):
    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    try:
        frame_index = snapshot.get("video_frame_index")

        if frame_index is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        else:
            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                float(snapshot["video_timestamp_s"]) * 1000,
            )

        success, frame = cap.read()

        if not success:
            raise RuntimeError("Could not read video frame")

        return frame
    finally:
        cap.release()

def format_detection(det: dict, model: str, index: int) -> str:
    name = det.get("vessel_type") or det.get("class_name") or f"class_{det.get('class_id', '?')}"
    confidence = det.get("confidence")
    conf = f" {float(confidence):.2f}" if isinstance(confidence, (float, int)) else ""
    track = f" ID:{det['track_id']}" if model == "llm_maritime" and det.get("track_id") is not None else ""
    return f"#{index} {name}{conf}{track}"


def draw_panel(frame: np.ndarray, snapshot: dict, key: str | None, title: str, color: tuple[int, int, int]) -> np.ndarray:
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    thickness = max(3, int(width / 900))
    font_scale = max(0.7, width / 2400)
    label_thickness = max(2, int(width / 1600))
    stage = snapshot.get("stages", {}).get(key, {}) if key else {}
    detections = stage.get("detections", []) if isinstance(stage, dict) else []
    if not isinstance(detections, list):
        detections = []
    for i, det in enumerate(detections, 1):
        bbox = xyxy(det)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        # Clip to frame for safe annotations.
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        name = format_detection(det, key or "", i)
        (text_w, text_h), baseline = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_thickness)
        top = max(0, y1 - text_h - baseline - 12)
        right = min(width - 1, x1 + text_w + 12)
        cv2.rectangle(canvas, (x1, top), (right, top + text_h + baseline + 12), color, -1)
        cv2.putText(canvas, name, (x1 + 5, top + text_h + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), label_thickness, cv2.LINE_AA)
    # Labeling as detections avoids falsely claiming RF-DETR class_9 is a vessel.
    display = f"{title}  |  {len(detections)} detections" if key else title
    header_size = max(65, height // 24)
    cv2.rectangle(canvas, (0, 0), (width, header_size), (22, 27, 35), -1)
    cv2.putText(canvas, display, (max(15, width // 80), int(header_size * 0.72)),
                cv2.FONT_HERSHEY_SIMPLEX, max(1.1, width / 1900), (255, 255, 255),
                max(2, width // 1200), cv2.LINE_AA)
    return canvas


def small_view(image: np.ndarray, width: int = 1280) -> np.ndarray:
    h, w = image.shape[:2]
    return cv2.resize(image, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def save_overlaps(snapshot: dict, target: Path, min_iou: float) -> dict[str, int]:
    stages = snapshot.get("stages", {})
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for key, _, _ in MODELS:
        detections = stages.get(key, {}).get("detections", [])
        counts[key] = len(detections) if isinstance(detections, list) else 0
    for left_idx, (left, _, _) in enumerate(MODELS):
        for right, _, _ in MODELS[left_idx + 1:]:
            left_dets = stages.get(left, {}).get("detections", [])
            right_dets = stages.get(right, {}).get("detections", [])
            for ia, a in enumerate(left_dets, 1):
                for ib, b in enumerate(right_dets, 1):
                    bbox_a, bbox_b = xyxy(a), xyxy(b)
                    if bbox_a is None or bbox_b is None:
                        continue
                    iou = overlap_iou(bbox_a, bbox_b)
                    if iou >= min_iou:
                        rows.append({"model_1": left, "detection_1": ia, "model_2": right,
                                     "detection_2": ib, "iou": f"{iou:.3f}"})
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model_1", "detection_1", "model_2", "detection_2", "iou"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: -float(r["iou"])))
    print(f"Potential cross-model overlaps (IoU >= {min_iou:.2f}): {len(rows)}")
    for row in sorted(rows, key=lambda r: -float(r["iou"])):
        print(f"  {row['model_1']} #{row['detection_1']} ↔ {row['model_2']} #{row['detection_2']}: IoU {row['iou']}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("second", type=float, nargs="?", default=0, help="Video timestamp in seconds (default: 0)")
    parser.add_argument("--video-id", default=DEFAULT_VIDEO_ID, help="Saved processed-video ID")
    parser.add_argument("--video", type=Path, default=DEFAULT_SOURCE, help="Original unannotated video file")
    parser.add_argument("--snapshots", type=Path, help="Override pipeline_snapshots.json location")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results", help="Output directory")
    parser.add_argument("--iou", type=float, default=0.30, help="Threshold for possible cross-model overlaps")
    parser.add_argument("--open", action="store_true", help="Open comparison in macOS Preview/Finder")
    args = parser.parse_args()

    if not 0 <= args.iou <= 1:
        parser.error("--iou must be between 0 and 1")
    base = PROJECT / "video_results" / args.video_id
    snapshots = args.snapshots or base / "pipeline_snapshots.json"
    if not snapshots.is_file():
        parser.error(f"Saved snapshot data not found: {snapshots}")
    if not args.video.is_file():
        parser.error(f"Original video not found: {args.video}\nUse --video /path/to/original.mov")
    snapshot = load_snapshot(snapshots, args.second)
    frame = read_exact_frame(args.video, snapshot)
    actual = float(snapshot.get("video_timestamp_s", args.second))
    secs = f"{actual:05.2f}s".replace(".", "p")
    args.out.mkdir(parents=True, exist_ok=True)
    panels = [draw_panel(frame, snapshot, None, f"Original  |  {actual:.2f}s", (255, 255, 255))]
    overlay = frame.copy()
    for key, name, color in MODELS:
        panels.append(draw_panel(frame, snapshot, key, name, color))
    # On the overlay, draw all boxes with color-coded model labels.
    for key, name, color in MODELS:
        result = snapshot.get("stages", {}).get(key, {})
        for i, det in enumerate(result.get("detections", []), 1):
            bb = xyxy(det)
            if bb is None:
                continue
            cv2.rectangle(overlay, (bb[0], bb[1]), (bb[2], bb[3]), color, max(4, overlay.shape[1] // 900))
            label = {"yolo": "MCP", "llm_maritime": "LLM", "rfdetr": "RF"}[key]
            x = max(0, bb[0])
            y = max(55, bb[1] - {"yolo": 16, "llm_maritime": 58, "rfdetr": 100}[key])
            cv2.putText(overlay, f"{label} #{i}", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        1.7, color, 5, cv2.LINE_AA)
    cells = [small_view(p) for p in panels]
    comparison = np.vstack((np.hstack(cells[:2]), np.hstack(cells[2:])))
    comparison_file = args.out / f"frame_{secs}_comparison.jpg"
    overlay_file = args.out / f"frame_{secs}_overlay.jpg"
    csv_file = args.out / f"frame_{secs}_overlaps.csv"
    if not cv2.imwrite(str(comparison_file), comparison) or not cv2.imwrite(str(overlay_file), overlay):
        raise OSError("Failed to save comparison images")
    counts = save_overlaps(snapshot, csv_file, args.iou)
    print(f"\nRequested: {args.second:.2f}s | Saved snapshot: {actual:.2f}s | Frame index: {snapshot.get('video_frame_index', '?')}")
    print(f"Raw detections: MCP YOLO {counts['yolo']}, LLM-Maritime {counts['llm_maritime']}, RF-DETR {counts['rfdetr']}")
    print("These counts are raw model detections, not validated vessel counts or accuracy scores.")
    print(f"Comparison: {comparison_file}")
    print(f"Combined overlay: {overlay_file}")
    print(f"Potential matches CSV: {csv_file}")
    if args.open:
        import subprocess
        subprocess.run(["open", str(comparison_file)], check=False)


if __name__ == "__main__":
    main()
