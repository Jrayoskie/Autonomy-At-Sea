#!/usr/bin/env python3
"""Run inference on image/video sources using a marine vessel detector.

Usage (from repository root):
    python -m perception.inference.predict --source path/to/images
    python -m perception.inference.predict --source path/to/image.jpg --show
    python -m perception.inference.predict --source test_videos/sample.mp4 --weights yolov8n.pt

Results (annotated outputs) are saved to runs/perception_baseline/predict/
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from perception.status.classify_status import classify_colregs_status
from perception.status.colregs_status import status_priority

# --------------- defaults ------------------------------------------------- #
_ROOT = Path(__file__).resolve().parents[2]
_WEIGHTS = _ROOT / "runs" / "perception_sanity" / "train" / "weights" / "best.pt"
_PROJECT = str(_ROOT / "runs" / "perception_baseline")
_IMGSZ = 640
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Marine vessel detector inference")
    parser.add_argument("--weights", type=str, default=str(_WEIGHTS),
                        help="Path to .pt weights (default: trained maritime best.pt)")
    parser.add_argument("--source", type=str, required=True,
                        help="Image / folder / video path")
    parser.add_argument("--imgsz", type=int, default=_IMGSZ)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--show", action="store_true",
                        help="Display results in a window")
    parser.add_argument("--save-txt", action="store_true",
                        help="Save detection labels as .txt files")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml",
                        help="Ultralytics tracker config (default: bytetrack.yaml)")
    parser.add_argument("--fps", type=float, default=0.0,
                        help="Override source FPS for timestamp/dt calculation")
    parser.add_argument("--ttc-scale", choices=("height", "sqrt_area"), default="height",
                        help="Scale used for TTC proxy: bbox height or sqrt(area)")
    parser.add_argument("--ttc-noise-eps", type=float, default=1e-3,
                        help="Absolute ds/dt threshold under which scale-rate is treated as zero")
    parser.add_argument("--ttc-alpha", type=float, default=0.35,
                        help="EMA alpha for TTC smoothing")
    parser.add_argument("--ttc-min-observations", type=int, default=2,
                        help="Minimum observations per track before TTC is reported")
    parser.add_argument("--ttc-max-track-gap-s", type=float, default=1.5,
                        help="Reset TTC history if the same track_id reappears after this gap")
    parser.add_argument("--track-state-ttl-s", type=float, default=3.0,
                        help="Prune unseen track state older than this many seconds")
    parser.add_argument("--kf-q-scale", type=float, default=1.0,
                        help="Kalman process noise variance for scale")
    parser.add_argument("--kf-q-vel", type=float, default=4.0,
                        help="Kalman process noise variance for scale velocity")
    parser.add_argument("--kf-r-scale", type=float, default=25.0,
                        help="Kalman measurement noise variance for observed scale")
    parser.add_argument("--kf-init-p", type=float, default=10.0,
                        help="Kalman initial covariance diagonal value")
    return parser.parse_args()


def infer_colregs_status(detection: dict) -> dict:
    status = classify_colregs_status(detection)
    category = status if status is not None else "Unknown"
    return {
        "category": category,
        "priority": status_priority.get(category),
        "evidence": {
            "class_id": detection.get("class_id"),
            "confidence": detection.get("confidence"),
        },
    }


def _build_frame_detections(result, frame_index: int, names: dict[int, str]) -> list[dict]:
    del frame_index  # reserved for potential downstream per-frame metadata

    frame_detections: list[dict] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return frame_detections

    xyxy = boxes.xyxy.tolist()
    conf = boxes.conf.tolist()
    cls = boxes.cls.tolist()

    for index in range(len(cls)):
        class_id = int(cls[index])
        detection = {
            "class_id": class_id,
            "class_name": names.get(class_id, str(class_id)),
            "confidence": float(conf[index]),
            "bbox": [float(value) for value in xyxy[index]],
        }
        detection["colregs_status"] = infer_colregs_status(detection)
        frame_detections.append(detection)

    return frame_detections


def _result_inference_ms(result) -> float:
    speed = getattr(result, "speed", None)
    if isinstance(speed, dict):
        return float(speed.get("inference", 0.0) or 0.0)
    return 0.0


def compute_scale(bbox: list[float], mode: str = "height") -> float:
    x1, y1, x2, y2 = bbox
    width = max(0.0, float(x2) - float(x1))
    height = max(0.0, float(y2) - float(y1))
    if mode == "sqrt_area":
        return math.sqrt(width * height)
    return height


def compute_ttc(prev_scale: float, curr_scale: float, dt_s: float, noise_eps: float) -> tuple[float, float]:
    if dt_s <= 0.0:
        return 0.0, math.inf

    ds_dt = (curr_scale - prev_scale) / dt_s
    if abs(ds_dt) < noise_eps:
        ds_dt = 0.0

    if ds_dt <= 0.0:
        return ds_dt, math.inf

    return ds_dt, curr_scale / ds_dt


def _ema(previous: float | None, current: float, alpha: float) -> float:
    if not math.isfinite(current):
        return current
    if previous is None or not math.isfinite(previous):
        return current
    return alpha * current + (1.0 - alpha) * previous


def _to_json_number(value: float) -> float | None:
    if math.isfinite(value):
        return float(value)
    return None


def _safe_track_id(raw_id) -> int | None:
    if raw_id is None:
        return None
    try:
        value = float(raw_id)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return int(value)


def _extract_track_ids(boxes, count: int) -> list[int | None]:
    ids_attr = getattr(boxes, "id", None)
    if ids_attr is None:
        return [None] * count

    try:
        raw_ids = ids_attr.tolist()
    except Exception:
        return [None] * count

    if not isinstance(raw_ids, list):
        return [None] * count

    parsed_ids: list[int | None] = []
    for raw_id in raw_ids:
        if isinstance(raw_id, list) and raw_id:
            parsed_ids.append(_safe_track_id(raw_id[0]))
        else:
            parsed_ids.append(_safe_track_id(raw_id))

    if len(parsed_ids) < count:
        parsed_ids.extend([None] * (count - len(parsed_ids)))
    elif len(parsed_ids) > count:
        parsed_ids = parsed_ids[:count]

    return parsed_ids


def _prune_track_state(track_state: dict[int, dict[str, Any]], now_s: float, ttl_s: float) -> None:
    if ttl_s <= 0.0:
        return

    stale_ids: list[int] = []
    for track_id, state in track_state.items():
        last_ts = float(state.get("timestamp_s", now_s))
        if now_s - last_ts > ttl_s:
            stale_ids.append(track_id)

    for track_id in stale_ids:
        del track_state[track_id]


def _kalman_predict(
    state: tuple[float, float],
    covariance: tuple[tuple[float, float], tuple[float, float]],
    dt_s: float,
    q_scale: float,
    q_vel: float,
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
    dt = max(1e-3, float(dt_s))
    if not math.isfinite(dt):
        dt = 1e-3

    s, v = state
    p00, p01 = covariance[0]
    p10, p11 = covariance[1]

    if not all(math.isfinite(value) for value in (s, v, p00, p01, p10, p11)):
        raise ValueError("Non-finite Kalman state/covariance before predict")

    # Constant-velocity state transition: x = [1 dt; 0 1] x
    pred_s = s + dt * v
    pred_v = v

    # P' = F P F^T + Q for 2x2 matrices.
    pp00 = p00 + dt * (p01 + p10) + (dt * dt) * p11 + max(1e-9, q_scale)
    pp01 = p01 + dt * p11
    pp10 = p10 + dt * p11
    pp11 = p11 + max(1e-9, q_vel)

    # Enforce symmetry to control floating-point drift across long sequences.
    sym01 = 0.5 * (pp01 + pp10)
    pp00 = max(pp00, 1e-12)
    pp11 = max(pp11, 1e-12)

    return (pred_s, pred_v), ((pp00, sym01), (sym01, pp11))


def _kalman_update(
    predicted_state: tuple[float, float],
    predicted_covariance: tuple[tuple[float, float], tuple[float, float]],
    measurement_scale: float,
    r_scale: float,
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
    pred_s, pred_v = predicted_state
    p00, p01 = predicted_covariance[0]
    p10, p11 = predicted_covariance[1]

    if not all(math.isfinite(value) for value in (pred_s, pred_v, p00, p01, p10, p11, measurement_scale)):
        raise ValueError("Non-finite Kalman state/covariance/measurement before update")

    # Measurement model: z = [1 0] x
    innovation = float(measurement_scale) - pred_s
    measurement_variance = max(1e-9, r_scale)
    innovation_cov = p00 + measurement_variance
    if innovation_cov <= 1e-12:
        innovation_cov = 1e-12

    k0 = p00 / innovation_cov
    k1 = p10 / innovation_cov

    upd_s = pred_s + k0 * innovation
    upd_v = pred_v + k1 * innovation

    # Joseph-form covariance update for scalar H=[1, 0] keeps P positive semi-definite.
    a00 = 1.0 - k0
    a01 = 0.0
    a10 = -k1
    a11 = 1.0

    t00 = a00 * p00 + a01 * p10
    t01 = a00 * p01 + a01 * p11
    t10 = a10 * p00 + a11 * p10
    t11 = a10 * p01 + a11 * p11

    up00 = t00 * a00 + t01 * a01 + (k0 * k0 * measurement_variance)
    up01 = t00 * a10 + t01 * a11 + (k0 * k1 * measurement_variance)
    up10 = t10 * a00 + t11 * a01 + (k1 * k0 * measurement_variance)
    up11 = t10 * a10 + t11 * a11 + (k1 * k1 * measurement_variance)

    sym01 = 0.5 * (up01 + up10)
    up00 = max(up00, 1e-12)
    up11 = max(up11, 1e-12)

    return (upd_s, upd_v), ((up00, sym01), (sym01, up11))


def kalman_step_scale(
    prev_state: tuple[float, float],
    prev_covariance: tuple[tuple[float, float], tuple[float, float]],
    measurement_scale: float,
    dt_s: float,
    q_scale: float,
    q_vel: float,
    r_scale: float,
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
    predicted_state, predicted_covariance = _kalman_predict(
        prev_state,
        prev_covariance,
        dt_s,
        q_scale,
        q_vel,
    )
    return _kalman_update(predicted_state, predicted_covariance, measurement_scale, r_scale)


def _safe_finite(value: float | None, fallback: float) -> float:
    if value is None:
        return float(fallback)
    try:
        cast_value = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    if math.isfinite(cast_value):
        return cast_value
    return float(fallback)


def _format_overlay_ttc(detection: dict[str, Any]) -> tuple[str, str | None]:
    display_ttc = detection.get("smoothed_ttc")
    if display_ttc is None:
        display_ttc = detection.get("ttc")

    if display_ttc is None:
        return "TTC: --", None

    ttc_value = _safe_finite(display_ttc, math.inf)
    if not math.isfinite(ttc_value) or ttc_value < 0.0:
        return "TTC: --", None

    if ttc_value < 3.0:
        risk = "HIGH"
    elif ttc_value < 8.0:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return f"TTC: {ttc_value:.1f}s", risk


def _draw_detection_overlay(frame, detection: dict[str, Any]) -> None:
    bbox = detection.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return

    class_name = str(detection.get("class_name", "obj"))
    track_id = detection.get("track_id")
    track_label = str(track_id) if track_id is not None else "--"
    ttc_text, risk = _format_overlay_ttc(detection)
    risk_text = f" [{risk}]" if risk is not None else ""
    overlay_text = f"{class_name} #{track_label} {ttc_text}{risk_text}"

    x1, y1 = int(bbox[0]), int(bbox[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(overlay_text, font, font_scale, thickness)

    text_x = max(2, x1)
    text_y = max(text_h + 4, y1 - 8)
    box_y1 = text_y - text_h - 4
    box_y2 = text_y + baseline + 2
    box_x2 = text_x + text_w + 6

    cv2.rectangle(frame, (text_x - 2, box_y1), (box_x2, box_y2), (0, 0, 0), thickness=-1)
    cv2.putText(frame, overlay_text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _build_output_stem(source_file: Path, source_root: Path | None = None) -> str:
    if source_root is not None:
        try:
            relative_path = source_file.resolve().relative_to(source_root.resolve())
            parts = list(relative_path.parts[:-1]) + [relative_path.stem]
            return "__".join(part.replace(" ", "_") for part in parts if part)
        except Exception:
            pass
    return source_file.stem.replace(" ", "_")


def _resolve_source_fps(source: str, fps_override: float) -> float | None:
    if fps_override and fps_override > 0:
        return float(fps_override)

    source_path = Path(source)
    if not source_path.exists() or source_path.is_dir():
        return None

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        cap.release()
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if fps > 1e-3:
        return fps
    return None


def build_detection_json(results) -> list[dict]:
    detection_json: list[dict] = []
    for result in results:
        detections: list[dict] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.tolist()
            conf = boxes.conf.tolist()
            cls = boxes.cls.tolist()
            for index in range(len(cls)):
                detection = {
                    "class_id": int(cls[index]),
                    "confidence": float(conf[index]),
                    "bbox": [float(value) for value in xyxy[index]],
                }
                # Attach COLREG classification with category, priority, and evidence
                detection["colregs_status"] = infer_colregs_status(detection)
                detections.append(detection)
        detection_json.append({
            "source": str(getattr(result, "path", "")),
            "detections": detections,
        })
    return detection_json


def main() -> list[dict]:
    args = parse_args()

    args.ttc_alpha = min(1.0, max(0.0, args.ttc_alpha))
    args.ttc_min_observations = max(2, int(args.ttc_min_observations))
    args.ttc_max_track_gap_s = max(0.0, float(args.ttc_max_track_gap_s))
    args.track_state_ttl_s = max(0.0, float(args.track_state_ttl_s))
    args.kf_q_scale = max(1e-9, float(args.kf_q_scale))
    args.kf_q_vel = max(1e-9, float(args.kf_q_vel))
    args.kf_r_scale = max(1e-9, float(args.kf_r_scale))
    args.kf_init_p = max(1e-6, float(args.kf_init_p))

    model = YOLO(args.weights)
    names = {int(key): value for key, value in model.names.items()}

    output_dir = Path(_PROJECT) / "predict"
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    source_path = Path(args.source)
    source_root = source_path if source_path.is_dir() else source_path.parent
    video_writer = None
    current_video_output_path: Path | None = None
    saved_video_paths: list[Path] = []
    show_enabled = bool(args.show)
    show_warning_printed = False

    source_fps = _resolve_source_fps(args.source, args.fps)
    total_frames = 0
    total_detections = 0
    total_inference_ms = 0.0
    detection_json: list[dict] = []
    track_state: dict[int, dict[str, Any]] = {}
    prev_frame_timestamp_s: float | None = None
    current_result_source: str | None = None
    source_frame_index = -1

    start_time = time.perf_counter()
    results = model.track(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        tracker=args.tracker,
        persist=True,
        save=False,
        save_txt=args.save_txt,
        show=False,
        project=_PROJECT,
        name="predict",
        exist_ok=True,
        stream=True,
    )

    for global_frame_index, result in enumerate(results):
        result_source = str(getattr(result, "path", ""))
        if result_source != current_result_source:
            if video_writer is not None:
                video_writer.release()
                video_writer = None
                current_video_output_path = None

            current_result_source = result_source
            current_source_path = Path(result_source) if result_source else source_path
            source_fps = _resolve_source_fps(str(current_source_path), args.fps)
            track_state = {}
            prev_frame_timestamp_s = None
            source_frame_index = 0
        else:
            current_source_path = Path(result_source) if result_source else source_path
            source_frame_index += 1

        if source_fps is not None:
            frame_timestamp_s = source_frame_index / source_fps
            frame_dt_s = (1.0 / source_fps) if source_frame_index > 0 else 0.0
        else:
            frame_timestamp_s = time.perf_counter() - start_time
            frame_dt_s = 0.0 if prev_frame_timestamp_s is None else max(0.0, frame_timestamp_s - prev_frame_timestamp_s)

        prev_frame_timestamp_s = frame_timestamp_s
        _prune_track_state(track_state, frame_timestamp_s, args.track_state_ttl_s)

        frame_detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.tolist()
            conf = boxes.conf.tolist()
            cls = boxes.cls.tolist()
            ids = _extract_track_ids(boxes, len(cls))

            for index in range(len(cls)):
                class_id = int(cls[index])
                bbox = [float(value) for value in xyxy[index]]
                track_id = ids[index]

                detection = {
                    "class_id": class_id,
                    "class_name": names.get(class_id, str(class_id)),
                    "confidence": float(conf[index]),
                    "bbox": bbox,
                    "track_id": track_id,
                    "frame_index": source_frame_index,
                    "global_frame_index": global_frame_index,
                    "timestamp_s": float(frame_timestamp_s),
                    "dt_s": float(frame_dt_s),
                }
                detection["colregs_status"] = infer_colregs_status(detection)

                scale = compute_scale(bbox, args.ttc_scale)
                detection["scale"] = float(scale)
                detection["filtered_scale"] = None
                detection["filtered_scale_rate"] = None
                detection["relative_scale_rate"] = None
                detection["ttc"] = None
                detection["smoothed_ttc"] = None

                if track_id is not None:
                    previous = track_state.get(track_id)
                    if previous is not None:
                        dt_track = frame_timestamp_s - previous["timestamp_s"]
                        observations = int(previous.get("observations", 1)) + 1

                        # If a track reappears after a long gap, reset history to avoid stale TTC.
                        if args.ttc_max_track_gap_s > 0.0 and dt_track > args.ttc_max_track_gap_s:
                            initial_state = (float(scale), 0.0)
                            initial_covariance = ((args.kf_init_p, 0.0), (0.0, args.kf_init_p))
                            track_state[track_id] = {
                                "scale": float(scale),
                                "filtered_scale": float(scale),
                                "timestamp_s": float(frame_timestamp_s),
                                "smoothed_ttc": math.inf,
                                "observations": 1,
                                "kalman_state": initial_state,
                                "kalman_covariance": initial_covariance,
                            }
                            detection["filtered_scale"] = float(scale)
                            detection["filtered_scale_rate"] = 0.0
                        else:
                            prev_kf_state = previous.get("kalman_state", (float(previous["filtered_scale"]), 0.0))
                            prev_kf_cov = previous.get(
                                "kalman_covariance",
                                ((args.kf_init_p, 0.0), (0.0, args.kf_init_p)),
                            )

                            try:
                                updated_state, updated_cov = kalman_step_scale(
                                    prev_kf_state,
                                    prev_kf_cov,
                                    float(scale),
                                    max(1e-3, dt_track),
                                    args.kf_q_scale,
                                    args.kf_q_vel,
                                    args.kf_r_scale,
                                )
                                filtered_scale = _safe_finite(updated_state[0], scale)
                                filtered_scale_rate = _safe_finite(updated_state[1], 0.0)
                            except Exception:
                                # Fallback to a safe state so one bad update does not poison the track.
                                filtered_scale = float(scale)
                                filtered_scale_rate = 0.0
                                updated_state = (filtered_scale, filtered_scale_rate)
                                updated_cov = ((args.kf_init_p, 0.0), (0.0, args.kf_init_p))

                            detection["filtered_scale"] = filtered_scale
                            detection["filtered_scale_rate"] = filtered_scale_rate

                            prev_filtered_scale = float(previous.get("filtered_scale", previous["scale"]))
                            ds_dt, ttc_s = compute_ttc(prev_filtered_scale, filtered_scale, max(1e-3, dt_track), args.ttc_noise_eps)
                            smoothed_ttc = _ema(previous.get("smoothed_ttc"), ttc_s, args.ttc_alpha)

                            if observations >= args.ttc_min_observations:
                                detection["relative_scale_rate"] = float(ds_dt)
                                detection["ttc"] = _to_json_number(ttc_s)
                                detection["smoothed_ttc"] = _to_json_number(smoothed_ttc)

                            track_state[track_id] = {
                                "scale": float(scale),
                                "filtered_scale": filtered_scale,
                                "timestamp_s": float(frame_timestamp_s),
                                "smoothed_ttc": float(smoothed_ttc) if math.isfinite(smoothed_ttc) else math.inf,
                                "observations": observations,
                                "kalman_state": updated_state,
                                "kalman_covariance": updated_cov,
                            }
                    else:
                        initial_state = (float(scale), 0.0)
                        initial_covariance = ((args.kf_init_p, 0.0), (0.0, args.kf_init_p))
                        track_state[track_id] = {
                            "scale": float(scale),
                            "filtered_scale": float(scale),
                            "timestamp_s": float(frame_timestamp_s),
                            "smoothed_ttc": math.inf,
                            "observations": 1,
                            "kalman_state": initial_state,
                            "kalman_covariance": initial_covariance,
                        }
                        detection["filtered_scale"] = float(scale)
                        detection["filtered_scale_rate"] = 0.0

                frame_detections.append(detection)

        annotated_frame = result.plot()
        for detection in frame_detections:
            _draw_detection_overlay(annotated_frame, detection)

        current_source_suffix = current_source_path.suffix.lower()
        current_source_is_video = current_source_suffix in _VIDEO_EXTENSIONS
        current_source_is_image = current_source_suffix in _IMAGE_EXTENSIONS

        if current_source_is_video:
            if video_writer is None:
                frame_h, frame_w = annotated_frame.shape[:2]
                writer_fps = float(source_fps) if source_fps is not None else 30.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                output_stem = _build_output_stem(current_source_path, source_root)
                current_video_output_path = annotated_dir / f"{output_stem}_annotated.mp4"
                video_writer = cv2.VideoWriter(str(current_video_output_path), fourcc, writer_fps, (frame_w, frame_h))
                if current_video_output_path not in saved_video_paths:
                    saved_video_paths.append(current_video_output_path)
            if video_writer is not None:
                video_writer.write(annotated_frame)

        if show_enabled:
            try:
                cv2.imshow("perception_baseline", annotated_frame)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    print("\nStopping early due to ESC key.")
                    break
            except cv2.error as exc:
                if not show_warning_printed:
                    print("\nWarning: --show requested, but OpenCV GUI backend is unavailable.")
                    print(f"   Falling back to headless mode and continuing inference. ({exc})")
                    show_warning_printed = True
                show_enabled = False

        total_frames += 1
        total_detections += len(frame_detections)
        total_inference_ms += _result_inference_ms(result)

        detection_json.append({
            "frame_index": source_frame_index,
            "global_frame_index": global_frame_index,
            "timestamp_s": float(frame_timestamp_s),
            "dt_s": float(frame_dt_s),
            "fps": float(source_fps) if source_fps is not None else None,
            "source": result_source,
            "detections": frame_detections,
        })

    elapsed_s = time.perf_counter() - start_time
    avg_inference_ms = (total_inference_ms / total_frames) if total_frames else 0.0

    if video_writer is not None:
        video_writer.release()
    if show_enabled:
        cv2.destroyAllWindows()

    json_path = output_dir / "detections.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(detection_json, handle, indent=2)

    print("\n✓  Inference complete")
    print(f"   Source: {args.source}")
    print(f"   Weights: {args.weights}")
    print(f"   Total frames processed: {total_frames}")
    print(f"   Total detections: {total_detections}")
    print(f"   Tracking: {args.tracker}")
    print(f"   Timing mode: {'FPS-based' if source_fps is not None else 'monotonic-clock-based'}")
    print(f"   Average inference time per frame: {avg_inference_ms:.2f} ms")
    print(f"   End-to-end elapsed time: {elapsed_s:.2f} s")
    if saved_video_paths and len(saved_video_paths) == 1 and source_path.is_file():
        print(f"   Annotated video saved to {saved_video_paths[0]}")
    elif saved_video_paths:
        print(f"   Annotated videos saved to {annotated_dir} ({len(saved_video_paths)} files)")
    else:
        print("   No annotated videos were saved (non-video sources are not written to disk).")
    print(f"   Detection JSON saved to {json_path}\n")
    return detection_json


if __name__ == "__main__":
    main()
