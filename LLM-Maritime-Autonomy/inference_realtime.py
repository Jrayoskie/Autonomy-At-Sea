#!/usr/bin/env python3
import cv2
import numpy as np
import os
import json
import math
from pathlib import Path
from ultralytics import YOLO

# --- Configuration ---
MODEL_PATH = "models/maritime_v1_30epoch.pt"
INPUT_DIR = Path("test_videos")
OUTPUT_DIR = INPUT_DIR / "autonomy_results"

# Autonomy Parameters
TELEMETRY_POLL_RATE_SEC = 1.0  # How often the ASV navigation controller logs data
VALID_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv'}

# --- Helper Functions ---
def calculate_heading(dx, dy):
    """
    Converts pixel deltas to a 0-360 degree navigational heading.
    0 = Up (Away/North), 90 = Right (East), 180 = Down (Towards/South), 270 = Left (West).
    """
    if dx == 0 and dy == 0:
        return 0.0
    angle_rad = math.atan2(-dy, dx)
    angle_deg = math.degrees(angle_rad)
    heading = (90 - angle_deg) % 360
    return round(heading, 2)

# --- Main Processing Loop ---
def process_video(input_path, output_path, model):
    print(f"\n-> Processing Real-Time Telemetry: {input_path.name}")
    
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"!!! Error: Could not open {input_path.name}. Skipping.")
        return

    # Video Properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Real-time continuous output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    telemetry_data = {}       # Stores the full lifecycle of every ID
    last_log_time = {}        # Tracks the last time we wrote to the JSON for each ID
    
    current_frame_idx = 0

    # Process EVERY frame for smooth BoT-SORT Kalman filtering
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        current_frame_idx += 1
        timestamp = round(current_frame_idx / fps, 2)
        
        # Log to terminal every 5 seconds to show progress without spamming
        if current_frame_idx % int(fps * 5) == 0:
            print(f"   Analyzing Frame {current_frame_idx}/{total_frames} ({timestamp}s)...")
        
        # Run BoT-SORT Tracking (Optimized for harbor arrays)
        results = model.track(
            frame, 
            persist=True, 
            tracker="botsort.yaml", 
            conf=0.15,      
            imgsz=1280,     
            iou=0.6,        
            verbose=False
        )
        current_ids_in_frame = []

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            classes = results[0].boxes.cls.int().cpu().tolist()
            
            for box, track_id, cls_id in zip(boxes, track_ids, classes):
                current_ids_in_frame.append(track_id)
                x, y, w, h = [float(val) for val in box]
                scale = math.sqrt(w * h)
                class_name = model.names[cls_id]
                
                # --- Initialize New Target Data ---
                if track_id not in telemetry_data:
                    telemetry_data[track_id] = {
                        "classification": class_name,
                        "start_x": x,
                        "start_y": y,
                        "start_scale": scale,
                        "snapshots": []
                    }
                    last_log_time[track_id] = 0.0

                # --- Absolute Movement & Vector Calculation ---
                abs_dx = x - telemetry_data[track_id]["start_x"]
                abs_dy = y - telemetry_data[track_id]["start_y"]
                abs_ds = scale - telemetry_data[track_id]["start_scale"]
                
                heading = calculate_heading(abs_dx, abs_dy)
                
                if abs_ds > 5.0: z_move = "Moving TOWARDS"
                elif abs_ds < -5.0: z_move = "Moving AWAY"
                else: z_move = "STATIONARY Depth"

                status = "MOVING" if (abs(abs_dx) > 10 or abs(abs_dy) > 10) else "STATIONARY"

                # --- Polled Data Logging ---
                # Only append to the JSON if enough time has passed (Simulating ASV datalink)
               # .get(track_id, 0.0) prevents the KeyError by returning 0.0 if the ID is new
                if timestamp - last_log_time.get(track_id, 0.0) >= TELEMETRY_POLL_RATE_SEC:
                    snapshot_entry = {
                        "time_sec": timestamp,
                        "pos_x": round(x, 1),
                        "pos_y": round(y, 1),
                        "scale": round(scale, 1),
                        "heading_deg": heading,
                        "z_movement": z_move,
                        "status": status
                    }
                    telemetry_data[track_id]["snapshots"].append(snapshot_entry)
                    last_log_time[track_id] = timestamp

                # --- Draw Smooth Real-Time HUD ---
                cv2.rectangle(frame, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 255, 0), 2)
                label_str = f"ID:{track_id} {class_name}"
                vector_str = f"{heading}deg | {z_move}"
                cv2.putText(frame, label_str, (int(x-w/2), int(y-h/2) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, vector_str, (int(x-w/2), int(y-h/2) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # --- Exited Frame Logic ---
        # If an ID we've tracked isn't in the current frame, it left our vision
        for tid in list(last_log_time.keys()):
            if tid not in current_ids_in_frame:
                telemetry_data[tid]["snapshots"].append({
                    "time_sec": timestamp,
                    "status": "LOST / EXITED FRAME"
                })
                # Remove from tracking cache so we don't spam the JSON
                del last_log_time[tid]

        out.write(frame)
        
        # Display the real-time HUD
        cv2.imshow("Real-Time Autonomy HUD", cv2.resize(frame, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("--- User Aborted Current Video ---")
            break

    cap.release()
    out.release()
    
    # --- EXPORT REPORTS ---
    base_name = input_path.stem
    json_path = OUTPUT_DIR / f"{base_name}_telemetry.json"
    txt_path = OUTPUT_DIR / f"{base_name}_telemetry.txt"
    
    final_report = {
        "video_file": input_path.name,
        "frame_size": {"width": width, "height": height},
        "telemetry_poll_rate_sec": TELEMETRY_POLL_RATE_SEC,
        "vessels": telemetry_data
    }
    
    with open(json_path, 'w') as jf:
        json.dump(final_report, jf, indent=4)
        
    with open(txt_path, 'w') as tf:
        tf.write(f"TELEMETRY SUMMARY: {input_path.name}\n")
        tf.write(f"Resolution: {width}x{height} | Polling: {TELEMETRY_POLL_RATE_SEC}Hz\n")
        tf.write("Vector Protocol: Absolute Heading from Initial Sighting\n")
        tf.write("===============================================================\n\n")
        
        for tid, data in telemetry_data.items():
            snaps = data["snapshots"]
            if len(snaps) > 1:  
                start_snap = snaps[0]
                end_snap = snaps[-1] if "pos_x" in snaps[-1] else snaps[-2]
                
                tf.write(f"Vessel ID {tid} ({data['classification']})\n")
                tf.write(f"  Lifespan     : {start_snap['time_sec']}s -> {end_snap.get('time_sec', 'Unknown')}s\n")
                tf.write(f"  Starting Pos : (X:{start_snap.get('pos_x', 'N/A')}, Y:{start_snap.get('pos_y', 'N/A')})\n")
                tf.write(f"  Ending Pos   : (X:{end_snap.get('pos_x', 'N/A')}, Y:{end_snap.get('pos_y', 'N/A')})\n")
                tf.write(f"  Final Heading: {end_snap.get('heading_deg', 0.0)} degrees\n")
                tf.write(f"  Final Status : {end_snap.get('z_movement', 'Unknown')} / {end_snap.get('status', 'Unknown')}\n")
                
                if snaps and "EXITED" in snaps[-1].get("status", ""):
                    tf.write(f"  * Note: Vessel left camera view at {snaps[-1]['time_sec']}s\n")
                tf.write("-" * 60 + "\n")

    print(f"    Saved Telemetry to: {json_path.name} and {txt_path.name}")

def main():
    if not INPUT_DIR.exists():
        print(f"!!! Error: Input directory '{INPUT_DIR}' not found.")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading Master Weights: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    video_files = [f for f in INPUT_DIR.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
    
    print(f"Found {len(video_files)} videos. Starting Real-Time Telemetry Extraction...")
    for video_file in video_files:
        output_path = OUTPUT_DIR / f"RealTimeHUD_{video_file.stem}.mp4"
        process_video(video_file, output_path, model)

    cv2.destroyAllWindows()
    print("\nExtraction Complete! Check the autonomy_results folder.")

if __name__ == "__main__":
    main()