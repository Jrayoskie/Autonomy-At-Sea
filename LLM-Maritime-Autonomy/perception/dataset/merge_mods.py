#!/usr/bin/env python3
import json
import os
import shutil
import hashlib
from pathlib import Path

# Paths
SOURCE_ROOT = Path("perception/data_sources/MODS")
DATASET_ROOT = Path("perception/dataset")
TARGET_CLASS = 4  # All MODS obstacles map to Class 4

def assign_split(filename: str) -> str:
    h = int(hashlib.md5(filename.encode()).hexdigest(), 16) % 100
    if h < 70: return "train"
    elif h < 85: return "val"
    else: return "test"

def merge():
    json_path = SOURCE_ROOT / "mods.json"
    if not json_path.exists():
        print(f"!!! ERROR: File not found at {json_path}")
        return

    print("--- STEP 1: Loading MODS Sequence Data ---")
    with open(json_path, 'r') as f:
        data = json.load(f)

    print("--- STEP 1.5: Indexing physical files (Bulletproof Pathing) ---")
    # Scan the drive for every JPG and map it by filename.
    # This bypasses ANY mismatch between JSON names and actual folder names.
    actual_files = {}
    seq_dir = SOURCE_ROOT / "sequences"
    for p in seq_dir.rglob("*.jpg"):
        actual_files[p.name] = p
        
    print(f"Found {len(actual_files)} images physically on disk.")

    sequences = data.get('dataset', {}).get('sequences', [])
    print(f"--- STEP 2: Processing {len(sequences)} video sequences ---")
    
    merged_count = 0
    missing_files = 0

    for seq in sequences:
        frames = seq.get('frames', [])
        
        for frame in frames:
            img_name = frame.get('image_file_name')
            if not img_name:
                continue

            # The Magic Fix: Look up the exact physical path by filename
            src_path = actual_files.get(img_name)
            
            if not src_path:
                missing_files += 1
                continue

            obstacles = frame.get('obstacles', [])
            if not obstacles:
                continue

            split = assign_split(img_name)
            img_w, img_h = 1280, 720 
            
            # Use the actual parent sequence folder name from the disk for uniqueness
            actual_seq_folder = src_path.parts[-3] 
            unique_name = f"mods_{actual_seq_folder}_{img_name}"
            
            dst_img = DATASET_ROOT / "images" / split / unique_name
            dst_lbl = DATASET_ROOT / "labels" / split / (Path(unique_name).stem + ".txt")

            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)

            yolo_lines = []
            for obs in obstacles:
                bbox = obs.get('bbox')
                if not bbox: continue
                
                x, y, w, h = bbox
                xc, yc = (x + w/2) / img_w, (y + h/2) / img_h
                nw, nh = w / img_w, h / img_h
                
                yolo_lines.append(f"{TARGET_CLASS} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            if yolo_lines:
                with open(dst_lbl, "w") as f:
                    f.write("\n".join(yolo_lines))
                
                if not dst_img.exists():
                    shutil.copy2(src_path, dst_img)
                    merged_count += 1

        if merged_count % 500 == 0 and merged_count > 0:
            print(f"      Current progress: {merged_count} images merged...")

    print(f"\n--- FINAL SUMMARY ---")
    print(f"Images Successfully Merged: {merged_count}")
    print(f"Missing Source Files: {missing_files}")

if __name__ == "__main__":
    merge()