#!/usr/bin/env python3
import os
import cv2
import numpy as np
import shutil
import hashlib
from pathlib import Path

# Paths - adjust if your folder names differ
SOURCE_ROOT = Path("perception/data_sources/MaSTr1325_raw")
DATASET_ROOT = Path("perception/dataset")

# MaSTr1325 Semantic Values:
# 0: Obstacles/Vessels, 1: Water, 2: Sky, 4: Ignore
OBSTACLE_VAL = 0

def assign_split(filename: str) -> str:
    """70/15/15 split to ensure we have obstacles in the TEST set."""
    h = int(hashlib.md5(filename.encode()).hexdigest(), 16) % 100
    if h < 70: return "train"
    elif h < 85: return "val"
    else: return "test"

def mask_to_yolo(mask_path: Path, img_w=512, img_h=384):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None: return []

    # Binary mask: pixels equal to 0 are the objects we want
    binary = np.where(mask == OBSTACLE_VAL, 255, 0).astype(np.uint8)
    
    # Extract distinct objects
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    yolo_lines = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 4 or h < 4: continue # Filter camera noise

        # Normalize for YOLO
        xc, yc = (x + w/2) / img_w, (y + h/2) / img_h
        nw, nh = w / img_w, h / img_h
        
        # HEURISTIC: Classify based on pixel area
        # Small things (buoys/debris) -> Class 4
        # Larger things (rowers/small boats) -> Class 3
        area = w * h
        class_id = 4 if area < 600 else 3
        
        yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    
    return yolo_lines

def merge():
    img_dir = SOURCE_ROOT / "images"
    mask_dir = SOURCE_ROOT / "masks"
    
    img_files = list(img_dir.glob("*.jpg"))
    print(f"Processing MaSTr1325: {len(img_files)} images...")

    count = 0
    for img_path in img_files:
        # Match 001.jpg to 001m.png
        mask_path = mask_dir / (img_path.stem + "m.png")
        if not mask_path.exists():
            continue

        split = assign_split(img_path.name)
        labels = mask_to_yolo(mask_path)
        
        if not labels: continue

        # Dest paths
        dst_img = DATASET_ROOT / "images" / split / img_path.name
        dst_lbl = DATASET_ROOT / "labels" / split / (img_path.stem + ".txt")
        
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(labels))
        count += 1

    print(f"Successfully added {count} high-quality near-field images.")

if __name__ == "__main__":
    merge()