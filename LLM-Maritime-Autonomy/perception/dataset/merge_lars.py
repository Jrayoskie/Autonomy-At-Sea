#!/usr/bin/env python3
import json
import os
import shutil
import hashlib
from pathlib import Path

# Paths
SOURCE_ROOT = Path("perception/data_sources/LARS_raw")
DATASET_ROOT = Path("perception/dataset")

# Targeted Mapping for Autonomy Safety
LARS_TO_YOURS = {
    10: 3, # Paddle boarder -> Small Craft
    11: 3, # Row boat -> Small Craft
    13: 4, # Buoy -> Obstacle
    14: 4, # Static Obstacle -> Obstacle
    15: 4  # Animal -> Obstacle
}

def assign_split(filename: str) -> str:
    h = int(hashlib.md5(filename.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")

def merge():
    print(f"--- STEP 1: Scanning {SOURCE_ROOT.name} ---")
    if not SOURCE_ROOT.exists():
        print(f"!!! ERROR: Could not find {SOURCE_ROOT.absolute()}")
        return

    # Specifically target Panoptic JSONs
    target_jsons = list(SOURCE_ROOT.rglob("*panoptic*.json"))
    if not target_jsons:
        print(f"!!! ERROR: No panoptic_annotations.json files found.")
        return

    print("--- STEP 1.5: Indexing physical files (Bulletproof Pathing) ---")
    actual_files = {p.name: p for p in SOURCE_ROOT.rglob("*.jpg")}
    actual_files.update({p.name: p for p in SOURCE_ROOT.rglob("*.png")}) 
    print(f"Found {len(actual_files)} images physically on disk.")

    merged_count = 0
    missing_images = 0

    print("\n--- STEP 2: Extracting targets from Panoptic Segments ---")
    
    for json_path in target_jsons:
        print(f"\n-> Processing: {json_path.relative_to(SOURCE_ROOT)}")
        with open(json_path, 'r') as f:
            data = json.load(f)

        # Build an easy lookup dictionary for the image dimensions and actual filenames
        images_meta = {img['id']: img for img in data.get('images', [])}
        
        # In panoptic format, each item in 'annotations' represents ONE entire image
        annotations = data.get('annotations', [])
        
        file_merge_count = 0

        for ann in annotations:
            img_id = ann.get('image_id')
            img_info = images_meta.get(img_id)
            if not img_info: continue

            # The gold is inside 'segments_info'
            segments = ann.get('segments_info', [])
            
            yolo_lines = []
            img_w, img_h = img_info.get('width', 1024), img_info.get('height', 1024)

            for seg in segments:
                cat_id = seg.get('category_id')
                if cat_id not in LARS_TO_YOURS:
                    continue

                bbox = seg.get('bbox') # [x, y, w, h]
                if not bbox: continue
                
                x, y, w, h = bbox
                xc, yc = (x + w/2) / img_w, (y + h/2) / img_h
                nw, nh = w / img_w, h / img_h
                
                target_class = LARS_TO_YOURS[cat_id]
                yolo_lines.append(f"{target_class} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            # If we found target objects in this image, move it and write the label
            if yolo_lines:
                raw_filename = Path(img_info.get('file_name', '')).name
                src_path = actual_files.get(raw_filename)
                
                if not src_path:
                    missing_images += 1
                    continue

                split = assign_split(src_path.name)
                
                unique_name = f"lars_{src_path.name}"
                dst_img = DATASET_ROOT / "images" / split / unique_name
                dst_lbl = DATASET_ROOT / "labels" / split / (Path(unique_name).stem + ".txt")

                dst_img.parent.mkdir(parents=True, exist_ok=True)
                dst_lbl.parent.mkdir(parents=True, exist_ok=True)

                with open(dst_lbl, "w") as f:
                    f.write("\n".join(yolo_lines))
                
                if not dst_img.exists():
                    shutil.copy2(src_path, dst_img)
                    merged_count += 1
                    file_merge_count += 1

        print(f"   -> Merged {file_merge_count} images from this split.")

    print(f"\n--- LARS MERGE COMPLETE ---")
    print(f"Successfully Merged: {merged_count} targeted images")
    if missing_images > 0:
        print(f"Missing Images on disk: {missing_images}")

if __name__ == "__main__":
    merge()