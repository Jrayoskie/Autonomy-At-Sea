import os
import shutil
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

SOURCE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_sources", "SailboatDetector"))
DATASET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))

ROBOFLOW_CLASS_MAPPING = {
    "sailboat": 0,
    "motorboat": 1,
    "boat": 1,
    "miscboat": 1,
    "cargoship": 2,
    "cruiseship": 2,
    "ferry": 2,
    "militaryship": 2,
    "passengership": 2,
    "seamark": 4,
    "miscellaneous": None,
}

TARGET_CLASS_IDS = [0, 1, 2, 3, 4]

def assign_split(filename: str) -> str:
    h = int(hashlib.md5(filename.encode()).hexdigest(), 16) % 100
    if h < 70:
        return "train"
    elif h < 90:
        return "val"
    else:
        return "test"

def iter_all_label_files(source_dir: str) -> Iterable[Path]:
    for root, _, files in os.walk(source_dir):
        if "labels" in root:
            for file in files:
                if file.endswith(".txt"):
                    yield Path(root) / file

def remap_label_lines(lines: Iterable[str], names: List[str]) -> Tuple[List[str], int]:
    remapped_lines = []
    dropped = 0
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            class_id = int(parts[0])
        except ValueError:
            dropped += 1
            continue
        if class_id < 0 or class_id >= len(names):
            dropped += 1
            continue
        class_name = names[class_id]
        target_id = ROBOFLOW_CLASS_MAPPING.get(class_name)
        if target_id is None:
            dropped += 1
            continue
        remapped_lines.append(" ".join([str(target_id)] + parts[1:]))
    return remapped_lines, dropped

def write_label_lines(dest_path: Path, new_lines: List[str]) -> List[str]:
    if not new_lines:
        return []
    existing = set()
    if dest_path.exists():
        with open(dest_path, "r", encoding="utf-8") as f:
            existing = {line.strip() for line in f if line.strip()}
            
    unique_lines = [line for line in new_lines if line not in existing]
    if not unique_lines:
        return []
        
    mode = "a" if dest_path.exists() else "w"
    with open(dest_path, mode, encoding="utf-8") as f:
        for line in unique_lines:
            f.write(line + "\n")
    return unique_lines

def merge() -> None:
    # Hardcoded names to avoid data.yaml crash
    names = ["sailboat", "motorboat", "boat"] 
    
    total_images = 0
    total_dropped = 0
    total_counts: Dict[int, int] = {c: 0 for c in TARGET_CLASS_IDS}

    print("Running SailboatDetector Merge...")

    for label_path in iter_all_label_files(SOURCE_ROOT):
        split = assign_split(label_path.name)
        
        dst_img_dir = Path(DATASET_ROOT) / "images" / split
        dst_lbl_dir = Path(DATASET_ROOT) / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        with open(label_path, "r", encoding="utf-8") as f:
            remapped, dropped = remap_label_lines(f.readlines(), names)
            
        total_dropped += dropped
        dest_label_path = dst_lbl_dir / label_path.name
        written_lines = write_label_lines(dest_label_path, remapped)
        
        for line in written_lines:
            total_counts[int(line.split()[0])] += 1

        # Locate image by replacing 'labels' with 'images' in the path
        img_dir = Path(str(label_path.parent).replace("labels", "images"))
        src_img = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG"]:
            candidate = img_dir / f"{label_path.stem}{ext}"
            if candidate.exists():
                src_img = candidate
                break

        if src_img and remapped:
            dst_img = dst_img_dir / src_img.name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
                total_images += 1

    print("\nSailboatDetector Merge Summary:")
    for class_id in TARGET_CLASS_IDS:
        print(f"  Class {class_id}: {total_counts[class_id]} objects")
    print(f"Images merged: {total_images}")
    print(f"Dropped objects: {total_dropped}\n")

if __name__ == "__main__":
    merge()