#!/usr/bin/env python3
import argparse
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SEASHIPS_CLASSES: Dict[int, str] = {
    0: "bulk cargo carrier",
    1: "container ship",
    2: "fishing boat",
    3: "general cargo ship",
    4: "ore carrier",
    5: "passenger ship",
}

TARGET_CLASSES: Dict[int, str] = {
    0: "Sailboat",
    1: "Powerboat",
    2: "Large Commercial Vessel",
    3: "Small Craft",
    4: "Non-Vessel Obstacle",
}

CLASS_REMAP: Dict[int, Optional[int]] = {
    0: 2,  
    1: 2,  
    2: 1,  # fishing boat -> Powerboat
    3: 2,  
    4: 2,  
    5: 2,  
}

def assign_split(filename: str) -> str:
    """Deterministically match a 70/20/10 split."""
    h = int(hashlib.md5(filename.encode()).hexdigest(), 16) % 100
    if h < 70:
        return "train"
    elif h < 90:
        return "val"
    else:
        return "test"

def remap_label_line(line: str, class_remap: Dict[int, Optional[int]]) -> Optional[str]:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        old_id = int(parts[0])
    except ValueError:
        return None
    new_id = class_remap.get(old_id)
    if new_id is None:
        return None
    parts[0] = str(new_id)
    return " ".join(parts)

def remap_label_file(src_label: Path, dst_label: Path, class_remap: Dict[int, Optional[int]]) -> Tuple[int, int, Counter]:
    counter: Counter = Counter()
    raw_lines = src_label.read_text(encoding="utf-8").splitlines()
    remapped: List[str] = []
    total_lines = 0
    for raw in raw_lines:
        if not raw.strip():
            continue
        total_lines += 1
        new_line = remap_label_line(raw, class_remap)
        if new_line is not None:
            remapped.append(new_line)
            counter[int(new_line.split()[0])] += 1
    dst_label.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")
    return total_lines, len(remapped), counter

def run_pipeline(src_root: Path, dst_root: Path, class_remap: Dict[int, Optional[int]], copy_images: bool = True) -> Dict[str, Counter]:
    src_images_dir = src_root / "train" / "images"
    src_labels_dir = src_root / "train" / "labels"

    if not src_labels_dir.is_dir():
        print(f"ERROR: Expected labels dir at {src_labels_dir}")
        return {}

    all_counters: Dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    label_files = sorted(src_labels_dir.glob("*.txt"))
    
    n_images = 0
    total_kept = 0

    for src_label in label_files:
        stem = src_label.stem
        src_img: Optional[Path] = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidate = src_images_dir / f"{stem}{ext}"
            if candidate.is_file():
                src_img = candidate
                break

        if src_img is None:
            continue

        split = assign_split(src_label.name)
        dst_images_dir = dst_root / "images" / split
        dst_labels_dir = dst_root / "labels" / split
        dst_images_dir.mkdir(parents=True, exist_ok=True)
        dst_labels_dir.mkdir(parents=True, exist_ok=True)

        dst_label = dst_labels_dir / src_label.name
        t, k, c = remap_label_file(src_label, dst_label, class_remap)
        total_kept += k
        all_counters[split] += c

        dst_img = dst_images_dir / src_img.name
        if copy_images:
            if not dst_img.exists() or dst_img.stat().st_size != src_img.stat().st_size:
                shutil.copy2(src_img, dst_img)
        else:
            if dst_img.is_symlink() or dst_img.exists():
                dst_img.unlink()
            dst_img.symlink_to(src_img.resolve())

        n_images += 1

    print(f"Processed SeaShips: {n_images} images | {total_kept} objects kept")
    return all_counters

def main() -> None:
    src_root = Path(__file__).resolve().parents[1] / "data_sources" / "SeaShips.v1-seaships.yolov8"
    dst_root = Path(__file__).resolve().parent
    print("Running SeaShips Merge...")
    counters = run_pipeline(src_root, dst_root, CLASS_REMAP, copy_images=True)
    print("SeaShips Merge Complete.\n")

if __name__ == "__main__":
    main()