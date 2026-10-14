#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
from typing import Dict

TARGET_CLASSES: Dict[int, str] = {
    0: "Sailboat", 1: "Powerboat", 2: "Large Commercial Vessel",
    3: "Small Craft", 4: "Non-Vessel Obstacle",
}

def count_split(labels_dir: Path) -> Counter:
    counter = Counter()
    if not labels_dir.exists(): return counter
    for label_file in labels_dir.glob("*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts: counter[int(parts[0])] += 1
    return counter

def print_table(title: str, counter: Counter):
    total = sum(counter.values())
    print(f"\n[{title}] Total: {total}")
    for cid, name in TARGET_CLASSES.items():
        count = counter.get(cid, 0)
        pct = (100 * count / total) if total else 0
        print(f"  {name:<25} {count:>5} ({pct:>4.1f}%)")

if __name__ == "__main__":
    root = Path("perception/dataset/labels")
    t_cnt = count_split(root / "train")
    v_cnt = count_split(root / "val")
    s_cnt = count_split(root / "test") # ADDED TEST SPLIT

    print_table("TRAIN", t_cnt)
    print_table("VAL", v_cnt)
    print_table("TEST", s_cnt)
    print_table("GRAND TOTAL", t_cnt + v_cnt + s_cnt)