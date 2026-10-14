# Dataset Conversion Guide for RF-DETR Training

This guide documents how to convert popular maritime datasets to COCO format for RF-DETR training. **This is a documentation-only guide** - the actual converter implementations are left as exercises for the team.

## Target Format: COCO

RF-DETR uses COCO format natively. Your final dataset structure should be:

```
dataset/
├── train/
│   ├── images/
│   │   ├── image001.jpg
│   │   └── ...
│   └── annotations/
│       └── instances.json
├── val/
│   ├── images/
│   └── annotations/
│       └── instances.json
└── test/
    ├── images/
    └── annotations/
        └── instances.json
```

### COCO Annotation Format

```json
{
  "info": {...},
  "licenses": [...],
  "images": [
    {
      "id": 1,
      "file_name": "image001.jpg",
      "width": 1920,
      "height": 1080
    }
  ],
  "categories": [
    {"id": 1, "name": "vessel_restricted", "supercategory": "vessel"},
    {"id": 2, "name": "vessel_aground", "supercategory": "vessel"},
    ...
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 8,
      "bbox": [x, y, width, height],
      "area": 12345.0,
      "iscrowd": 0
    }
  ]
}
```

**Important**: COCO bounding boxes are `[x, y, width, height]` in **pixels**, where (x, y) is the top-left corner.

---

## Dataset 1: LaRS (Large-scale Real and Synthetic)

**Source**: https://lojzezust.github.io/lars-dataset/  
**Paper**: "LaRS: A Diverse Panoptic Maritime Obstacle Detection Dataset and Benchmark"

### Dataset Overview

- 4,000+ real maritime images + synthetic data
- Multiple annotation types: segmentation masks, bounding boxes
- Classes: water, sky, obstacle, boat, buoy, person, etc.
- Format: Custom JSON with panoptic segmentation

### LaRS Annotation Format

```json
{
  "images": [...],
  "annotations": [
    {
      "image_id": 1,
      "segments_info": [
        {
          "id": 1,
          "category_id": 3,
          "bbox": [x, y, w, h],
          "area": 1234
        }
      ]
    }
  ],
  "categories": [
    {"id": 1, "name": "water", "isthing": 0},
    {"id": 2, "name": "sky", "isthing": 0},
    {"id": 3, "name": "obstacle", "isthing": 1},
    {"id": 4, "name": "boat", "isthing": 1},
    {"id": 5, "name": "buoy", "isthing": 1},
    ...
  ]
}
```

### Conversion Strategy

1. **Filter for "thing" categories only** (isthing=1) - we don't need water/sky
2. **Map LaRS classes to COLREGS classes**:
   ```python
   LARS_TO_COLREGS = {
       "boat": 8,           # vessel_power_driven (default)
       "sailboat": 7,       # vessel_sailing
       "buoy": 15,          # buoy
       "person": 18,        # non_vessel_object (or skip)
       "obstacle": 16,      # floating_object
       "row_boat": 13,      # kayak_canoe
       "paddle_board": 13,  # kayak_canoe
       "jetski": 14,        # personal_watercraft
   }
   ```
3. **Extract bounding boxes** from `segments_info`
4. **Generate COCO instances.json**

### Implementation Skeleton

```python
import json
from pathlib import Path

def convert_lars_to_coco(
    lars_json_path: str,
    images_dir: str,
    output_path: str,
    class_mapping: dict[str, int]
) -> None:
    """
    Convert LaRS panoptic annotations to COCO instance format.
    
    Args:
        lars_json_path: Path to LaRS annotations JSON
        images_dir: Directory containing images
        output_path: Output COCO JSON path
        class_mapping: Dict mapping LaRS class names to COLREGS category IDs
    """
    with open(lars_json_path) as f:
        lars_data = json.load(f)
    
    coco_images = []
    coco_annotations = []
    annotation_id = 1
    
    for img_info in lars_data["images"]:
        # Add image entry
        coco_images.append({
            "id": img_info["id"],
            "file_name": img_info["file_name"],
            "width": img_info["width"],
            "height": img_info["height"],
        })
        
        # Find matching annotation
        for ann in lars_data["annotations"]:
            if ann["image_id"] != img_info["id"]:
                continue
            
            for segment in ann.get("segments_info", []):
                # Get LaRS category name
                lars_cat = next(
                    (c for c in lars_data["categories"] 
                     if c["id"] == segment["category_id"]),
                    None
                )
                
                if not lars_cat or not lars_cat.get("isthing"):
                    continue  # Skip stuff categories
                
                # Map to COLREGS category
                colregs_id = class_mapping.get(lars_cat["name"])
                if not colregs_id:
                    continue  # Unknown class
                
                coco_annotations.append({
                    "id": annotation_id,
                    "image_id": img_info["id"],
                    "category_id": colregs_id,
                    "bbox": segment["bbox"],
                    "area": segment.get("area", 0),
                    "iscrowd": 0,
                })
                annotation_id += 1
    
    # Build final COCO structure
    from annotation.pipeline import get_coco_categories
    
    coco_dataset = {
        "info": {"description": "LaRS converted to COCO for RF-DETR"},
        "images": coco_images,
        "categories": get_coco_categories(),
        "annotations": coco_annotations,
    }
    
    with open(output_path, "w") as f:
        json.dump(coco_dataset, f, indent=2)
    
    print(f"Converted {len(coco_images)} images, {len(coco_annotations)} annotations")
```

---

## Dataset 2: WaterScenes

**Source**: https://waterscenes.github.io/  
**Paper**: "WaterScenes: A Multi-Task 4D Radar-Camera Fusion Dataset for Autonomous Driving on Water Surfaces"

### Dataset Overview

- Multi-modal: Camera + 4D Radar (we only need camera)
- Focus: Water surface obstacle detection
- Classes: Ship, Buoy, Floater, Swimmer, Pier, Bridge, etc.
- Format: YOLO format (.txt files per image)

### WaterScenes YOLO Format

Each image `image_001.jpg` has a corresponding `image_001.txt`:

```
# class_id center_x center_y width height (all normalized 0-1)
0 0.5 0.5 0.2 0.1
3 0.7 0.3 0.05 0.08
```

### Conversion Strategy

1. **Parse YOLO .txt files**
2. **Map WaterScenes classes to COLREGS**:
   ```python
   WATERSCENES_TO_COLREGS = {
       0: 8,   # ship -> vessel_power_driven
       1: 15,  # buoy -> buoy
       2: 16,  # floater -> floating_object
       3: 18,  # swimmer -> non_vessel_object
       4: 18,  # pier -> non_vessel_object (or skip)
       5: 18,  # bridge -> non_vessel_object (or skip)
   }
   ```
3. **Convert YOLO normalized coords to COCO pixel coords**
4. **Aggregate into COCO JSON**

### Implementation Skeleton

```python
import json
from pathlib import Path
from PIL import Image

def convert_yolo_to_coco(
    images_dir: str,
    labels_dir: str,
    output_path: str,
    class_mapping: dict[int, int]
) -> None:
    """
    Convert YOLO format labels to COCO format.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing .txt label files
        output_path: Output COCO JSON path
        class_mapping: Dict mapping YOLO class IDs to COLREGS category IDs
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    coco_images = []
    coco_annotations = []
    annotation_id = 1
    
    # Find all images
    image_files = list(images_path.glob("*.jpg")) + list(images_path.glob("*.png"))
    
    for img_id, image_file in enumerate(sorted(image_files), start=1):
        # Get image dimensions
        with Image.open(image_file) as img:
            width, height = img.size
        
        coco_images.append({
            "id": img_id,
            "file_name": image_file.name,
            "width": width,
            "height": height,
        })
        
        # Find corresponding label file
        label_file = labels_path / f"{image_file.stem}.txt"
        if not label_file.exists():
            continue
        
        # Parse YOLO annotations
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                yolo_class = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                
                # Map class
                colregs_id = class_mapping.get(yolo_class)
                if not colregs_id:
                    continue
                
                # Convert YOLO (center, normalized) to COCO (top-left, pixels)
                box_w = w * width
                box_h = h * height
                box_x = (cx * width) - (box_w / 2)
                box_y = (cy * height) - (box_h / 2)
                
                coco_annotations.append({
                    "id": annotation_id,
                    "image_id": img_id,
                    "category_id": colregs_id,
                    "bbox": [box_x, box_y, box_w, box_h],
                    "area": box_w * box_h,
                    "iscrowd": 0,
                })
                annotation_id += 1
    
    # Build COCO structure
    from annotation.pipeline import get_coco_categories
    
    coco_dataset = {
        "info": {"description": "WaterScenes converted to COCO for RF-DETR"},
        "images": coco_images,
        "categories": get_coco_categories(),
        "annotations": coco_annotations,
    }
    
    with open(output_path, "w") as f:
        json.dump(coco_dataset, f, indent=2)
    
    print(f"Converted {len(coco_images)} images, {len(coco_annotations)} annotations")
```

---

## Dataset 3: Singapore Maritime Dataset (SMD)

**Source**: https://sites.google.com/site/dilaboratorysingapore/singapore-maritime-dataset  
**Format**: Custom XML

### Conversion Notes

- Contains bounding box annotations for ships
- Multiple weather/lighting conditions
- XML format with `<object>` tags containing `<bndbox>`
- Map all ship detections to `vessel_power_driven` (category 8)

---

## Dataset 4: MODD (Marine Obstacle Detection Dataset)

**Source**: http://www.vicos.si/Research/SemanticSegmentation  
**Format**: Pixel-wise segmentation masks

### Conversion Notes

- Originally for semantic segmentation
- Convert segmentation masks to bounding boxes using `cv2.findContours()`
- Categories: water, sky, obstacle
- Map obstacles to appropriate COLREGS classes based on size/shape

---

## Merging Multiple Datasets

After converting individual datasets, merge them:

```python
def merge_coco_datasets(
    dataset_paths: list[str],
    output_path: str
) -> None:
    """
    Merge multiple COCO datasets into one.
    
    Handles ID conflicts by remapping image and annotation IDs.
    """
    merged_images = []
    merged_annotations = []
    
    img_id_offset = 0
    ann_id_offset = 0
    
    for dataset_path in dataset_paths:
        with open(dataset_path) as f:
            data = json.load(f)
        
        # Get max IDs for offset calculation
        max_img_id = max((img["id"] for img in data["images"]), default=0)
        max_ann_id = max((ann["id"] for ann in data["annotations"]), default=0)
        
        # Remap and add images
        img_id_map = {}
        for img in data["images"]:
            new_id = img["id"] + img_id_offset
            img_id_map[img["id"]] = new_id
            merged_images.append({**img, "id": new_id})
        
        # Remap and add annotations
        for ann in data["annotations"]:
            merged_annotations.append({
                **ann,
                "id": ann["id"] + ann_id_offset,
                "image_id": img_id_map[ann["image_id"]],
            })
        
        img_id_offset += max_img_id
        ann_id_offset += max_ann_id
    
    # Use consistent categories
    from annotation.pipeline import get_coco_categories
    
    merged = {
        "info": {"description": "Merged maritime dataset for RF-DETR"},
        "images": merged_images,
        "categories": get_coco_categories(),
        "annotations": merged_annotations,
    }
    
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)
    
    print(f"Merged: {len(merged_images)} images, {len(merged_annotations)} annotations")
```

---

## Data Splits

After merging, split into train/val/test:

```python
import random
from pathlib import Path
import shutil

def split_coco_dataset(
    coco_json: str,
    images_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> None:
    """Split COCO dataset into train/val/test."""
    random.seed(seed)
    
    with open(coco_json) as f:
        data = json.load(f)
    
    # Shuffle image IDs
    image_ids = [img["id"] for img in data["images"]]
    random.shuffle(image_ids)
    
    # Calculate split points
    n = len(image_ids)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    splits = {
        "train": set(image_ids[:train_end]),
        "val": set(image_ids[train_end:val_end]),
        "test": set(image_ids[val_end:]),
    }
    
    # Create output structure
    output = Path(output_dir)
    for split_name, split_ids in splits.items():
        split_dir = output / split_name
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "annotations").mkdir(parents=True, exist_ok=True)
        
        # Filter data for this split
        split_images = [img for img in data["images"] if img["id"] in split_ids]
        split_anns = [ann for ann in data["annotations"] if ann["image_id"] in split_ids]
        
        # Save annotations
        split_data = {
            "info": data.get("info", {}),
            "images": split_images,
            "categories": data["categories"],
            "annotations": split_anns,
        }
        
        with open(split_dir / "annotations" / "instances.json", "w") as f:
            json.dump(split_data, f, indent=2)
        
        # Copy images
        images_path = Path(images_dir)
        for img in split_images:
            src = images_path / img["file_name"]
            dst = split_dir / "images" / img["file_name"]
            if src.exists():
                shutil.copy(src, dst)
        
        print(f"{split_name}: {len(split_images)} images, {len(split_anns)} annotations")
```

---

## Class Balancing Tips

Maritime datasets often have class imbalance. Consider:

1. **Oversample rare classes** during training
2. **Use focal loss** (RF-DETR supports this)
3. **Augment underrepresented classes** more aggressively
4. **Generate synthetic data** for rare vessel types

Check your class distribution:

```python
from collections import Counter

def analyze_class_distribution(coco_json: str) -> None:
    """Print class distribution statistics."""
    with open(coco_json) as f:
        data = json.load(f)
    
    # Count annotations per category
    cat_counts = Counter(ann["category_id"] for ann in data["annotations"])
    
    # Map to names
    cat_names = {cat["id"]: cat["name"] for cat in data["categories"]}
    
    print("Class Distribution:")
    print("-" * 40)
    total = sum(cat_counts.values())
    for cat_id, count in sorted(cat_counts.items()):
        name = cat_names.get(cat_id, f"unknown_{cat_id}")
        pct = 100 * count / total
        bar = "█" * int(pct / 2)
        print(f"{name:30s} {count:5d} ({pct:5.1f}%) {bar}")
```

---

## Quick Reference: COLREGS Categories

| ID | Name | Common Sources |
|----|------|----------------|
| 1 | vessel_restricted | Rare - may need synthetic |
| 2 | vessel_aground | Rare - may need synthetic |
| 3 | vessel_not_under_command | Rare - may need synthetic |
| 4 | vessel_constrained | Rare - may need synthetic |
| 5 | vessel_fishing | LaRS, WaterScenes |
| 6 | vessel_trawling | LaRS |
| 7 | vessel_sailing | LaRS, WaterScenes |
| 8 | vessel_power_driven | All datasets (most common) |
| 9 | vessel_towing | Rare |
| 10 | vessel_pushing | Rare |
| 11 | pilot_vessel | Rare |
| 12 | seaplane | Very rare |
| 13 | kayak_canoe | LaRS, WaterScenes |
| 14 | personal_watercraft | LaRS, WaterScenes |
| 15 | buoy | LaRS, WaterScenes (common) |
| 16 | floating_object | LaRS, WaterScenes |
| 17 | vessel_unknown | Fallback for uncertain detections |
| 18 | non_vessel_object | Various |

---

## Next Steps

1. Download LaRS and WaterScenes datasets
2. Implement converters following the skeletons above
3. Merge converted datasets
4. Analyze class distribution
5. Split into train/val/test
6. Use VLM annotation for additional images from Google Drive
7. Train RF-DETR!
