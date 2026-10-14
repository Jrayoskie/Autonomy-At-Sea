# Detection Baseline Summary (Phase 1 Milestone)

> **Tag:** `v1.0_detection_baseline`
> **Date:** 2026-02-12

---

## Datasets Used

| Source | Format | Notes |
|---|---|---|
| **SeaShips v1** (Roboflow YOLOv8 export) | YOLO bounding boxes | Remapped 6 ship classes → 5-class taxonomy via `merge_seaships.py` |
| **SailboatDetector** (Roboflow) | YOLO bounding boxes | Merged via `merge_sailboat_detector.py` |
| **LARS** (panoptic segmentation) | Panoptic masks → YOLO boxes | Converted panoptic annotations to YOLO bounding boxes via `merge_lars.py` |

---

## Final Class Distribution

### Train Split — 38 254 instances

| Class | Count | Share |
|---|---:|---:|
| Sailboat | 6 437 | 16.8% |
| Powerboat | 21 835 | 57.1% |
| Large Commercial Vessel | 4 907 | 12.8% |
| Small Craft | 499 | 1.3% |
| Non-Vessel Obstacle | 4 576 | 12.0% |

### Val Split — 4 707 instances

| Class | Count | Share |
|---|---:|---:|
| Sailboat | 415 | 8.8% |
| Powerboat | 1 802 | 38.3% |
| Large Commercial Vessel | 1 398 | 29.7% |
| Small Craft | 123 | 2.6% |
| Non-Vessel Obstacle | 969 | 20.6% |

### Total — 42 961 instances across 5 classes

---

## Best Training Run — 20 Epochs

| Setting | Value |
|---|---|
| Model | YOLOv8n (nano) |
| Pretrained weights | `yolov8n.pt` |
| Image size | 640 |
| Batch size | 16 |
| Epochs | 20 |
| Device | GPU (CUDA) |

### Training Command

```bash
python -m perception.training.train --epochs 20 --batch 16 --device 0
```

---

## mAP Results (20-epoch best run)

### Aggregate

| Metric | Value |
|---|---|
| mAP@0.5 | **0.6918** |
| mAP@0.5:0.95 | **0.4609** |
| Precision | **0.7434** |
| Recall | **0.6507** |

### Per-Class

| Class | Precision | Recall | mAP@0.5 |
|---|---:|---:|---:|
| Sailboat | 0.6488 | 0.6458 | 0.7028 |
| Powerboat | 0.7772 | 0.7592 | 0.8092 |
| Large Commercial Vessel | 0.9093 | 0.9742 | 0.9851 |
| Small Craft | 0.5754 | 0.3252 | 0.3581 |
| Non-Vessel Obstacle | 0.8062 | 0.5490 | 0.6035 |

---

## Repository Structure (Post-Cleanup)

```
perception/
  __init__.py
  README.md
  dataset/
    data.yaml
    merge_seaships.py
    merge_sailboat_detector.py
    merge_lars.py
    print_class_distribution.py
  training/
    train.py
  evaluation/
    evaluate.py
    sanity_baseline.json
  inference/
    predict.py
```

---

## Notes

- Dataset images/labels are **not tracked** in git (`.gitignore`).
  They must be generated locally by running the merge scripts against
  the raw data sources in `perception/data_sources/`.
- Training outputs (`runs/`) are also excluded from version control.
- Model weight files (`*.pt`) are excluded from version control.
- This summary represents the **Phase 1 detection baseline**.
  Phase 2 adds COLREG operational status classification on top of these detections.
