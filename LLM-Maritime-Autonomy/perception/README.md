# Perception Module — Marine Vessel Detection Baseline

This module provides a reproducible YOLOv8‑nano baseline for detecting marine
vessels in camera imagery. It is the first stage of the collision‑risk assessment
pipeline and does **not** include tracking or motion estimation.

---

## Folder Structure

```
perception/
├── __init__.py
├── README.md               ← you are here
│
├── dataset/
│   ├── data.yaml            ← Ultralytics YOLO dataset config
│   ├── images/
│   │   ├── train/           ← training images (JPEG / PNG)
│   │   └── val/             ← validation images
│   └── labels/
│       ├── train/           ← YOLO label .txt files (one per image)
│       └── val/
│
├── training/
│   └── train.py             ← training entry‑point
│
├── evaluation/
│   └── evaluate.py          ← evaluation + JSON report
│
└── inference/
    └── predict.py           ← single‑image / batch inference
```

---

## Class Definitions

| ID | Class Name              |
|----|-------------------------|
| 0  | Sailboat                |
| 1  | Powerboat               |
| 2  | Large Commercial Vessel |
| 3  | Small Craft             |
| 4  | Non‑Vessel Obstacle     |

---

## Dataset Format

Each image in `dataset/images/{train,val}/` must have a corresponding
`.txt` label file in `dataset/labels/{train,val}/` **with the same stem name**.

**Label format** — one line per object, space‑separated:
```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are **normalised** to `[0, 1]` relative to image dimensions.

Example (`boat_001.txt`):
```
1 0.512 0.340 0.120 0.085
0 0.731 0.610 0.090 0.070
```

## How to Train

```bash
# From the repository root:
python -m perception.training.train                      # uses defaults
python -m perception.training.train --epochs 50 --batch 8 --imgsz 640

# Resume a previous run:
python -m perception.training.train --resume
```

| Flag        | Default | Description                         |
|-------------|---------|-------------------------------------|
| `--model`   | yolov8n.pt | Pretrained weight file           |
| `--data`    | perception/dataset/data.yaml | Dataset config    |
| `--epochs`  | 100     | Training epochs                     |
| `--batch`   | 16      | Batch size                          |
| `--imgsz`   | 640     | Input resolution                    |
| `--project` | runs/perception_baseline | Output directory     |
| `--name`    | train   | Experiment sub‑folder name          |
| `--resume`  | —       | Resume from last checkpoint         |

Trained weights are saved to `runs/perception_baseline/train/weights/best.pt`.

---

## How to Evaluate

```bash
python -m perception.evaluation.evaluate
python -m perception.evaluation.evaluate --weights runs/perception_baseline/train/weights/best.pt
```

The script prints per‑class **precision**, **recall**, and **mAP@0.5** and
writes a full JSON report to `runs/perception_baseline/eval_results.json`.

| Flag        | Default | Description                      |
|-------------|---------|----------------------------------|
| `--weights` | runs/perception_baseline/train/weights/best.pt | Trained weights |
| `--data`    | perception/dataset/data.yaml | Dataset config |
| `--imgsz`   | 640     | Inference resolution             |
| `--conf`    | 0.25    | Confidence threshold             |
| `--iou`     | 0.6     | NMS IoU threshold                |
| `--output`  | runs/perception_baseline/eval_results.json | JSON output path |

---

## How to Run Inference

```bash
python -m perception.inference.predict --source path/to/images/
python -m perception.inference.predict --source photo.jpg --show
```

Annotated images are saved to `runs/perception_baseline/predict/`.

---

## Dependencies

All dependencies are declared in the repository‑root `requirements.txt`. The
core requirements for this module are:

| Package       | Version   | Purpose                |
|---------------|-----------|------------------------|
| ultralytics   | ≥ 8.3.0   | YOLOv8 training / eval |
| torch         | ≥ 2.1.0   | Backend                |
| opencv‑python | ≥ 4.8.0   | Image I/O              |
| numpy         | ≥ 1.24    | Array ops              |

Install everything:
```bash
pip install -r requirements.txt
```

Python **3.10+** is required.

---

## Notes

* Tracking and motion estimation are **not** part of this module and will be
  added in a later phase.
* Jetson‑specific optimisations (TensorRT export, DLA offload) are deferred.
* The old `yolo/` directory is superseded by this module; it is kept only for
  reference and should not be used for new experiments.
