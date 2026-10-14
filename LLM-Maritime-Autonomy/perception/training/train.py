#!/usr/bin/env python3
"""Train a YOLOv8-nano model for marine vessel detection.

Usage (from repository root)::

    python -m perception.training.train                 # defaults (5 epochs)
    python -m perception.training.train --epochs 2      # quick smoke-test
    python -m perception.training.train --full          # 100-epoch full run

After training the script automatically:
    1. Runs ``model.val()`` on the validation set.
    2. Prints aggregate and per-class metrics.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

# --------------- paths ---------------------------------------------------- #
_ROOT = Path(__file__).resolve().parents[2]          # repository root
_DATA_YAML = "perception/dataset/data.yaml"
_EVAL_JSON = _ROOT / "perception" / "evaluation" / "sanity_baseline.json"

# --------------- training defaults ---------------------------------------- #
_MODEL = "yolov8n.pt"                                # nano pretrained weights
_PROJECT = str(_ROOT / "runs" / "perception_sanity")
_IMGSZ = 640
_EPOCHS = 5
_BATCH = 32
_WORKERS = 0   # Hardcoded to 0 to prevent Windows multiprocessing crash
_NAME = "train"
_DEVICE = "0"  # Default to RTX 5070

# --------------- class names (must match data.yaml) ----------------------- #
CLASS_NAMES: list[str] = [
    "Sailboat",
    "Powerboat",
    "Large Commercial Vessel",
    "Small Craft",
    "Non-Vessel Obstacle",
]


# ──────────────────────────────────────────────────────────────────────────── #
#  CLI                                                                         #
# ──────────────────────────────────────────────────────────────────────────── #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train marine vessel detector",
    )
    parser.add_argument("--model", type=str, default=_MODEL,
                        help="Pretrained YOLO weights (default: yolov8n.pt)")
    parser.add_argument("--data", type=str, default=str(_DATA_YAML),
                        help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=_EPOCHS)
    parser.add_argument("--batch", type=int, default=_BATCH)
    parser.add_argument("--imgsz", type=int, default=_IMGSZ)
    parser.add_argument("--workers", type=int, default=_WORKERS)
    parser.add_argument("--device", type=str, default=_DEVICE,
                        help="Device to use, e.g. '0', 'cpu', or 'auto'")
    parser.add_argument("--project", type=str, default=_PROJECT)
    parser.add_argument("--name", type=str, default=_NAME)
    parser.add_argument("--eval-json", type=str, default=str(_EVAL_JSON),
                        help="Path for post-training evaluation JSON report")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    parser.add_argument("--full", action="store_true",
                        help="Override epochs to 100 for a full training run")
    
    # --- Imbalance Mitigation Parameters ---
    parser.add_argument("--mosaic", type=float, default=1.0,
                        help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument("--mixup", type=float, default=0.15,
                        help="Mixup augmentation probability (default: 0.15)")
    parser.add_argument("--copy-paste", type=float, default=0.3,
                        help="Copy-paste augmentation for minority classes (default: 0.3)")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="Label smoothing fraction (default: 0.1)")
    
    # --- Loss & Tuning Parameters ---
    parser.add_argument("--cls-gain", type=float, default=2.0,
                        help="Classification loss gain multiplier (default: 2.0)")
    parser.add_argument("--box-gain", type=float, default=7.5,
                        help="Box loss gain multiplier (default: 7.5)")
    parser.add_argument("--close-mosaic", type=int, default=10,
                        help="Disable mosaic for final N epochs to fine-tune (default: 10)")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience (default: 50)")
    
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────── #
#  Post-training evaluation                                                    #
# ──────────────────────────────────────────────────────────────────────────── #

def evaluate_and_report(model: YOLO, args: argparse.Namespace) -> dict:
    """Run ``model.val()`` and return a structured results dictionary.

    Also pretty-prints aggregate and per-class metrics to stdout and saves
    the report as JSON.
    """
    print("\n" + "=" * 66)
    print("  Running post-training evaluation …")
    print("=" * 66 + "\n")

    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        project=args.project,
        name="eval",
        exist_ok=True,
        plots=True,
    )

    # ---- build results dict ---------------------------------------------- #
    results: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "data": args.data,
        "aggregate": {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
        "per_class": [],
    }

    per_p = metrics.box.p
    per_r = metrics.box.r
    per_map50 = metrics.box.ap50

    for idx, name in enumerate(CLASS_NAMES):
        entry: dict = {
            "class_id": idx,
            "class_name": name,
            "precision": float(per_p[idx]) if idx < len(per_p) else None,
            "recall":    float(per_r[idx]) if idx < len(per_r) else None,
            "mAP50":     float(per_map50[idx]) if idx < len(per_map50) else None,
        }
        results["per_class"].append(entry)

    # ---- pretty-print ---------------------------------------------------- #
    agg = results["aggregate"]
    print()
    print("=" * 66)
    print("  Sanity Baseline — Evaluation Results")
    print("=" * 66)
    print(f"  mAP@0.5       : {agg['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95  : {agg['mAP50_95']:.4f}")
    print(f"  Precision      : {agg['precision']:.4f}")
    print(f"  Recall         : {agg['recall']:.4f}")
    print("-" * 66)
    print(f"  {'Class':<28s} {'P':>8s} {'R':>8s} {'mAP50':>8s}")
    print("-" * 66)
    for c in results["per_class"]:
        p = f"{c['precision']:.4f}" if c["precision"] is not None else "   n/a"
        r = f"{c['recall']:.4f}"    if c["recall"]    is not None else "   n/a"
        m = f"{c['mAP50']:.4f}"     if c["mAP50"]     is not None else "   n/a"
        print(f"  {c['class_name']:<28s} {p:>8s} {r:>8s} {m:>8s}")
    print("=" * 66)

    # ---- save JSON report ------------------------------------------------ #
    json_path = Path(args.eval_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  JSON report → {json_path}")

    return results


# ──────────────────────────────────────────────────────────────────────────── #
#  Main                                                                        #
# ──────────────────────────────────────────────────────────────────────────── #

def main() -> None:
    args = parse_args()

    if args.full:
        args.epochs = 100

    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    original_cwd = Path.cwd()
    os.chdir(data_path.parent)

    model = YOLO(args.model)

    try:
        args.data = str(data_path)

        print(f"Starting training for {args.epochs} epochs")

        # ---- train ------------------------------------------------------- #
        model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name,
            exist_ok=True,
            resume=args.resume,
            
            # --- Imbalance Mitigation ---
            mosaic=args.mosaic,
            mixup=args.mixup,
            copy_paste=args.copy_paste,
            label_smoothing=args.label_smoothing,
            
            # --- Loss & Tuning Adjustments ---
            cls=args.cls_gain,
            box=args.box_gain,
            close_mosaic=args.close_mosaic,
            patience=args.patience,
            
            # ---- validation / metrics ------------------------------------
            val=True,
            plots=True,
            save=True,
            save_period=10,
        )

        print(f"\n✓  Training complete.  Results saved to {args.project}/{args.name}")

        # ---- automatic post-training evaluation -------------------------- #
        evaluate_and_report(model, args)
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()