#!/usr/bin/env python3
"""Evaluate a trained YOLOv8 marine vessel detector.

Usage (from repository root):
    python -m perception.evaluation.evaluate
    python -m perception.evaluation.evaluate --weights runs/perception_baseline/train/weights/best.pt

Outputs:
    * Per-class precision, recall, mAP@0.5, mAP@0.5:0.95 printed to stdout
    * JSON report saved to  runs/perception_baseline/eval_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

# --------------- defaults ------------------------------------------------- #
_ROOT = Path(__file__).resolve().parents[2]
_DATA_YAML = _ROOT / "perception" / "dataset" / "data.yaml"
_WEIGHTS = _ROOT / "runs" / "perception_baseline" / "train" / "weights" / "best.pt"
_PROJECT = str(_ROOT / "runs" / "perception_baseline")
_IMGSZ = 640

CLASS_NAMES: list[str] = [
    "Sailboat",
    "Powerboat",
    "Large Commercial Vessel",
    "Small Craft",
    "Non-Vessel Obstacle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate marine vessel detector")
    parser.add_argument("--weights", type=str, default=str(_WEIGHTS),
                        help="Path to trained .pt weights")
    parser.add_argument("--data", type=str, default=str(_DATA_YAML),
                        help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=_IMGSZ)
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold for detections")
    parser.add_argument("--iou", type=float, default=0.6,
                        help="NMS IoU threshold")
    parser.add_argument("--output", type=str,
                        default=str(Path(_PROJECT) / "eval_results.json"),
                        help="Path for JSON results file")
    return parser.parse_args()


def run_evaluation(args: argparse.Namespace) -> dict:
    """Run model.val() and return structured results dict."""
    weights_path = Path(args.weights)
    if not weights_path.exists():
        sys.exit(f"[ERROR] Weights not found: {weights_path}")

    model = YOLO(str(weights_path))

    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=False,
        project=_PROJECT,
        name="eval",
        exist_ok=True,
    )

    # ---- aggregate metrics ------------------------------------------------ #
    results: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "weights": str(weights_path),
        "imgsz": args.imgsz,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "aggregate": {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
        "per_class": [],
    }

    # ---- per-class metrics ------------------------------------------------ #
    per_class_p = metrics.box.p          # precision array
    per_class_r = metrics.box.r          # recall array
    per_class_map50 = metrics.box.all_ap[:, 0] if metrics.box.all_ap is not None else per_class_p * 0
    per_class_map = metrics.box.ap50     # mAP@0.5 per class

    for idx, name in enumerate(CLASS_NAMES):
        entry = {
            "class_id": idx,
            "class_name": name,
            "precision": float(per_class_p[idx]) if idx < len(per_class_p) else None,
            "recall": float(per_class_r[idx]) if idx < len(per_class_r) else None,
            "mAP50": float(per_class_map[idx]) if idx < len(per_class_map) else None,
        }
        results["per_class"].append(entry)

    return results


def main() -> None:
    args = parse_args()
    results = run_evaluation(args)

    # ---- pretty-print ----------------------------------------------------- #
    print("\n" + "=" * 62)
    print("  Marine Vessel Detection — Evaluation Results")
    print("=" * 62)
    agg = results["aggregate"]
    print(f"  mAP@0.5       : {agg['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95  : {agg['mAP50_95']:.4f}")
    print(f"  Precision      : {agg['precision']:.4f}")
    print(f"  Recall         : {agg['recall']:.4f}")
    print("-" * 62)
    print(f"  {'Class':<28s} {'P':>7s} {'R':>7s} {'mAP50':>7s}")
    print("-" * 62)
    for c in results["per_class"]:
        p = f"{c['precision']:.4f}" if c["precision"] is not None else "  n/a"
        r = f"{c['recall']:.4f}" if c["recall"] is not None else "  n/a"
        m = f"{c['mAP50']:.4f}" if c["mAP50"] is not None else "  n/a"
        print(f"  {c['class_name']:<28s} {p:>7s} {r:>7s} {m:>7s}")
    print("=" * 62)

    # ---- write JSON ------------------------------------------------------- #
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\n✓  Results saved to {output_path}\n")


if __name__ == "__main__":
    main()
