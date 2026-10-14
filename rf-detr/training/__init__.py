"""
================================================================================
RF-DETR TRAINING MODULE
================================================================================

This module provides training utilities for RF-DETR with COCO format datasets.
Designed for maritime object detection fine-tuning.

COCO FORMAT OVERVIEW:
--------------------
COCO (Common Objects in Context) format uses JSON annotations with:

{
    "images": [
        {"id": 1, "file_name": "image.jpg", "width": 1920, "height": 1080}
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [x, y, width, height],  # Top-left corner format!
            "area": 1234,
            "iscrowd": 0
        }
    ],
    "categories": [
        {"id": 1, "name": "vessel_motor", "supercategory": "vessel"}
    ]
}

WHY COCO OVER YOLO?
-------------------
COCO format offers richer annotation capabilities:
1. Segmentation masks for water/horizon detection
2. Keypoints for vessel orientation
3. Caption fields for COLREGS rule annotations  
4. Supercategories for hierarchical vessel types
5. iscrowd for dense vessel scenes

================================================================================
"""

from .train import (
    RFDETRTrainer,
    TrainingConfig,
    create_coco_dataset,
)

from .coco_utils import (
    COCODataset,
    yolo_to_coco,
    validate_coco_dataset,
    split_coco_dataset,
)

__all__ = [
    'RFDETRTrainer',
    'TrainingConfig',
    'create_coco_dataset',
    'COCODataset',
    'yolo_to_coco',
    'validate_coco_dataset',
    'split_coco_dataset',
]
