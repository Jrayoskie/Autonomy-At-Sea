"""COLREG operational status classification hooks."""

from __future__ import annotations

from .colregs_status import ColregsStatus


def classify_colregs_status(detection: dict, image_crop=None):
    """
    Input:
        detection: dict with keys {class_id, confidence, bbox}
        image_crop: optional image region for second-stage classifier

    Output:
        status: one of:
            "NUC"
            "RAM"
            "CBD"
            "Fishing"
            "Sailing"
            "Power-driven"
            "Unknown"
    """
    class_id = detection.get("class_id")

    if class_id == 0:
        return ColregsStatus.SAILING.value

    if class_id in (1, 2, 3):
        # TODO: MobileNet fishing classifier hook
        # - Run binary fishing-vs-not classifier on image_crop
        # - If P(fishing) >= threshold, return "Fishing"
        # - Else return "Power-driven"
        return ColregsStatus.POWER_DRIVEN.value

    if class_id == 4:
        return None

    return ColregsStatus.UNKNOWN.value