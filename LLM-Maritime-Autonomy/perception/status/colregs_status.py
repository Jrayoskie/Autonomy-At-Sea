"""COLREG vessel status definitions and priority order."""

from __future__ import annotations

from enum import Enum


# only statuses a vessel can have
class ColregsStatus(str, Enum):
    NUC = "NUC" #not under command
    RAM = "RAM" #restricted in ability to maneuver
    CBD = "CBD" #constrained by draft
    FISHING = "Fishing"
    SAILING = "Sailing"
    POWER_DRIVEN = "Power-driven"
    UNKNOWN = "Unknown"

#sets the picking order of who keeps out of whose way. vessels at the top have the most right of way
RULE_18_PRIORITY = (
    ColregsStatus.NUC,
    ColregsStatus.RAM,
    ColregsStatus.CBD,
    ColregsStatus.FISHING,
    ColregsStatus.SAILING,
    ColregsStatus.POWER_DRIVEN, #least right of way, has to stay clear of everything above
)

#priority lookup, imported by predict.py:25
status_priority = {
    status.value: index for index, status in enumerate(RULE_18_PRIORITY, start=1)
}

#YOLO's class numbers from data.yaml
DETECTOR_CLASS_TO_DEFAULT_STATUS = {
    0: ColregsStatus.SAILING.value, #sailboat
    1: ColregsStatus.POWER_DRIVEN.value, #power boat
    2: ColregsStatus.POWER_DRIVEN.value, #large commercial vessel
    3: ColregsStatus.POWER_DRIVEN.value, #small craft
    4: None, #non-vessel obstacle
}