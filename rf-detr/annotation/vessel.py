"""
Vessel Model for VLM-based Maritime Object Detection

This module defines the Pydantic model used for structured output from
Vision-Language Models (Gemini) when annotating maritime images.

The vessel types are aligned with COLREGS definitions and the RF-DETR
class configuration in config/colregs_classes.yaml.

Usage:
    from annotation.vessel import Vessel, VesselType
    
    # Gemini returns structured output matching this schema
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=[image, prompt],
        config={"response_schema": list[Vessel]}
    )
"""

import enum
from typing import Annotated
from pydantic import BaseModel, Field


class VesselType(enum.Enum):
    """
    COLREGS-aligned vessel classification.
    
    These categories match the RF-DETR training classes and are ordered
    by COLREGS Rule 18 priority (vessels that must be given way to first).
    
    See config/colregs_classes.yaml for full descriptions.
    """
    # Priority 1: Restricted/Cannot maneuver
    VESSEL_RESTRICTED = "Vessel Restricted in Ability to Maneuver"
    VESSEL_AGROUND = "Vessel Aground"
    VESSEL_NOT_UNDER_COMMAND = "Vessel Not Under Command"
    
    # Priority 2: Limited maneuverability
    VESSEL_CONSTRAINED_BY_DRAUGHT = "Vessel Constrained by Draught"
    VESSEL_FISHING = "Vessel Engaged in Fishing"
    VESSEL_TRAWLING = "Vessel Engaged in Trawling"
    VESSEL_SAILING = "Sailing Vessel"
    
    # Priority 3: Power-driven
    VESSEL_POWER_DRIVEN = "Power-Driven Vessel"
    VESSEL_TOWING = "Vessel Engaged in Towing"
    VESSEL_PUSHING = "Vessel Engaged in Pushing"
    
    # Special vessels
    PILOT_VESSEL = "Pilot Vessel"
    SEAPLANE = "Seaplane or WIG Craft"
    
    # Small craft / recreational
    KAYAK_CANOE = "Kayak, Canoe, or Paddleboard"
    PERSONAL_WATERCRAFT = "Personal Watercraft (Jet Ski)"
    
    # Navigation aids (not vessels but must be detected)
    BUOY = "Navigation Buoy or Marker"
    
    # Obstacles
    FLOATING_OBJECT = "Floating Object or Debris"
    
    # Unknown
    VESSEL_UNKNOWN = "Unknown Vessel Type"
    NON_VESSEL_OBJECT = "Non-Vessel Object"


class RelativeMotion(enum.Enum):
    """Observed motion of target relative to own vessel (ego)."""
    APPROACHING = "Approaching"
    RECEDING = "Receding"
    CROSSING_LEFT_TO_RIGHT = "Crossing Left to Right"
    CROSSING_RIGHT_TO_LEFT = "Crossing Right to Left"
    STATIONARY_RELATIVE = "No Apparent Motion Relative to Ego"
    UNKNOWN = "Cannot Determine Motion"


class Vessel(BaseModel):
    """
    Pydantic model for VLM-detected maritime objects.
    
    This model is used as the response_schema for Gemini's structured output,
    ensuring consistent annotation format across all images.
    
    Attributes:
        vessel_type: COLREGS-aligned classification
        bounding_box: [ymin, xmin, ymax, xmax] normalized to 0-1000
        description: Free-text description of the vessel/object
        underway: Whether the vessel is underway (not anchored/moored/aground)
        relative_bearing_degrees: Angle from bow (0=ahead, 90=starboard, 180=astern, 270=port)
        relative_motion: Observed motion relative to ego vessel
        confidence: VLM's confidence in this detection (0.0-1.0)
    """
    
    vessel_type: VesselType = Field(
        description="""Classify the vessel according to COLREGS definitions:
        
- "Vessel Restricted in Ability to Maneuver": Dredgers, cable layers, minesweepers. Shows ball-diamond-ball.
- "Vessel Aground": Grounded vessel. Shows three balls vertically.
- "Vessel Not Under Command": Cannot maneuver due to exceptional circumstances. Shows two balls vertically.
- "Vessel Constrained by Draught": Large vessel limited by water depth. Shows cylinder day shape.
- "Vessel Engaged in Fishing": Using nets/trawls that restrict movement. Shows basket shapes.
- "Vessel Engaged in Trawling": Specifically dragging nets through water.
- "Sailing Vessel": Under sail only, no engine in use.
- "Power-Driven Vessel": Any vessel using engine/motor for propulsion.
- "Vessel Engaged in Towing": Pulling another vessel with towline.
- "Vessel Engaged in Pushing": Pushing ahead or alongside.
- "Pilot Vessel": Vessel engaged in pilot duties. Shows H flag or white-over-red lights.
- "Seaplane or WIG Craft": Aircraft operating on water.
- "Kayak, Canoe, or Paddleboard": Small human-powered watercraft.
- "Personal Watercraft (Jet Ski)": Jet-propelled personal craft.
- "Navigation Buoy or Marker": Fixed or floating navigation aid.
- "Floating Object or Debris": Non-vessel obstacle in water.
- "Unknown Vessel Type": Vessel type cannot be determined.
- "Non-Vessel Object": Land, dock, or other non-maritime object."""
    )
    
    bounding_box: Annotated[list[float], Field(min_length=4, max_length=4)] = Field(
        description="Bounding box as [ymin, xmin, ymax, xmax]. All values normalized to 0-1000 range."
    )
    
    description: str = Field(
        description="Brief description of the vessel including visible features, colors, size estimate."
    )
    
    underway: bool = Field(
        description='Whether the vessel is "underway" (not at anchor, not moored, not aground).'
    )
    
    relative_bearing_degrees: float = Field(
        ge=0.0,
        le=360.0,
        description="Bearing from own vessel's bow to target (0=ahead, 90=starboard, 180=astern, 270=port)."
    )
    
    relative_motion: RelativeMotion = Field(
        description="Observed motion of target vessel relative to own vessel, inferred visually."
    )
    
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="VLM confidence in this detection (0.0-1.0). Filter detections below 0.8."
    )


# Mapping from VesselType to COCO category IDs (matching colregs_classes.yaml)
VESSEL_TYPE_TO_CATEGORY_ID: dict[VesselType, int] = {
    VesselType.VESSEL_RESTRICTED: 1,
    VesselType.VESSEL_AGROUND: 2,
    VesselType.VESSEL_NOT_UNDER_COMMAND: 3,
    VesselType.VESSEL_CONSTRAINED_BY_DRAUGHT: 4,
    VesselType.VESSEL_FISHING: 5,
    VesselType.VESSEL_TRAWLING: 6,
    VesselType.VESSEL_SAILING: 7,
    VesselType.VESSEL_POWER_DRIVEN: 8,
    VesselType.VESSEL_TOWING: 9,
    VesselType.VESSEL_PUSHING: 10,
    VesselType.PILOT_VESSEL: 11,
    VesselType.SEAPLANE: 12,
    VesselType.KAYAK_CANOE: 13,
    VesselType.PERSONAL_WATERCRAFT: 14,
    VesselType.BUOY: 15,
    VesselType.FLOATING_OBJECT: 16,
    VesselType.VESSEL_UNKNOWN: 17,
    VesselType.NON_VESSEL_OBJECT: 18,
}


def get_category_id(vessel_type: VesselType) -> int:
    """Get COCO category ID for a vessel type."""
    return VESSEL_TYPE_TO_CATEGORY_ID.get(vessel_type, 17)  # Default to unknown
