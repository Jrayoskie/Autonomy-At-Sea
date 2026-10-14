"""
================================================================================
RF-DETR ANNOTATION MODULE
================================================================================

This module provides annotation utilities for COCO format datasets, including
VLM-assisted annotation using the Gemini API.

CAPABILITIES:
------------
1. VLM-powered auto-annotation (Gemini structured output)
2. Complete annotation pipeline with visualization
3. COCO format output for RF-DETR training
4. COLREGS-compliant vessel classification (18 classes)

VLM ANNOTATION PIPELINE:
------------------------
Uses Gemini Vision-Language Model for automatic vessel detection:

    from annotation import AnnotationPipeline, run_annotation
    
    # Quick usage
    stats = run_annotation("images/", "output/", api_key="...")
    
    # Full control
    pipeline = AnnotationPipeline(
        input_dir="images/",
        output_dir="output/",
        confidence_threshold=0.8,
        visualize=True,
    )
    stats = pipeline.run()

VESSEL MODEL:
-------------
The Vessel Pydantic model defines 18 COLREGS-aligned classes:
- Priority 1: vessel_restricted, vessel_aground, vessel_not_under_command
- Priority 2: vessel_constrained, vessel_fishing, vessel_trawling, vessel_sailing
- Priority 3: vessel_power_driven, vessel_towing, vessel_pushing
- Special: pilot_vessel, seaplane
- Small craft: kayak_canoe, personal_watercraft
- Navigation aids: buoy, floating_object
- Other: vessel_unknown, non_vessel_object

================================================================================
"""

# VLM-based annotation (ported from YOLO team's Gemini pipeline)
from .vessel import (
    Vessel,
    VesselType,
    RelativeMotion,
    VESSEL_TYPE_TO_CATEGORY_ID,
    get_category_id,
)

from .vlm_analysis import (
    analyze_image,
    analyze_batch,
    create_client,
    DEFAULT_MODEL,
)

from .pipeline import (
    AnnotationPipeline,
    AnnotationStats,
    run_annotation,
    get_coco_categories,
    convert_bbox_to_coco,
    vessel_to_coco_annotation,
)

# Legacy annotator (placeholder for future GUI/manual annotation)
from .annotator import (
    COCOAnnotator,
    auto_annotate_with_rfdetr,
    annotate_with_llm,
)

__all__ = [
    # Vessel model
    'Vessel',
    'VesselType', 
    'RelativeMotion',
    'VESSEL_TYPE_TO_CATEGORY_ID',
    'get_category_id',
    
    # VLM analysis
    'analyze_image',
    'analyze_batch',
    'create_client',
    'DEFAULT_MODEL',
    
    # Pipeline
    'AnnotationPipeline',
    'AnnotationStats',
    'run_annotation',
    'get_coco_categories',
    'convert_bbox_to_coco',
    'vessel_to_coco_annotation',
    
    # Legacy
    'COCOAnnotator',
    'auto_annotate_with_rfdetr',
    'annotate_with_llm',
]
