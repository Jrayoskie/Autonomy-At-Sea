#!/usr/bin/env python3
"""
YOLO Vessel Detection Module for Maritime MCP Server
=====================================================
Detects and classifies vessels for COLREGS compliance.
Trained classes match COLREGS vessel categories.
"""

import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
import torch

# Configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent
YOLO_MODEL_PATH = PROJECT_DIR / "models" / "best.pt"

# Force CPU due to CUDA architecture mismatch on Jetson with cu126 PyTorch
# The Jetson Orin needs JetPack PyTorch builds for GPU acceleration
DEVICE = "cpu"

# COLREGS vessel classes (from training)
VESSEL_CLASSES = {
    0: "Power Driven Vessel",
    1: "Sailing Vessel", 
    2: "Vessel Engaged In Fishing",
    3: "Seaplane",
    4: "Vessel Not Under Command",
    5: "Vessel Restricted In Her Ability To Manoeuvre",
    6: "Vessel Constrained By Her Draught",
    7: "Non Vessel Object"
}

# COLREGS priority (higher number = we should give way)
# Based on Rule 18 - Responsibilities Between Vessels
COLREGS_PRIORITY = {
    "Power Driven Vessel": 1,           # Lowest priority (must give way to all others)
    "Seaplane": 1,                       # Same as power driven
    "Sailing Vessel": 2,                 # Priority over power driven
    "Vessel Engaged In Fishing": 3,      # Priority over sailing and power
    "Vessel Restricted In Her Ability To Manoeuvre": 4,  # High priority
    "Vessel Constrained By Her Draught": 4,              # High priority
    "Vessel Not Under Command": 5,       # Highest priority (cannot maneuver)
    "Non Vessel Object": 0               # Just avoid it
}

# Global model instance
_yolo_model = None


def _get_yolo_model():
    """Lazy-load the YOLO model."""
    global _yolo_model
    if _yolo_model is None:
        print(f"[YOLO] Loading vessel detection model on {DEVICE}...")
        from ultralytics import YOLO
        _yolo_model = YOLO(str(YOLO_MODEL_PATH))
        print(f"[YOLO] Model loaded successfully. Classes: {list(VESSEL_CLASSES.values())}")
    return _yolo_model


def preload_yolo_model() -> Dict[str, Any]:
    """
    Pre-load the YOLO model at startup.
    
    Returns:
        Status dict with load time
    """
    import time
    start = time.time()
    try:
        _get_yolo_model()
        load_time = time.time() - start
        return {
            "status": "loaded",
            "device": DEVICE,
            "load_time_sec": round(load_time, 2),
            "classes": list(VESSEL_CLASSES.values()),
            "message": f"YOLO model loaded on {DEVICE} in {load_time:.1f}s"
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def detect_vessels(image_path: str, 
                   confidence_threshold: float = 0.5,
                   save_annotated: bool = False) -> Dict[str, Any]:
    """
    Detect and classify vessels in an image.
    
    Args:
        image_path: Path to the image file
        confidence_threshold: Minimum confidence for detections (0-1)
        save_annotated: Whether to save annotated image
    
    Returns:
        Detection results with vessel classifications
    """
    if not Path(image_path).exists():
        return {"status": "error", "error": f"Image not found: {image_path}"}
    
    try:
        model = _get_yolo_model()
        
        # Run inference
        print(f"[YOLO] Running detection on {Path(image_path).name}...")
        start_time = datetime.now()
        
        results = model(
            image_path, 
            conf=confidence_threshold,
            device=DEVICE,
            verbose=False
        )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Parse detections
        detections = []
        result = results[0]  # First (only) image
        
        if result.boxes is not None and len(result.boxes) > 0:
            for i, box in enumerate(result.boxes):
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                
                vessel_type = VESSEL_CLASSES.get(class_id, "Unknown")
                priority = COLREGS_PRIORITY.get(vessel_type, 0)
                
                # Calculate center and approximate bearing
                center_x = (bbox[0] + bbox[2]) / 2
                img_width = result.orig_shape[1]
                # Rough bearing estimate (assuming 84° FOV centered at 0°)
                CAMERA_FOV_DEGREES = 84.0
                bearing = (center_x / img_width - 0.5) * CAMERA_FOV_DEGREES
                
                detections.append({
                    "id": i,
                    "class_id": class_id,
                    "vessel_type": vessel_type,
                    "confidence": round(confidence, 3),
                    "colregs_priority": priority,
                    "bbox": [round(b, 1) for b in bbox],
                    "center_x": round(center_x, 1),
                    "estimated_bearing_deg": round(bearing, 1)
                })
        
        # Sort by priority (highest priority first = we should give way)
        detections.sort(key=lambda d: (-d["colregs_priority"], -d["confidence"]))
        
        # Determine base filename for outputs (use original image name)
        img_path = Path(image_path)
        original_filename = img_path.stem
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_name = f"{original_filename}_{timestamp}"
        
        # Save annotated image and label file if requested
        output_path = None
        label_path = None
        if save_annotated:
            output_dir = PROJECT_DIR / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save annotated image
            output_path = output_dir / f"{base_name}.jpg"
            result.save(str(output_path))
            
            # Save YOLO format label file (for edit_annotations.py compatibility)
            label_path = output_dir / f"{base_name}.txt"
            with open(label_path, 'w') as f:
                for det in detections:
                    # Convert bbox to YOLO format: class_id center_x center_y width height (normalized 0-1)
                    bbox = det["bbox"]
                    img_width = result.orig_shape[1]
                    img_height = result.orig_shape[0]
                    
                    x_center = ((bbox[0] + bbox[2]) / 2) / img_width
                    y_center = ((bbox[1] + bbox[3]) / 2) / img_height
                    width = (bbox[2] - bbox[0]) / img_width
                    height = (bbox[3] - bbox[1]) / img_height
                    
                    f.write(f"{det['class_id']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        return {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "source_image": str(image_path),
            "processing_time_sec": round(processing_time, 3),
            "device": DEVICE,
            "detection_count": len(detections),
            "detections": detections,
            "colregs_summary": _generate_colregs_summary(detections),
            "annotated_image": str(output_path) if output_path else None,
            "label_file": str(label_path) if label_path else None
        }
        
    except Exception as e:
        import traceback
        return {
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "source_image": str(image_path)
        }


def detect_vessels_from_capture() -> Dict[str, Any]:
    """
    Run YOLO detection on the most recently captured image (from vision module).
    
    Returns:
        Detection results
    """
    from vision import _current_capture
    
    if _current_capture is None:
        return {
            "status": "error",
            "error": "No image captured. Call capture_environment() first."
        }
    
    image_path = _current_capture.get("source_path")
    if not image_path:
        return {"status": "error", "error": "No source path in current capture"}
    
    
    #Reusing YOLO detections if this capture has already been analyzed
    cached_result = _current_capture.get("_yolo_result")
    if cached_result is not None:
        print("[YOLO] Reusing detections from current capture")
        return cached_result
    
    #Running YOLO if no cached result exists 
    result = detect_vessels(image_path, save_annotated=True)

    #Cached successful detections for this capture only
    if result.get("status") == "success":
        _current_capture["_yolo_result"] = result 
    
    return result 

    #return detect_vessels(image_path, save_annotated=True)


def _generate_colregs_summary(detections: List[Dict]) -> Dict[str, Any]:
    """Generate COLREGS action summary based on detections."""
    
    if not detections:
        return {
            "action_required": False,
            "message": "No vessels detected. Maintain course and speed.",
            "give_way_to": [],
            "stand_on_for": []
        }
    
    # Assuming we are a Power Driven Vessel (priority 1)
    our_priority = 1
    
    give_way_to = []
    stand_on_for = []
    
    for det in detections:
        vessel_info = {
            "vessel_type": det["vessel_type"],
            "bearing_deg": det["estimated_bearing_deg"],
            "confidence": det["confidence"]
        }
        
        if det["colregs_priority"] > our_priority:
            give_way_to.append(vessel_info)
        elif det["colregs_priority"] < our_priority and det["colregs_priority"] > 0:
            stand_on_for.append(vessel_info)
    
    action_required = len(give_way_to) > 0
    
    if give_way_to:
        highest_priority = max(give_way_to, key=lambda x: COLREGS_PRIORITY.get(x["vessel_type"], 0))
        message = f"GIVE WAY to {highest_priority['vessel_type']} at {highest_priority['bearing_deg']:+.1f}° (Rule 18)"
    else:
        message = "STAND ON - No higher priority vessels detected."
    
    return {
        "action_required": action_required,
        "message": message,
        "give_way_to": give_way_to,
        "stand_on_for": stand_on_for,
        "our_vessel_type": "Power Driven Vessel",
        "our_priority": our_priority
    }


def get_colregs_action(vessel_type: str, relative_bearing: float) -> Dict[str, Any]:
    """
    Determine COLREGS action for a specific vessel encounter.
    
    Args:
        vessel_type: Type of vessel detected
        relative_bearing: Bearing to vessel in degrees (-ve=port, +ve=starboard)
    
    Returns:
        Recommended action based on COLREGS
    """
    priority = COLREGS_PRIORITY.get(vessel_type, 0)
    our_priority = 1  # Assuming we're power driven
    
    # Determine crossing situation
    if -5 <= relative_bearing <= 5:
        situation = "HEAD_ON"
    elif -112.5 <= relative_bearing < -5:
        situation = "CROSSING_FROM_PORT"
    elif 5 < relative_bearing <= 112.5:
        situation = "CROSSING_FROM_STARBOARD"
    elif relative_bearing < -112.5:
        situation = "OVERTAKING_PORT"
    else:
        situation = "OVERTAKING_STARBOARD"
    
    # COLREGS Rules
    if priority > our_priority:
        # They have priority - always give way
        action = "GIVE_WAY"
        rule = f"Rule 18 - Give way to {vessel_type}"
    elif situation == "HEAD_ON":
        action = "ALTER_STARBOARD"
        rule = "Rule 14 - Head-on situation, both alter to starboard"
    elif situation == "CROSSING_FROM_STARBOARD":
        action = "GIVE_WAY"
        rule = "Rule 15 - Crossing, give way to vessel on starboard"
    elif situation == "CROSSING_FROM_PORT":
        action = "STAND_ON"
        rule = "Rule 15 - Crossing, stand on (they give way)"
    elif "OVERTAKING" in situation:
        action = "STAND_ON"
        rule = "Rule 13 - Being overtaken, maintain course and speed"
    else:
        action = "MONITOR"
        rule = "Continue monitoring"
    
    return {
        "vessel_type": vessel_type,
        "relative_bearing": relative_bearing,
        "situation": situation,
        "action": action,
        "rule": rule,
        "vessel_priority": priority,
        "our_priority": our_priority
    }


# Test function
if __name__ == "__main__":
    print("Testing YOLO Vessel Detection Module")
    print("=" * 50)
    
    # Pre-load model
    print("\n1. Pre-loading model...")
    result = preload_yolo_model()
    print(f"   {result}")
    
    # Test with a sample image
    test_images = list(Path("/home/jetson/Desktop/Pictures").glob("*.jpg"))[:1]
    if test_images:
        print(f"\n2. Testing detection on {test_images[0].name}...")
        result = detect_vessels(str(test_images[0]), confidence_threshold=0.25)
        print(f"   Status: {result.get('status')}")
        print(f"   Detections: {result.get('detection_count')}")
        print(f"   Processing time: {result.get('processing_time_sec')}s")
        if result.get('detections'):
            for det in result['detections']:
                print(f"     - {det['vessel_type']} @ {det['estimated_bearing_deg']:+.1f}° (conf: {det['confidence']:.2f})")
        print(f"   COLREGS: {result.get('colregs_summary', {}).get('message')}")
