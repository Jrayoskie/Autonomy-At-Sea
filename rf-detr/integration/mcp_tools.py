#!/usr/bin/env python3
"""
================================================================================
RF-DETR MCP TOOLS
================================================================================

MCP tool functions for RF-DETR vessel detection. These functions can be
registered with FastMCP to expose RF-DETR capabilities to an LLM.

TOOL DESIGN PHILOSOPHY:
----------------------
Each tool is designed to:
1. Be self-descriptive (LLM can understand from docstring)
2. Return structured data with clear field names
3. Include COLREGS-relevant information for maritime decisions
4. Handle errors gracefully with informative messages

AVAILABLE TOOLS:
----------------
| Tool | Purpose |
|------|---------|
| detect_with_rfdetr | Basic detection on image path |
| detect_vessels_rfdetr | Maritime-specific detection with COLREGS |
| get_rfdetr_status | Check model status and performance |
| compare_yolo_rfdetr | Run both models and compare results |
| preload_rfdetr_model | Pre-load model at startup |

EXAMPLE LLM INTERACTION:
-----------------------
User: "What vessels are in the current camera view?"

LLM calls: detect_vessels_rfdetr(image_path="/path/to/capture.jpg")

LLM receives:
{
    "status": "success",
    "detection_count": 2,
    "detections": [
        {
            "vessel_type": "vessel_motor",
            "colregs_priority": 3,
            "bearing_deg": -12.5,
            ...
        }
    ],
    "colregs_summary": {
        "action_required": true,
        "give_way_to": ["Sailing vessel at bearing -12.5°"]
    }
}

LLM responds: "I detect a sailing vessel at bearing -12.5°. Under COLREGS 
Rule 18, as a power-driven vessel we should give way."

================================================================================
"""

from __future__ import annotations
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
import logging

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from detection.detector import MaritimeRFDETR, DetectedVessel, COLREGS_CLASSES

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Default model configuration
RFDETR_MODEL_PATH = Path("/home/jetson/projects/rf-detr/models/best.pt")
RFDETR_MODEL_SIZE = "nano"  # Best for Jetson Orin Nano
RFDETR_CONFIDENCE = 0.5

# Force CPU if CUDA architecture mismatch (common on Jetson without JetPack PyTorch)
# Set to "cuda" if using proper JetPack builds
DEVICE = os.environ.get("RFDETR_DEVICE", "cpu")

# Camera field of view for bearing calculations
CAMERA_FOV_DEGREES = 84.0

# Output directory for annotated images
OUTPUT_DIR = Path("/home/jetson/projects/rf-detr/output")

# ============================================================================
# GLOBAL MODEL INSTANCE
# ============================================================================

_rfdetr_model: Optional[MaritimeRFDETR] = None


def _get_model() -> MaritimeRFDETR:
    """
    Lazy-load the RF-DETR model.
    
    Uses global instance to avoid reloading on each tool call.
    """
    global _rfdetr_model
    
    if _rfdetr_model is None:
        logger.info(f"[RF-DETR] Loading model on {DEVICE}...")
        
        # Check for custom checkpoint
        checkpoint = str(RFDETR_MODEL_PATH) if RFDETR_MODEL_PATH.exists() else None
        
        _rfdetr_model = MaritimeRFDETR(
            model_size=RFDETR_MODEL_SIZE,
            checkpoint_path=checkpoint,
            confidence=RFDETR_CONFIDENCE,
            device=DEVICE,
        )
        
        logger.info("[RF-DETR] Model loaded successfully")
    
    return _rfdetr_model


# ============================================================================
# MCP TOOLS
# ============================================================================

def preload_rfdetr_model() -> Dict[str, Any]:
    """
    Pre-load the RF-DETR model at startup.
    
    Call this during server initialization to avoid cold start latency
    on the first detection request.
    
    Returns:
        Status dict with:
        - status: "loaded" or "error"
        - device: Computation device (cuda/cpu)
        - load_time_sec: Time to load model
        - model_size: Model variant (nano/small/medium/large)
        - classes: List of detectable classes
    """
    import time
    start = time.time()
    
    try:
        model = _get_model()
        load_time = time.time() - start
        
        return {
            "status": "loaded",
            "device": DEVICE,
            "model_size": RFDETR_MODEL_SIZE,
            "load_time_sec": round(load_time, 2),
            "classes": list(COLREGS_CLASSES.keys()),
            "message": f"RF-DETR {RFDETR_MODEL_SIZE} loaded on {DEVICE} in {load_time:.1f}s"
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "message": "Failed to load RF-DETR model"
        }


def detect_with_rfdetr(
    image_path: str,
    confidence_threshold: float = 0.5,
    save_annotated: bool = False,
) -> Dict[str, Any]:
    """
    Detect objects in an image using RF-DETR.
    
    This is the basic detection tool. For maritime-specific output with
    COLREGS information, use detect_vessels_rfdetr instead.
    
    Args:
        image_path: Path to the image file to analyze
        confidence_threshold: Minimum detection confidence (0-1, default 0.5)
        save_annotated: Whether to save an annotated copy of the image
    
    Returns:
        Detection results with:
        - status: "success" or "error"
        - detection_count: Number of objects detected
        - detections: List of detected objects with class, confidence, bbox
        - processing_time_sec: Inference time
        - annotated_image: Path to saved image (if save_annotated=True)
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        return {
            "status": "error",
            "error": f"Image not found: {image_path}"
        }
    
    try:
        model = _get_model()
        
        start_time = datetime.now()
        detections = model.detect(str(image_path), confidence=confidence_threshold)
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Convert to serializable format
        detection_dicts = [det.to_dict() for det in detections]
        
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "source_image": str(image_path),
            "processing_time_sec": round(processing_time, 3),
            "device": DEVICE,
            "detection_count": len(detections),
            "detections": detection_dicts,
        }
        
        # Save annotated image if requested
        if save_annotated and detections:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = OUTPUT_DIR / f"{image_path.stem}_{timestamp}_rfdetr.jpg"
            model.save_annotated(str(image_path), output_path, detections)
            result["annotated_image"] = str(output_path)
        
        return result
        
    except Exception as e:
        import traceback
        return {
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "source_image": str(image_path)
        }


def detect_vessels_rfdetr(
    image_path: str,
    confidence_threshold: float = 0.5,
    save_annotated: bool = True,
) -> Dict[str, Any]:
    """
    Detect and classify vessels for COLREGS compliance using RF-DETR.
    
    This is the primary tool for maritime navigation decisions. Returns
    detailed vessel information including COLREGS priority and bearing
    estimates for collision avoidance.
    
    COLREGS PRIORITY LEVELS:
    Priority determines who has right-of-way (Rule 18):
    - 1: Restricted/aground (we must give way)
    - 2: Sailing/fishing (we must give way)
    - 3: Power-driven (equal, apply other rules)
    - 4: Small craft (they should give way)
    - 5: Navigational aids (avoid)
    - 6: Other objects (avoid)
    
    Args:
        image_path: Path to the image file to analyze
        confidence_threshold: Minimum detection confidence (0-1)
        save_annotated: Save annotated image with COLREGS color coding
    
    Returns:
        Maritime detection results with:
        - status: "success" or "error"
        - detection_count: Number of vessels detected
        - detections: List with vessel_type, colregs_priority, bearing
        - colregs_summary: Action recommendations based on detected vessels
        - annotated_image: Path to saved image with color-coded boxes
    """
    # First run basic detection
    result = detect_with_rfdetr(image_path, confidence_threshold, save_annotated)
    
    if result["status"] != "success":
        return result
    
    # Enhance with maritime-specific information
    enhanced_detections = []
    
    for det in result["detections"]:
        # Calculate bearing from center position
        bbox = det["bbox"]
        # Assume standard HD image if not specified
        img_width = 1920  # Would be better to get from image
        
        center_x = (bbox[0] + bbox[2]) / 2
        bearing = (center_x / img_width - 0.5) * CAMERA_FOV_DEGREES
        
        enhanced_det = {
            **det,
            "vessel_type": det["class_name"],
            "estimated_bearing_deg": round(bearing, 1),
        }
        enhanced_detections.append(enhanced_det)
    
    # Sort by COLREGS priority
    enhanced_detections.sort(key=lambda d: (d["colregs_priority"], -d["confidence"]))
    
    # Generate COLREGS action summary
    colregs_summary = _generate_colregs_summary(enhanced_detections)
    
    result["detections"] = enhanced_detections
    result["colregs_summary"] = colregs_summary
    
    return result


def _generate_colregs_summary(detections: List[Dict]) -> Dict[str, Any]:
    """
    Generate COLREGS action summary based on detections.
    
    Assumes we are a Power Driven Vessel (priority 3).
    """
    if not detections:
        return {
            "action_required": False,
            "message": "No vessels detected. Maintain course and speed.",
            "give_way_to": [],
            "stand_on_for": [],
            "avoid": []
        }
    
    # Our vessel's COLREGS priority (Power Driven Vessel)
    our_priority = 3
    
    give_way_to = []
    stand_on_for = []
    avoid = []
    
    for det in detections:
        vessel_info = f"{det['vessel_type']} at bearing {det['estimated_bearing_deg']:.1f}°"
        priority = det["colregs_priority"]
        
        if priority < our_priority:
            # Higher priority vessel - we must give way
            give_way_to.append({
                "vessel": vessel_info,
                "priority": priority,
                "reason": "COLREGS Rule 18 - Give way to restricted/sailing vessel"
            })
        elif priority == our_priority:
            # Equal priority - apply crossing/overtaking rules
            bearing = det["estimated_bearing_deg"]
            if -112.5 < bearing < 0:
                # On our port bow - we may be give-way vessel
                give_way_to.append({
                    "vessel": vessel_info,
                    "priority": priority,
                    "reason": "COLREGS Rule 15 - Crossing from port, assess situation"
                })
            else:
                # On starboard - we may be stand-on
                stand_on_for.append({
                    "vessel": vessel_info,
                    "reason": "May be stand-on vessel - maintain course"
                })
        elif priority == 5:
            # Navigational aid
            avoid.append({
                "object": vessel_info,
                "reason": "Navigational aid - maintain safe distance"
            })
        elif priority == 6:
            # Unknown/debris
            avoid.append({
                "object": vessel_info,
                "reason": "Unknown object - avoid collision"
            })
        else:
            # Lower priority vessel - they should give way
            stand_on_for.append({
                "vessel": vessel_info,
                "reason": "Lower priority vessel should give way"
            })
    
    action_required = len(give_way_to) > 0 or len(avoid) > 0
    
    if action_required:
        if give_way_to:
            message = f"Action required: Give way to {len(give_way_to)} vessel(s). "
            # Most important action first
            primary = give_way_to[0]
            message += f"Primary: {primary['reason']}"
        else:
            message = f"Avoid {len(avoid)} object(s) in path."
    else:
        message = "Maintain course and speed."
    
    return {
        "action_required": action_required,
        "message": message,
        "give_way_to": give_way_to,
        "stand_on_for": stand_on_for,
        "avoid": avoid
    }


def get_rfdetr_status() -> Dict[str, Any]:
    """
    Get RF-DETR model status and performance information.
    
    Use this to check if the model is loaded and get configuration details.
    
    Returns:
        Status information:
        - loaded: Whether model is loaded
        - model_size: Model variant (nano/small/medium/large)
        - device: Computation device
        - confidence_threshold: Current detection threshold
        - classes: Available detection classes
    """
    global _rfdetr_model
    
    return {
        "loaded": _rfdetr_model is not None,
        "model_size": RFDETR_MODEL_SIZE,
        "device": DEVICE,
        "confidence_threshold": RFDETR_CONFIDENCE,
        "checkpoint_path": str(RFDETR_MODEL_PATH) if RFDETR_MODEL_PATH.exists() else None,
        "output_dir": str(OUTPUT_DIR),
        "classes": list(COLREGS_CLASSES.keys()),
        "camera_fov_deg": CAMERA_FOV_DEGREES,
    }


def compare_yolo_rfdetr(
    image_path: str,
    confidence_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Run both YOLO and RF-DETR on an image and compare results.
    
    Useful for evaluating which model performs better for a given scenario.
    Both models are run on the same image and results are compared.
    
    Args:
        image_path: Path to the image file
        confidence_threshold: Confidence threshold for both models
    
    Returns:
        Comparison results with:
        - rfdetr: RF-DETR detection results
        - yolo: YOLO detection results (if available)
        - comparison: Summary comparison
        - processing_times: Inference time for each model
    """
    result = {
        "image_path": image_path,
        "timestamp": datetime.now().isoformat(),
        "rfdetr": None,
        "yolo": None,
        "comparison": {}
    }
    
    # Run RF-DETR
    rfdetr_result = detect_with_rfdetr(image_path, confidence_threshold, save_annotated=False)
    result["rfdetr"] = {
        "detection_count": rfdetr_result.get("detection_count", 0),
        "processing_time_sec": rfdetr_result.get("processing_time_sec", 0),
        "status": rfdetr_result.get("status")
    }
    
    # Try to run YOLO if available
    try:
        # Import from existing maritime MCP server
        sys.path.insert(0, "/home/jetson/projects/jetson-mcp-maritime/src")
        from yolo_detection import detect_vessels
        
        yolo_result = detect_vessels(image_path, confidence_threshold, save_annotated=False)
        result["yolo"] = {
            "detection_count": yolo_result.get("detection_count", 0),
            "processing_time_sec": yolo_result.get("processing_time_sec", 0),
            "status": yolo_result.get("status")
        }
    except ImportError:
        result["yolo"] = {
            "status": "not_available",
            "message": "YOLO module not found"
        }
    
    # Generate comparison summary
    if result["rfdetr"]["status"] == "success" and result["yolo"] and result["yolo"].get("status") == "success":
        rfdetr_count = result["rfdetr"]["detection_count"]
        yolo_count = result["yolo"]["detection_count"]
        rfdetr_time = result["rfdetr"]["processing_time_sec"]
        yolo_time = result["yolo"]["processing_time_sec"]
        
        result["comparison"] = {
            "detection_difference": rfdetr_count - yolo_count,
            "faster_model": "rfdetr" if rfdetr_time < yolo_time else "yolo",
            "speed_difference_sec": abs(rfdetr_time - yolo_time),
            "rfdetr_faster_by_percent": round(((yolo_time - rfdetr_time) / yolo_time) * 100, 1) if yolo_time > 0 else 0
        }
    
    return result


# ============================================================================
# MCP SERVER (STANDALONE MODE)
# ============================================================================

class RFDETRMCPServer:
    """
    Standalone MCP server for RF-DETR.
    
    Use this class to run RF-DETR as its own MCP server, separate from
    the main Maritime MCP Server.
    
    Usage:
        server = RFDETRMCPServer()
        server.run(port=8001)
    """
    
    def __init__(self, preload_model: bool = True):
        """
        Initialize the RF-DETR MCP server.
        
        Args:
            preload_model: Pre-load the model on initialization
        """
        from fastmcp import FastMCP
        
        self.mcp = FastMCP("RF-DETR Maritime Detection Server")
        
        # Register tools
        self.mcp.tool()(detect_with_rfdetr)
        self.mcp.tool()(detect_vessels_rfdetr)
        self.mcp.tool()(get_rfdetr_status)
        self.mcp.tool()(compare_yolo_rfdetr)
        self.mcp.tool()(preload_rfdetr_model)
        
        # Pre-load model if requested
        if preload_model:
            preload_rfdetr_model()
    
    def run(self, host: str = "0.0.0.0", port: int = 8001):
        """
        Start the MCP server.
        
        Args:
            host: Host address to bind to
            port: Port number
        """
        logger.info(f"Starting RF-DETR MCP Server on {host}:{port}")
        self.mcp.run()


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    """
    Run RF-DETR as a standalone MCP server.
    
    Usage:
        python mcp_tools.py
        python mcp_tools.py --port 8001
        python mcp_tools.py --no-preload
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="RF-DETR MCP Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host address")
    parser.add_argument("--port", type=int, default=8001, help="Port number")
    parser.add_argument("--no-preload", action="store_true", help="Don't pre-load model")
    parser.add_argument("--test", help="Test detection on an image and exit")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    if args.test:
        # Test mode - run detection and print results
        print(f"\nTesting RF-DETR on: {args.test}")
        result = detect_vessels_rfdetr(args.test, save_annotated=True)
        
        import json
        print(json.dumps(result, indent=2))
    else:
        # Server mode
        server = RFDETRMCPServer(preload_model=not args.no_preload)
        server.run(host=args.host, port=args.port)
