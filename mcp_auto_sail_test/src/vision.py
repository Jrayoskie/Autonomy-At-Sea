#!/usr/bin/env python3
"""
Vision Module for Maritime MCP Server
======================================
Integrates with the water segmentation model from water_segment project.
Provides capture and segmentation capabilities.
"""

import os
import sys
import io
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

# Repo root (mcp_auto_sail_test/), so paths work on both the Jetson and a laptop
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Add the water_segment project to path for importing Calc
WATER_SEGMENT_PATH = Path(
    os.environ.get(
        "WATER_SEGMENT_PATH", 
        str(PROJECT_DIR.parent / "spatialawareness4sailing")
    )
)
sys.path.insert(0, str(WATER_SEGMENT_PATH))
sys.path.insert(0, str(WATER_SEGMENT_PATH / "app"))

# Enable HEIC support
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_SUPPORTED = True
    print("[Vision] HEIC support enabled")
except ImportError:
    HEIC_SUPPORTED = False
    print("[Vision] Warning: pillow-heif not installed, HEIC files won't work")

# =============================================================================
# Camera/FOV Configuration
# =============================================================================
# iPhone 16 Pro Max main camera: 24mm equivalent = ~84° horizontal FOV
# iPhone 16 Pro Max ultra-wide: 13mm equivalent = ~120° horizontal FOV
CAMERA_FOV_DEGREES = 84.0  # Current camera FOV

# For 360° panoramic setup (commented out for reference):
# CAMERA_FOV_DEGREES = 360.0  # Full panoramic

# =============================================================================
# Image Source Configuration
# =============================================================================
IMAGE_SOURCES = [
    Path("/home/jetson/Desktop/Pictures"),   # Primary: Converted JPEGs
    WATER_SEGMENT_PATH / "input",            # Secondary: water_segment input (PNGs)
    Path("/home/jetson/Pictures"),           # Tertiary: Pictures folder
    PROJECT_DIR / "training_data" / "images",  # Fallback: sample images in this repo
]
# Include HEIC in supported extensions
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.heic', '.JPG', '.JPEG', '.PNG', '.HEIC']

# Output and logging
IMAGE_OUTPUT_DIR = PROJECT_DIR / "output"
CAPTURE_LOG_FILE = PROJECT_DIR / "capture_log.json"

# Global state for captured image
_current_capture: Optional[Dict[str, Any]] = None
_calc_instance = None


def _load_capture_log() -> Dict[str, Any]:
    """Load the capture log from disk."""
    default_log = {"processed_images": [], "capture_history": []}
    
    if CAPTURE_LOG_FILE.exists():
        try:
            with open(CAPTURE_LOG_FILE, 'r') as f:
                log = json.load(f)
                # Ensure both keys exist (backward compatibility)
                if "processed_images" not in log:
                    log["processed_images"] = []
                if "capture_history" not in log:
                    log["capture_history"] = []
                return log
        except (json.JSONDecodeError, IOError):
            pass
    return default_log


def _save_capture_log(log: Dict[str, Any]) -> None:
    """Save the capture log to disk."""
    CAPTURE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CAPTURE_LOG_FILE, 'w') as f:
        json.dump(log, f, indent=2)


def _get_calc():
    """Lazy-load the Calc instance (model takes time to load)."""
    global _calc_instance
    if _calc_instance is None:
        print("[Vision] Loading segmentation model (this may take 30-60 seconds)...")
        try:
            # Need to change to water_segment directory for model.pth to be found
            original_dir = os.getcwd()
            os.chdir(WATER_SEGMENT_PATH)
            
            from calc.calc import Calc
            _calc_instance = Calc()
            
            os.chdir(original_dir)
            print("[Vision] Model loaded successfully")
        except Exception as e:
            print(f"[Vision] ERROR loading model: {e}")
            import traceback
            traceback.print_exc()
            raise
    return _calc_instance


def preload_model() -> Dict[str, Any]:
    """
    Pre-load the segmentation model at startup to avoid delay on first query.
    Call this during system initialization.
    
    Returns:
        Status dict with load time
    """
    import time
    start = time.time()
    try:
        _get_calc()
        load_time = time.time() - start
        return {
            "status": "loaded",
            "load_time_sec": round(load_time, 2),
            "message": f"Model pre-loaded in {load_time:.1f}s"
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


def detect_edges(distances: Dict[float, float], threshold_ft: float = 20.0) -> List[Dict[str, Any]]:
    """
    Detect sharp contrasts between adjacent angle segments.
    
    A sharp contrast indicates a potential obstacle edge (e.g., boat hull,
    shoreline, dock). This can trigger YOLO detection for COLREGS compliance.
    
    Args:
        distances: Dict of {angle: distance_ft} from segmentation
        threshold_ft: Minimum distance difference to consider an "edge" (default 20ft)
    
    Returns:
        List of detected edges with angle, distance delta, and direction
    """
    if not distances or len(distances) < 2:
        return []
    
    edges = []
    sorted_angles = sorted(distances.keys())
    
    for i in range(len(sorted_angles) - 1):
        angle1 = sorted_angles[i]
        angle2 = sorted_angles[i + 1]
        
        dist1 = distances[angle1]
        dist2 = distances[angle2]
        
        delta = dist2 - dist1  # Positive = getting farther, Negative = getting closer
        
        if abs(delta) >= threshold_ft:
            edge_type = "CLOSING" if delta < 0 else "OPENING"
            edges.append({
                "angle_deg": round((angle1 + angle2) / 2, 1),  # Edge is between segments
                "left_distance_ft": round(float(dist1), 1),
                "right_distance_ft": round(float(dist2), 1),
                "delta_ft": round(float(delta), 1),
                "edge_type": edge_type,  # CLOSING = obstacle appearing, OPENING = obstacle ending
                "trigger_yolo": bool(abs(delta) >= threshold_ft * 2)  # Strong edges should trigger YOLO
            })
    
    # Sort by absolute delta (strongest edges first)
    edges.sort(key=lambda e: abs(e["delta_ft"]), reverse=True)
    
    return edges


def analyze_for_obstacles(distances: Dict[float, float], 
                          edge_threshold_ft: float = 20.0,
                          close_threshold_ft: float = 50.0) -> Dict[str, Any]:
    """
    Analyze segmentation results for potential obstacles that need YOLO verification.
    
    This is the key function for triggering YOLO-based COLREGS decision making.
    
    Args:
        distances: Dict of {angle: distance_ft} from segmentation
        edge_threshold_ft: Threshold for edge detection
        close_threshold_ft: Distance below which objects are "close"
    
    Returns:
        Analysis results with recommendations for YOLO invocation
    """
    edges = detect_edges(distances, edge_threshold_ft)
    
    # Find close objects
    close_objects = [
        {"angle_deg": round(float(angle), 1), "distance_ft": round(float(dist), 1)}
        for angle, dist in distances.items()
        if dist < close_threshold_ft
    ]
    close_objects.sort(key=lambda x: x["distance_ft"])
    
    # Determine if we should invoke YOLO
    strong_edges = [e for e in edges if e.get("trigger_yolo", False)]
    has_close_objects = len(close_objects) > 0
    
    should_invoke_yolo = len(strong_edges) > 0 or has_close_objects
    
    # Determine urgency
    if close_objects and close_objects[0]["distance_ft"] < 20:
        urgency = "HIGH"
    elif close_objects and close_objects[0]["distance_ft"] < 50:
        urgency = "MEDIUM"
    elif strong_edges:
        urgency = "LOW"
    else:
        urgency = "NONE"
    
    return {
        "should_invoke_yolo": bool(should_invoke_yolo),
        "urgency": urgency,
        "edge_count": int(len(edges)),
        "strong_edge_count": int(len(strong_edges)),
        "close_object_count": int(len(close_objects)),
        "edges": edges[:5],  # Top 5 strongest edges
        "close_objects": close_objects[:5],  # Top 5 closest
        "recommendation": _get_recommendation(urgency, strong_edges, close_objects)
    }


def _get_recommendation(urgency: str, edges: list, close_objects: list) -> str:
    """Generate a human-readable recommendation."""
    if urgency == "HIGH":
        return "IMMEDIATE: Close obstacle detected. Invoke YOLO for COLREGS assessment."
    elif urgency == "MEDIUM":
        return "ADVISORY: Objects within 50ft. Consider YOLO scan for vessel identification."
    elif urgency == "LOW":
        return "MONITOR: Sharp edges detected. May indicate vessel or obstacle."
    else:
        return "CLEAR: No significant obstacles or edges detected."


def get_available_images() -> List[Path]:
    """
    List all available images from all source directories.
    Returns list of image paths sorted by modification time (newest first).
    """
    images = []
    for source_dir in IMAGE_SOURCES:
        if source_dir.exists():
            for ext in IMAGE_EXTENSIONS:
                images.extend(source_dir.glob(f"*{ext}"))
                # Also check lowercase
                images.extend(source_dir.glob(f"*{ext.lower()}"))
    
    # Remove duplicates and sort by modification time
    images = list(set(images))
    images.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return images


def get_unused_images() -> List[Path]:
    """
    Get images that haven't been processed yet.
    Returns list of unused image paths.
    """
    log = _load_capture_log()
    processed = set(log.get("processed_images", []))
    
    available = get_available_images()
    unused = [img for img in available if str(img) not in processed]
    
    return unused


def capture_environment(source: str = "auto") -> Dict[str, Any]:
    """
    Capture an image of the environment for analysis.
    
    Tracks which images have been used in capture_log.json.
    Prioritizes unused images from ~/Pictures, then water_segment/input.
    
    Args:
        source: "auto" to select next unused image, "any" for any image,
                or filename/path to use specific image
        
    Returns:
        Dictionary with capture info including path, timestamp, and status
    """
    global _current_capture
    
    log = _load_capture_log()
    available = get_available_images()
    
    if not available:
        return {
            "status": "error",
            "error": "No images available in any source directory",
            "searched_dirs": [str(d) for d in IMAGE_SOURCES]
        }
    
    selected = None
    
    if source == "auto":
        # Prefer unused images
        unused = get_unused_images()
        if unused:
            selected = unused[0]  # Most recent unused
            print(f"[Vision] Selected unused image: {selected.name}")
        else:
            # All images used - pick the oldest-used one (round robin)
            print("[Vision] All images have been used. Reusing oldest...")
            # Find least recently used
            history = log.get("capture_history", [])
            if history:
                # Get usage counts
                usage_count = {}
                for entry in history:
                    path = entry.get("path", "")
                    usage_count[path] = usage_count.get(path, 0) + 1
                
                # Find available image with lowest usage
                min_usage = min(usage_count.get(str(img), 0) for img in available)
                for img in available:
                    if usage_count.get(str(img), 0) == min_usage:
                        selected = img
                        break
            if not selected:
                selected = available[0]
    
    elif source == "any":
        # Just pick the most recent
        selected = available[0]
    
    else:
        # Find specific image by name or path
        for img in available:
            if source in str(img) or source == img.name:
                selected = img
                break
        
        if not selected:
            return {
                "status": "error", 
                "error": f"Image '{source}' not found",
                "available": [p.name for p in available[:10]],  # Show first 10
                "total_available": len(available)
            }
    
    # Read the image
    try:
        with open(selected, 'rb') as f:
            image_data = f.read()
    except IOError as e:
        return {"status": "error", "error": f"Failed to read image: {e}"}
    
    # Record in log
    capture_entry = {
        "timestamp": datetime.now().isoformat(),
        "path": str(selected),
        "filename": selected.name,
        "size_bytes": len(image_data)
    }
    
    if str(selected) not in log["processed_images"]:
        log["processed_images"].append(str(selected))
    log["capture_history"].append(capture_entry)
    
    # Keep history manageable (last 100 captures)
    if len(log["capture_history"]) > 100:
        log["capture_history"] = log["capture_history"][-100:]
    
    _save_capture_log(log)
    
    # Store capture info
    _current_capture = {
        "status": "captured",
        "timestamp": capture_entry["timestamp"],
        "source_path": str(selected),
        "filename": selected.name,
        "size_bytes": len(image_data),
        "image_data": image_data,  # Store raw bytes for segmentation
        "segmented": False
    }
    
    # Return info without the raw bytes (too large for LLM response)
    unused_count = len(get_unused_images())
    return {
        "status": "captured",
        "timestamp": _current_capture["timestamp"],
        "filename": _current_capture["filename"],
        "source_dir": str(selected.parent),
        "size_bytes": _current_capture["size_bytes"],
        "remaining_unused": unused_count,
        "message": f"Image captured: {selected.name}. Ready for segmentation."
    }


def segment_navigable_water(wind_direction: float = 0.0) -> Dict[str, Any]:
    """
    Run water segmentation on the most recently captured image.
    
    Identifies navigable water vs obstacles/land and estimates distances
    to non-navigable areas across the camera's field of view.
    
    The segmentation model outputs 60 segments assuming 360° panoramic view.
    We remap these to the actual camera FOV (default 84° for iPhone 16 Pro Max).
    
    Args:
        wind_direction: Current wind direction in degrees (0-360) for upwind filtering
        
    Returns:
        Dictionary with segmentation results including distances per segment
    """
    global _current_capture
    
    if _current_capture is None or "image_data" not in _current_capture:
        return {
            "status": "error",
            "error": "No image captured. Call capture_environment() first."
        }
    
    if _current_capture.get("segmented"):
        # Return cached results
        return _current_capture.get("segmentation_results", {})
    
    try:
        # Get the model
        calc = _get_calc()
        
        # Set image and parameters
        calc.set_current_image(_current_capture["image_data"])
        calc.set_current_wind_direction(wind_direction)
        
        # Run segmentation
        print(f"[Vision] Running segmentation on {_current_capture['filename']}...")
        start_time = datetime.now()
        calc.compute_new_mask()
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Get raw distances (model assumes 360° FOV with 60 segments)
        raw_distances = calc.get_distances()
        
        # =================================================================
        # Remap angles from 360° panoramic to actual camera FOV
        # =================================================================
        # The model divides the image into 60 segments assuming 360° = 6° each
        # For 84° FOV, each segment actually covers: 84°/60 = 1.4°
        # Angles should be relative to camera center (0° = straight ahead)
        # Range: -FOV/2 to +FOV/2 (e.g., -42° to +42° for 84° FOV)
        
        MODEL_ASSUMED_FOV = 360.0  # What the model assumes
        ACTUAL_FOV = CAMERA_FOV_DEGREES  # Our camera's actual FOV
        NUM_SEGMENTS = len(raw_distances) if raw_distances else 60
        
        distances = {}
        if raw_distances:
            # Sort by original angle to maintain order
            sorted_angles = sorted(raw_distances.keys())
            
            for i, old_angle in enumerate(sorted_angles):
                # Remap: convert segment index to actual angle
                # Segment 0 = left edge, Segment 59 = right edge
                # Center of segment i: (i + 0.5) / NUM_SEGMENTS * ACTUAL_FOV - ACTUAL_FOV/2
                segment_center = (i + 0.5) / NUM_SEGMENTS * ACTUAL_FOV
                new_angle = segment_center - (ACTUAL_FOV / 2)  # Center at 0°
                
                # Alternative: Use positive angles from left (0°) to right (84°)
                # new_angle = segment_center  # Uncomment for 0-84° range
                
                distances[new_angle] = raw_distances[old_angle]
        
        # For 360° panoramic mode (commented out):
        # distances = raw_distances  # Use raw angles directly (0-360°)
        
        # Analyze the results
        if distances:
            min_dist = float(min(distances.values()))
            max_dist = float(max(distances.values()))
            avg_dist = float(sum(distances.values()) / len(distances))
            
            # Find closest obstacles (non-water) by direction
            closest_segments = sorted(distances.items(), key=lambda x: x[1])[:5]
            
            # Determine navigability status
            if min_dist < 10:  # Less than 10 feet
                nav_status = "DANGER - Obstacle very close"
            elif min_dist < 30:
                nav_status = "CAUTION - Limited clearance"
            else:
                nav_status = "CLEAR - Open water ahead"
        else:
            min_dist = max_dist = avg_dist = 0.0
            closest_segments = []
            nav_status = "UNKNOWN - No distance data"
        
        # Build results
        results = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "source_image": _current_capture["filename"],
            "processing_time_sec": round(processing_time, 2),
            "wind_direction": wind_direction,
            "camera_fov_degrees": CAMERA_FOV_DEGREES,
            "num_segments": len(distances),
            "degrees_per_segment": round(CAMERA_FOV_DEGREES / len(distances), 2) if distances else 0,
            "navigability": nav_status,
            "summary": {
                "min_distance_ft": round(min_dist, 1),
                "max_distance_ft": round(max_dist, 1),
                "avg_distance_ft": round(avg_dist, 1),
                "segments_analyzed": len(distances)
            },
            # Angles are relative to camera center: negative=left, 0=center, positive=right
            "closest_obstacles": [
                {"angle_deg": round(float(angle), 1), "distance_ft": round(float(dist), 1)} 
                for angle, dist in closest_segments
            ],
            # Full distance data for detailed analysis
            # Keys are angles in degrees from camera center (-FOV/2 to +FOV/2)
            "distances_by_angle": {
                str(round(float(angle), 1)): round(float(dist), 1) 
                for angle, dist in distances.items()
            }
        }
        
        # =================================================================
        # Edge Detection for YOLO Triggering
        # =================================================================
        # Detect sharp contrasts that may indicate vessel/obstacle edges
        obstacle_analysis = analyze_for_obstacles(distances)
        results["obstacle_analysis"] = obstacle_analysis
        
        # =================================================================
        # For 360° panoramic mode (commented out):
        # =================================================================
        # results["closest_obstacles"] = [
        #     {"bearing": float(angle), "distance_ft": round(float(dist), 1)} 
        #     for angle, dist in closest_segments
        # ]
        # results["distances_by_bearing"] = {
        #     str(int(angle)): round(float(dist), 1) 
        #     for angle, dist in distances.items()
        # }
        # =================================================================
        
        # Cache results
        _current_capture["segmented"] = True
        _current_capture["segmentation_results"] = results
        
        # Save output files for demonstration
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Use original image name for file naming (for editor compatibility)
        original_filename = Path(_current_capture["filename"]).stem
        base_name = f"{original_filename}_{timestamp}"
        
        # Save JSON results with original image reference
        output_file = IMAGE_OUTPUT_DIR / f"{base_name}.json"
        results["image"] = _current_capture["filename"]  # Add original image name to JSON
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save the mask as PNG (required for web_mask_editor.py)
        mask = calc.mask
        if mask is not None:
            from PIL import Image
            mask_path = IMAGE_OUTPUT_DIR / f"{base_name}_mask.png"
            mask_img = Image.fromarray(mask)
            mask_img.save(mask_path)
            results["mask_path"] = str(mask_path)
        
        # Save visual overlay for demonstration
        overlay_path = save_segmentation_visualization(base_name=base_name)
        if overlay_path:
            results["visualization_path"] = overlay_path
        
        return results
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "source_image": _current_capture.get("filename", "unknown")
        }


def get_current_capture_status() -> Dict[str, Any]:
    """
    Get the status of the current captured image.
    
    Returns:
        Dictionary with capture status and basic info
    """
    if _current_capture is None:
        return {
            "status": "no_capture",
            "message": "No image has been captured yet"
        }
    
    return {
        "status": "ready" if not _current_capture.get("segmented") else "segmented",
        "filename": _current_capture.get("filename"),
        "timestamp": _current_capture.get("timestamp"),
        "segmented": _current_capture.get("segmented", False)
    }


def get_capture_log_summary() -> Dict[str, Any]:
    """
    Get a summary of the capture log.
    
    Returns:
        Dictionary with log statistics and recent captures
    """
    log = _load_capture_log()
    available = get_available_images()
    unused = get_unused_images()
    
    recent_captures = log.get("capture_history", [])[-5:]  # Last 5
    
    return {
        "total_available_images": len(available),
        "unused_images": len(unused),
        "processed_images": len(log.get("processed_images", [])),
        "total_captures": len(log.get("capture_history", [])),
        "recent_captures": [
            {"filename": Path(c["path"]).name, "timestamp": c["timestamp"]}
            for c in recent_captures
        ],
        "source_directories": [str(d) for d in IMAGE_SOURCES if d.exists()]
    }


def reset_capture_log() -> Dict[str, Any]:
    """
    Reset the capture log, marking all images as unused again.
    
    Returns:
        Confirmation of reset
    """
    log = {"processed_images": [], "capture_history": []}
    _save_capture_log(log)
    return {
        "status": "reset",
        "message": "Capture log cleared. All images are now marked as unused."
    }


# Test function
if __name__ == "__main__":
    print("Testing Vision Module")
    print("=" * 50)
    
    # Show capture log status
    print("\n0. Capture log summary:")
    summary = get_capture_log_summary()
    print(f"   Available images: {summary['total_available_images']}")
    print(f"   Unused images: {summary['unused_images']}")
    print(f"   Source dirs: {summary['source_directories']}")
    
    # Test capture
    print("\n1. Capturing environment...")
    result = capture_environment()
    print(f"   Result: {result}")
    
    # Test segmentation
    print("\n2. Running segmentation...")
    result = segment_navigable_water(wind_direction=45.0)
    print(f"   Status: {result.get('status')}")
    print(f"   Navigability: {result.get('navigability')}")
    print(f"   Summary: {result.get('summary')}")
    print(f"   Closest obstacles: {result.get('closest_obstacles')}")


# ===============================================================================
# Visualization Functions for Demonstration
# ===============================================================================

def save_segmentation_visualization(save_overlay: bool = True, base_name: Optional[str] = None) -> Optional[str]:
    """
    Save a visualization of the segmentation results.
    Creates an overlay showing water (blue) vs obstacles (red).
    
    Args:
        save_overlay: Whether to save the overlaid image
        base_name: Optional base name for the file (e.g., "IMG_2163_20260106_083932")
    
    Returns:
        Path to saved visualization, or None if failed
    """
    global _current_capture, _calc_instance
    
    if _current_capture is None or not _current_capture.get("segmented"):
        return None
    
    try:
        from PIL import Image
        import numpy as np
        
        calc = _get_calc()
        
        # Get the mask (binary: 255 = water, 0 = obstacle)
        mask = calc.mask
        if mask is None:
            return None
        
        # Load original image
        original_img = Image.open(io.BytesIO(_current_capture["image_data"])).convert("RGB")
        original_np = np.array(original_img)
        
        # Resize mask to match original image
        mask_img = Image.fromarray(mask).resize(original_img.size, Image.NEAREST)
        mask_np = np.array(mask_img)
        
        # Create overlay
        overlay = original_np.copy()
        
        # Water areas (mask == 255) -> blue tint
        water_mask = mask_np > 127
        overlay[water_mask] = (overlay[water_mask] * 0.6 + np.array([0, 100, 200]) * 0.4).astype(np.uint8)
        
        # Obstacle areas (mask == 0) -> red tint  
        obstacle_mask = mask_np <= 127
        overlay[obstacle_mask] = (overlay[obstacle_mask] * 0.6 + np.array([200, 50, 50]) * 0.4).astype(np.uint8)
        
        # Add distance annotations
        results = _current_capture.get("segmentation_results", {})
        closest = results.get("closest_obstacles", [])
        
        # Save the overlay
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if base_name is None:
            # Fallback to timestamp-only naming
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = IMAGE_OUTPUT_DIR / f"seg_overlay_{timestamp}.jpg"
        else:
            # Use the provided base name for consistency
            output_path = IMAGE_OUTPUT_DIR / f"{base_name}_overlay.jpg"
        
        overlay_img = Image.fromarray(overlay)
        
        # Add text annotations if PIL has drawing support
        try:
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(overlay_img)
            
            # Try to get a font, fall back to default
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
                small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
            except:
                font = ImageFont.load_default()
                small_font = font
            
            # Add title
            nav_status = results.get("navigability", "UNKNOWN")
            color = (0, 255, 0) if "CLEAR" in nav_status else (255, 255, 0) if "CAUTION" in nav_status else (255, 0, 0)
            draw.text((10, 10), f"Status: {nav_status}", fill=color, font=font)
            
            # Add closest obstacles
            y_pos = 50
            for i, obs in enumerate(closest[:3]):
                angle = obs.get("angle_deg", 0)
                dist = obs.get("distance_ft", 0)
                direction = "LEFT" if angle < -5 else "RIGHT" if angle > 5 else "CENTER"
                draw.text((10, y_pos), f"  {direction}: {dist:.0f}ft @ {angle:+.1f}°", fill=(255, 255, 255), font=small_font)
                y_pos += 25
            
            # Add FOV indicator
            draw.text((10, overlay_img.height - 30), f"FOV: {CAMERA_FOV_DEGREES}° | Segments: {results.get('num_segments', 60)}", fill=(200, 200, 200), font=small_font)
            
        except ImportError:
            pass  # No drawing support, save without annotations
        
        overlay_img.save(str(output_path), quality=95)
        print(f"[Vision] Saved segmentation overlay: {output_path}")
        
        return str(output_path)
        
    except Exception as e:
        print(f"[Vision] Error saving visualization: {e}")
        import traceback
        traceback.print_exc()
        return None

