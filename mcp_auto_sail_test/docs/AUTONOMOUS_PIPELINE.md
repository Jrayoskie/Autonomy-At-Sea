# Autonomous Perception Pipeline

## Overview

The maritime MCP server now features a **fully autonomous perception pipeline** that automatically chains multiple perception and decision-making stages when you call `capture_environment()`.

## How It Works

### Single Function Call → Complete Analysis

```python
result = capture_environment(source="auto", auto_analyze=True)
```

This single call automatically executes:

1. **📸 CAPTURE** - Finds an unused image (simulation) or captures from camera (production)
2. **🌊 SEGMENT** - Runs U-Net water segmentation to identify navigable areas
3. **🔍 EDGE DETECT** - Analyzes distance gradients for potential vessels/obstacles
4. **🤖 CONDITIONAL YOLO** - If `should_invoke_yolo: true`, runs YOLO vessel detection
5. **⚓ COLREGS ANALYSIS** - If vessels detected, analyzes collision avoidance requirements
6. **🧭 NAVIGATION REC** - Provides actionable navigation recommendations

## When YOLO is Triggered

YOLO detection is automatically invoked when:

- **Strong edge contrasts detected** (>40 ft distance change between adjacent segments)
- **Close objects detected** (within 50 ft)

This intelligent triggering saves computation while ensuring safety-critical vessel detection.

## Response Structure

### Autonomous Mode Response

```json
{
  "status": "success",
  "pipeline_mode": "autonomous",
  "timestamp": "2026-01-06T10:30:45",
  
  "stages": {
    "1_capture": {
      "status": "success",
      "filename": "IMG_2163.jpg",
      "remaining_unused": 5
    },
    
    "2_segmentation": {
      "status": "success",
      "navigability": "CLEAR - Open water ahead",
      "min_distance_ft": 125.4,
      "avg_distance_ft": 450.2,
      "closest_obstacles": [...],
      "should_invoke_yolo": true,
      "urgency": "LOW"
    },
    
    "3_yolo": {
      "triggered": true,
      "status": "success",
      "detection_count": 2,
      "detections": [
        {
          "vessel_type": "Sailing Vessel",
          "confidence": 0.87,
          "estimated_bearing_deg": -15.5,
          "colregs_priority": 2
        }
      ],
      "colregs_action_required": true,
      "colregs_message": "GIVE WAY to Sailing Vessel at -15.5° (Rule 18)"
    },
    
    "4_navigation": {
      "recommendation": "GIVE WAY",
      "action": "GIVE WAY to Sailing Vessel at -15.5° (Rule 18)",
      "vessels_to_avoid": [...]
    }
  },
  
  "summary": {
    "navigability": "CLEAR - Open water ahead",
    "yolo_triggered": true,
    "vessels_detected": 2,
    "navigation_action": "GIVE WAY"
  }
}
```

## Usage Examples

### Autonomous Mode (Default)

```python
# Full autonomous pipeline
result = capture_environment(source="auto", auto_analyze=True)

# Or simply (auto_analyze defaults to True)
result = capture_environment()
```

### Simple Capture Only

```python
# Just capture, no analysis
result = capture_environment(source="auto", auto_analyze=False)

# Or use the legacy function
result = capture_environment_simple(source="auto")
```

### Specific Image

```python
# Analyze a specific image file
result = capture_environment(source="IMG_2163.jpg", auto_analyze=True)
```

## Testing

Run the test script to verify the autonomous pipeline:

```bash
cd ~/projects/jetson-mcp-maritime/src
python test_autonomous_pipeline.py
```

## Demo Integration

The `demo_client.py` now uses autonomous mode by default:

```bash
cd ~/projects/jetson-mcp-maritime/src
python demo_client.py
```

When the LLM calls `capture_environment()`, it will automatically receive:
- Water segmentation results
- YOLO vessel detections (if triggered)
- COLREGS recommendations
- Navigation actions

## Benefits

✅ **Simplified LLM Integration** - One tool call does everything  
✅ **Intelligent Compute Allocation** - YOLO only runs when needed  
✅ **Complete Situational Awareness** - Full perception → decision pipeline  
✅ **COLREGS Compliant** - Automatic collision avoidance analysis  
✅ **Production Ready** - Seamless transition from simulation to live camera

## Architecture

```
capture_environment(auto_analyze=True)
  ↓
  ├─→ [1] _capture_environment(source)
  │     └─→ Find unused image / trigger camera
  │
  ├─→ [2] _segment_navigable_water()
  │     ├─→ U-Net segmentation
  │     ├─→ Distance estimation (60 segments)
  │     └─→ analyze_for_obstacles() → should_invoke_yolo
  │
  ├─→ [3] IF should_invoke_yolo == True:
  │     └─→ _detect_vessels_from_capture()
  │           ├─→ YOLO detection
  │           ├─→ COLREGS classification
  │           └─→ Generate collision avoidance recommendations
  │
  └─→ [4] Build complete response with navigation actions
```

## Configuration

### Edge Detection Thresholds

Edit `vision.py`:

```python
def analyze_for_obstacles(
    distances: Dict[float, float], 
    edge_threshold_ft: float = 20.0,    # Adjust sensitivity
    close_threshold_ft: float = 50.0    # "Close" object distance
)
```

### YOLO Confidence

YOLO uses 0.5 confidence threshold by default. Modify in `detect_vessels()`.

## Future Enhancements

- [ ] Add LiDAR fusion for improved distance estimation
- [ ] Integrate AIS data for vessel identification
- [ ] Add weather/sea state analysis
- [ ] Implement path planning with NetworkX
- [ ] Add radar integration
- [ ] Real-time video stream processing
