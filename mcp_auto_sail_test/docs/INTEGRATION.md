# Component Integration Guide

## How Components Work Together

This guide explains the data flow and integration between all system components.

---

## 1. Image Capture Flow

```
┌──────────────────────────────────────────────────────────────────┐
│                    Image Source Directories                       │
│                                                                   │
│  Priority 1: /home/jetson/Desktop/Pictures/  (189 JPEGs)         │
│  Priority 2: /home/jetson/projects/water_segment/input/ (PNGs)   │
│  Priority 3: /home/jetson/Pictures/                              │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    capture_environment()                          │
│                                                                   │
│  1. Check capture_log.json for already-used images               │
│  2. Find next unused image from source directories               │
│  3. Load image bytes into _current_capture global                │
│  4. Record usage in capture_log.json                             │
│  5. Return capture metadata                                       │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│              _current_capture (Global State)                      │
│                                                                   │
│  {                                                                │
│    "filename": "IMG_1711.jpg",                                   │
│    "image_data": <bytes>,        # Raw image for processing      │
│    "source_path": "/home/.../IMG_1711.jpg",                      │
│    "timestamp": "2026-01-06T09:30:00",                           │
│    "segmented": false,           # Updated after segmentation    │
│    "segmentation_results": null  # Cached results                │
│  }                                                                │
└──────────────────────────────────────────────────────────────────┘
```

---

## 2. Segmentation Flow

```
┌──────────────────────────────────────────────────────────────────┐
│                 segment_navigable_water()                         │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    U-Net Model (Lazy Load)                        │
│                                                                   │
│  Location: /home/jetson/projects/water_segment/app/model.pth     │
│  Encoder: ResNet34                                                │
│  Input: 512x1024 RGB image                                        │
│  Output: Binary mask (water=255, obstacle=0)                      │
│  Device: CPU (forced due to CUDA mismatch)                        │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Distance Estimation                            │
│                                                                   │
│  1. Divide mask into 60 vertical segments                        │
│  2. For each segment:                                             │
│     - Find lowest water pixel (closest obstacle)                 │
│     - Convert pixel height to distance (calibrated formula)      │
│  3. Output: {angle: distance_ft} for 60 segments                 │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FOV Angle Remapping                            │
│                                                                   │
│  Model assumes: 360° panoramic (6° per segment)                  │
│  Actual camera: 84° FOV (1.4° per segment)                       │
│                                                                   │
│  Remapping formula:                                               │
│  new_angle = (segment_index + 0.5) / 60 * 84° - 42°              │
│                                                                   │
│  Result: Angles from -42° (left) to +42° (right)                 │
│          with 0° = straight ahead                                 │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Output Generation                              │
│                                                                   │
│  1. seg_overlay_*.jpg - Visual overlay:                          │
│     - Original image                                              │
│     - Blue tint on water areas (40% opacity)                     │
│     - Red tint on obstacle areas (40% opacity)                   │
│     - Text: navigability, closest obstacles, FOV                 │
│                                                                   │
│  2. seg_*.json - Data file:                                       │
│     - All 60 distance measurements                               │
│     - Summary statistics                                          │
│     - Obstacle analysis                                           │
└──────────────────────────────────────────────────────────────────┘
```

---

## 3. YOLO Detection Flow

```
┌──────────────────────────────────────────────────────────────────┐
│              detect_vessels() / detect_vessels_from_capture()     │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    YOLO Model (Lazy Load)                         │
│                                                                   │
│  Location: /home/jetson/projects/jetson-mcp-maritime/models/best.pt
│  Architecture: YOLOv8                                             │
│  Size: 5.7 MB                                                     │
│  Classes: 8 (COLREGS vessel types)                               │
│  Device: CPU                                                      │
│  Inference time: ~0.5s                                           │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Detection Processing                           │
│                                                                   │
│  For each detection:                                              │
│  1. Extract bounding box [x1, y1, x2, y2]                        │
│  2. Get class ID and confidence                                   │
│  3. Map class ID to vessel type name                             │
│  4. Look up COLREGS priority                                      │
│  5. Calculate bearing from image center:                         │
│                                                                   │
│     center_x = (x1 + x2) / 2                                     │
│     bearing = (center_x / img_width - 0.5) * 84°                 │
│                                                                   │
│     Negative = port (left), Positive = starboard (right)         │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    COLREGS Summary Generation                     │
│                                                                   │
│  1. Sort detections by priority (highest first)                  │
│  2. For each detection:                                           │
│     - If priority > our priority (1): add to give_way_to list   │
│     - Else: add to stand_on_for list                             │
│  3. Generate action message based on highest priority vessel     │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Output Generation                              │
│                                                                   │
│  yolo_*.jpg - Annotated image with:                              │
│    - Original image                                               │
│    - Bounding boxes around detected vessels                      │
│    - Class labels and confidence scores                          │
└──────────────────────────────────────────────────────────────────┘
```

---

## 4. Edge Detection & Smart YOLO Triggering

```
┌──────────────────────────────────────────────────────────────────┐
│           Why? Power optimization on Jetson                       │
│                                                                   │
│  YOLO is expensive (~0.5s, ~2W extra power)                      │
│  Only run when segmentation suggests something interesting       │
└──────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│              analyze_for_obstacles(distances)                     │
│                                                                   │
│  Input: {angle: distance_ft} from segmentation                   │
│                                                                   │
│  Step 1: Edge Detection                                           │
│  ─────────────────────                                           │
│  For each segment i:                                              │
│    left_dist = distances[i-1]                                    │
│    right_dist = distances[i+1]                                   │
│    contrast = max(|dist[i] - left_dist|, |dist[i] - right_dist|) │
│                                                                   │
│    If contrast > 20 ft:  → Edge detected                         │
│    If contrast > 50 ft:  → Strong edge (trigger YOLO)            │
│                                                                   │
│  Step 2: Close Object Detection                                   │
│  ───────────────────────────────                                  │
│  Find all segments with distance < 50 ft                         │
│                                                                   │
│  Step 3: Decision                                                 │
│  ───────────────────                                              │
│  trigger_yolo = (strong_edges > 0) OR (close_objects > 0)        │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Urgency Levels                                 │
│                                                                   │
│  HIGH   - Object < 20 ft (immediate YOLO)                        │
│  MEDIUM - Object < 50 ft (YOLO recommended)                      │
│  LOW    - Strong edges but no close objects (YOLO optional)      │
│  NONE   - Open water, no edges (skip YOLO)                       │
└──────────────────────────────────────────────────────────────────┘
```

---

## 5. Combined Pipeline (analyze_environment)

```
┌──────────────────────────────────────────────────────────────────┐
│                analyze_environment(trigger_yolo=False)            │
└───────────────────────────────┬──────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       │                       │
┌───────────────┐               │               ┌───────────────┐
│    Stage 1    │               │               │    Stage 4    │
│    Capture    │───────────────┤               │     YOLO      │
│               │               │               │  (Conditional) │
└───────────────┘               │               └───────────────┘
        │                       │                       ▲
        ▼                       │                       │
┌───────────────┐               │               ┌───────┴───────┐
│    Stage 2    │               │               │   Decision    │
│ Segmentation  │───────────────┤               │               │
│               │               │               │ trigger_yolo  │
└───────────────┘               │               │      OR       │
        │                       │               │ edges.should_ │
        ▼                       │               │ invoke_yolo   │
┌───────────────┐               │               └───────────────┘
│    Stage 3    │               │                       ▲
│Edge Detection │───────────────┴───────────────────────┘
│               │
└───────────────┘

Return Structure:
{
  "status": "success",
  "timestamp": "...",
  "navigability": "CLEAR - Open water ahead",
  "yolo_triggered": true/false,
  "yolo_reason": "No edge anomalies detected",  // if not triggered
  "stages": {
    "capture": {...},
    "segmentation": {...},
    "edge_detection": {...},
    "yolo": {...}  // only if triggered
  }
}
```

---

## 6. COLREGS Decision Making

```
┌──────────────────────────────────────────────────────────────────┐
│                    Input: YOLO Detection                          │
│                                                                   │
│  vessel_type: "Sailing Vessel"                                   │
│  bearing: -31.3° (port side)                                     │
│  confidence: 0.66                                                 │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Step 1: Priority Comparison                    │
│                                                                   │
│  Our vessel: Power Driven Vessel (priority 1)                    │
│  Their vessel: Sailing Vessel (priority 2)                       │
│                                                                   │
│  Since their_priority > our_priority:                            │
│    → We must GIVE WAY (Rule 18)                                  │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Step 2: Situation Assessment                   │
│                                                                   │
│  Bearing: -31.3° (port side)                                     │
│  Situation: CROSSING_FROM_PORT                                   │
│                                                                   │
│  If same priority, Rule 15 would apply:                          │
│    Port crossing → We would stand on                             │
│                                                                   │
│  But Rule 18 overrides:                                          │
│    Power gives way to Sail regardless of position                │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Output: Recommendation                         │
│                                                                   │
│  {                                                                │
│    "action": "GIVE_WAY",                                         │
│    "rule": "Rule 18 - Give way to Sailing Vessel",               │
│    "urgency": "immediate"                                         │
│  }                                                                │
└──────────────────────────────────────────────────────────────────┘
```

---

## 7. Output Files

All outputs saved to `/home/jetson/projects/jetson-mcp-maritime/output/`

### Segmentation Overlay (seg_overlay_*.jpg)
```
┌─────────────────────────────────────────────────────────────────┐
│  Status: CAUTION - Limited clearance                            │
│    LEFT: 25ft @ -15.3°                                          │
│    CENTER: 120ft @ +2.1°                                        │
│    RIGHT: 85ft @ +30.5°                                         │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                                                              │ │
│  │    [Blue tinted areas = navigable water]                    │ │
│  │                                                              │ │
│  │    [Red tinted areas = obstacles/land]                      │ │
│  │                                                              │ │
│  └─────────────────────────────────────────────────────────────┘ │
│  FOV: 84° | Segments: 60                                        │
└─────────────────────────────────────────────────────────────────┘
```

### YOLO Detection (yolo_*.jpg)
```
┌─────────────────────────────────────────────────────────────────┐
│                                                                  │
│     ┌──────────────┐                                            │
│     │              │ Sailing Vessel                             │
│     │   [Vessel]   │ 0.66                                       │
│     │              │                                            │
│     └──────────────┘                                            │
│                                                                  │
│                          ┌──────────────┐                       │
│                          │              │ Power Driven          │
│                          │   [Vessel]   │ 0.45                  │
│                          └──────────────┘                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 8. State Management

### Global State Variables

| Variable | Location | Purpose |
|----------|----------|---------|
| `_current_capture` | vision.py | Current image and metadata |
| `_calc_instance` | vision.py | Loaded U-Net model (lazy) |
| `_yolo_model` | yolo_detection.py | Loaded YOLO model (lazy) |
| `vessel_state` | mcp_server.py | Simulated vessel position/heading |

### Persistence

| File | Purpose |
|------|---------|
| `capture_log.json` | Track used images to avoid reprocessing |
| `output/seg_*.json` | Archived segmentation results |

---

## 9. Error Recovery

### Common Error Scenarios

1. **No capture before segmentation**
   ```python
   segment_navigable_water()  # Error!
   # Fix: Call capture_environment() first
   ```

2. **No segmentation before obstacle analysis**
   ```python
   check_for_obstacles()  # Error!
   # Fix: Call segment_navigable_water() first
   ```

3. **Image not found**
   ```python
   detect_vessels("/invalid/path.jpg")  # Error!
   # Fix: Use valid path or call without args to use captured image
   ```

### Recommended Workflow

```python
# Option 1: Step-by-step (full control)
capture_environment()
segment_navigable_water()
check_for_obstacles()
detect_vessels()  # If obstacles suggest vessels

# Option 2: All-in-one
analyze_environment(trigger_yolo=True)
```
