# Maritime MCP Server Architecture

## Overview

The Maritime MCP Server is an autonomous navigation system designed for the Jetson Orin Nano. It integrates multiple AI models through the Model Context Protocol (MCP) to enable LLM-based decision making for maritime navigation with COLREGS compliance.

```
┌─────────────────────────────────────────────────────────────────────┐
│                         LLM (Ollama/FunctionGemma)                  │
│                      "Analyze environment and navigate"             │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │ Tool Calls (JSON)
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         MCP Server (FastMCP)                        │
│                        mcp_server.py                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │  Navigation  │  │  Perception  │  │   COLREGS    │              │
│  │    Tools     │  │    Tools     │  │    Tools     │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        ▼                         ▼                         ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│  vision.py    │       │yolo_detection │       │  Navigation   │
│  (U-Net)      │       │   (YOLOv8)    │       │   (Simulated) │
│               │       │               │       │               │
│ Water/Land    │       │ Vessel        │       │ GPS, Heading  │
│ Segmentation  │       │ Detection     │       │ Waypoints     │
└───────────────┘       └───────────────┘       └───────────────┘
        │                       │
        ▼                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        Output Directory                             │
│  output/seg_overlay_*.jpg  output/yolo_*.jpg  output/seg_*.json    │
└─────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. MCP Server (`src/mcp_server.py`)

The central hub that exposes all functionality as tools callable by an LLM.

**Responsibilities:**
- Initialize FastMCP server
- Register all tools with descriptions
- Handle tool invocations from the LLM
- Coordinate between perception and navigation modules

**Key Tools Exposed:**
| Tool | Category | Description |
|------|----------|-------------|
| `capture_environment()` | Perception | Capture/select an image for analysis |
| `segment_navigable_water()` | Perception | Run U-Net segmentation |
| `detect_vessels()` | Perception | Run YOLO vessel detection |
| `analyze_environment()` | Perception | Full pipeline (capture → segment → YOLO) |
| `check_colregs_situation()` | COLREGS | Analyze vessel encounters for rules compliance |
| `get_colregs_recommendation()` | COLREGS | Get specific action for vessel type/bearing |
| `get_vessel_position()` | Navigation | Get current position, heading, speed |
| `set_heading()` | Navigation | Change vessel heading |
| `set_speed()` | Navigation | Change vessel speed |
| `get_waypoints()` | Navigation | Get navigation plan |
| `preload_models()` | System | Warm up all ML models |

---

### 2. Vision Module (`src/vision.py`)

Handles image capture and water/land segmentation using a U-Net model.

**Model:** U-Net with ResNet34 encoder (from `water_segment` project)

**Key Functions:**

```python
capture_environment(source="auto") -> dict
```
- Selects next unused image from `Desktop/Pictures/` (or specified file)
- Loads image into memory for processing
- Tracks used images in `capture_log.json`

```python
segment_navigable_water(wind_direction=0.0) -> dict
```
- Runs U-Net segmentation on captured image
- Outputs distance estimates for 60 angular segments
- Remaps from model's assumed 360° FOV to actual 84° camera FOV
- Saves visual overlay (`seg_overlay_*.jpg`) and JSON results

```python
save_segmentation_visualization() -> str
```
- Creates annotated image with:
  - Blue overlay on water areas
  - Red overlay on obstacles/land
  - Text showing navigability status and closest obstacles

**Configuration:**
```python
CAMERA_FOV_DEGREES = 84.0      # iPhone 16 Pro Max main camera
NUM_SEGMENTS = 60              # Angular resolution
IMAGE_SOURCES = [
    "/home/jetson/Desktop/Pictures",     # Converted JPEGs
    "/home/jetson/projects/water_segment/input",  # Test images
]
```

---

### 3. YOLO Detection Module (`src/yolo_detection.py`)

Detects and classifies vessels for COLREGS compliance.

**Model:** Custom-trained YOLOv8 (`models/best.pt`, 5.7MB)

**Vessel Classes (COLREGS-aligned):**
| Class ID | Vessel Type | COLREGS Priority |
|----------|-------------|------------------|
| 0 | Power Driven Vessel | 1 (lowest - must give way) |
| 1 | Sailing Vessel | 2 |
| 2 | Vessel Engaged In Fishing | 3 |
| 3 | Seaplane | 1 |
| 4 | Vessel Not Under Command | 5 (highest - give way to) |
| 5 | Vessel Restricted In Ability To Manoeuvre | 4 |
| 6 | Vessel Constrained By Draught | 4 |
| 7 | Non Vessel Object | 0 |

**Key Functions:**

```python
detect_vessels(image_path, confidence_threshold=0.5, save_annotated=True) -> dict
```
- Runs YOLO inference on image
- Returns detections with vessel type, confidence, bearing
- Saves annotated image with bounding boxes

```python
get_colregs_action(vessel_type, relative_bearing) -> dict
```
- Determines appropriate action based on COLREGS rules:
  - Rule 13: Overtaking
  - Rule 14: Head-on
  - Rule 15: Crossing
  - Rule 18: Responsibilities between vessels

**Output Format:**
```json
{
  "status": "success",
  "detection_count": 2,
  "detections": [
    {
      "vessel_type": "Sailing Vessel",
      "confidence": 0.85,
      "estimated_bearing_deg": -31.3,
      "colregs_priority": 2
    }
  ],
  "colregs_summary": {
    "action_required": true,
    "message": "GIVE WAY to Sailing Vessel at -31.3° (Rule 18)"
  }
}
```

---

### 4. Edge Detection & YOLO Triggering

The system uses edge detection on segmentation data to intelligently trigger YOLO only when needed (power optimization).

```python
analyze_for_obstacles(distances) -> dict
```
- Detects sharp distance contrasts in segmentation
- Returns whether YOLO should be triggered
- Urgency levels: NONE, LOW, MEDIUM, HIGH

**Trigger Logic:**
1. Find segments with distance contrast > 20ft from neighbors
2. Check for objects closer than 50ft
3. If either condition met → trigger YOLO

---

## Data Flow

### Full Perception Pipeline

```
1. capture_environment("auto")
   │
   ├── Select next unused image from Desktop/Pictures/
   ├── Load image bytes into memory
   └── Return: {filename, timestamp, source_path}

2. segment_navigable_water(wind_direction=0)
   │
   ├── Load U-Net model (lazy, ~30s first time)
   ├── Run inference → binary mask
   ├── Estimate distances for 60 segments
   ├── Remap angles: 360° → 84° FOV
   ├── Save: seg_overlay_*.jpg (visual)
   ├── Save: seg_*.json (data)
   └── Return: {navigability, distances_by_angle, closest_obstacles}

3. analyze_for_obstacles(distances)
   │
   ├── Detect sharp edges in distance data
   ├── Find close objects (<50ft)
   └── Return: {should_invoke_yolo, urgency, edge_count}

4. detect_vessels() [if triggered]
   │
   ├── Load YOLO model (lazy, ~2s)
   ├── Run inference → bounding boxes
   ├── Classify vessels (8 COLREGS classes)
   ├── Calculate bearing from image position
   ├── Save: yolo_*.jpg (annotated)
   └── Return: {detections, colregs_summary}
```

### Combined Pipeline (analyze_environment)

```python
result = analyze_environment(trigger_yolo=False)
```

Runs all stages automatically:
1. Capture image
2. Run segmentation
3. Analyze for obstacles
4. **If** edges detected OR `trigger_yolo=True` → run YOLO
5. Return combined results

---

## File Structure

```
jetson-mcp-maritime/
├── src/
│   ├── mcp_server.py       # MCP server with all tools
│   ├── vision.py           # Segmentation module
│   ├── yolo_detection.py   # YOLO vessel detection
│   ├── config.py           # Configuration settings
│   └── test_client.py      # Ollama test client
├── models/
│   └── best.pt             # YOLO weights (5.7MB)
├── output/                  # Saved visualizations
│   ├── seg_overlay_*.jpg   # Segmentation overlays
│   ├── yolo_*.jpg          # YOLO detections
│   └── seg_*.json          # Segmentation data
├── setup/
│   ├── install_ollama.sh   # Ollama installation
│   └── pull_models.sh      # Model download script
├── captures/               # Raw captures (if any)
├── docs/                   # Documentation
└── capture_log.json        # Image usage tracking
```

---

## Hardware Requirements

| Component | Specification |
|-----------|--------------|
| Platform | Jetson Orin Nano (8GB) |
| Storage | ~500MB for models |
| Camera | 84° FOV (iPhone 16 Pro Max main lens) |

## Performance Characteristics

| Operation | Time | Device |
|-----------|------|--------|
| Segmentation (first run) | ~30s | CPU (model load) |
| Segmentation (subsequent) | ~2s | CPU |
| YOLO (first run) | ~2s | CPU (model load) |
| YOLO (subsequent) | ~0.5s | CPU |

**Note:** GPU acceleration requires JetPack PyTorch builds. Current setup uses CPU due to CUDA architecture mismatch.

---

## COLREGS Integration

The system implements key International Regulations for Preventing Collisions at Sea:

- **Rule 5 (Lookout):** Continuous perception via segmentation + YOLO
- **Rule 6 (Safe Speed):** Speed recommendations based on obstacle proximity
- **Rule 13 (Overtaking):** Detect and respond to overtaking situations
- **Rule 14 (Head-on):** Both vessels alter to starboard
- **Rule 15 (Crossing):** Give way to vessel on starboard side
- **Rule 18 (Responsibilities):** Priority hierarchy for vessel types
