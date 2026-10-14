# MCP Server API Reference

## Tool Reference

All tools are exposed via the Model Context Protocol and can be called by an LLM.

---

## Navigation Tools

### `get_vessel_position()`

Get the current position and state of our vessel.

**Parameters:** None

**Returns:**
```json
{
  "latitude": 37.8044,
  "longitude": -122.2712,
  "heading": 45.0,
  "speed": 5.0,
  "timestamp": "2026-01-06T09:30:00"
}
```

---

### `set_heading(new_heading: float)`

Set a new heading for the vessel.

**Parameters:**
| Name | Type | Description |
|------|------|-------------|
| `new_heading` | float | Desired heading in degrees (0-360, 0=North) |

**Returns:**
```json
{
  "status": "success",
  "old_heading": 45.0,
  "new_heading": 90.0,
  "turn_direction": "starboard"
}
```

---

### `set_speed(new_speed: float)`

Set a new speed for the vessel.

**Parameters:**
| Name | Type | Description |
|------|------|-------------|
| `new_speed` | float | Desired speed in knots (clamped to 0-15) |

**Returns:**
```json
{
  "status": "success",
  "old_speed": 5.0,
  "new_speed": 8.0
}
```

---

### `get_waypoints()`

Get all waypoints in the current navigation plan.

**Parameters:** None

**Returns:**
```json
[
  {"id": "WP1", "lat": 37.81, "lon": -122.27, "name": "Channel Marker A"},
  {"id": "WP2", "lat": 37.82, "lon": -122.265, "name": "Harbor Entrance"}
]
```

---

### `get_next_waypoint()`

Get the next waypoint with distance and bearing from current position.

**Parameters:** None

**Returns:**
```json
{
  "waypoint": {"id": "WP1", "lat": 37.81, "lon": -122.27, "name": "Channel Marker A"},
  "distance_nm": 0.35,
  "bearing": 12.5,
  "heading_correction": -32.5
}
```

---

### `query_path(start_wp: str, end_wp: str)`

Query the navigation graph for a path between waypoints.

**Parameters:**
| Name | Type | Description |
|------|------|-------------|
| `start_wp` | str | Starting waypoint ID (e.g., "WP1") |
| `end_wp` | str | Ending waypoint ID (e.g., "WP3") |

**Returns:**
```json
{
  "path": [/* waypoint objects */],
  "num_waypoints": 3,
  "estimated_distance_nm": 0.9,
  "estimated_time_minutes": 10.8
}
```

---

## Perception Tools

### `capture_environment(source: str = "auto")`

Capture an image for analysis.

**Parameters:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `source` | str | "auto" | "auto" for next unused image, or specific filename |

**Returns:**
```json
{
  "status": "captured",
  "filename": "IMG_1711.jpg",
  "source_path": "/home/jetson/Desktop/Pictures/IMG_1711.jpg",
  "timestamp": "2026-01-06T09:30:00",
  "source_dir": "/home/jetson/Desktop/Pictures"
}
```

**Notes:**
- Images are tracked in `capture_log.json` to avoid reprocessing
- Supports: .jpg, .jpeg, .png, .bmp, .heic

---

### `segment_navigable_water(wind_direction: float = 0.0)`

Run water segmentation to identify navigable areas.

**Prerequisites:** Call `capture_environment()` first.

**Parameters:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `wind_direction` | float | 0.0 | Wind direction in degrees (for upwind filtering) |

**Returns:**
```json
{
  "status": "success",
  "source_image": "IMG_1711.jpg",
  "processing_time_sec": 1.65,
  "camera_fov_degrees": 84.0,
  "num_segments": 60,
  "degrees_per_segment": 1.4,
  "navigability": "CAUTION - Limited clearance",
  "summary": {
    "min_distance_ft": 25.3,
    "max_distance_ft": 450.0,
    "avg_distance_ft": 180.5,
    "segments_analyzed": 60
  },
  "closest_obstacles": [
    {"angle_deg": -15.3, "distance_ft": 25.3},
    {"angle_deg": -12.5, "distance_ft": 32.1}
  ],
  "distances_by_angle": {
    "-41.3": 120.5,
    "-39.9": 125.3,
    /* ... 60 segments ... */
  },
  "visualization_path": "/home/jetson/projects/jetson-mcp-maritime/output/seg_overlay_20260106_093708.jpg"
}
```

**Navigability Status:**
- `DANGER - Obstacle very close` (min_distance < 10ft)
- `CAUTION - Limited clearance` (min_distance < 30ft)
- `CLEAR - Open water ahead` (min_distance >= 30ft)

---

### `detect_vessels(image_path: str = "", confidence: float = 0.5)`

Run YOLO vessel detection.

**Parameters:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `image_path` | str | "" | Path to image, or empty to use captured image |
| `confidence` | float | 0.5 | Detection confidence threshold (0-1) |

**Returns:**
```json
{
  "status": "success",
  "timestamp": "2026-01-06T09:37:09",
  "source_image": "/home/jetson/Desktop/Pictures/IMG_1711.jpg",
  "processing_time_sec": 0.457,
  "device": "cpu",
  "detection_count": 3,
  "detections": [
    {
      "id": 0,
      "class_id": 1,
      "vessel_type": "Sailing Vessel",
      "confidence": 0.66,
      "colregs_priority": 2,
      "bbox": [1205.3, 450.2, 1380.5, 620.8],
      "center_x": 1292.9,
      "estimated_bearing_deg": -31.3
    }
  ],
  "colregs_summary": {
    "action_required": true,
    "message": "GIVE WAY to Sailing Vessel at -31.3° (Rule 18)",
    "give_way_to": [{"vessel_type": "Sailing Vessel", "bearing_deg": -31.3}],
    "stand_on_for": []
  },
  "annotated_image": "/home/jetson/projects/jetson-mcp-maritime/output/yolo_20260106_093709.jpg"
}
```

---

### `check_for_obstacles()`

Analyze segmentation for sharp distance contrasts.

**Prerequisites:** Call `segment_navigable_water()` first.

**Returns:**
```json
{
  "should_invoke_yolo": true,
  "urgency": "MEDIUM",
  "edge_count": 3,
  "strong_edge_count": 1,
  "close_object_count": 2,
  "edges": [
    {"angle_deg": -15.3, "distance_contrast_ft": 45.2, "trigger_yolo": true}
  ],
  "closest_object_ft": 25.3
}
```

---

### `analyze_environment(trigger_yolo: bool = False)`

Full perception pipeline: capture → segment → analyze → optionally YOLO.

**Parameters:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `trigger_yolo` | bool | False | Force YOLO even if edges don't suggest vessels |

**Returns:**
```json
{
  "status": "success",
  "timestamp": "2026-01-06T09:38:19",
  "navigability": "CLEAR - Open water ahead",
  "yolo_triggered": true,
  "stages": {
    "capture": {/* capture result */},
    "segmentation": {
      "status": "success",
      "navigability": "CLEAR - Open water ahead",
      "summary": {/* distance summary */}
    },
    "edge_detection": {/* obstacle analysis */},
    "yolo": {
      "status": "success",
      "detection_count": 0,
      "detections": []
    }
  }
}
```

---

### `list_available_images()`

List all images available for capture.

**Returns:**
```json
{
  "count": 191,
  "images": ["IMG_1343.jpg", "IMG_1344.jpg", /* ... */]
}
```

---

## COLREGS Tools

### `check_colregs_situation()`

Analyze current situation for COLREGS compliance using YOLO detections.

**Prerequisites:** Call `capture_environment()` first (will run YOLO automatically).

**Returns:**
```json
{
  "status": "analyzed",
  "risk_level": "high",
  "detection_count": 2,
  "action_required": true,
  "summary": "GIVE WAY to Sailing Vessel at -31.3° (Rule 18)",
  "recommendations": [
    {
      "vessel": "Sailing Vessel",
      "bearing": -31.3,
      "action": "GIVE_WAY",
      "rule": "Rule 18 - Give way to Sailing Vessel",
      "urgency": "immediate"
    }
  ]
}
```

---

### `get_colregs_recommendation(vessel_type: str, bearing: float)`

Get COLREGS action for a specific vessel encounter.

**Parameters:**
| Name | Type | Description |
|------|------|-------------|
| `vessel_type` | str | Type of vessel (e.g., "Sailing Vessel") |
| `bearing` | float | Relative bearing (-ve=port, +ve=starboard) |

**Returns:**
```json
{
  "vessel_type": "Sailing Vessel",
  "relative_bearing": -31.3,
  "situation": "CROSSING_FROM_PORT",
  "action": "GIVE_WAY",
  "rule": "Rule 18 - Give way to Sailing Vessel",
  "vessel_priority": 2,
  "our_priority": 1
}
```

**Situations:**
- `HEAD_ON` (bearing -5° to +5°)
- `CROSSING_FROM_PORT` (bearing -112.5° to -5°)
- `CROSSING_FROM_STARBOARD` (bearing +5° to +112.5°)
- `OVERTAKING_PORT` / `OVERTAKING_STARBOARD`

**Actions:**
- `GIVE_WAY` - Alter course to avoid
- `STAND_ON` - Maintain course and speed
- `ALTER_STARBOARD` - Head-on situation
- `MONITOR` - Continue observing

---

### `get_vessel_classes()`

Get all detectable vessel classes and their COLREGS priorities.

**Returns:**
```json
{
  "classes": {
    "0": "Power Driven Vessel",
    "1": "Sailing Vessel",
    "2": "Vessel Engaged In Fishing",
    /* ... */
  },
  "priorities": {
    "Power Driven Vessel": 1,
    "Sailing Vessel": 2,
    /* ... */
  },
  "note": "Higher priority = we should give way to them",
  "our_type": "Power Driven Vessel",
  "our_priority": 1
}
```

---

## System Tools

### `get_system_status()`

Get status of all onboard systems.

**Returns:**
```json
{
  "timestamp": "2026-01-06T09:30:00",
  "compute": {
    "cuda_available": true,
    "device_name": "Orin",
    "power_mode": "15W (estimated)"
  },
  "sensors": {
    "camera": "simulated",
    "gps": "simulated",
    "compass": "simulated"
  },
  "models": {
    "segmentation": "U-Net (ResNet34)",
    "vessel_detection": "YOLO (8 classes)",
    "llm": "FunctionGemma (Ollama)"
  },
  "camera_fov": "84°"
}
```

---

### `preload_models()`

Pre-load all ML models to reduce first-inference latency.

**Returns:**
```json
{
  "segmentation": {
    "status": "loaded",
    "load_time_sec": 28.5
  },
  "yolo": {
    "status": "loaded",
    "device": "cpu",
    "load_time_sec": 2.3,
    "classes": ["Power Driven Vessel", "Sailing Vessel", /* ... */]
  },
  "timestamp": "2026-01-06T09:30:00"
}
```

---

### `log_event(event_type: str, message: str)`

Log a navigation event to ship's log.

**Parameters:**
| Name | Type | Description |
|------|------|-------------|
| `event_type` | str | Type: "navigation", "colregs", "system", "alert" |
| `message` | str | Event description |

**Returns:**
```json
{
  "status": "logged",
  "entry": {
    "timestamp": "2026-01-06T09:30:00",
    "position": "37.8044, -122.2712",
    "heading": 45.0,
    "speed": 5.0,
    "event_type": "colregs",
    "message": "Gave way to sailing vessel"
  }
}
```

---

## Error Handling

All tools return errors in a consistent format:

```json
{
  "status": "error",
  "error": "Description of what went wrong"
}
```

Common errors:
- `"No image captured. Call capture_environment() first."` - Missing capture step
- `"No segmentation data. Run segment_navigable_water() first."` - Missing segmentation
- `"Image not found: {path}"` - Invalid image path
