# Maritime MCP Server for Jetson Orin Nano

An experimental MCP (Model Context Protocol) server for autonomous maritime research. This project bridges high-frequency perception systems (YOLO, segmentation) with low-frequency LLM-based reasoning.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Jetson Orin Nano                         │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐ │
│  │   Ollama    │◄──►│ MCP Server  │◄──►│  Vision Stack   │ │
│  │  (LLM Host) │    │  (FastMCP)  │    │ (YOLO/Segment)  │ │
│  │             │    │             │    │                │ │
│  │functiongemma│    │ - Navigation│    │ - Boat detect   │ │
│  │             │    │ - COLREGS   │    │ - Water segment │ │
│  │             │    │ - Waypoints │    │ - Depth est.    │ │
│  └─────────────┘    └─────────────┘    └─────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install Ollama

```bash
cd ~/projects/jetson-mcp-maritime
chmod +x setup/*.sh
./setup/install_ollama.sh
```

### 2. Download a Model

```bash
./setup/pull_models.sh
```

Recommended models for 8GB RAM:
- `functiongemma` - **Recommended!** Purpose-built for function calling, tiny (~200MB)
- `qwen2.5:3b` - Good general + function-calling support
- `gemma2:2b` - Smallest general-purpose footprint

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Test the System

```bash
# Interactive mode
python src/test_client.py

# Run test scenarios
python src/test_client.py --test
```

## Available Tools

The MCP server exposes these tools to the LLM:

| Tool | Description |
|------|-------------|
| `get_vessel_position()` | Get current lat/lon, heading, speed |
| `set_heading(degrees)` | Change vessel heading |
| `set_speed(knots)` | Change vessel speed |
| `get_detected_vessels()` | List nearby vessels from YOLO |
| `check_water_ahead(meters)` | Check if water is navigable |
| `check_colregs_situation()` | Analyze COLREGS compliance |
| `get_next_waypoint()` | Get next navigation waypoint |
| `query_path(start, end)` | Query NetworkX graph for path |
| `get_system_status()` | System health check |
| `log_event(type, message)` | Log to ship's log |

## Example Interactions

```
🧑‍✈️ Captain> What's our current position?

🤖 Navigator> We are currently at position 37.8044°N, 122.2712°W, 
   heading 045° at 5.0 knots.

🧑‍✈️ Captain> Are there any vessels nearby?

🤖 Navigator> I detect 2 vessels:
   - V001: Sailboat, bearing 030°, 0.5nm - crossing from port
   - V002: Cargo vessel, bearing 180°, 1.2nm - overtaking
   
   COLREGS Action Required: We should alter course to starboard 
   to give way to V001 (Rule 15 - Crossing situation).
```

## Project Structure

```
jetson-mcp-maritime/
├── setup/
│   ├── install_ollama.sh    # Ollama installer for Jetson
│   └── pull_models.sh       # Model downloader
├── src/
│   ├── config.py            # Configuration
│   ├── mcp_server.py        # FastMCP server with tools
│   └── test_client.py       # Test client with Ollama
├── requirements.txt
└── README.md
```

## Power Management

The Jetson Orin Nano supports multiple power modes:

```bash
# Check current mode
sudo nvpmodel -q

# Set to 15W mode (full performance)
sudo nvpmodel -m 0

# Set to 7W mode (power saving)
sudo nvpmodel -m 1
```

For autonomous operation:
- Use 15W mode when processing detections
- Drop to 7W in open water with no targets

## Integration with Your Existing Stack

### Connecting YOLO Detection

Replace the simulated `get_detected_vessels()` with your actual YOLO output:

```python
@mcp.tool()
def get_detected_vessels() -> list:
    # Your YOLO inference here
    results = yolo_model(frame)
    vessels = []
    for det in results:
        vessels.append({
            "id": f"V{det.id}",
            "bearing": calculate_bearing(det.bbox),
            "distance": depth_heuristic(det.bbox),
            "type": det.class_name
        })
    return vessels
```

### Connecting NetworkX Graph

Replace `query_path()` with your actual graph:

```python
import networkx as nx

@mcp.tool()
def query_path(start_wp: str, end_wp: str) -> dict:
    path = nx.shortest_path(nav_graph, start_wp, end_wp)
    return {"path": [nav_graph.nodes[n] for n in path]}
```

## Next Steps

1. **Integrate real sensors** - Replace simulated data with GPS, compass, camera
2. **Connect to Raspberry Pi** - Use the Pi as mission controller via MQTT/ZeroMQ
3. **Add safety constraints** - Implement hard limits on speed/heading changes
4. **Logging & telemetry** - Record all LLM decisions for analysis

## Editor Tools for Training Dataset Creation

The MCP server now generates editor-compatible outputs for both CV models:

### Segmentation Mask Editor
```bash
# Edit water segmentation masks
./edit_segmentation.sh output/IMG_2163_20260106_083932.json
# Opens web editor at http://localhost:5000
```

### YOLO Annotation Editor
```bash
# Edit vessel detection boxes
./edit_yolo.sh output/IMG_2163_20260106_083933.jpg
# Opens Qt editor
```

**See [EDITOR_INTEGRATION.md](EDITOR_INTEGRATION.md) for complete guide.**

The editors allow you to:
- ✅ Correct segmentation masks with brush/eraser tools
- ✅ Adjust/add/remove YOLO bounding boxes
- ✅ Automatically build training datasets
- ✅ Refine models with real-world corrections

## Troubleshooting

### Ollama not starting
```bash
sudo systemctl status ollama
journalctl -u ollama -f
```

### Out of memory
- Use a smaller model (`gemma2:2b`)
- Set `OLLAMA_NUM_PARALLEL=1` in `/etc/ollama/ollama.env`
- Close other GPU applications

### Slow inference
- Ensure CUDA is being used: check `nvidia-smi` or `jtop`
- Use quantized models (q4_K_M variants)

## License

MIT - Use at your own risk for research purposes.

## References

- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Ollama](https://ollama.com/)
- [COLREGS](https://www.imo.org/en/About/Conventions/Pages/COLREG.aspx)
- [Jetson Orin Nano](https://developer.nvidia.com/embedded/jetson-orin-nano-developer-kit)
