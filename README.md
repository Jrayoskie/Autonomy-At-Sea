# Autonomy At Sea

Evaluating and improving maritime autonomy using the Model Context Protocol (MCP). CSUSM CSE Capstone, Fall 2026 (Team 003), sponsored by Kline LLC. 

This repository integrates four inherited maritime-autonomy projects into one codebase:

- YOLOv8 vessel detection and tracking
- RF-DETR transformer detection
- U-Net water segmentation with distance estimation
- MCP "AI Captain" server that lets a local LLM call those perception tools

## Repository layout

| Folder | What it does | Main tech |
|---|---|---|
| [`LLM-Maritime-Autonomy/`](LLM-Maritime-Autonomy/) | Vessel detection, multi-frame tracking, heading and time-to-collision telemetry, COLREGS status labels | YOLOv8, BoT-SORT |
| [`rf-detr/`](rf-detr/) | Transformer-based vessel detection, benchmarked against YOLO | RF-DETR Nano |
| [`spatialawareness4sailing/`](spatialawareness4sailing/) | Navigable-water segmentation and distance-to-obstacle by bearing, served over an HTTP API | U-Net (ResNet-34), FastAPI |
| [`mcp_auto_sail_test/`](mcp_auto_sail_test/) | MCP server ("AI Captain") exposing perception and navigation tools to a local LLM, plus terminal and web clients | MCP SDK, Ollama (`qwen2.5:3b`), Flask |

Each folder has its own README with full details.

## How it fits together

1. A camera image is captured (`capture_environment`).
2. The U-Net segments navigable water and estimates distance to obstacles at each bearing.
3. A detector (YOLOv8 or RF-DETR) finds vessels; tracking adds heading and time-to-collision.
4. COLREGS rules classify each encounter (e.g. head-on, crossing, overtaking).
5. The AI Captain (an LLM via Ollama) calls these as MCP tools and gives a recommendation to the human operator, who stays in control.

## Setup (macOS)

**Prerequisites**
- Python 3.11 and [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- [Git LFS](https://git-lfs.com/) (`brew install git-lfs`), needed for the U-Net weights
- [Ollama](https://ollama.com/) for the AI Captain (`brew install ollama`)

**Clone**
```bash
git lfs install
git clone https://github.com/Jrayoskie/Autonomy-At-Sea.git
cd Autonomy-At-Sea
```

Each folder uses its own virtual environment. For example:
```bash
cd LLM-Maritime-Autonomy
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r requirements-macos.txt
```
Use `requirements-macos.txt` where it exists (`LLM-Maritime-Autonomy`, `spatialawareness4sailing`); the plain `requirements.txt` files target CUDA/Jetson. For `rf-detr`, run `uv sync` inside the folder.

## Running

**AI Captain (MCP server + LLM)**
```bash
ollama serve                      # in one terminal
ollama pull qwen2.5:3b
cd mcp_auto_sail_test
python src/test_client.py         # terminal chat
./start_dashboard.sh              # or: web dashboard
```

**Vessel detection (YOLOv8)**, from `LLM-Maritime-Autonomy/`:
```bash
.venv/bin/python -m perception.inference.predict --source path/to/image.jpg
```

**RF-DETR detection**, from `rf-detr/`:
```bash
uv run python -m detection.detector image.jpg
```

**Segmentation API**, from `spatialawareness4sailing/`:
```bash
uvicorn api.api:app    # serves on http://localhost:8000
```

## Known limitations

- Inference runs on CPU; the device is hard-coded in `yolo_detection.py` and `calc.py`.
- `mcp_auto_sail_test/requirements.txt` does not yet list the perception dependencies (torch, ultralytics, rfdetr, etc.).
- COLREGS status classification only distinguishes Sailing / Power-driven; Fishing, NUC, RAM, and CBD are not detected yet.
- No Dockerfile yet (planned, SP-03-01).

## Licenses

See [LICENSES.md](LICENSES.md). Note that YOLOv8 is AGPL-3.0 and Qwen 2.5 3B is research-use only.

## Team

Victoria Valendo, Savanna Smith, Jack Rose, Thomas Kline (Sponsor)