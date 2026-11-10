# Autonomy at Sea

Research workspace for an AI Captain and maritime perception stack. The repository combines an MCP server, vessel detection, water segmentation, RF-DETR evaluation, and tracking/telemetry experiments. The capstone charter is the project brief; this README is the development entry point.

## Components

| Directory | Role |
| --- | --- |
| `mcp_auto_sail_test/` | FastMCP server, simulated navigation tools, and perception integration. |
| `LLM-Maritime-Autonomy/` | Five-class YOLO training, inference, COLREGS status, and telemetry experiments. |
| `spatialawareness4sailing/` | U-Net water segmentation, distance estimation, API, and tests. |
| `rf-detr/` | RF-DETR detector, training, annotation, and export experiments. |

The MCP server is the tool-entry point. The sibling projects provide model implementations; they are not interchangeable checkpoints. The proposal's main work is to integrate tracking and geometry, compare YOLO + U-Net with RF-DETR-Seg, and establish repeatable regression tests and deployment.

## Shared Environment

Use Python 3.12 for the shared environment. The ML dependencies are aligned around Torch 2.6.0, torchvision 0.21.0, and NumPy 2.0.2. Create one `.venv` at the repository root.

### Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r mcp_auto_sail_test/requirements.txt
python -m pip install -r spatialawareness4sailing/requirements.txt
python -m pip install -e ./rf-detr
cd LLM-Maritime-Autonomy
python -m pip install -r requirements.txt
cd ..
python -m pip check
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r mcp_auto_sail_test/requirements.txt
python -m pip install -r spatialawareness4sailing/requirements.txt
python -m pip install -e .\rf-detr
Set-Location LLM-Maritime-Autonomy
python -m pip install -r requirements.txt
Set-Location ..
python -m pip check
```

The LLM-Maritime requirements file contains an editable local install, so install it from inside `LLM-Maritime-Autonomy` as shown. RF-DETR's training, export, and VLM annotation dependencies are optional; add them only when needed:

```bash
python -m pip install -e "./rf-detr[training,export,annotation]"
```

The default Torch package is for a portable environment. For GPU acceleration, install the PyTorch build that matches the host OS, GPU, and CUDA/driver stack. The CUDA 12.8 nightly instructions are specific to supported NVIDIA systems and should not be applied to every platform.

## Run the MCP Server

The MCP server uses stdio. Launch it through an MCP client such as Inspector; do not type shell commands into the running server's terminal.

From the repository root, with `.venv` installed:

```bash
# Linux/macOS
npx -y @modelcontextprotocol/inspector \
  "$(pwd)/.venv/bin/python" \
  "$(pwd)/mcp_auto_sail_test/src/mcp_server.py"
```

```powershell
# Windows PowerShell
npx -y @modelcontextprotocol/inspector `
  "$PWD/.venv/Scripts/python.exe" `
  "$PWD/mcp_auto_sail_test/src/mcp_server.py"
```

Inspector starts the server as a child process. Select a tool in its UI and provide image paths as absolute paths. For Ollama-backed chat, start Ollama separately and use `python src/demo_client.py` or `python src/test_client.py` from `mcp_auto_sail_test`; those clients are not the MCP Inspector transport.

## Docker

The root Dockerfile builds a CPU-oriented development image and starts the MCP server over stdio. It uses the same component requirements as the shared `.venv` setup above.

```bash
docker build -t autonomy-at-sea:dev .
docker run --rm -i autonomy-at-sea:dev
```

To connect MCP Inspector, let it launch the container:

```bash
npx -y @modelcontextprotocol/inspector docker run -i --rm autonomy-at-sea:dev
```

The `.dockerignore` excludes model checkpoints and generated artifacts. Detection and segmentation tools that require local weights need those checkpoints mounted at the paths expected by their component. For example, mount the tracked U-Net checkpoint with:

```bash
docker run --rm -i \
  -v "$PWD/spatialawareness4sailing/SMP_UNET_resnet34_8bib_epoch_42.pth:/app/spatialawareness4sailing/SMP_UNET_resnet34_8bib_epoch_42.pth:ro" \
  autonomy-at-sea:dev
```

This image does not include CUDA or JetPack. NVIDIA GPU and Jetson deployment require a base image and PyTorch build compatible with the target host.

## Models and Data

Model weights and datasets may be local artifacts and are not guaranteed to be present in a fresh checkout. Check each component's README for its expected paths.

Important checkpoint distinction:

- The MCP YOLO detector uses an eight-class COLREGS checkpoint, normally at `mcp_auto_sail_test/models/best.pt`.
- LLM-Maritime's `perception/dataset/data.yaml` defines five classes: Sailboat, Powerboat, Large Commercial Vessel, Small Craft, and Non-Vessel Obstacle.
- The checkpoint currently at `LLM-Maritime-Autonomy/models/maritime_v1_30epoch.pt` reports the eight-class labels, so it is not a valid five-class LLM-Maritime checkpoint despite its location/name.
- The spatial U-Net checkpoint is `spatialawareness4sailing/SMP_UNET_resnet34_8bib_epoch_42.pth`.

Verify a YOLO checkpoint's embedded class names before using it:

```bash
python -c 'from ultralytics import YOLO; print(YOLO("/path/to/best.pt").names)'
```

## Tests and Checks

Start with dependency consistency:

```bash
python -m pip check
```

Spatial-awareness tests are under `spatialawareness4sailing/testing/` and use pytest. The MCP client scenarios require Ollama and model weights. Vision-tool tests also need their model checkpoints and test images. Run only the tests whose external data and model prerequisites are available; a successful MCP tool response alone does not establish detector accuracy or navigation safety.

## Safety and Scope

This is a research prototype. Navigation state is simulated, model paths and sensor inputs require configuration, and COLREGS outputs are not certified control advice. Do not connect it to a vessel's actuators without independent safety constraints, hardware-in-the-loop tests, and review.