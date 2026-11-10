# LLM Maritime Autonomy

Passive optical perception and predictive telemetry system for Autonomous Surface Vessels (ASVs). Utilizing YOLOv8 and BoT-SORT, this pipeline extracts real-time vessel tracking, 0-360° absolute headings, and relative Z-axis movement to enable COLREGS-compliant navigational decision-making without active radar emissions (EMCON).

## Overview

This project trains a **5-class marine vessel detector** on a merged dataset of ~109,000 objects from SeaShips, MODS, MaSTr1325, and LaRS. The detection layer is bridged to a mathematical telemetry extractor, translating raw bounding box data into stable, filtered vectors (JSON/TXT) for downstream AI-Captain integration.

### Detection Classes

| ID | Class | Description / Priority |
|----|---|---|
| 0 | Sailboat | Civilian recreation, erratic wind-based movement |
| 1 | Powerboat | High-speed civilian/commercial |
| 2 | Large Commercial Vessel | Critical collision threat (High Precision Priority) |
| 3 | Small Craft | Skiffs, rowboats, minority class |
| 4 | Non-Vessel Obstacle | Buoys, debris, floating infrastructure |

## Installation & Environment

The project supports macOS, Windows, and Linux. CPU inference works on all three platforms. NVIDIA GPU acceleration depends on installing a PyTorch build compatible with the operating system, GPU, and CUDA version.

```bash
# Create a virtual environment
python -m venv .venv

# Activate it on macOS/Linux
source .venv/bin/activate

# Or activate it on Windows PowerShell
# .venv\Scripts\Activate.ps1

# Install the project and its dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the matching PyTorch build for your OS and CUDA version using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the project requirements above. The default requirements do not pin a CUDA or nightly build.

```bash
python -m perception.dataset.merge_seaships
python -m perception.dataset.merge_sailboat_detector
python -m perception.dataset.merge_lars

# Verify the combined dataset distribution:
python -m perception.dataset.print_class_distribution

# Run continuous Real-Time tracking and telemetry logging
python inference_realtime.py

# (Legacy) Run Sparse/Discrete sampling inference
python inference_telemetry.py

# Quick smoke-test (1 epoch, CPU)
python -m perception.training.train --epochs 1 --device cpu

# Full 100-epoch GPU run (RTX 5070)
python -m perception.training.train --full --batch 16 --device 0

perception/
  dataset/          # data.yaml + merge scripts
  training/         # train.py
  evaluation/       # evaluate.py
test_videos/        # Raw 4K/1080p target videos
autonomy_results/   # Output HUD videos, JSON telemetry, TXT reports
inference_realtime.py   # Continuous tracking / discrete polling pipeline
inference_telemetry.py  # Sparse interval tracking pipeline
requirements.txt    # Cross-platform project dependencies
```