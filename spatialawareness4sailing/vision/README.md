# Water Segmentation with UNet

This project implements water segmentation using a UNet architecture in PyTorch. The goal is to segment water areas in images, which can be useful for autonomous sailing, maritime navigation, and water detection applications.

## Project Structure

```
vision/
├── data/               # Data directory
│   ├── images/         # Input images
│   └── masks/          # Ground truth masks
├── src/                # Source code
│   ├── models/         # Model definitions
│   │   ├── __init__.py
│   │   └── unet.py     # UNet architecture
│   └── utils/          # Utility functions
│       ├── __init__.py
│       ├── losses.py   # Custom loss functions
│       ├── metrics.py  # Evaluation metrics
│       └── visualization.py # Visualization utilities
├── dataset.py          # Dataset class for loading image-mask pairs
├── train.py            # Training script
├── requirements.txt    # Dependencies
└── README.md
```

## Features

- UNet model for image segmentation to differentiate between water and not-water
- Custom dataset implementation for handling image and mask pairs
- Various loss functions (BCE, Dice, IoU)
- Multiple evaluation metrics (WIP)
- Training and validation loops
- Checkpoint saving and loading
- Visualization utilities (WIP)

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/jakezacharia/autosail.git
   cd vision
   ```

2. Create and activate a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Data Preparation

Place your data in the following structure:
```
data/
├── images/  # RGB images
└── masks/   # Binary masks where white (255) represents water
```

## Training

To train the model:

```
python train.py --data_dir ./data --epochs 50 --batch_size 8
```

Common parameters:
- `--data_dir`: Path to data directory (default: ./data)
- `--image_dir`: Image directory name (default: images)
- `--mask_dir`: Mask directory name (default: masks)
- `--epochs`: Number of epochs (default: 50)
- `--batch_size`: Batch size (default: 8)
- `--lr`: Learning rate (default: 0.001)
- `--val_split`: Validation split ratio (default: 0.2)
- `--device`: Device to use (defaults to CUDA, otherwise CPU if CUDA is unavailable)
- `--checkpoint_dir`: Directory to save checkpoints (default: ./checkpoints)

## Model Architecture

The implementation uses a standard UNet architecture with:
- Encoder path with downsampling blocks
- Decoder path with upsampling blocks
- Skip connections between encoder and decoder
- Final output layer with sigmoid activation

## Evaluation

The model is evaluated using:
- Dice coefficient
- IoU (Intersection over Union)
- Pixel accuracy
- Precision, recall, and F1 score

## License
TODO

## Acknowledgements
TODO
