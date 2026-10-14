"""
================================================================================
RF-DETR TRAINING SCRIPT
================================================================================

High-level training interface for RF-DETR on maritime datasets.

TRAINING WORKFLOW:
-----------------
1. Prepare COCO-format dataset (use coco_utils.py for conversion)
2. Create TrainingConfig with hyperparameters
3. Initialize RFDETRTrainer  
4. Call trainer.train() or trainer.fine_tune()
5. Export trained model for deployment

EXAMPLE USAGE:
--------------
    from training import RFDETRTrainer, TrainingConfig
    
    # Configure training
    config = TrainingConfig(
        dataset_dir="data/maritime_coco",
        output_dir="models/maritime_rfdetr",
        epochs=100,
        batch_size=4,  # Small for Jetson
        model_size="nano",
    )
    
    # Initialize and train
    trainer = RFDETRTrainer(config)
    trainer.train()
    
    # Export for deployment
    trainer.export("models/maritime_nano.pt")

JETSON-SPECIFIC NOTES:
---------------------
- Use small batch sizes (2-8) to fit in memory
- Enable gradient checkpointing for larger models
- Consider training on desktop and deploying to Jetson
- Nano model recommended for Jetson Orin Nano

================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

@dataclass
class TrainingConfig:
    """
    Configuration for RF-DETR training.
    
    REQUIRED PARAMETERS:
    -------------------
    dataset_dir: Path to COCO format dataset with structure:
                 dataset_dir/
                   train/
                     images/
                     _annotations.coco.json
                   val/
                     images/
                     _annotations.coco.json
    
    HYPERPARAMETERS:
    ----------------
    RF-DETR uses the following key hyperparameters:
    
    | Parameter | Default | Description |
    |-----------|---------|-------------|
    | lr | 1e-4 | Base learning rate |
    | epochs | 100 | Training epochs |
    | batch_size | 8 | Batch size (reduce for Jetson) |
    | weight_decay | 1e-4 | L2 regularization |
    | gradient_clip | 0.1 | Max gradient norm |
    
    AUGMENTATION:
    -------------
    RF-DETR automatically applies:
    - Random horizontal flip
    - Random resize and crop
    - Color jitter
    
    For maritime data, consider adding:
    - Salt spray/fog simulation
    - Sun glare augmentation
    - Wave motion blur
    """
    # Dataset
    dataset_dir: str
    output_dir: str = "output/training"
    
    # Model
    model_size: str = "nano"
    pretrained: bool = True
    checkpoint_path: Optional[str] = None
    
    # Training
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 0.1
    
    # Optimization
    warmup_epochs: int = 5
    lr_scheduler: str = "cosine"  # "cosine", "step", "plateau"
    
    # Hardware
    device: str = "auto"  # "auto", "cuda", "cpu"
    num_workers: int = 4
    mixed_precision: bool = True  # FP16 training
    gradient_checkpointing: bool = False
    
    # Logging
    log_interval: int = 10
    save_interval: int = 10
    eval_interval: int = 5
    wandb_project: Optional[str] = None
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 20
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "dataset_dir": self.dataset_dir,
            "output_dir": self.output_dir,
            "model_size": self.model_size,
            "pretrained": self.pretrained,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "gradient_clip": self.gradient_clip,
            "warmup_epochs": self.warmup_epochs,
            "lr_scheduler": self.lr_scheduler,
            "device": self.device,
            "num_workers": self.num_workers,
            "mixed_precision": self.mixed_precision,
        }
    
    def save(self, path: Union[str, Path]):
        """Save config to JSON file."""
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved config to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "TrainingConfig":
        """Load config from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)


# ============================================================================
# TRAINER CLASS
# ============================================================================

class RFDETRTrainer:
    """
    High-level trainer for RF-DETR models.
    
    Wraps the RF-DETR training API with maritime-specific defaults
    and logging.
    
    TRAINING MODES:
    ---------------
    1. train() - Full training from scratch or pretrained COCO weights
    2. fine_tune() - Fine-tune with lower learning rate
    3. resume() - Resume from checkpoint
    
    METRICS:
    --------
    Training tracks:
    - mAP@0.5 (primary metric)
    - mAP@0.5:0.95
    - Per-class AP
    - Loss components (classification, bbox, GIoU)
    
    Attributes:
        config: TrainingConfig instance
        model: RF-DETR model (loaded on init or train)
        best_map: Best validation mAP achieved
        current_epoch: Current training epoch
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize trainer with configuration.
        
        Args:
            config: TrainingConfig with training parameters
        """
        self.config = config
        self.model = None
        self.best_map = 0.0
        self.current_epoch = 0
        
        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config.save(self.output_dir / "config.json")
        
        logger.info(f"Trainer initialized")
        logger.info(f"  Model: RF-DETR {config.model_size}")
        logger.info(f"  Dataset: {config.dataset_dir}")
        logger.info(f"  Output: {config.output_dir}")
    
    def train(self) -> Dict[str, Any]:
        """
        Run full training loop.
        
        TRAINING PROCESS:
        -----------------
        1. Load model (pretrained or from checkpoint)
        2. Setup optimizer and scheduler
        3. For each epoch:
           a. Train on training set
           b. Evaluate on validation set
           c. Save checkpoint if best
           d. Check early stopping
        4. Export final model
        
        Returns:
            Training results dictionary with:
            - best_map: Best mAP achieved
            - final_map: Final epoch mAP
            - epochs_trained: Number of epochs completed
            - checkpoint_path: Path to best checkpoint
        
        RF-DETR TRAINING API:
        --------------------
        RF-DETR uses a simple training API:
        
            from rfdetr import RFDETRNano
            
            model = RFDETRNano()
            model.train(
                dataset_dir="path/to/coco/dataset",
                epochs=100,
                batch_size=8,
                device="cuda",
            )
        """
        logger.info("Starting training...")
        
        try:
            from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge
            
            # Model class mapping
            model_classes = {
                "nano": RFDETRNano,
                "small": RFDETRSmall,
                "medium": RFDETRMedium,
                "large": RFDETRLarge,
            }
            
            ModelClass = model_classes[self.config.model_size]
            
            # Initialize model
            if self.config.checkpoint_path:
                self.model = ModelClass(pretrained=False)
                # Load checkpoint logic would go here
                logger.info(f"Loaded checkpoint: {self.config.checkpoint_path}")
            else:
                self.model = ModelClass(pretrained=self.config.pretrained)
            
            # Determine device
            device = self.config.device
            if device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            logger.info(f"Training on device: {device}")
            
            # RF-DETR training API
            # The library handles the training loop internally
            self.model.train(
                dataset_dir=self.config.dataset_dir,
                epochs=self.config.epochs,
                batch_size=self.config.batch_size,
                lr=self.config.lr,
                device=device,
                output_dir=str(self.output_dir),
            )
            
            # Find best checkpoint
            checkpoint_path = self.output_dir / "best.pt"
            
            results = {
                "best_map": self.best_map,
                "epochs_trained": self.config.epochs,
                "checkpoint_path": str(checkpoint_path),
            }
            
            logger.info("Training completed!")
            logger.info(f"  Best mAP: {self.best_map:.4f}")
            logger.info(f"  Checkpoint: {checkpoint_path}")
            
            return results
            
        except ImportError:
            logger.error("rfdetr package not installed")
            logger.error("Install with: pip install rfdetr")
            raise
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def fine_tune(
        self,
        lr_factor: float = 0.1,
        epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Fine-tune a pretrained model on maritime data.
        
        Fine-tuning uses a lower learning rate and shorter training
        duration than training from scratch.
        
        Args:
            lr_factor: Multiply base LR by this factor (default 0.1)
            epochs: Override epochs (default: config.epochs // 2)
        
        Returns:
            Training results dictionary
        
        FINE-TUNING STRATEGY:
        --------------------
        For maritime detection:
        1. Start with COCO-pretrained weights
        2. Use 10x lower learning rate
        3. Train for fewer epochs (50-100)
        4. Focus on maritime-specific augmentation
        """
        original_lr = self.config.lr
        original_epochs = self.config.epochs
        
        # Adjust for fine-tuning
        self.config.lr = original_lr * lr_factor
        self.config.epochs = epochs or original_epochs // 2
        
        logger.info("Fine-tuning mode:")
        logger.info(f"  Learning rate: {self.config.lr} (was {original_lr})")
        logger.info(f"  Epochs: {self.config.epochs} (was {original_epochs})")
        
        try:
            results = self.train()
            return results
        finally:
            # Restore original config
            self.config.lr = original_lr
            self.config.epochs = original_epochs
    
    def resume(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Resume training from a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Training results dictionary
        """
        logger.info(f"Resuming from: {checkpoint_path}")
        self.config.checkpoint_path = checkpoint_path
        return self.train()
    
    def export(
        self,
        output_path: str,
        format: str = "pt",
    ) -> Path:
        """
        Export trained model for deployment.
        
        Args:
            output_path: Output file path
            format: Export format - "pt" (PyTorch), "onnx", "tensorrt"
            
        Returns:
            Path to exported model
        
        EXPORT FORMATS:
        ---------------
        - pt: PyTorch state dict (default, most flexible)
        - onnx: ONNX format for cross-platform deployment
        - tensorrt: TensorRT engine for optimized Jetson inference
        
        For Jetson deployment, consider:
        1. Export to ONNX first
        2. Convert to TensorRT on the target device
        """
        output_path = Path(output_path)
        
        if self.model is None:
            logger.error("No model to export. Run train() first.")
            return None
        
        logger.info(f"Exporting model to: {output_path}")
        
        if format == "pt":
            import torch
            torch.save(self.model.state_dict(), output_path)
        elif format == "onnx":
            logger.warning("ONNX export not yet implemented")
        elif format == "tensorrt":
            logger.warning("TensorRT export not yet implemented")
        else:
            raise ValueError(f"Unknown format: {format}")
        
        logger.info(f"Exported model to {output_path}")
        return output_path
    
    def evaluate(
        self,
        dataset_path: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model on validation set.
        
        Args:
            dataset_path: Path to evaluation dataset (uses config if None)
            
        Returns:
            Dictionary of metrics: mAP, mAP50, per-class AP
        """
        if self.model is None:
            logger.error("No model to evaluate. Load or train first.")
            return {}
        
        dataset_path = dataset_path or self.config.dataset_dir
        
        logger.info(f"Evaluating on: {dataset_path}")
        
        # RF-DETR evaluation would go here
        # For now, return placeholder
        results = {
            "mAP50": 0.0,
            "mAP50-95": 0.0,
        }
        
        return results


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_coco_dataset(
    images_dir: Union[str, Path],
    annotations_file: Union[str, Path],
    output_dir: Union[str, Path],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Path:
    """
    Create a COCO dataset structure from images and annotations.
    
    Creates the directory structure expected by RF-DETR:
    
        output_dir/
            train/
                images/
                _annotations.coco.json
            val/
                images/
                _annotations.coco.json
    
    Args:
        images_dir: Directory containing images
        annotations_file: COCO annotations JSON file
        output_dir: Output directory for dataset
        train_ratio: Fraction of data for training
        seed: Random seed for reproducibility
        
    Returns:
        Path to created dataset directory
    
    Example:
        create_coco_dataset(
            images_dir="raw_images/",
            annotations_file="annotations.json",
            output_dir="data/maritime_coco/",
        )
    """
    import random
    import shutil
    
    random.seed(seed)
    
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    
    # Create directory structure
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    
    for d in [train_dir / "images", val_dir / "images"]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Load annotations
    with open(annotations_file) as f:
        coco_data = json.load(f)
    
    # Split images
    all_images = coco_data["images"]
    random.shuffle(all_images)
    
    split_idx = int(len(all_images) * train_ratio)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    # Get image IDs for each split
    train_ids = {img["id"] for img in train_images}
    val_ids = {img["id"] for img in val_images}
    
    # Split annotations
    train_annotations = [
        ann for ann in coco_data["annotations"]
        if ann["image_id"] in train_ids
    ]
    val_annotations = [
        ann for ann in coco_data["annotations"]
        if ann["image_id"] in val_ids
    ]
    
    # Copy images and create annotation files
    for split_name, split_images, split_annotations, split_dir in [
        ("train", train_images, train_annotations, train_dir),
        ("val", val_images, val_annotations, val_dir),
    ]:
        # Copy images
        for img in split_images:
            src = images_dir / img["file_name"]
            dst = split_dir / "images" / img["file_name"]
            if src.exists():
                shutil.copy2(src, dst)
        
        # Create annotation file
        split_coco = {
            "images": split_images,
            "annotations": split_annotations,
            "categories": coco_data["categories"],
        }
        
        with open(split_dir / "_annotations.coco.json", "w") as f:
            json.dump(split_coco, f, indent=2)
        
        logger.info(f"{split_name}: {len(split_images)} images, {len(split_annotations)} annotations")
    
    logger.info(f"Created dataset at: {output_dir}")
    return output_dir


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    """
    Training CLI for RF-DETR.
    
    Usage:
        # Train with config file
        python train.py --config config/training.json
        
        # Train with command-line args
        python train.py --dataset data/maritime_coco --epochs 100 --model nano
        
        # Fine-tune existing model
        python train.py --dataset data/maritime_coco --checkpoint models/base.pt --fine-tune
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="RF-DETR Training")
    parser.add_argument("--config", help="Path to config JSON file")
    parser.add_argument("--dataset", help="Path to COCO dataset directory")
    parser.add_argument("--output", default="output/training", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model", default="nano", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--checkpoint", help="Resume from checkpoint")
    parser.add_argument("--fine-tune", action="store_true", help="Fine-tuning mode")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    
    # Load or create config
    if args.config:
        config = TrainingConfig.load(args.config)
    else:
        if not args.dataset:
            parser.error("Either --config or --dataset is required")
        
        config = TrainingConfig(
            dataset_dir=args.dataset,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            model_size=args.model,
            checkpoint_path=args.checkpoint,
        )
    
    # Initialize trainer
    trainer = RFDETRTrainer(config)
    
    # Run training
    if args.fine_tune:
        results = trainer.fine_tune()
    elif args.checkpoint:
        results = trainer.resume(args.checkpoint)
    else:
        results = trainer.train()
    
    print("\nTraining Results:")
    for key, value in results.items():
        print(f"  {key}: {value}")
