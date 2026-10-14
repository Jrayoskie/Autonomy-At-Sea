import os
import random
import string
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import torch.optim as optim
import numpy as np

# config imports for global config parameters
from src.utils.colors import *
from src.utils import dice_coefficient, iou_score, BCEDiceLoss
from src.config import (
    get_transforms, get_loss_config,
    TRAINING_PARAMS, LOSS_PARAMS, DATA_PARAMS
)
from src.utils.plot import plot_training_results
from dataset import WaterSegmentationDataset

def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet for water segmentation using SMP")
    parser.add_argument('--data_dir', type=str, default='/data/shared/autosailor/annotated_images', help='Path to data directory containing images/ and masks/ subdirectories')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--checkpoint_dir', type=str, default='/data/shared/autosailor/checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--encoder', type=str, default='resnet34', help='Encoder backbone for UNet')
    return parser.parse_args()

def create_dataloaders(args, train_transform, val_transform):
    # Get list of all image files
    image_dir = os.path.join(args.data_dir, "images")
    all_images = os.listdir(image_dir)

    # Split into train and validation
    np.random.seed(42)
    np.random.shuffle(all_images)
    split_idx = int(len(all_images) * (1 - args.val_split))
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]

    # Create custom dataset subsets
    train_dataset = WaterSegmentationDataset(
        image_dir=image_dir,
        mask_dir=os.path.join(args.data_dir, "masks"),
        transform=train_transform
    )
    train_dataset.images = train_images

    val_dataset = WaterSegmentationDataset(
        image_dir=image_dir,
        mask_dir=os.path.join(args.data_dir, "masks"),
        transform=val_transform
    )
    val_dataset.images = val_images

    # Create data loaders using configuration parameters
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=DATA_PARAMS['shuffle'],
        num_workers=DATA_PARAMS['num_workers'],
        pin_memory=DATA_PARAMS['pin_memory']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Don't shuffle validation data
        num_workers=DATA_PARAMS['num_workers'],
        pin_memory=DATA_PARAMS['pin_memory']
    )

    return train_loader, val_loader

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0

    for batch in tqdm(loader, desc="Training"):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0
    dice_scores = []
    iou_scores = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)

            # Apply sigmoid to get the probability map
            pred = torch.sigmoid(outputs)
            # Convert to binary predictions
            pred = (pred > 0.5).float()

            # Calculate metrics
            dice = dice_coefficient(pred, masks)
            iou = iou_score(pred, masks)

            val_loss += loss.item()
            dice_scores.append(dice)
            iou_scores.append(iou)

    avg_val_loss = val_loss / len(loader)
    avg_dice = np.mean(dice_scores)
    avg_iou = np.mean(iou_scores)

    return avg_val_loss, avg_dice, avg_iou

def create_checkpoint_dir(model_type, batch_size, epochs, checkpoint_dir, session_id):
    # determines subdirectory location and label, nested within the passed main checkpoints arg
    saved_dir = os.path.join(checkpoint_dir, f"{session_id}_{model_type}_{batch_size}_{epochs}")

    # Create main session directory
    os.makedirs(saved_dir, exist_ok=True)
    print(f"{MAGENTA}Created checkpoint directory: {saved_dir}{RESET}")

    # Create a training_results directory for outputs from training
    training_dir = os.path.join(saved_dir, "training_results")
    training_plots_dir = os.path.join(training_dir, "plots")

    # Create an eval directory explicitly for evaluate.py test results
    eval_dir = os.path.join(saved_dir, "eval")
    eval_plots_dir = os.path.join(eval_dir, "plots")
    eval_masks_dir = os.path.join(eval_dir, "masks")

    # Make all directories
    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(training_plots_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(eval_plots_dir, exist_ok=True)
    os.makedirs(eval_masks_dir, exist_ok=True)

    print(f"{MAGENTA}Created directory structure for training results and evaluation outputs{RESET}")

    # Return directory structure
    return {
        "checkpoint_dir": saved_dir,
        "training_dir": training_dir,
        "training_plots_dir": training_plots_dir,
        "eval_dir": eval_dir,
        "eval_plots_dir": eval_plots_dir,
        "eval_masks_dir": eval_masks_dir
    }

def save_checkpoint(model, optimizer, scheduler, batch_size, epoch, loss, dice, iou, checkpoint_dir, session_id, model_type):
    # Save the checkpoint in the given directory
    checkpoint_path = os.path.join(checkpoint_dir, f'{model_type}_{session_id}_epoch_{epoch}.pth')

    torch.save({
        'epoch': epoch,
        'batch_size': batch_size,
        'scheduler_state_dict': scheduler.state_dict(),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'dice': dice,
        'iou': iou
    }, checkpoint_path)

    print(f"{BRIGHT_BLUE}Checkpoint saved to {checkpoint_path}{RESET}")


def main():
    # Parse arguments
    args = parse_args()

    # Set device
    device = torch.device(args.device)
    print(f"{CYAN}Using device: {device}{RESET}")

    # Generate Session ID
    session_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=4))
    print(f"{YELLOW}Session identifier: {session_id}{RESET}")

    # Create transforms and dataloaders
    train_transform, val_transform = get_transforms()
    train_loader, val_loader = create_dataloaders(args, train_transform, val_transform)

    print(f"{BRIGHT_GREEN}Training on {len(train_loader.dataset)} samples, validating on {len(val_loader.dataset)} samples{RESET}")

    # Initialize SMP UNet model
    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None  # We'll apply sigmoid during loss calculation
    ).to(device)

    print(f"{BRIGHT_CYAN}Model initialized: UNet with {args.encoder} encoder (ImageNet weights){RESET}")

    # Get loss configuration
    loss_config = get_loss_config()
    criterion = BCEDiceLoss(
        dice_weight=loss_config['dice_weight'],
        bce_weight=loss_config['bce_weight']
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=0)

    # Create checkpoint directory for this session
    model_type = f"SMP_UNET_{args.encoder}"
    dirs = create_checkpoint_dir(model_type, args.batch_size, args.epochs, args.checkpoint_dir, session_id)

    # Training loop
    train_losses = []
    val_losses = []
    dice_scores = []
    iou_scores = []

    best_dice = 0.0
    last_checkpoint_path = None

    for epoch in range(1, args.epochs + 1):
        print(f"{GREEN}\nEpoch {epoch}/{args.epochs}")

        # Train for one epoch
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        # Validate
        val_loss, dice, iou = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        dice_scores.append(dice)
        iou_scores.append(iou)

        # Update scheduler after validation
        scheduler.step(val_loss)

        # Print metrics
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Dice: {dice:.4f}, IoU: {iou:.4f}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        # Save checkpoint if best model
        if dice > best_dice:
            best_dice = dice

            # Delete previous checkpoint if it exists
            if last_checkpoint_path and os.path.exists(last_checkpoint_path):
                os.remove(last_checkpoint_path)

            # Save new best
            checkpoint_path = os.path.join(dirs["checkpoint_dir"], f'{model_type}_{session_id}_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, scheduler, args.batch_size, epoch, val_loss, dice, iou, dirs["checkpoint_dir"], session_id, model_type)
            last_checkpoint_path = checkpoint_path

    # Save training metrics
    metrics_path = os.path.join(dirs["training_dir"], "training_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Final Training Loss: {train_losses[-1]:.6f}\n")
        f.write(f"Final Validation Loss: {val_losses[-1]:.6f}\n")
        f.write(f"Best Dice Coefficient: {best_dice:.6f}\n")
        f.write(f"Final IoU Score: {iou_scores[-1]:.6f}\n")

    # Plot training graphs
    plot_training_results(train_losses, val_losses, dice_scores, iou_scores, dirs["training_plots_dir"])
    print(f"Training plots saved to {dirs['training_plots_dir']}")
    print(f"Training metrics saved to {metrics_path}")

    print("Training completed!")

if __name__ == "__main__":
    main()