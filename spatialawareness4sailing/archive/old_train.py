from curses import pair_content
import os
import random
import string
import torch
import torch.nn as nn

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import torch.optim as optim
import numpy as np
from datetime import datetime

# config imports for global config parameters
from src.models import UNet
from src.utils import dice_coefficient, iou_score, BCEDiceLoss
from src.config import (
    get_transforms, get_unet_config, get_loss_config,
    UNET_PARAMS, TRAINING_PARAMS, LOSS_PARAMS, DATA_PARAMS, IMG_HEIGHT, IMG_WIDTH
)
from src.utils.plot import plot_training_results
from dataset import WaterSegmentationDataset

def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet for water segmentation")
    parser.add_argument('--data_dir', type=str, default='/data/shared/autosailor/annotated_images', help='Path to data directory')
    parser.add_argument('--image_dir', type=str, default='images', help='Image directory name')
    parser.add_argument('--mask_dir', type=str, default='masks', help='Mask directory name')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--checkpoint_dir', type=str, default='/data/shared/autosailor/checkpoints', help='Directory to save checkpoints') # specify the main directory to store model subdirectories
    parser.add_argument('--img_height', type=int, default=IMG_HEIGHT, help='Image height after resize (defaults to config value)')
    parser.add_argument('--img_width', type=int, default=IMG_WIDTH, help='Image width after resize (defaults to config value)')
    parser.add_argument('--plot_output_dir', type=str, default=None, help='Optional directory to save training plots')

    return parser.parse_args()

def create_dataloaders(args, train_transform, val_transform):
    # Get list of all image files
    image_dir = os.path.join(args.data_dir, args.image_dir)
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
        mask_dir=os.path.join(args.data_dir, args.mask_dir),
        transform=train_transform
    )
    train_dataset.images = train_images

    val_dataset = WaterSegmentationDataset(
        image_dir=image_dir,
        mask_dir=os.path.join(args.data_dir, args.mask_dir),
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
    batch_count = 0

    for batch in tqdm(loader, desc="Training"):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        # Debug shapes for first batch
        if batch_count == 0:
            print(f"Training - Image shape: {images.shape}, Mask shape: {masks.shape}")

        # Forward pass
        optimizer.zero_grad()
        try:
            outputs = model(images)

            # Debug output shape for first batch
            if batch_count == 0:
                print(f"Output shape: {outputs.shape}")
                batch_count += 1

            loss = criterion(outputs, masks)

            # Backward pass
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        except RuntimeError as e:
            print(f"Error during training: {e}")
            print(f"Image shape: {images.shape}, Mask shape: {masks.shape}")
            if 'outputs' in locals():
                print(f"Output shape: {outputs.shape}")
            raise e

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

            try:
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

            except RuntimeError as e:
                print(f"Error during validation: {e}")
                print(f"Image shape: {images.shape}, Mask shape: {masks.shape}")
                if 'outputs' in locals():
                    print(f"Output shape: {outputs.shape}")
                raise e

    avg_val_loss = val_loss / len(loader)
    avg_dice = np.mean(dice_scores)
    avg_iou = np.mean(iou_scores)

    return avg_val_loss, avg_dice, avg_iou

def create_checkpoint_dir(model, batch_size, epochs, checkpoint_dir, session_id):

    # determines subdirectory location and label, nested within the passed main checkpoints arg
    saved_dir = os.path.join(checkpoint_dir, f"{session_id}_{model}_{batch_size}_{epochs}")

    os.makedirs(saved_dir, exist_ok=True)
    print(f"Created checkpoint directory: {saved_dir}")
    # this will return the new checkpoint_dir to be used in main
    return saved_dir

def save_checkpoint(model, optimizer, scheduler, batch_size, epoch, loss, dice, iou, checkpoint_dir, session_id):
    # Save the checkpoint in the given directory
    checkpoint_path = os.path.join(checkpoint_dir, f'unet_{session_id}_epoch_{epoch}.pth')

    torch.save({
        'epoch': epoch,
        'batch_size': batch_size,
        'scheduler_state_dict': scheduler.state_dict(), # saving scheduler state
        'model_state_dict': model.state_dict(), # this is the model
        'optimizer_state_dict': optimizer.state_dict(), # this is also important
        'loss': loss,
        'dice': dice,
        'iou': iou
    }, checkpoint_path)

    print(f"Checkpoint saved to {checkpoint_path}")

def main():
    # Parse arguments
    args = parse_args()

    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Generate Session ID
    session_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=4))
    print(f"Session identifier: {session_id}")

    # Create transforms and dataloaders
    # Use global defaults from transforms_config.py
    train_transform, val_transform = get_transforms()
    train_loader, val_loader = create_dataloaders(args, train_transform, val_transform)

    print(f"Training on {len(train_loader.dataset)} samples, validating on {len(val_loader.dataset)} samples")

    # Get model configuration
    model_config = get_unet_config({
        'n_channels': 3,
        'n_classes': 1,
        'bilinear': True
    })

    # Initialize model, loss and optimizer
    model = UNet(**model_config).to(device)

    # Print model summary (for debugging)
    print(f"Model initialized. Input channels: {model_config['n_channels']}, Output classes: {model_config['n_classes']}")

    # Get loss configuration
    loss_config = get_loss_config()
    criterion = BCEDiceLoss(
        dice_weight=loss_config['dice_weight'],
        bce_weight=loss_config['bce_weight']
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=0)

    # create the checkpoint directory for this session
    checkpoint_dir = create_checkpoint_dir("UNET", args.batch_size, args.epochs, args.checkpoint_dir, session_id)

    # Training loop
    train_losses = []
    val_losses = []
    dice_scores = []
    iou_scores = []

    best_dice = 0.0

    last_checkpoint_path = None

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        # Train for one epoch
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        # Validate
        val_loss, dice, iou = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        dice_scores.append(dice)
        iou_scores.append(iou)

        # update schedular after validation
        scheduler.step(val_loss)

        # Print metrics
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Dice: {dice:.4f}, IoU: {iou:.4f}")

        # Save checkpoint if best model
        if dice > best_dice:
            best_dice = dice

            # Delete previous checkpoint if it exists
            if last_checkpoint_path and os.path.exists(last_checkpoint_path):
                os.remove(last_checkpoint_path)

            # Save new best
            checkpoint_path = os.path.join(checkpoint_dir, f'unet_{session_id}_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, scheduler, args.batch_size, epoch, val_loss, dice, iou, checkpoint_dir, session_id)
            last_checkpoint_path = checkpoint_path

    # Set output directory for plots
    plot_dir = args.plot_output_dir if args.plot_output_dir else checkpoint_dir

    # Plot training graphs
    plot_training_results(train_losses, val_losses, dice_scores, iou_scores, plot_dir)

    print("Training completed!")

if __name__ == "__main__":
    main()