import os
import torch
import argparse
import numpy as np
import segmentation_models_pytorch as smp
from tqdm import tqdm
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from src.utils import dice_coefficient, iou_score, BCEDiceLoss
from src.config import IMG_HEIGHT, IMG_WIDTH, DATA_PARAMS
from dataset import WaterSegmentationDataset

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model on test set")
    parser.add_argument('--test_dir', type=str, default='/data/shared/autosailor/test_set', help='Path to test data directory')
    parser.add_argument('--image_dir', type=str, default='images', help='Image directory name')
    parser.add_argument('--mask_dir', type=str, default='masks', help='Mask directory name')
    parser.add_argument('--checkpoint_dir', type=str, default='/data/shared/autosailor/checkpoints', help='Directory containing model checkpoints')
    parser.add_argument('--session_id', type=str, required=True, help='Session ID of the trained model to evaluate')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save evaluation results. Defaults to checkpoint_dir/session_id/eval')
    parser.add_argument('--visualize', action='store_true', help='Visualize predictions on test images')
    parser.add_argument('--num_visualizations', type=int, default=5, help='Number of predictions to visualize')
    return parser.parse_args()

def find_last_checkpoint(checkpoint_dir, session_id):
    """Find the most recent checkpoint for the given session ID"""

    # First, look for session directories that start with the session ID
    all_dirs = [d for d in os.listdir(checkpoint_dir)
                if os.path.isdir(os.path.join(checkpoint_dir, d)) and d.startswith(session_id)]

    if all_dirs:
        # Found directory(ies) with matching session ID
        session_dir = os.path.join(checkpoint_dir, all_dirs[0])
        print(f"Found session directory: {session_dir}")

        # Look for checkpoint files in this directory
        checkpoint_files = [f for f in os.listdir(session_dir) if f.endswith('.pth')]

        if checkpoint_files:
            # Extract epoch numbers and find the highest
            try:
                epochs = [int(f.split('_epoch_')[1].split('.')[0]) for f in checkpoint_files]
                max_epoch = max(epochs)
                latest_file = [f for f in checkpoint_files if f"_epoch_{max_epoch}" in f][0]
                return os.path.join(session_dir, latest_file)
            except (ValueError, IndexError):
                # If parsing fails, return the first checkpoint file
                return os.path.join(session_dir, checkpoint_files[0])

    # If no directory found or no checkpoints in the directory,
    # look for files directly in the checkpoint directory that match the session ID
    checkpoint_files = [f for f in os.listdir(checkpoint_dir)
                        if f.endswith('.pth') and session_id in f]

    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint files found for session ID '{session_id}' in {checkpoint_dir}")

    # Find the latest epoch
    try:
        epochs = [int(f.split('_epoch_')[1].split('.')[0]) for f in checkpoint_files]
        max_epoch = max(epochs)
        latest_file = [f for f in checkpoint_files if f"_epoch_{max_epoch}" in f][0]
        return os.path.join(checkpoint_dir, latest_file)
    except (ValueError, IndexError):
        # If parsing fails, return the first checkpoint file
        return os.path.join(checkpoint_dir, checkpoint_files[0])

def load_model(checkpoint_path, device):
    """Load model from checkpoint"""
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract encoder name from checkpoint filename or use default
    model_type = os.path.basename(checkpoint_path)
    if '_SMP_UNET_' in model_type:
        encoder = model_type.split('_SMP_UNET_')[1].split('_')[0]
    else:
        encoder = 'resnet34'  # Default encoder

    # Initialize model
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,  # Don't use pretrained weights for evaluation
        in_channels=3,
        classes=1,
        activation=None
    ).to(device)

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, checkpoint

def create_test_dataloader(args):
    """Create dataloader for test dataset"""
    # Create dataset
    test_image_dir = os.path.join(args.test_dir, args.image_dir)
    test_mask_dir = os.path.join(args.test_dir, args.mask_dir)

    test_dataset = WaterSegmentationDataset(
        image_dir=test_image_dir,
        mask_dir=test_mask_dir,
        transform=None  # Use default normalization only
    )

    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=DATA_PARAMS['num_workers'],
        pin_memory=DATA_PARAMS['pin_memory']
    )

    return test_loader

def evaluate(model, dataloader, device):
    """Evaluate model on dataset"""
    model.eval()
    dice_scores = []
    iou_scores = []

    # For visualization
    images_to_visualize = []
    masks_to_visualize = []
    preds_to_visualize = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)

            # Forward pass
            outputs = model(images)

            # Apply sigmoid to get probability map
            pred = torch.sigmoid(outputs)
            # Convert to binary predictions
            pred_binary = (pred > 0.5).float()

            # Calculate metrics
            dice = dice_coefficient(pred_binary, masks)
            iou = iou_score(pred_binary, masks)

            dice_scores.append(dice)
            iou_scores.append(iou)

            # Store some examples for visualization
            if len(images_to_visualize) < args.num_visualizations:
                for i in range(min(images.size(0), args.num_visualizations - len(images_to_visualize))):
                    images_to_visualize.append(images[i].cpu())
                    masks_to_visualize.append(masks[i].cpu())
                    preds_to_visualize.append(pred_binary[i].cpu())

    avg_dice = np.mean(dice_scores)
    avg_iou = np.mean(iou_scores)

    return avg_dice, avg_iou, images_to_visualize, masks_to_visualize, preds_to_visualize

def visualize_predictions(images, masks, preds, output_dir):
    """Visualize and save model predictions"""
    os.makedirs(output_dir, exist_ok=True)

    for i, (image, mask, pred) in enumerate(zip(images, masks, preds)):
        # Convert from tensor to numpy
        image = image.permute(1, 2, 0).numpy()
        mask = mask.permute(1, 2, 0).numpy()
        pred = pred.permute(1, 2, 0).numpy()

        # Denormalize image (assuming ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = image * std + mean
        image = np.clip(image, 0, 1)

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot image
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # Plot ground truth mask
        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Ground Truth Mask")
        axes[1].axis("off")

        # Plot prediction
        axes[2].imshow(pred, cmap="gray")
        axes[2].set_title("Model Prediction")
        axes[2].axis("off")

        # Save figure
        fig.tight_layout()
        plt.savefig(os.path.join(output_dir, f"prediction_{i}.png"), bbox_inches="tight")
        plt.close(fig)

def main():
    global args
    torch.serialization.add_safe_globals(['numpy._core.multiarray.scalar'])

    args = parse_args()

    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Find last checkpoint file
    checkpoint_path = find_last_checkpoint(args.checkpoint_dir, args.session_id)
    print(f"Using checkpoint: {checkpoint_path}")

    # Create output directory if not specified
    if args.output_dir is None:
        args.output_dir = os.path.join(args.checkpoint_dir, args.session_id, 'eval')
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model, checkpoint = load_model(checkpoint_path, device)
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")

    # Create test dataloader
    test_loader = create_test_dataloader(args)
    print(f"Evaluating on {len(test_loader.dataset)} test images")

    # Evaluate model
    avg_dice, avg_iou, images, masks, preds = evaluate(model, test_loader, device)

    # Print and save results
    print(f"Test Dice Coefficient: {avg_dice:.4f}")
    print(f"Test IoU Score: {avg_iou:.4f}")

    # Save results
    with open(os.path.join(args.output_dir, "results.txt"), "w") as f:
        f.write(f"Test Dice Coefficient: {avg_dice:.4f}\n")
        f.write(f"Test IoU Score: {avg_iou:.4f}\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        if 'epoch' in checkpoint:
            f.write(f"Epoch: {checkpoint['epoch']}\n")
        if 'batch_size' in checkpoint:
            f.write(f"Batch Size: {checkpoint['batch_size']}\n")

    # Visualize predictions if requested
    if args.visualize and images:
        vis_dir = os.path.join(args.output_dir, "visualizations")
        visualize_predictions(images, masks, preds, vis_dir)
        print(f"Saved visualizations to {vis_dir}")

if __name__ == "__main__":
    main()