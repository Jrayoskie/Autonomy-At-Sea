import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import segmentation_models_pytorch as smp
import random

'''
View how to use on the README.md
'''

def find_latest_checkpoint(session_id=None, model_path=None):
    """
    Find checkpoint either by session ID or direct model path
    session_id: ID to search for in checkpoints directory
    model_path: Direct path to model file or directory containing model
    """
    if model_path is not None and model_path.endswith('.pth') and os.path.isfile(model_path):
        return model_path

    # Set base checkpoint directory
    checkpoint_dir = '/data/shared/autosailor/checkpoints'
    
    if session_id is None and (model_path is None or model_path == '/data/shared/autosailor/checkpoints'):
        raise ValueError("Session ID must be provided when model path is not specified")

    # If session_id is provided, construct the paths
    if session_id is not None:
        # Path to the eval directory containing results.txt
        eval_dir = os.path.join(checkpoint_dir, session_id, 'eval')
        results_file = os.path.join(eval_dir, 'results.txt')
        
        if not os.path.exists(results_file):
            raise ValueError(f'No results.txt found in eval directory: {eval_dir}')
        
        # Read checkpoint path from results.txt
        with open(results_file, 'r') as f:
            for line in f:
                if line.startswith('Checkpoint:'):
                    checkpoint_path = line.split('Checkpoint:')[1].strip()
                    # The checkpoint should be in a directory like 8bib_SMP_UNET_resnet34_8_50
                    if os.path.exists(checkpoint_path):
                        return checkpoint_path
                    else:
                        # Try to find the checkpoint in the expected directory structure
                        model_dir = os.path.join(checkpoint_dir, f"{session_id}_SMP_UNET_resnet34_8_50")
                        if os.path.exists(model_dir):
                            checkpoint_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
                            if checkpoint_files:
                                return os.path.join(model_dir, checkpoint_files[0])
        
        raise ValueError(f'No valid checkpoint path found in results.txt or expected directory structure')

    raise ValueError("Unable to find checkpoint with provided parameters")

def load_model(checkpoint_path, device):
    # Initialize SMP UNet model with ResNet34 encoder
    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights=None,  # Changed from 'imagenet' to None to skip pretrained weights
        in_channels=3,
        classes=1,
        activation=None  # We'll apply sigmoid during inference
    ).to(device)
    
    # Load checkpoint with better error handling
    try:
        print(f"Attempting to load checkpoint from: {checkpoint_path}")
        # Use context manager for safe globals and set weights_only=False
        with torch.serialization.safe_globals(['numpy._core.multiarray.scalar']):
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        print("Checkpoint loaded successfully")
        
        # Print model state dictionary keys
        print("\nModel State Dictionary Keys:")
        for key in checkpoint['model_state_dict'].keys():
            print(f"- {key}")
        print("\n")
        
        # Print checkpoint information
        print(f"Checkpoint Info:")
        print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"Batch Size: {checkpoint.get('batch_size', 'N/A')}")
        print(f"Loss: {checkpoint.get('loss', 'N/A'):.4f}")
        print(f"Dice Score: {checkpoint.get('dice', 'N/A'):.4f}")
        print(f"IoU Score: {checkpoint.get('iou', 'N/A'):.4f}")
        
        # Load model state dictionary
        if 'model_state_dict' not in checkpoint:
            raise ValueError("Checkpoint does not contain model state dictionary")
        
        # Remove 'module.' prefix from state dict keys if present
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v  # Remove 'module.' prefix
            else:
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict)
        print("Model state dictionary loaded successfully")
        
        model.eval()
        return model
        
    except Exception as e:
        print(f"Error loading checkpoint: {str(e)}")
        raise

def process_image(image_path, transform):
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    input_tensor = transform(image).unsqueeze(0)
    return input_tensor, image

def get_transform(img_height=512, img_width=1024):
    return transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
    ])

def create_overlay(image, mask, alpha=0.5):
    """
    Create an overlay of the mask on the image
    """
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
        image = np.transpose(image, (1, 2, 0))  # CHW -> HWC
        image = (image * 255).astype(np.uint8)

    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
        # Ensure mask has the same spatial dimensions as image
        mask = mask.squeeze()  # Remove any extra dimensions

    # Create RGB mask (same size as image)
    mask_rgb = np.zeros_like(image)
    mask_rgb[mask > 0.5] = [255, 0, 0]  # Red color for mask

    # Blend the images
    overlay = Image.fromarray(image).convert('RGBA')
    mask_overlay = Image.fromarray(mask_rgb).convert('RGBA')

    # Create the composite
    composite = Image.blend(overlay, mask_overlay, alpha)
    return composite  # Correct indentation

def create_comparison_visualization(image, ground_truth, prediction, output_path):
    """
    Create and save a comparison visualization between ground truth and prediction
    """
    # Convert tensors to numpy arrays if needed
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
        image = np.transpose(image, (1, 2, 0))
    if isinstance(ground_truth, torch.Tensor):
        ground_truth = ground_truth.squeeze().cpu().numpy()
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.squeeze().cpu().numpy()

    # Create RGB visualization mask
    result_mask = np.zeros((*ground_truth.shape, 3))
    
    # Calculate metrics
    true_positives = (prediction == 1) & (ground_truth == 1)
    false_positives = (prediction == 1) & (ground_truth == 0)
    false_negatives = (prediction == 0) & (ground_truth == 1)
    
    # Calculate total pixels and percentages
    total_pixels = ground_truth.size
    total_positive_ground_truth = np.sum(ground_truth == 1)
    total_positive_predictions = np.sum(prediction == 1)
    
    tp_percent = (np.sum(true_positives) / total_pixels) * 100
    fp_percent = (np.sum(false_positives) / total_pixels) * 100
    fn_percent = (np.sum(false_negatives) / total_pixels) * 100
    
    # Color the mask
    result_mask[true_positives] = [0, 1, 0]  # Green
    result_mask[false_positives] = [1, 0, 0]  # Red
    result_mask[false_negatives] = [0, 0, 1]  # Blue

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.suptitle('Segmentation Analysis', fontsize=16)

    # Plot original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    # Plot ground truth
    axes[0, 1].imshow(ground_truth, cmap='gray')
    axes[0, 1].set_title(f"Ground Truth\n(Total Positive: {total_positive_ground_truth} pixels)")
    axes[0, 1].axis("off")

    # Plot prediction
    axes[1, 0].imshow(prediction, cmap='gray')
    axes[1, 0].set_title(f"Model Prediction\n(Total Predicted: {total_positive_predictions} pixels)")
    axes[1, 0].axis("off")

    # Plot comparison mask with percentages
    axes[1, 1].imshow(result_mask)
    title = "Comparison\n"
    title += f"True Positive: {tp_percent:.2f}%\n"
    title += f"False Positive: {fp_percent:.2f}%\n"
    title += f"False Negative: {fn_percent:.2f}%"
    axes[1, 1].set_title(title)
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Generate mask overlays using trained UNet model')
    parser.add_argument('--session_id', type=str, help='Session ID of the trained model (required if path_to_model is not provided)')
    parser.add_argument('--img_height', type=int, default=512, help='Image height after resize')
    parser.add_argument('--img_width', type=int, default=1024, help='Image width after resize')
    parser.add_argument('--path_to_images', type=str, 
                       default='/data/shared/autosailor/annotated_images/images', 
                       help='Path to the images to process')
    parser.add_argument('--path_to_masks', type=str,
                       default='/data/shared/autosailor/annotated_images/masks',
                       help='Path to the mask directory')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of random samples to visualize')
    args = parser.parse_args()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Find checkpoint and create output directory
    checkpoint_path = find_latest_checkpoint(session_id=args.session_id)
    
    # Create result_masks directory in current working directory instead
    session_dir = f"{args.session_id}_results"
    result_masks_dir = os.path.join(os.getcwd(), session_dir, 'result_masks')
    os.makedirs(result_masks_dir, exist_ok=True)
    print(f"Saving results to: {result_masks_dir}")

    # Load model
    model = load_model(checkpoint_path, device)
    transform = get_transform(args.img_height, args.img_width)

    # Get list of test images and their corresponding masks
    image_dir = args.path_to_images
    mask_dir = args.path_to_masks
    
    # Verify directories exist
    if not os.path.exists(image_dir):
        raise ValueError(f"Image directory not found: {image_dir}")
    if not os.path.exists(mask_dir):
        raise ValueError(f"Mask directory not found: {mask_dir}")
    
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if len(image_files) == 0:
        raise ValueError(f"No images found in {image_dir}")

    # Randomly select images
    selected_images = random.sample(image_files, min(args.num_samples, len(image_files)))

    # Process selected images
    for idx, filename in enumerate(selected_images):
        print(f'Processing {filename} ({idx + 1}/{len(selected_images)})...')
        
        # Load and process image
        image_path = os.path.join(image_dir, filename)
        
        # Convert image filename to mask filename format
        image_base = os.path.splitext(filename)[0]
        image_number = image_base.split('_')[0]  # Get the number part
        mask_filename = f"{image_number}_mask.png"
        mask_path = os.path.join(mask_dir, mask_filename)
        
        if not os.path.exists(mask_path):
            print(f"Warning: No matching mask found for {filename} at {mask_path}, skipping...")
            continue
        
        # Load image and ground truth mask
        try:
            input_tensor, original_image = process_image(image_path, transform)
            ground_truth = Image.open(mask_path).convert('L')
            ground_truth = transform(ground_truth)
            
            # Generate prediction
            with torch.no_grad():
                input_tensor = input_tensor.to(device)
                output = model(input_tensor)
                pred_mask = torch.sigmoid(output) > 0.5

            # Create and save comparison visualization
            save_path = os.path.join(result_masks_dir, f'comparison_{idx+1}.png')
            create_comparison_visualization(
                input_tensor[0],
                ground_truth,
                pred_mask[0],
                save_path
            )
            print(f'Saved comparison to {save_path}')
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")
            continue

    print(f"\nVisualization complete! Results saved in: {result_masks_dir}")

if __name__ == '__main__':
    main()