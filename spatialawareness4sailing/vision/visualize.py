import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import segmentation_models_pytorch as smp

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
    composite = Image.blend(overlay, mask_overlay, alpha).convert('RGB')
    return composite  # Correct indentation

def main():
    parser = argparse.ArgumentParser(description='Generate mask overlays using trained UNet model')
    parser.add_argument('--session_id', type=str, help='Session ID of the trained model (required if path_to_model is not provided)')
    parser.add_argument('--img_height', type=int, default=512, help='Image height after resize')
    parser.add_argument('--img_width', type=int, default=1024, help='Image width after resize')
    parser.add_argument('--path_to_images', type=str, 
                       default='/data/shared/autosailor/annotated_images/images', 
                       help='Path to the images to process')
    parser.add_argument('--path_to_model', type=str, 
                       default='/data/shared/autosailor/checkpoints', 
                       help='Path to the model checkpoint')
    parser.add_argument('--output_path', type=str, 
                       default='./visualizations/predictions', 
                       help='Path to save the output masks')
    args = parser.parse_args()

    # Ensure either session_id or path_to_model is provided
    if not args.session_id and args.path_to_model == './checkpoints':
        parser.error('Either --session_id or --path_to_model must be provided')

    # Fixed paths
    image_dir = args.path_to_images
    output_dir = args.output_path

    # Create output directory and print paths
    print(f"Looking for images in: {os.path.abspath(image_dir)}")
    print(f"Saving outputs to: {os.path.abspath(output_dir)}")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)

    # Check if there are any images
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print(f"No image files found in {image_dir}")
        print("Please add some images to process")
        return
    else:
        print(f"Found {len(image_files)} images in total")
        # Randomly select 10 images
        if len(image_files) > 10:
            import random
            image_files = random.sample(image_files, 10)
        print(f"Processing {len(image_files)} random images")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Find and load the latest checkpoint for the given session ID or model path
    checkpoint_path = find_latest_checkpoint(
        session_id=args.session_id,
        model_path=args.path_to_model
    )
    print(f'Loading checkpoint: {checkpoint_path}')

    # Load model
    model = load_model(checkpoint_path, device)
    transform = get_transform(args.img_height, args.img_width)

    # Process selected images
    for filename in image_files:
        image_path = os.path.join(image_dir, filename)
        print(f'Processing {filename}...')

        # Load and process image
        input_tensor, original_image = process_image(image_path, transform)
        input_tensor = input_tensor.to(device)

        # Generate prediction
        with torch.no_grad():
            output = model(input_tensor)
            pred_mask = torch.sigmoid(output) > 0.5

        # Create and save overlay
        overlay = create_overlay(input_tensor[0], pred_mask[0])
        save_path = os.path.join(output_dir, f'overlay_{filename}')

        # If the file already exists, remove it
        if os.path.exists(save_path):
            os.remove(save_path)

        # Save the overlay
        overlay.save(save_path)
        print(f'Saved overlay to {save_path}')

if __name__ == '__main__':
    main()