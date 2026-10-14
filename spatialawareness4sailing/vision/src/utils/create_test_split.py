import os
import argparse
import shutil
import numpy as np
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Create a test set from the dataset")

    parser.add_argument('--data_dir', type=str, default='/data/shared/autosailor/annotated_images',help='Path to data directory containing images and masks')
    parser.add_argument('--image_dir', type=str, default='images', help='Image directory name')
    parser.add_argument('--mask_dir', type=str, default='masks', help='Mask directory name')
    parser.add_argument('--output_dir', type=str, default='/data/shared/autosailor/test_set', help='Output directory where test dataset will be stored')
    parser.add_argument('--test_split', type=float, default=0.1, help='Test split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    return parser.parse_args()

def create_directory_structure(output_dir):
    """Create the directory structure for test dataset"""
    dirs = [
        os.path.join(output_dir, 'images'),
        os.path.join(output_dir, 'masks')
    ]

    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

    return dirs

def move_files(image_paths, mask_paths, source_image_dir, source_mask_dir,
               target_image_dir, target_mask_dir):
    """Move image and mask files to target directories"""
    for img_file in tqdm(image_paths, desc=f"Moving to test set"):
        # Get corresponding mask name based on naming convention
        mask_name = img_file.split('.')[0].replace("_image", "_mask") + '.png'

        # Check if mask exists
        if mask_name not in mask_paths:
            print(f"Warning: No matching mask found for {img_file}. Skipping.")
            continue

        # Source paths
        img_src = os.path.join(source_image_dir, img_file)
        mask_src = os.path.join(source_mask_dir, mask_name)

        # Target paths
        img_dst = os.path.join(target_image_dir, img_file)
        mask_dst = os.path.join(target_mask_dir, mask_name)

        # Move files (shutil.move handles cross-device moves correctly)
        shutil.move(img_src, img_dst)
        shutil.move(mask_src, mask_dst)

def main():
    args = parse_args()

    # Set random seed for reproducibility
    np.random.seed(args.seed)

    # Source directories
    source_image_dir = os.path.join(args.data_dir, args.image_dir)
    source_mask_dir = os.path.join(args.data_dir, args.mask_dir)

    # Check if source directories exist
    if not os.path.exists(source_image_dir) or not os.path.exists(source_mask_dir):
        raise FileNotFoundError(f"Source directories not found: {source_image_dir} or {source_mask_dir}")

    # Create output directory structure
    test_img_dir, test_mask_dir = create_directory_structure(args.output_dir)

    # Get list of all image files
    all_images = os.listdir(source_image_dir)
    all_masks = os.listdir(source_mask_dir)

    # Shuffle the image list
    np.random.shuffle(all_images)

    # Calculate test size
    n_images = len(all_images)
    test_size = int(n_images * args.test_split)

    # Select test images
    test_images = all_images[:test_size]

    print(f"Total images: {n_images}")
    print(f"Test set: {len(test_images)} images ({len(test_images)/n_images:.1%})")

    # Move files to test directory
    move_files(test_images, all_masks, source_image_dir, source_mask_dir, test_img_dir, test_mask_dir)

    print("Test set creation complete!")
    print(f"Output directory: {args.output_dir}")
    print("\nTo train with this test set, use:")
    print(f"python train.py --data_dir {args.data_dir} --test_dir {args.output_dir}")

if __name__ == "__main__":
    main()