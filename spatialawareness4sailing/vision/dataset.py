import os
import torch

from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from src.config.transforms_config import *

class WaterSegmentationDataset(Dataset):
  def __init__(self, image_dir, mask_dir, transform=None):
    self.image_dir = image_dir
    self.mask_dir = mask_dir
    self.transform = transform
    self.images = os.listdir(image_dir) # list all files in img dir, can comment out later if needed

  def __len__(self):
    return len(self.images)

  def __getitem__(self, idx):
    img_path = os.path.join(self.image_dir, self.images[idx])
    mask_name = self.images[idx].split('.')[0].replace("_image", "_mask") + '.png'
    mask_path = os.path.join(self.mask_dir, mask_name)

    try:
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
    except Exception as e:
        print(f"Error loading {img_path} or {mask_path}: {e}")
        # If there's an error, use a fallback image (first image in the list)
        if idx != 0:
            return self.__getitem__(0)
        else:
            raise e

    # ALWAYS resize both image and mask to the global defaults first
    image = transforms.Resize((IMG_HEIGHT, IMG_WIDTH))(image)
    mask = transforms.Resize((IMG_HEIGHT, IMG_WIDTH), interpolation=transforms.InterpolationMode.NEAREST)(mask)

    # Apply remaining transforms to image
    if self.transform:
        # If transform is a Compose object, strip out any Resize operations
        if hasattr(self.transform, 'transforms'):
            custom_transforms = [t for t in self.transform.transforms if not isinstance(t, transforms.Resize)]
            for t in custom_transforms:
                image = t(image)
        else:
            # If transform is not a Compose object, apply it directly
            # (This handles custom transforms that don't expose their components)
            image = self.transform(image)
            # The transform may have already converted to tensor or may still be PIL
            if hasattr(image, 'size'): # PIL Image
                if image.size != (IMG_WIDTH, IMG_HEIGHT):
                    image = transforms.Resize((IMG_HEIGHT, IMG_WIDTH))(image)
    else:
        # Just convert to tensor and normalize
        image = transforms.ToTensor()(image)
        image = transforms.Normalize(mean=MEAN, std=STD)(image)

    # Process mask
    mask = transforms.ToTensor()(mask)
    mask = (mask > 0).float()

    # Final check to ensure both have correct dimensions
    if image.shape[1] != IMG_HEIGHT or image.shape[2] != IMG_WIDTH:
        raise ValueError(f"Image has incorrect dimensions: {image.shape}. Expected: [C, {IMG_HEIGHT}, {IMG_WIDTH}]")
    if mask.shape[1] != IMG_HEIGHT or mask.shape[2] != IMG_WIDTH:
        raise ValueError(f"Mask has incorrect dimensions: {mask.shape}. Expected: [1, {IMG_HEIGHT}, {IMG_WIDTH}]")

    return {"image": image, "mask": mask}