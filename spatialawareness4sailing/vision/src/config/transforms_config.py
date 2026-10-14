import torchvision.transforms as transforms

# Image dimensions - These values are used as global defaults
# These dimensions will be enforced in dataset.py for both images and masks
IMG_HEIGHT = 512  # Height for both images and masks
IMG_WIDTH = 1024  # Width for both images and masks

# Normalization parameters (ImageNet mean and std)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def get_train_transforms(img_height=IMG_HEIGHT, img_width=IMG_WIDTH):
    """
    Get transforms for training images

    Args:
        img_height (int): Image height after resize
        img_width (int): Image width after resize

    Returns:
        transforms.Compose: Composition of transforms for training
    """
    # IMPORTANT: Resize must be first to ensure consistent size with masks
    # DO NOT CHANGE THE ORDER OF METHODS ON TRANSFORMS
    return transforms.Compose([
        transforms.Resize((img_height, img_width)),  # Keep this as first transform
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def get_val_transforms(img_height=IMG_HEIGHT, img_width=IMG_WIDTH):
    """
    Get transforms for validation images

    Args:
        img_height (int): Image height after resize
        img_width (int): Image width after resize

    Returns:
        transforms.Compose: Composition of transforms for validation
    """
    # IMPORTANT: Resize must be first to ensure consistent size with masks.
    # DO NOT CHANGE THE ORDER OF METHODS ON TRANSFORMS
    return transforms.Compose([
        transforms.Resize((img_height, img_width)),  # Keep this as first transform
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

def get_test_transforms(img_height=IMG_HEIGHT, img_width=IMG_WIDTH):
    """
    Get transforms for test images (same as validation)

    Args:
        img_height (int): Image height after resize
        img_width (int): Image width after resize

    Returns:
        transforms.Compose: Composition of transforms for testing
    """
    return get_val_transforms(img_height, img_width)

def get_transforms(img_height=IMG_HEIGHT, img_width=IMG_WIDTH):
    """
    Get both training and validation transforms

    Args:
        img_height (int): Image height after resize
        img_width (int): Image width after resize

    Returns:
        tuple: (train_transform, val_transform)
    """
    train_transform = get_train_transforms(img_height, img_width)
    val_transform = get_val_transforms(img_height, img_width)

    return train_transform, val_transform

# Advanced transforms for data augmentation (optional)
def get_advanced_train_transforms(img_height=IMG_HEIGHT, img_width=IMG_WIDTH):
    """
    Get advanced transforms for training with more augmentations

    Args:
        img_height (int): Image height after resize
        img_width (int): Image width after resize

    Returns:
        transforms.Compose: Composition of advanced transforms for training
    """
    return transforms.Compose([
        transforms.Resize((img_height, img_width)),  # Keep this as first transform
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])