# Model configuration parameters
# These are sensible defaults and can be modified during runtime as args passed when running train.py

TRAINING_PARAMS = {
    'batch_size': 8,           # Batch size for training
    'num_epochs': 50,          # Number of training epochs
    'learning_rate': 1e-4,    # Learning rate
    'weight_decay': 1e-5,      # Weight decay for Adam optimizer
    'val_split': 0.2,          # Validation split ratio
    'early_stop_patience': 10  # Early stopping patience
}

LOSS_PARAMS = {
    'dice_weight': 1.0,        # Weight for Dice loss component
    'bce_weight': 1.0,         # Weight for BCE loss component
    'smooth': 1.0              # Smoothing factor for Dice and IoU
}

DATA_PARAMS = {
    'num_workers': 16,          # Number of workers for data loading
    'pin_memory': True,        # Pin memory for faster data transfer to GPU
    'shuffle': True            # Shuffle training data
}

METRICS_PARAMS = {
    'threshold': 0.5           # Threshold for binary prediction
}

CHECKPOINT_PARAMS = {
    'save_best_only': True,    # Save only the best model
    'monitor': 'dice',         # Metric to monitor for saving best model
    'mode': 'max'              # Mode for monitoring (max or min)
}

def get_training_config(custom_params=None):
    """
    Get training configuration

    Args:
        custom_params (dict, optional): Custom parameters to override defaults

    Returns:
        dict: Training configuration parameters
    """
    config = TRAINING_PARAMS.copy()

    if custom_params:
        config.update(custom_params)

    return config

def get_loss_config(custom_params=None):
    """
    Get loss function configuration

    Args:
        custom_params (dict, optional): Custom parameters to override defaults

    Returns:
        dict: Loss configuration parameters
    """
    config = LOSS_PARAMS.copy()

    if custom_params:
        config.update(custom_params)

    return config