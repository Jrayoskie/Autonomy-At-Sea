import os
import matplotlib.pyplot as plt

def plot_training_results(train_losses, val_losses, dice_scores, iou_scores, output_dir):
    """
    Plot training and validation losses and metrics.

    Args:
        train_losses (list): List of training losses per epoch.
        val_losses (list): List of validation losses per epoch.
        dice_scores (list): List of Dice scores per epoch.
        iou_scores (list): List of IoU scores per epoch.
        output_dir (str): Directory to save plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    # Plot Losses
    plt.figure()
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'loss_plot.png'))
    plt.close()

    # Plot Dice Coefficient
    plt.figure()
    plt.plot(epochs, dice_scores, label='Dice Coefficient', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Dice Coefficient')
    plt.title('Dice Coefficient Over Epochs')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'dice_plot.png'))
    plt.close()

    # Plot IoU
    plt.figure()
    plt.plot(epochs, iou_scores, label='IoU', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.title('IoU Over Epochs')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'iou_plot.png'))
    plt.close()

    print(f"[INFO] Plots saved to {output_dir}")
