import torch
import torch.nn.functional as F
import numpy as np

def dice_coefficient(pred, target, smooth=1.0):
    """
    Calculate Dice coefficient

    Args:
        pred: Prediction tensor
        target: Ground truth mask
        smooth: Smoothing factor to avoid division by zero

    Returns:
        dice: Dice coefficient value
    """
    # Ensure shapes match by resizing predictions if necessary
    if pred.shape != target.shape:
        pred = F.interpolate(pred, size=(target.size(2), target.size(3)),
                          mode='bilinear', align_corners=False)

    # Apply sigmoid if not already applied
    if pred.max() > 1:
        pred = torch.sigmoid(pred)

    # Convert to binary prediction
    pred = (pred > 0.5).float()

    # Now flatten for calculation
    pred = pred.view(-1)
    target = target.view(-1)

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    dice = (2. * intersection + smooth) / (union + smooth)

    return dice.item()

def iou_score(pred, target, smooth=1.0):
    """
    Calculate IoU (Jaccard) score

    Args:
        pred: Prediction tensor
        target: Ground truth mask
        smooth: Smoothing factor to avoid division by zero

    Returns:
        iou: IoU score value
    """
    # Ensure shapes match by resizing predictions if necessary
    if pred.shape != target.shape:
        pred = F.interpolate(pred, size=(target.size(2), target.size(3)),
                          mode='bilinear', align_corners=False)

    # Apply sigmoid if not already applied
    if pred.max() > 1:
        pred = torch.sigmoid(pred)

    # Convert to binary prediction
    pred = (pred > 0.5).float()

    # Now flatten for calculation
    pred = pred.view(-1)
    target = target.view(-1)

    intersection = (pred * target).sum()
    total = pred.sum() + target.sum()
    union = total - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou.item()

def pixel_accuracy(pred, target):
    """
    Calculate pixel accuracy

    Args:
        pred: Prediction tensor
        target: Ground truth mask

    Returns:
        accuracy: Pixel accuracy value
    """
    # Ensure shapes match by resizing predictions if necessary
    if pred.shape != target.shape:
        pred = F.interpolate(pred, size=(target.size(2), target.size(3)),
                          mode='bilinear', align_corners=False)

    # Apply sigmoid if not already applied
    if pred.max() > 1:
        pred = torch.sigmoid(pred)

    # Convert to binary prediction
    pred = (pred > 0.5).float()

    # Now flatten for calculation
    pred = pred.view(-1)
    target = target.view(-1)

    correct = (pred == target).sum().float()
    total = torch.prod(torch.tensor(target.shape)).float()

    accuracy = correct / total

    return accuracy.item()

def precision_recall_f1(pred, target, smooth=1e-7):
    """
    Calculate precision, recall and F1 score

    Args:
        pred: Prediction tensor
        target: Ground truth mask
        smooth: Smoothing factor to avoid division by zero

    Returns:
        precision: Precision value
        recall: Recall value
        f1: F1 score value
    """
    # Ensure shapes match by resizing predictions if necessary
    if pred.shape != target.shape:
        pred = F.interpolate(pred, size=(target.size(2), target.size(3)),
                          mode='bilinear', align_corners=False)

    # Apply sigmoid if not already applied
    if pred.max() > 1:
        pred = torch.sigmoid(pred)

    # Convert to binary prediction
    pred = (pred > 0.5).float()

    # Now flatten for calculation
    pred = pred.view(-1)
    target = target.view(-1)

    true_positive = (pred * target).sum()
    false_positive = pred.sum() - true_positive
    false_negative = target.sum() - true_positive

    precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
    recall = (true_positive + smooth) / (true_positive + false_negative + smooth)

    f1 = 2 * (precision * recall) / (precision + recall + smooth)

    return precision.item(), recall.item(), f1.item()