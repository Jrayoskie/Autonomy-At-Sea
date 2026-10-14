import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # Ensure shapes match by resizing logits if necessary
        if logits.shape != targets.shape:
            logits = F.interpolate(logits, size=(targets.size(2), targets.size(3)),
                                  mode='bilinear', align_corners=False)

        # Flatten predictions and targets, apply sigmoid to logits
        logits = logits.view(-1)
        targets = targets.view(-1)
        probs = torch.sigmoid(logits)

        # Calculate intersection and union
        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()

        # Calculate Dice coefficient and loss
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        loss = 1 - dice

        return loss

class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight=1.0, bce_weight=1.0):
        super(BCEDiceLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        # ensure shapes match by reshaping logits to match targets
        if logits.shape != targets.shape:
            # check if logits dont match targets size. The logging here will spam the terminal - use it only for debugging.
            # print(f"Shape mismatch: logits {logits.shape}, targets {targets.shape}")

            # Resize logits to match target dimensions
            if logits.size(2) != targets.size(2) or logits.size(3) != targets.size(3):
                logits = F.interpolate(logits, size=(targets.size(2), targets.size(3)),
                                      mode='bilinear', align_corners=False)
                # this will also spam terminal, use for debugging only.
                # print(f"Reshaped logits to {logits.shape}")

        dice_loss = self.dice_loss(logits, targets)
        bce_loss = self.bce_loss(logits, targets)
        combined_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss

        return combined_loss

class IoULoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(IoULoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # Ensure shapes match by resizing logits if necessary
        if logits.shape != targets.shape:
            logits = F.interpolate(logits, size=(targets.size(2), targets.size(3)),
                                  mode='bilinear', align_corners=False)

        # Flatten predictions and targets
        logits = logits.view(-1)
        targets = targets.view(-1)

        # Apply sigmoid to logits
        probs = torch.sigmoid(logits)

        # Calculate intersection and union
        intersection = (probs * targets).sum()
        total = probs.sum() + targets.sum()
        union = total - intersection

        # Calculate IoU and loss
        iou = (intersection + self.smooth) / (union + self.smooth)
        loss = 1 - iou

        return loss