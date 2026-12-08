import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEDiceLoss(nn.Module):

    def __init__(self, bce_weight=0.5, smooth=1e-6):
        super().__init__()

        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits, targets, valid_masks):

        # Binary cross-entropy
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        bce = (bce * valid_masks).sum() / (
            valid_masks.sum().clamp_min(1)
        )

        # Dice loss
        probabilities = torch.sigmoid(logits)

        probabilities = probabilities * valid_masks
        targets = targets * valid_masks

        intersection = (probabilities * targets).sum()

        dice = (
            2 * intersection + self.smooth
        ) / (
            probabilities.sum()
            + targets.sum()
            + self.smooth
        )

        dice_loss = 1 - dice

        return (
            self.bce_weight * bce
            + (1 - self.bce_weight) * dice_loss
        )