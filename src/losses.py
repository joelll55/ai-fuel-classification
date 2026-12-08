import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedCEDiceLoss(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor | None = None,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-5,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)

        # Softmax probabilities: (B, C, H, W)
        probs = F.softmax(logits, dim=1)
        num_classes = logits.shape[1]

        # One-hot targets: (B, H, W) -> (B, C, H, W)
        targets_oh = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        # Sum over batch and spatial dims (B, H, W) -> (C,) for stable macro Dice
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_oh, dim=dims)
        cardinality = torch.sum(probs + targets_oh, dim=dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss