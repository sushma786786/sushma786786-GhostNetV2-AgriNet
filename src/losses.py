import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=1.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()


class CombinedLoss(nn.Module):
    def __init__(self, focal_weight=0.7, smoothing_weight=0.3):
        super().__init__()
        self.focal = FocalLoss()
        self.smooth_ce = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.focal_weight = focal_weight
        self.smoothing_weight = smoothing_weight

    def forward(self, logits, targets):
        return self.focal_weight * self.focal(logits, targets) + self.smoothing_weight * self.smooth_ce(logits, targets)
