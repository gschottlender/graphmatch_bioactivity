"""Validated binary and noise-aware losses."""
import torch
from torch import nn
from torch.nn import functional as F

from .config import PRESETS, normalize_preset


class AsymmetricRobustLoss(nn.Module):
    def __init__(self, q=0.7):
        super().__init__()
        if not 0 < q <= 1:
            raise ValueError("GCE q must be in (0, 1]")
        self.q = float(q)

    def forward(self, logits, labels):
        labels = labels.to(logits.dtype)
        positive = labels >= 0.5
        terms = []
        if positive.any():
            terms.append(F.binary_cross_entropy_with_logits(logits[positive], labels[positive]))
        if (~positive).any():
            p_negative = torch.sigmoid(-logits[~positive]).clamp(1e-7, 1.0)
            terms.append(((1 - p_negative.pow(self.q)) / self.q).mean())
        return torch.stack(terms).mean() if terms else logits.sum() * 0


class BCEWithPairwiseRankingLoss(nn.Module):
    def __init__(self, weight=0.25, margin=0.20):
        super().__init__()
        if weight < 0 or margin < 0:
            raise ValueError("Ranking weight and margin must be non-negative")
        self.weight, self.margin = float(weight), float(margin)

    def forward(self, logits, labels):
        labels = labels.to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, labels)
        positive, negative = logits[labels >= 0.5], logits[labels < 0.5]
        count = min(positive.numel(), negative.numel())
        if not count or self.weight == 0:
            return bce
        return bce + self.weight * F.softplus(
            self.margin - positive[:count] + negative[:count]).mean()


def build_loss(preset, gce_q=0.7, ranking_weight=0.25, ranking_margin=0.20):
    loss = PRESETS[normalize_preset(preset)]["loss"]
    if loss == "bce":
        return nn.BCEWithLogitsLoss()
    if loss == "asymmetric-robust":
        return AsymmetricRobustLoss(gce_q)
    return BCEWithPairwiseRankingLoss(ranking_weight, ranking_margin)
