"""Dual classification loss. Minute weights use the training split only."""

import math

import torch
from torch import nn


def minute_class_weights(minutes, power=0.5):
    """Normalized inverse-frequency weights with optional square-root smoothing."""
    if not 0 < power <= 1:
        raise ValueError("power must be in (0, 1]")
    labels = torch.as_tensor(list(minutes))
    if (labels.ndim != 1 or not labels.numel() or labels.dtype != torch.long
            or labels.min() < 0 or labels.max() >= 60):
        raise ValueError("Expected nonempty integer minute labels in 0..59")
    counts = torch.bincount(labels, minlength=60)
    weights = counts.clamp_min(1).float().pow(-power)
    return weights / weights.mean()


class ClockLoss(nn.Module):
    def __init__(self, hour_weight=1.0, minute_weight=1.0, minute_weights=None, label_smoothing=0.0):
        super().__init__()
        if not 0 <= label_smoothing < 1:
            raise ValueError("label_smoothing must be in [0, 1)")
        if not all(math.isfinite(w) and w > 0 for w in (hour_weight, minute_weight)):
            raise ValueError("Both loss coefficients must be finite and positive")
        if minute_weights is not None:
            minute_weights = torch.as_tensor(minute_weights, dtype=torch.float32)
            if (minute_weights.shape != (60,) or not torch.isfinite(minute_weights).all()
                    or not (minute_weights > 0).all()):
                raise ValueError("Expected 60 positive finite minute weights")
        self.hour_weight = hour_weight
        self.minute_weight = minute_weight
        self.hour_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.minute_ce = nn.CrossEntropyLoss(weight=minute_weights, label_smoothing=label_smoothing)

    def forward(self, hour_logits, minute_logits, hours, minutes):
        return (self.hour_weight * self.hour_ce(hour_logits, hours)
                + self.minute_weight * self.minute_ce(minute_logits, minutes))


def build_loss(config, train_samples):
    weights = None
    if config["balance_minutes"]:
        weights = minute_class_weights((m for _, _, m in train_samples), config["frequency_power"])
    return ClockLoss(config["hour_weight"], config["minute_weight"], weights,
                     config.get("label_smoothing", 0.0))
