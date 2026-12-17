"""ImageNet feature extractors with independently trained clock heads."""

from pathlib import Path

import torch
from torch import nn
from torchvision import models

TORCH_HUB = Path(__file__).resolve().parents[2] / "data" / "torch" / "hub"
BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
}


class ClockModel(nn.Module):
    """Input N x 3 x H x W. Return raw N x 12 and N x 60 logits."""

    def __init__(self, backbone="resnet18", pretrained=True):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone: {backbone}")
        builder, weights = BACKBONES[backbone]
        self.backbone = builder(weights=None)
        if pretrained:
            # Keep the cache on the project volume even when TORCH_HOME is unset.
            state = torch.hub.load_state_dict_from_url(
                weights.url, model_dir=str(TORCH_HUB / "checkpoints"),
                map_location="cpu", check_hash=True, weights_only=True, progress=False,
            )
            self.backbone.load_state_dict(state, strict=True)
        if backbone == "resnet18":
            features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            features = self.backbone.classifier[0].in_features
            self.backbone.classifier = nn.Identity()
        self.hour_head = nn.Linear(features, 12)
        self.minute_head = nn.Linear(features, 60)
        for head in (self.hour_head, self.minute_head):
            nn.init.kaiming_normal_(head.weight, mode="fan_in", nonlinearity="linear")
            nn.init.zeros_(head.bias)

    def forward(self, images):
        features = self.backbone(images)
        return self.hour_head(features), self.minute_head(features)


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    for name in BACKBONES:
        total, trainable = parameter_counts(ClockModel(name))
        print(f"{name}: total={total:,}, trainable={trainable:,}")
