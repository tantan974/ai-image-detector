import torch.nn as nn
from torchvision import models


def build_resnet50(pretrained=True):
    """ResNet-50 with a single-logit head (fake vs real)."""
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m
