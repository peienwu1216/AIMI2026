"""Explicit TorchVision weight versions and a four-class classification head."""
from torch import nn
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

from data import CLASSES

WEIGHT_NAMES = {"resnet18": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}


def build_model(name: str, pretrained: bool = True):
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    elif name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    else:
        raise ValueError(f"Unsupported model: {name}")
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model
