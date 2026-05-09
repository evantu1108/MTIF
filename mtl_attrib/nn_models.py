"""Neural encoders used by the released MTIF image experiments.

The public release keeps only the encoder families needed for the paper's
main-text image benchmarks: CelebA10, Office-31, and Office-Home.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights
from torchvision.models import resnet18 as torchvision_resnet18

from LibMTL.LibMTL.model import resnet18 as libmtl_resnet18


class Encoder(nn.Module):
    """Map precomputed 512-dimensional image features into MTIF features."""

    def __init__(self, input_dim: int = 512, hidden_dim: int = 64) -> None:
        """Initialize the feature projection head.

        Args:
            input_dim: Width of the incoming feature vector.
            hidden_dim: Width of the shared representation consumed by decoders.
        """
        super().__init__()
        self.with_resnet = False
        self.hidden_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        nn.init.normal_(self.hidden_layer[0].weight, 0, 0.005)
        nn.init.constant_(self.hidden_layer[0].bias, 0.1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return the shared representation for a batch of feature tensors."""
        return self.hidden_layer(torch.flatten(features, 1))


class Encoder_Office(nn.Module):
    """ResNet-18 encoder used for Office-31 and Office-Home domain tasks."""

    def __init__(self, hidden_dim: int = 512) -> None:
        """Initialize an ImageNet-pretrained LibMTL ResNet-18 backbone."""
        super().__init__()
        self.resnet_network = libmtl_resnet18(pretrained=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.hidden_layer = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        nn.init.normal_(self.hidden_layer[0].weight, 0, 0.005)
        nn.init.constant_(self.hidden_layer[0].bias, 0.1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode Office images into a 512-dimensional representation."""
        features = self.resnet_network(inputs)
        features = torch.flatten(self.avgpool(features), 1)
        return self.hidden_layer(features)


class MTLResNet18(nn.Module):
    """Torchvision ResNet-18 encoder used for CelebA multitask training."""

    def __init__(self, hidden_dim: int = 64, freeze_backbone: bool = False) -> None:
        """Initialize the ResNet-18 backbone and shared projection head.

        Args:
            hidden_dim: Width of the shared representation consumed by task heads.
            freeze_backbone: Whether to freeze ImageNet-pretrained ResNet weights.
        """
        super().__init__()
        self.backbone = torchvision_resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        self.hidden_layer = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        nn.init.normal_(self.hidden_layer[0].weight, 0, 0.005)
        nn.init.constant_(self.hidden_layer[0].bias, 0.1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode images into the CelebA shared task representation."""
        features = self.backbone(inputs)
        return self.hidden_layer(features)


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "Encoder": Encoder,
    "Encoder_Office": Encoder_Office,
    "MTLResNet18": MTLResNet18,
}


def get_model(model_name: str, **_: object) -> Callable[..., nn.Module]:
    """Return the encoder class registered under ``model_name``.

    Args:
        model_name: Name from the experiment configuration.
        **_: Ignored keyword arguments kept for compatibility with callers.

    Raises:
        ValueError: If ``model_name`` is not part of the release registry.
    """
    try:
        return MODEL_REGISTRY[model_name]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model name: {model_name}. Available: {available}") from exc

