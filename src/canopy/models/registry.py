"""PyTorch model factory and parameter accounting for Canopy architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from torch import nn

from canopy.models.spec import (
    ConvNeXtUNetSpec,
    EfficientNetUNetSpec,
    InputNormalization,
    ModelSpec,
    ResNetUNetSpec,
    SegFormerSpec,
    SwinUNetSpec,
    UNetSpec,
)
from canopy.models.unet import UNet


@dataclass(frozen=True)
class ParameterCounts:
    """Total and trainable parameter counts for an instantiated PyTorch model."""

    total: int
    trainable: int


def build_model(
    spec: ModelSpec,
    *,
    load_pretrained: bool = False,
) -> nn.Module:
    """Instantiate a segmentation model from a concrete ``ModelSpec``.

    Args:
        spec: Validated concrete model specification.
        load_pretrained: When ``True`` and ``spec.pretrained`` is enabled,
            initialize backbone weights from torchvision / Hugging Face Hub.
            Keep ``False`` when loading fine-tuned checkpoints or bundles so
            evaluation and inference work completely offline.

    Returns:
        Instantiated PyTorch segmentation module returning ``(B, 1, H, W)``
        building logits.
    """
    use_pretrained = load_pretrained and spec.pretrained
    normalize_imagenet = spec.input_normalization is InputNormalization.IMAGENET

    match spec:
        case UNetSpec():
            return UNet(
                in_channels=spec.in_channels,
                base_channels=spec.base_channels,
                out_channels=spec.out_channels,
            )
        case ResNetUNetSpec():
            from canopy.models.resnet_unet import ResNetUNet

            return ResNetUNet(
                backbone=spec.backbone,
                pretrained=use_pretrained,
                in_channels=spec.in_channels,
                out_channels=spec.out_channels,
                normalize_imagenet=normalize_imagenet,
            )
        case EfficientNetUNetSpec():
            from canopy.models.efficientnet_unet import EfficientNetUNet

            return EfficientNetUNet(
                backbone=spec.backbone,
                pretrained=use_pretrained,
                in_channels=spec.in_channels,
                out_channels=spec.out_channels,
                normalize_imagenet=normalize_imagenet,
            )
        case ConvNeXtUNetSpec():
            from canopy.models.convnext_unet import ConvNeXtUNet

            return ConvNeXtUNet(
                backbone=spec.backbone,
                pretrained=use_pretrained,
                in_channels=spec.in_channels,
                out_channels=spec.out_channels,
                normalize_imagenet=normalize_imagenet,
            )
        case SwinUNetSpec():
            from canopy.models.swin_unet import SwinUNet

            return SwinUNet(
                backbone=spec.backbone,
                pretrained=use_pretrained,
                in_channels=spec.in_channels,
                out_channels=spec.out_channels,
                normalize_imagenet=normalize_imagenet,
            )
        case SegFormerSpec():
            from canopy.models.segformer import SegFormerSegmentation

            return SegFormerSegmentation(
                backbone=spec.backbone,
                pretrained=use_pretrained,
                in_channels=spec.in_channels,
                out_channels=spec.out_channels,
                normalize_imagenet=normalize_imagenet,
            )
        case _:
            assert_never(spec)


def count_parameters(model: nn.Module) -> ParameterCounts:
    """Count total and trainable scalar parameters in ``model``."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return ParameterCounts(total=total, trainable=trainable)
