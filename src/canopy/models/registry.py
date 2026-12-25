"""PyTorch model factory and parameter accounting for Canopy architectures."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from canopy.models.spec import (
    DEFAULT_CONVNEXT_BACKBONE,
    DEFAULT_EFFICIENTNET_BACKBONE,
    DEFAULT_RESNET_BACKBONE,
    DEFAULT_SEGFORMER_BACKBONE,
    DEFAULT_SWIN_BACKBONE,
    InputNormalization,
    ModelArchitecture,
    ModelSpec,
    validate_model_spec,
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
    """Instantiate a segmentation model from ``spec``.

    Args:
        spec: Validated model specification.
        load_pretrained: When ``True`` and ``spec.pretrained`` is enabled,
            initialize backbone weights from torchvision / Hugging Face Hub.
            Keep ``False`` when loading fine-tuned checkpoints or bundles so
            evaluation and inference work completely offline.

    Returns:
        Instantiated PyTorch segmentation module returning ``(B, 1, H, W)``
        building logits.
    """
    validate_model_spec(spec)
    use_pretrained = bool(load_pretrained and spec.pretrained)
    normalize_imagenet = spec.input_normalization is InputNormalization.IMAGENET

    if spec.architecture is ModelArchitecture.UNET:
        assert spec.base_channels is not None
        return UNet(
            in_channels=spec.in_channels,
            base_channels=spec.base_channels,
        )
    if spec.architecture is ModelArchitecture.RESNET_UNET:
        from canopy.models.resnet_unet import ResNetUNet

        return ResNetUNet(
            backbone=spec.backbone or DEFAULT_RESNET_BACKBONE,
            pretrained=use_pretrained,
            in_channels=spec.in_channels,
            normalize_imagenet=normalize_imagenet,
        )
    if spec.architecture is ModelArchitecture.EFFICIENTNET_UNET:
        from canopy.models.efficientnet_unet import EfficientNetUNet

        return EfficientNetUNet(
            backbone=spec.backbone or DEFAULT_EFFICIENTNET_BACKBONE,
            pretrained=use_pretrained,
            in_channels=spec.in_channels,
            normalize_imagenet=normalize_imagenet,
        )
    if spec.architecture is ModelArchitecture.CONVNEXT_UNET:
        from canopy.models.convnext_unet import ConvNeXtUNet

        return ConvNeXtUNet(
            backbone=spec.backbone or DEFAULT_CONVNEXT_BACKBONE,
            pretrained=use_pretrained,
            in_channels=spec.in_channels,
            normalize_imagenet=normalize_imagenet,
        )
    if spec.architecture is ModelArchitecture.SWIN_UNET:
        from canopy.models.swin_unet import SwinUNet

        return SwinUNet(
            backbone=spec.backbone or DEFAULT_SWIN_BACKBONE,
            pretrained=use_pretrained,
            in_channels=spec.in_channels,
            normalize_imagenet=normalize_imagenet,
        )
    if spec.architecture is ModelArchitecture.SEGFORMER:
        from canopy.models.segformer import SegFormerSegmentation

        return SegFormerSegmentation(
            backbone=spec.backbone or DEFAULT_SEGFORMER_BACKBONE,
            pretrained=use_pretrained,
            in_channels=spec.in_channels,
            normalize_imagenet=normalize_imagenet,
        )
    raise ValueError(f"Unsupported model architecture: {spec.architecture!r}")


def count_parameters(model: nn.Module) -> ParameterCounts:
    """Count total and trainable scalar parameters in ``model``."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return ParameterCounts(total=total, trainable=trainable)
