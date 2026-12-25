"""Pure-Python model architecture specifications shared across Canopy stages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

DEFAULT_IN_CHANNELS = 3
DEFAULT_UNET_BASE_CHANNELS = 16


class ModelArchitecture(StrEnum):
    """Supported segmentation model architectures across training and inference."""

    UNET = "unet"
    RESNET_UNET = "resnet_unet"
    EFFICIENTNET_UNET = "efficientnet_unet"
    CONVNEXT_UNET = "convnext_unet"
    SWIN_UNET = "swin_unet"
    SEGFORMER = "segformer"


class InputNormalization(StrEnum):
    """Supported model-side RGB channel normalization policies."""

    NONE = "none"
    IMAGENET = "imagenet"


class ResNetBackbone(StrEnum):
    """Supported torchvision ResNet encoder backbones."""

    RESNET18 = "resnet18"
    RESNET34 = "resnet34"


class EfficientNetBackbone(StrEnum):
    """Supported torchvision EfficientNet encoder backbones."""

    EFFICIENTNET_B0 = "efficientnet_b0"


class ConvNeXtBackbone(StrEnum):
    """Supported torchvision ConvNeXt encoder backbones."""

    CONVNEXT_TINY = "convnext_tiny"
    CONVNEXT_SMALL = "convnext_small"


class SwinBackbone(StrEnum):
    """Supported torchvision Swin Transformer encoder backbones."""

    SWIN_V2_T = "swin_v2_t"
    SWIN_T = "swin_t"


class SegFormerBackbone(StrEnum):
    """Supported SegFormer encoder variants."""

    MIT_B0 = "nvidia/mit-b0"
    MIT_B1 = "nvidia/mit-b1"
    TINY = "tiny"


DEFAULT_RESNET_BACKBONE = ResNetBackbone.RESNET34
DEFAULT_EFFICIENTNET_BACKBONE = EfficientNetBackbone.EFFICIENTNET_B0
DEFAULT_CONVNEXT_BACKBONE = ConvNeXtBackbone.CONVNEXT_TINY
DEFAULT_SWIN_BACKBONE = SwinBackbone.SWIN_V2_T
DEFAULT_SEGFORMER_BACKBONE = SegFormerBackbone.MIT_B0


@dataclass(frozen=True)
class ModelSpec:
    """Normalized architecture specification shared by training, eval, and inference.

    Attributes:
        architecture: Segmentation architecture family.
        in_channels: Expected input RGB channel count.
        base_channels: First-stage width for plain ``unet`` (``None`` for
            backbone-based architectures).
        backbone: Backbone identifier for ``resnet_unet`` or ``segformer``.
        pretrained: Whether training initializes from pretrained weights.
        input_normalization: Built-in per-channel normalization applied after
            dividing raw pixels by ``image_scale``.
    """

    architecture: ModelArchitecture
    in_channels: int = DEFAULT_IN_CHANNELS
    base_channels: int | None = None
    backbone: str | None = None
    pretrained: bool = False
    input_normalization: InputNormalization = InputNormalization.NONE


def default_input_normalization(
    architecture: ModelArchitecture,
) -> InputNormalization:
    """Return the default model-side normalization for ``architecture``."""
    if architecture is ModelArchitecture.UNET:
        return InputNormalization.NONE
    return InputNormalization.IMAGENET


def validate_model_spec(spec: ModelSpec) -> None:
    """Validate that a ``ModelSpec`` is internally consistent.

    Args:
        spec: Candidate model specification.

    Raises:
        ValueError: If fields are missing, unsupported, or contradictory.
    """
    if spec.in_channels < 1:
        raise ValueError("in_channels must be positive")

    if spec.architecture is ModelArchitecture.UNET:
        if spec.base_channels is None or spec.base_channels < 1:
            raise ValueError("model.base_channels must be positive")
        if spec.pretrained:
            raise ValueError("model.pretrained is not supported for plain unet")
        if spec.input_normalization is not InputNormalization.NONE:
            raise ValueError("model.input_normalization must be 'none' for plain unet")
        return

    if spec.in_channels != DEFAULT_IN_CHANNELS:
        raise ValueError(
            f"{spec.architecture.value} requires {DEFAULT_IN_CHANNELS} RGB input "
            f"channels; received {spec.in_channels}"
        )

    if spec.architecture is ModelArchitecture.RESNET_UNET:
        backbone_value = spec.backbone or DEFAULT_RESNET_BACKBONE.value
        try:
            ResNetBackbone(backbone_value)
        except ValueError as error:
            valid = ", ".join(member.value for member in ResNetBackbone)
            raise ValueError(
                f"model.backbone for resnet_unet must be one of: {valid}"
            ) from error
        return

    if spec.architecture is ModelArchitecture.EFFICIENTNET_UNET:
        backbone_value = spec.backbone or DEFAULT_EFFICIENTNET_BACKBONE.value
        try:
            EfficientNetBackbone(backbone_value)
        except ValueError as error:
            valid = ", ".join(member.value for member in EfficientNetBackbone)
            raise ValueError(
                f"model.backbone for efficientnet_unet must be one of: {valid}"
            ) from error
        return

    if spec.architecture is ModelArchitecture.CONVNEXT_UNET:
        backbone_value = spec.backbone or DEFAULT_CONVNEXT_BACKBONE.value
        try:
            ConvNeXtBackbone(backbone_value)
        except ValueError as error:
            valid = ", ".join(member.value for member in ConvNeXtBackbone)
            raise ValueError(
                f"model.backbone for convnext_unet must be one of: {valid}"
            ) from error
        return

    if spec.architecture is ModelArchitecture.SWIN_UNET:
        backbone_value = spec.backbone or DEFAULT_SWIN_BACKBONE.value
        try:
            SwinBackbone(backbone_value)
        except ValueError as error:
            valid = ", ".join(member.value for member in SwinBackbone)
            raise ValueError(
                f"model.backbone for swin_unet must be one of: {valid}"
            ) from error
        return

    if spec.architecture is ModelArchitecture.SEGFORMER:
        backbone_value = spec.backbone or DEFAULT_SEGFORMER_BACKBONE.value
        try:
            resolved = SegFormerBackbone(backbone_value)
        except ValueError as error:
            valid = ", ".join(member.value for member in SegFormerBackbone)
            raise ValueError(
                f"model.backbone for segformer must be one of: {valid}"
            ) from error
        if spec.pretrained and resolved is SegFormerBackbone.TINY:
            raise ValueError("model.pretrained cannot be true for segformer 'tiny'")
        return

    raise ValueError(f"Unsupported model architecture: {spec.architecture!r}")


def model_spec_from_config(model_config: Mapping[str, object]) -> ModelSpec:
    """Parse and validate a ``ModelSpec`` from an experiment or bundle model table.

    Args:
        model_config: ``[model]`` mapping from an experiment config or bundle.

    Returns:
        Validated ``ModelSpec`` with architecture-appropriate defaults filled in.

    Raises:
        TypeError: If any field has an unexpected value type.
        ValueError: If the architecture or its parameters are invalid.
    """
    raw_arch = model_config.get("architecture")
    if not isinstance(raw_arch, str):
        raise TypeError("model.architecture must be a string")
    try:
        architecture = ModelArchitecture(raw_arch)
    except ValueError as error:
        valid = ", ".join(member.value for member in ModelArchitecture)
        raise ValueError(f"model.architecture must be one of: {valid}") from error

    raw_in_channels = model_config.get("in_channels", DEFAULT_IN_CHANNELS)
    if isinstance(raw_in_channels, bool) or not isinstance(raw_in_channels, int):
        raise TypeError("model.in_channels must be an integer")

    raw_base_channels = model_config.get("base_channels")
    base_channels: int | None
    if raw_base_channels is None:
        base_channels = None
    elif isinstance(raw_base_channels, bool) or not isinstance(raw_base_channels, int):
        raise TypeError("model.base_channels must be an integer")
    else:
        base_channels = raw_base_channels

    raw_backbone = model_config.get("backbone")
    backbone: str | None
    if raw_backbone is None:
        if architecture is ModelArchitecture.RESNET_UNET:
            backbone = DEFAULT_RESNET_BACKBONE.value
        elif architecture is ModelArchitecture.EFFICIENTNET_UNET:
            backbone = DEFAULT_EFFICIENTNET_BACKBONE.value
        elif architecture is ModelArchitecture.CONVNEXT_UNET:
            backbone = DEFAULT_CONVNEXT_BACKBONE.value
        elif architecture is ModelArchitecture.SWIN_UNET:
            backbone = DEFAULT_SWIN_BACKBONE.value
        elif architecture is ModelArchitecture.SEGFORMER:
            backbone = DEFAULT_SEGFORMER_BACKBONE.value
        else:
            backbone = None
    elif not isinstance(raw_backbone, str) or not raw_backbone.strip():
        raise TypeError("model.backbone must be a non-empty string")
    else:
        backbone = raw_backbone.strip()

    raw_pretrained = model_config.get("pretrained")
    if raw_pretrained is None:
        pretrained = architecture is not ModelArchitecture.UNET and backbone != (
            SegFormerBackbone.TINY.value
        )
    elif not isinstance(raw_pretrained, bool):
        raise TypeError("model.pretrained must be a boolean")
    else:
        pretrained = raw_pretrained

    raw_norm = model_config.get("input_normalization")
    if raw_norm is None:
        input_normalization = default_input_normalization(architecture)
    elif not isinstance(raw_norm, str):
        raise TypeError("model.input_normalization must be a string")
    else:
        try:
            input_normalization = InputNormalization(raw_norm)
        except ValueError as error:
            valid = ", ".join(member.value for member in InputNormalization)
            raise ValueError(
                f"model.input_normalization must be one of: {valid}"
            ) from error

    spec = ModelSpec(
        architecture=architecture,
        in_channels=raw_in_channels,
        base_channels=base_channels,
        backbone=backbone,
        pretrained=pretrained,
        input_normalization=input_normalization,
    )
    validate_model_spec(spec)
    return spec


def describe_model(spec: ModelSpec) -> str:
    """Return a compact human-readable label for a ``ModelSpec``."""
    if spec.architecture is ModelArchitecture.UNET:
        return f"U-Net (base_channels={spec.base_channels})"
    suffix = "pretrained" if spec.pretrained else "scratch"
    if spec.architecture is ModelArchitecture.RESNET_UNET:
        return f"ResNet-UNet ({spec.backbone}, {suffix})"
    if spec.architecture is ModelArchitecture.EFFICIENTNET_UNET:
        return f"EfficientNet-UNet ({spec.backbone}, {suffix})"
    if spec.architecture is ModelArchitecture.CONVNEXT_UNET:
        return f"ConvNeXt-UNet ({spec.backbone}, {suffix})"
    if spec.architecture is ModelArchitecture.SWIN_UNET:
        return f"Swin-UNet ({spec.backbone}, {suffix})"
    if spec.architecture is ModelArchitecture.SEGFORMER:
        return f"SegFormer ({spec.backbone}, {suffix})"
    return spec.architecture.value
