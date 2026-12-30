"""Pure-Python OOP model specifications shared across Canopy stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Self

RGB_IN_CHANNELS = 3
DEFAULT_OUT_CHANNELS = 1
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
    """Model-side RGB channel standardization applied after ``image_scale`` division.

    Canopy always divides raw GeoTIFF digital numbers by ``dataset.image_scale``
    (for example ``2047.0`` for 11-bit SpaceNet 2 ``PS-RGB``) to obtain ``[0, 1]``
    floats before tensors reach the model:

    - ``NONE``: pass scaled ``[0, 1]`` tensors directly to the network. Used by
      the scratch ``UNet`` baseline, which learns its own first-layer statistics
      directly from scaled satellite imagery.
    - ``IMAGENET``: standardize scaled ``[0, 1]`` RGB channels inside
      ``forward()`` using ImageNet per-channel mean and standard deviation so
      ImageNet-pretrained backbones receive their expected input distribution
      without requiring model-specific preprocessing in ``SpaceNetDataset`` or
      ``canopy infer``.
    """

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


class BaseModelSpec(ABC):
    """Abstract contract for validated Canopy model architecture specifications.

    Each concrete subclass owns the exact fields required by its architecture
    (avoiding ``None`` placeholder attributes), validates invariants upon
    construction, parses its own ``[model]`` config mapping, and serializes
    cleanly for inference bundles and run metadata.
    """

    ARCHITECTURE: ClassVar[ModelArchitecture]
    in_channels: int
    out_channels: int
    pretrained: bool
    input_normalization: InputNormalization

    @property
    def architecture(self) -> ModelArchitecture:
        """Return the segmentation architecture family for this specification."""
        return self.ARCHITECTURE

    @abstractmethod
    def is_smoke_scale(self, max_unet_base_channels: int) -> bool:
        """Return whether this architecture is lightweight enough for CPU smoke runs.

        Args:
            max_unet_base_channels: Upper bound on ``UNetSpec.base_channels``
                considered smoke-scale on resource-constrained hosts.
        """

    @abstractmethod
    def describe(self) -> str:
        """Return a compact human-readable label for logs and reports."""

    @abstractmethod
    def to_config_dict(self) -> dict[str, object]:
        """Serialize model settings for inference bundles and run metadata."""

    @classmethod
    @abstractmethod
    def from_config(
        cls,
        model_config: Mapping[str, object],
        *,
        allow_pretrained: bool = True,
    ) -> Self:
        """Parse and validate a concrete specification from a ``[model]`` table.

        Args:
            model_config: Raw ``[model]`` mapping from TOML or JSON config.
            allow_pretrained: When ``False`` (for example inference bundles),
                force ``pretrained=False`` rather than defaulting to ``True``.
        """


@dataclass(frozen=True)
class UNetSpec(BaseModelSpec):
    """Specification for the scratch four-level binary U-Net.

    Attributes:
        base_channels: Feature width at the first encoder stage.
        in_channels: Expected number of input image bands.
    """

    ARCHITECTURE: ClassVar[ModelArchitecture] = ModelArchitecture.UNET

    base_channels: int
    in_channels: int = RGB_IN_CHANNELS
    out_channels: int = DEFAULT_OUT_CHANNELS

    def __post_init__(self) -> None:
        """Validate channel counts upon construction."""
        if self.in_channels < 1:
            raise ValueError("in_channels must be positive")
        if self.out_channels < 1:
            raise ValueError("model.out_channels must be positive")
        if self.base_channels < 1:
            raise ValueError("model.base_channels must be positive")

    @property
    def pretrained(self) -> bool:
        """Plain U-Net is always trained from scratch."""
        return False

    @property
    def input_normalization(self) -> InputNormalization:
        """Plain U-Net consumes ``[0, 1]`` scaled imagery directly."""
        return InputNormalization.NONE

    def is_smoke_scale(self, max_unet_base_channels: int) -> bool:
        """Return ``True`` when ``base_channels`` fits the smoke width limit."""
        return self.base_channels <= max_unet_base_channels

    def describe(self) -> str:
        """Return a compact human-readable label for this U-Net spec."""
        return f"U-Net (base_channels={self.base_channels})"

    def to_config_dict(self) -> dict[str, object]:
        """Serialize U-Net settings for inference bundles and metadata."""
        payload: dict[str, object] = {
            "architecture": self.architecture.value,
            "in_channels": self.in_channels,
            "base_channels": self.base_channels,
            "input_normalization": self.input_normalization.value,
        }
        if self.out_channels != DEFAULT_OUT_CHANNELS:
            payload["out_channels"] = self.out_channels
        return payload

    @classmethod
    def from_config(
        cls,
        model_config: Mapping[str, object],
        *,
        allow_pretrained: bool = True,
    ) -> Self:
        """Parse and validate a ``UNetSpec`` from a ``[model]`` mapping."""
        in_channels = _parse_in_channels(model_config)
        out_channels = _parse_out_channels(model_config)
        base_channels = _parse_required_int(model_config, "base_channels")
        pretrained = _parse_optional_bool(model_config, "pretrained", default=False)
        if allow_pretrained and pretrained:
            raise ValueError("model.pretrained is not supported for plain unet")
        normalization = _parse_input_normalization(
            model_config, default=InputNormalization.NONE
        )
        if normalization is not InputNormalization.NONE:
            raise ValueError("model.input_normalization must be 'none' for plain unet")
        return cls(
            base_channels=base_channels,
            in_channels=in_channels,
            out_channels=out_channels,
        )


@dataclass(frozen=True)
class PretrainedBackboneSpec[BackboneT: StrEnum](BaseModelSpec):
    """Base specification for pretrained RGB encoder segmentation architectures.

    Attributes:
        backbone: Strictly typed encoder backbone variant enum.
        pretrained: Whether training initializes from pretrained weights.
        input_normalization: Model-side RGB normalization applied inside
            ``forward()`` after dividing pixels by ``image_scale``.
        in_channels: Expected RGB input band count (must be 3).
    """

    BACKBONE_TYPE: ClassVar[type[StrEnum]]
    DEFAULT_BACKBONE: ClassVar[StrEnum]
    DISPLAY_NAME: ClassVar[str]

    backbone: BackboneT
    pretrained: bool
    input_normalization: InputNormalization
    in_channels: int = RGB_IN_CHANNELS
    out_channels: int = DEFAULT_OUT_CHANNELS

    def __post_init__(self) -> None:
        """Validate RGB channel contract and backbone enum type."""
        if self.in_channels != RGB_IN_CHANNELS:
            raise ValueError(
                f"{self.architecture.value} requires {RGB_IN_CHANNELS} RGB input "
                f"channels; received {self.in_channels}"
            )
        if self.out_channels < 1:
            raise ValueError("model.out_channels must be positive")
        if not isinstance(self.backbone, self.BACKBONE_TYPE):
            valid = ", ".join(member.value for member in self.BACKBONE_TYPE)
            raise TypeError(
                f"model.backbone for {self.architecture.value} must be a "
                f"{self.BACKBONE_TYPE.__name__} ({valid}); received {self.backbone!r}"
            )

    def is_smoke_scale(self, max_unet_base_channels: int) -> bool:
        """Return ``False`` unless a subclass marks a backbone as smoke-scale."""
        del max_unet_base_channels
        return False

    def describe(self) -> str:
        """Return a compact human-readable label including backbone and init mode."""
        suffix = "pretrained" if self.pretrained else "scratch"
        return f"{self.DISPLAY_NAME} ({self.backbone.value}, {suffix})"

    def to_config_dict(self) -> dict[str, object]:
        """Serialize backbone model settings for inference bundles and metadata."""
        payload: dict[str, object] = {
            "architecture": self.architecture.value,
            "in_channels": self.in_channels,
            "backbone": self.backbone.value,
            "input_normalization": self.input_normalization.value,
        }
        if self.out_channels != DEFAULT_OUT_CHANNELS:
            payload["out_channels"] = self.out_channels
        return payload

    @classmethod
    def _default_pretrained_for_backbone(cls, backbone: StrEnum) -> bool:
        """Return the config-level default ``pretrained`` flag for ``backbone``."""
        del backbone
        return True

    @classmethod
    def from_config(
        cls,
        model_config: Mapping[str, object],
        *,
        allow_pretrained: bool = True,
    ) -> Self:
        """Parse and validate a backbone model spec from a ``[model]`` mapping."""
        in_channels = _parse_in_channels(model_config)
        out_channels = _parse_out_channels(model_config)
        backbone = _parse_backbone(
            model_config,
            architecture=cls.ARCHITECTURE,
            backbone_type=cls.BACKBONE_TYPE,
            default=cls.DEFAULT_BACKBONE,
        )
        if allow_pretrained:
            pretrained = _parse_optional_bool(
                model_config,
                "pretrained",
                default=cls._default_pretrained_for_backbone(backbone),
            )
        else:
            pretrained = False
        input_normalization = _parse_input_normalization(
            model_config, default=InputNormalization.IMAGENET
        )
        return cls(
            backbone=backbone,  # type: ignore[arg-type]
            pretrained=pretrained,
            input_normalization=input_normalization,
            in_channels=in_channels,
            out_channels=out_channels,
        )


@dataclass(frozen=True)
class ResNetUNetSpec(PretrainedBackboneSpec[ResNetBackbone]):
    """Specification for a torchvision ResNet encoder with a U-Net decoder."""

    ARCHITECTURE: ClassVar[ModelArchitecture] = ModelArchitecture.RESNET_UNET
    BACKBONE_TYPE: ClassVar[type[StrEnum]] = ResNetBackbone
    DEFAULT_BACKBONE: ClassVar[StrEnum] = DEFAULT_RESNET_BACKBONE
    DISPLAY_NAME: ClassVar[str] = "ResNet-UNet"

    def is_smoke_scale(self, max_unet_base_channels: int) -> bool:
        """Allow ResNet-18 for small offline CPU smoke checks."""
        del max_unet_base_channels
        return self.backbone is ResNetBackbone.RESNET18


@dataclass(frozen=True)
class EfficientNetUNetSpec(PretrainedBackboneSpec[EfficientNetBackbone]):
    """Specification for a torchvision EfficientNet encoder with a U-Net decoder."""

    ARCHITECTURE: ClassVar[ModelArchitecture] = ModelArchitecture.EFFICIENTNET_UNET
    BACKBONE_TYPE: ClassVar[type[StrEnum]] = EfficientNetBackbone
    DEFAULT_BACKBONE: ClassVar[StrEnum] = DEFAULT_EFFICIENTNET_BACKBONE
    DISPLAY_NAME: ClassVar[str] = "EfficientNet-UNet"

    def is_smoke_scale(self, max_unet_base_channels: int) -> bool:
        """Allow compact EfficientNet-B0 for small offline CPU smoke checks."""
        del max_unet_base_channels
        return self.backbone is EfficientNetBackbone.EFFICIENTNET_B0


@dataclass(frozen=True)
class ConvNeXtUNetSpec(PretrainedBackboneSpec[ConvNeXtBackbone]):
    """Specification for a torchvision ConvNeXt encoder with a U-Net decoder."""

    ARCHITECTURE: ClassVar[ModelArchitecture] = ModelArchitecture.CONVNEXT_UNET
    BACKBONE_TYPE: ClassVar[type[StrEnum]] = ConvNeXtBackbone
    DEFAULT_BACKBONE: ClassVar[StrEnum] = DEFAULT_CONVNEXT_BACKBONE
    DISPLAY_NAME: ClassVar[str] = "ConvNeXt-UNet"


@dataclass(frozen=True)
class SwinUNetSpec(PretrainedBackboneSpec[SwinBackbone]):
    """Specification for a torchvision Swin Transformer encoder with a U-Net decoder."""

    ARCHITECTURE: ClassVar[ModelArchitecture] = ModelArchitecture.SWIN_UNET
    BACKBONE_TYPE: ClassVar[type[StrEnum]] = SwinBackbone
    DEFAULT_BACKBONE: ClassVar[StrEnum] = DEFAULT_SWIN_BACKBONE
    DISPLAY_NAME: ClassVar[str] = "Swin-UNet"


@dataclass(frozen=True)
class SegFormerSpec(PretrainedBackboneSpec[SegFormerBackbone]):
    """Specification for a Hugging Face SegFormer segmentation model."""

    ARCHITECTURE: ClassVar[ModelArchitecture] = ModelArchitecture.SEGFORMER
    BACKBONE_TYPE: ClassVar[type[StrEnum]] = SegFormerBackbone
    DEFAULT_BACKBONE: ClassVar[StrEnum] = DEFAULT_SEGFORMER_BACKBONE
    DISPLAY_NAME: ClassVar[str] = "SegFormer"

    def __post_init__(self) -> None:
        """Reject requesting pretrained weights for the synthetic ``tiny`` variant."""
        super().__post_init__()
        if self.pretrained and self.backbone is SegFormerBackbone.TINY:
            raise ValueError("model.pretrained cannot be true for segformer 'tiny'")

    def is_smoke_scale(self, max_unet_base_channels: int) -> bool:
        """Allow synthetic ``tiny`` SegFormer for offline CPU smoke checks."""
        del max_unet_base_channels
        return self.backbone is SegFormerBackbone.TINY

    @classmethod
    def _default_pretrained_for_backbone(cls, backbone: StrEnum) -> bool:
        """Default ``pretrained`` to ``False`` for the synthetic ``tiny`` variant."""
        return backbone is not SegFormerBackbone.TINY


type ModelSpec = (
    UNetSpec
    | ResNetUNetSpec
    | EfficientNetUNetSpec
    | ConvNeXtUNetSpec
    | SwinUNetSpec
    | SegFormerSpec
)

_SPEC_CLASSES: dict[ModelArchitecture, type[BaseModelSpec]] = {
    ModelArchitecture.UNET: UNetSpec,
    ModelArchitecture.RESNET_UNET: ResNetUNetSpec,
    ModelArchitecture.EFFICIENTNET_UNET: EfficientNetUNetSpec,
    ModelArchitecture.CONVNEXT_UNET: ConvNeXtUNetSpec,
    ModelArchitecture.SWIN_UNET: SwinUNetSpec,
    ModelArchitecture.SEGFORMER: SegFormerSpec,
}


def default_input_normalization(
    architecture: ModelArchitecture,
) -> InputNormalization:
    """Return the default model-side normalization for ``architecture``."""
    if architecture is ModelArchitecture.UNET:
        return InputNormalization.NONE
    return InputNormalization.IMAGENET


def model_spec_from_config(
    model_config: Mapping[str, object],
    *,
    allow_pretrained: bool = True,
) -> ModelSpec:
    """Parse and validate a concrete ``ModelSpec`` from a ``[model]`` mapping.

    Args:
        model_config: ``[model]`` mapping from an experiment config or bundle.
        allow_pretrained: When ``False`` (for example inference bundles), force
            ``pretrained=False`` in the returned specification.

    Returns:
        Validated concrete ``ModelSpec`` subclass for the configured architecture.

    Raises:
        TypeError: If any field has an unexpected value type.
        ValueError: If the architecture or its parameters are invalid.
    """
    architecture = _parse_architecture(model_config)
    spec_cls = _SPEC_CLASSES[architecture]
    spec = spec_cls.from_config(model_config, allow_pretrained=allow_pretrained)
    if not isinstance(
        spec,
        (
            UNetSpec,
            ResNetUNetSpec,
            EfficientNetUNetSpec,
            ConvNeXtUNetSpec,
            SwinUNetSpec,
            SegFormerSpec,
        ),
    ):
        raise TypeError(f"Unexpected model spec class: {type(spec).__name__}")
    return spec


def describe_model(spec: ModelSpec) -> str:
    """Return a compact human-readable label for a ``ModelSpec``."""
    return spec.describe()


def _parse_architecture(model_config: Mapping[str, object]) -> ModelArchitecture:
    """Extract and validate ``model.architecture`` from a config mapping."""
    raw_arch = model_config.get("architecture")
    if not isinstance(raw_arch, str):
        raise TypeError("model.architecture must be a string")
    try:
        return ModelArchitecture(raw_arch)
    except ValueError as error:
        valid = ", ".join(member.value for member in ModelArchitecture)
        raise ValueError(f"model.architecture must be one of: {valid}") from error


def _parse_in_channels(model_config: Mapping[str, object]) -> int:
    """Extract and validate ``model.in_channels``, defaulting to RGB (3)."""
    raw_in_channels = model_config.get("in_channels", RGB_IN_CHANNELS)
    if isinstance(raw_in_channels, bool) or not isinstance(raw_in_channels, int):
        raise TypeError("model.in_channels must be an integer")
    return raw_in_channels


def _parse_out_channels(model_config: Mapping[str, object]) -> int:
    """Extract and validate ``model.out_channels``, defaulting to binary (1)."""
    raw_out_channels = model_config.get("out_channels", DEFAULT_OUT_CHANNELS)
    if isinstance(raw_out_channels, bool) or not isinstance(raw_out_channels, int):
        raise TypeError("model.out_channels must be an integer")
    return raw_out_channels


def _parse_required_int(model_config: Mapping[str, object], field_name: str) -> int:
    """Extract a required integer field from ``model_config``."""
    raw_value = model_config.get(field_name)
    if raw_value is None:
        raise ValueError(f"model.{field_name} is required")
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        raise TypeError(f"model.{field_name} must be an integer")
    return raw_value


def _parse_optional_bool(
    model_config: Mapping[str, object],
    field_name: str,
    *,
    default: bool,
) -> bool:
    """Extract an optional boolean field from ``model_config``."""
    raw_value = model_config.get(field_name)
    if raw_value is None:
        return default
    if not isinstance(raw_value, bool):
        raise TypeError(f"model.{field_name} must be a boolean")
    return raw_value


def _parse_backbone(
    model_config: Mapping[str, object],
    *,
    architecture: ModelArchitecture,
    backbone_type: type[StrEnum],
    default: StrEnum,
) -> StrEnum:
    """Extract and validate ``model.backbone`` against ``backbone_type``."""
    raw_backbone = model_config.get("backbone")
    if raw_backbone is None:
        return default
    if not isinstance(raw_backbone, str) or not raw_backbone.strip():
        raise TypeError("model.backbone must be a non-empty string")
    try:
        return backbone_type(raw_backbone.strip())
    except ValueError as error:
        valid = ", ".join(member.value for member in backbone_type)
        raise ValueError(
            f"model.backbone for {architecture.value} must be one of: {valid}"
        ) from error


def _parse_input_normalization(
    model_config: Mapping[str, object],
    *,
    default: InputNormalization,
) -> InputNormalization:
    """Extract and validate ``model.input_normalization``."""
    raw_norm = model_config.get("input_normalization")
    if raw_norm is None:
        return default
    if not isinstance(raw_norm, str):
        raise TypeError("model.input_normalization must be a string")
    try:
        return InputNormalization(raw_norm)
    except ValueError as error:
        valid = ", ".join(member.value for member in InputNormalization)
        raise ValueError(
            f"model.input_normalization must be one of: {valid}"
        ) from error
