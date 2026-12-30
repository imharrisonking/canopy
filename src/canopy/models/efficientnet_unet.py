"""Pretrained EfficientNet-backed U-Net for compact building-footprint segmentation."""

from __future__ import annotations

from typing import assert_never

from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from canopy.models.base import (
    BINARY_OUTPUT_CHANNELS,
    DEFAULT_DECODER_CHANNELS,
    PretrainedSegmentationModel,
    validate_decoder_channels,
)
from canopy.models.spec import RGB_IN_CHANNELS, EfficientNetBackbone
from canopy.models.unet import DoubleConv, UpBlock

# EfficientNet-B0 stage widths at strides (2, 4, 8, 16, 32).
EFFICIENTNET_B0_STAGE_CHANNELS: tuple[int, int, int, int, int] = (
    16,
    24,
    40,
    112,
    1280,
)


class EfficientNetUNet(PretrainedSegmentationModel):
    """Compact U-Net with a torchvision EfficientNet encoder and skip decoder.

    Extracts five multi-scale feature stages (strides 2, 4, 8, 16, and 32) and
    reconstructs full-resolution logits for arbitrary spatial input dimensions
    such as 650 x 650 SpaceNet 2 tiles.

    Attributes:
        backbone: Resolved EfficientNet backbone identifier.
        in_channels: Expected input RGB band count (must be 3).
        decoder_channels: Channel widths for the four U-Net decoder stages.
        normalize_imagenet: Whether ``[0, 1]`` RGB inputs are standardized with
            ImageNet channel statistics inside ``forward``.
    """

    def __init__(
        self,
        *,
        backbone: EfficientNetBackbone,
        pretrained: bool,
        normalize_imagenet: bool,
        in_channels: int = RGB_IN_CHANNELS,
        out_channels: int = BINARY_OUTPUT_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the EfficientNet encoder stages, U-Net decoder, and head.

        Args:
            backbone: EfficientNet variant (``EfficientNetBackbone.EFFICIENTNET_B0``).
            pretrained: Whether to initialize encoder weights from torchvision
                ImageNet-1k checkpoints. Pass ``False`` for offline evaluation,
                inference bundles, and unit tests.
            normalize_imagenet: Apply ImageNet mean/std normalization inside
                ``forward`` after dividing raw digital numbers by ``image_scale``.
            in_channels: Expected number of input RGB channels (must be 3).
            decoder_channels: Output channel widths for the four U-Net decoder
                stages from deepest (stride 16) to shallowest (stride 2).

        Raises:
            ValueError: If ``in_channels`` is not 3 or ``decoder_channels`` does
                not have four positive widths.
        """
        super().__init__(
            in_channels=in_channels,
            normalize_imagenet=normalize_imagenet,
        )
        validate_decoder_channels(decoder_channels)
        if out_channels < 1:
            raise ValueError("out_channels must be positive")
        self.backbone = backbone
        self.out_channels = out_channels
        self.decoder_channels = decoder_channels

        match backbone:
            case EfficientNetBackbone.EFFICIENTNET_B0:
                encoder = efficientnet_b0(
                    weights=(
                        EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
                    )
                )
            case _:
                assert_never(backbone)

        features = encoder.features
        self.stage0 = nn.Sequential(features[0], features[1])
        self.stage1 = features[2]
        self.stage2 = features[3]
        self.stage3 = nn.Sequential(features[4], features[5])
        self.stage4 = nn.Sequential(features[6], features[7], features[8])

        c0, c1, c2, c3, c4 = EFFICIENTNET_B0_STAGE_CHANNELS
        self.decoder4 = UpBlock(c4, c3, decoder_channels[0])
        self.decoder3 = UpBlock(decoder_channels[0], c2, decoder_channels[1])
        self.decoder2 = UpBlock(decoder_channels[1], c1, decoder_channels[2])
        self.decoder1 = UpBlock(decoder_channels[2], c0, decoder_channels[3])
        self.final_refine = DoubleConv(decoder_channels[3], decoder_channels[3])
        self.output = nn.Conv2d(decoder_channels[3], out_channels, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return binary building logits aligned to the input image grid.

        Args:
            inputs: Batch of RGB images with shape ``(batch, 3, height, width)``.

        Returns:
            Logits with shape ``(batch, 1, height, width)``.

        Raises:
            ValueError: If ``inputs`` is not a 4D tensor with 3 channels.
        """
        features = self._prepare_inputs(inputs)

        skip0 = self.stage0(features)
        skip1 = self.stage1(skip0)
        skip2 = self.stage2(skip1)
        skip3 = self.stage3(skip2)
        center = self.stage4(skip3)

        decoded = self.decoder4(center, skip3)
        decoded = self.decoder3(decoded, skip2)
        decoded = self.decoder2(decoded, skip1)
        decoded = self.decoder1(decoded, skip0)
        upsampled = functional.interpolate(
            decoded, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.output(self.final_refine(upsampled))
