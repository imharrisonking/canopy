"""Pretrained ConvNeXt-backed U-Net for binary building-footprint segmentation."""

from __future__ import annotations

from typing import assert_never

from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_small,
    convnext_tiny,
)

from canopy.models.base import (
    BINARY_OUTPUT_CHANNELS,
    DEFAULT_DECODER_CHANNELS,
    PretrainedSegmentationModel,
    validate_decoder_channels,
)
from canopy.models.spec import RGB_IN_CHANNELS, ConvNeXtBackbone
from canopy.models.unet import DoubleConv, UpBlock

# ConvNeXt-Tiny / ConvNeXt-Small stage widths at strides (4, 8, 16, 32).
CONVNEXT_STAGE_CHANNELS: tuple[int, int, int, int] = (96, 192, 384, 768)


class ConvNeXtUNet(PretrainedSegmentationModel):
    """U-Net with a torchvision ConvNeXt encoder and progressive skip decoder.

    Extracts four hierarchical feature stages (strides 4, 8, 16, and 32), fuses
    them via U-Net skip blocks, and progressively upsamples from stride 4 to
    stride 2 and exact full input resolution so building edges stay sharp on
    arbitrary dimensions (including 650 x 650 SpaceNet 2 tiles).

    Attributes:
        backbone: Resolved ConvNeXt backbone identifier.
        in_channels: Expected input RGB band count (must be 3).
        decoder_channels: Channel widths for the decoder stages.
        normalize_imagenet: Whether ``[0, 1]`` RGB inputs are standardized with
            ImageNet channel statistics inside ``forward``.
    """

    def __init__(
        self,
        *,
        backbone: ConvNeXtBackbone,
        pretrained: bool,
        normalize_imagenet: bool,
        in_channels: int = RGB_IN_CHANNELS,
        out_channels: int = BINARY_OUTPUT_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the ConvNeXt encoder stages, U-Net decoder, and output head.

        Args:
            backbone: ConvNeXt variant (``ConvNeXtBackbone.CONVNEXT_TINY`` or
                ``ConvNeXtBackbone.CONVNEXT_SMALL``).
            pretrained: Whether to load torchvision ImageNet-1k weights. Pass
                ``False`` when loading fine-tuned checkpoints or running offline
                tests.
            normalize_imagenet: Standardize scaled ``[0, 1]`` RGB inputs using
                ImageNet channel statistics inside ``forward``.
            in_channels: Expected number of input RGB channels (must be 3).
            decoder_channels: Output channel widths for the three skip-fusion
                stages (strides 16, 8, 4) and the stride-2/full-res refinement
                head.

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
            case ConvNeXtBackbone.CONVNEXT_TINY:
                encoder = convnext_tiny(
                    weights=(
                        ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
                    )
                )
            case ConvNeXtBackbone.CONVNEXT_SMALL:
                encoder = convnext_small(
                    weights=(
                        ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
                    )
                )
            case _:
                assert_never(backbone)

        features = encoder.features
        self.stage1 = nn.Sequential(features[0], features[1])
        self.stage2 = nn.Sequential(features[2], features[3])
        self.stage3 = nn.Sequential(features[4], features[5])
        self.stage4 = nn.Sequential(features[6], features[7])

        c1, c2, c3, c4 = CONVNEXT_STAGE_CHANNELS
        self.decoder3 = UpBlock(c4, c3, decoder_channels[0])
        self.decoder2 = UpBlock(decoder_channels[0], c2, decoder_channels[1])
        self.decoder1 = UpBlock(decoder_channels[1], c1, decoder_channels[2])
        self.half_refine = DoubleConv(decoder_channels[2], decoder_channels[3])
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

        skip1 = self.stage1(features)
        skip2 = self.stage2(skip1)
        skip3 = self.stage3(skip2)
        center = self.stage4(skip3)

        decoded = self.decoder3(center, skip3)
        decoded = self.decoder2(decoded, skip2)
        decoded = self.decoder1(decoded, skip1)

        height, width = inputs.shape[-2:]
        half_size = ((height + 1) // 2, (width + 1) // 2)
        half = functional.interpolate(
            decoded, size=half_size, mode="bilinear", align_corners=False
        )
        half = self.half_refine(half)
        full = functional.interpolate(
            half, size=(height, width), mode="bilinear", align_corners=False
        )
        return self.output(self.final_refine(full))
