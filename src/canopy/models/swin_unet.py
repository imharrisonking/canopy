"""Pretrained Swin Transformer U-Net for binary building-footprint segmentation."""

from __future__ import annotations

from typing import assert_never

from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import (
    Swin_T_Weights,
    Swin_V2_T_Weights,
    swin_t,
    swin_v2_t,
)

from canopy.models.base import (
    BINARY_OUTPUT_CHANNELS,
    DEFAULT_DECODER_CHANNELS,
    PretrainedSegmentationModel,
    validate_decoder_channels,
)
from canopy.models.spec import RGB_IN_CHANNELS, SwinBackbone
from canopy.models.unet import DoubleConv, UpBlock

# Swin-Tiny / Swin-V2-Tiny stage widths at strides (4, 8, 16, 32).
SWIN_STAGE_CHANNELS: tuple[int, int, int, int] = (96, 192, 384, 768)
# Permutation mapping torchvision Swin (B, H, W, C) outputs to NCHW (B, C, H, W).
NHWC_TO_NCHW_AXES: tuple[int, int, int, int] = (0, 3, 1, 2)


class SwinUNet(PretrainedSegmentationModel):
    """Hierarchical shifted-window Vision Transformer with a U-Net skip decoder.

    Uses permissively licensed ``torchvision`` Swin / Swin-V2 encoders
    (BSD-3-Clause), permutes internal channel-last stage outputs back to NCHW
    feature pyramids (strides 4, 8, 16, and 32), and progressively decodes to
    exact input dimensions (such as 650 x 650 SpaceNet 2 tiles).

    Attributes:
        backbone: Resolved Swin backbone identifier (``swin_v2_t`` or ``swin_t``).
        in_channels: Expected input RGB band count (must be 3).
        decoder_channels: Channel widths for the decoder stages.
        normalize_imagenet: Whether ``[0, 1]`` RGB inputs are standardized with
            ImageNet channel statistics inside ``forward``.
    """

    def __init__(
        self,
        *,
        backbone: SwinBackbone,
        pretrained: bool,
        normalize_imagenet: bool,
        in_channels: int = RGB_IN_CHANNELS,
        out_channels: int = BINARY_OUTPUT_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the Swin Transformer encoder stages, U-Net decoder, and head.

        Args:
            backbone: Swin variant (``SwinBackbone.SWIN_V2_T`` or
                ``SwinBackbone.SWIN_T``).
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
            case SwinBackbone.SWIN_T:
                encoder = swin_t(
                    weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
                )
            case SwinBackbone.SWIN_V2_T:
                encoder = swin_v2_t(
                    weights=Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
                )
            case _:
                assert_never(backbone)

        features = encoder.features
        self.stage1 = nn.Sequential(features[0], features[1])
        self.stage2 = nn.Sequential(features[2], features[3])
        self.stage3 = nn.Sequential(features[4], features[5])
        self.stage4 = nn.Sequential(features[6], features[7])

        c1, c2, c3, c4 = SWIN_STAGE_CHANNELS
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

        h1 = self.stage1(features)
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)

        skip1 = h1.permute(*NHWC_TO_NCHW_AXES).contiguous()
        skip2 = h2.permute(*NHWC_TO_NCHW_AXES).contiguous()
        skip3 = h3.permute(*NHWC_TO_NCHW_AXES).contiguous()
        center = h4.permute(*NHWC_TO_NCHW_AXES).contiguous()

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
