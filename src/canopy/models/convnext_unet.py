"""Pretrained ConvNeXt-backed U-Net for binary building-footprint segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_small,
    convnext_tiny,
)

from canopy.models.resnet_unet import IMAGENET_CHANNEL_MEAN, IMAGENET_CHANNEL_STD
from canopy.models.spec import DEFAULT_CONVNEXT_BACKBONE, ConvNeXtBackbone
from canopy.models.unet import DoubleConv, UpBlock

DEFAULT_CONVNEXT_IN_CHANNELS = 3
DEFAULT_CONVNEXT_DECODER_CHANNELS: tuple[int, int, int, int] = (256, 128, 64, 32)


class ConvNeXtUNet(nn.Module):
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

    _image_mean: Tensor
    _image_std: Tensor

    def __init__(
        self,
        *,
        backbone: ConvNeXtBackbone | str = DEFAULT_CONVNEXT_BACKBONE,
        pretrained: bool = True,
        in_channels: int = DEFAULT_CONVNEXT_IN_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_CONVNEXT_DECODER_CHANNELS,
        normalize_imagenet: bool = True,
    ) -> None:
        """Initialize the ConvNeXt encoder stages, U-Net decoder, and output head.

        Args:
            backbone: ConvNeXt variant (``convnext_tiny`` or ``convnext_small``).
            pretrained: Whether to load torchvision ImageNet-1k weights. Set
                ``False`` when loading fine-tuned checkpoints or running offline
                tests.
            in_channels: Expected number of input RGB channels (must be 3).
            decoder_channels: Output channel widths for the three skip-fusion
                stages (strides 16, 8, 4) and the stride-2/full-res refinement
                head.
            normalize_imagenet: Standardize scaled ``[0, 1]`` RGB inputs using
                ImageNet channel statistics inside ``forward``.

        Raises:
            ValueError: If ``in_channels`` is not 3, ``backbone`` is unknown,
                or ``decoder_channels`` does not have four positive widths.
        """
        super().__init__()
        if in_channels != DEFAULT_CONVNEXT_IN_CHANNELS:
            raise ValueError(
                f"ConvNeXtUNet requires {DEFAULT_CONVNEXT_IN_CHANNELS} RGB input "
                f"channels; received {in_channels}"
            )
        if len(decoder_channels) != 4 or any(width < 1 for width in decoder_channels):
            raise ValueError(
                "decoder_channels must contain exactly four positive integers"
            )
        resolved_backbone = ConvNeXtBackbone(backbone)
        self.backbone = resolved_backbone
        self.in_channels = in_channels
        self.decoder_channels = decoder_channels
        self.normalize_imagenet = normalize_imagenet

        self.register_buffer(
            "_image_mean",
            torch.tensor(IMAGENET_CHANNEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor(IMAGENET_CHANNEL_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        if resolved_backbone is ConvNeXtBackbone.CONVNEXT_SMALL:
            encoder = convnext_small(
                weights=ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            )
        else:
            encoder = convnext_tiny(
                weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            )
        features = encoder.features
        self.stage1 = nn.Sequential(features[0], features[1])
        self.stage2 = nn.Sequential(features[2], features[3])
        self.stage3 = nn.Sequential(features[4], features[5])
        self.stage4 = nn.Sequential(features[6], features[7])

        self.decoder3 = UpBlock(768, 384, decoder_channels[0])
        self.decoder2 = UpBlock(decoder_channels[0], 192, decoder_channels[1])
        self.decoder1 = UpBlock(decoder_channels[1], 96, decoder_channels[2])
        self.half_refine = DoubleConv(decoder_channels[2], decoder_channels[3])
        self.final_refine = DoubleConv(decoder_channels[3], decoder_channels[3])
        self.output = nn.Conv2d(decoder_channels[3], 1, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return binary building logits aligned to the input image grid.

        Args:
            inputs: Batch of RGB images with shape ``(batch, 3, height, width)``.

        Returns:
            Logits with shape ``(batch, 1, height, width)``.

        Raises:
            ValueError: If ``inputs`` is not a 4D tensor with 3 channels.
        """
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected (batch, {self.in_channels}, height, width) input; "
                f"received {tuple(inputs.shape)}"
            )
        features = inputs
        if self.normalize_imagenet:
            mean = self._image_mean.to(device=inputs.device, dtype=inputs.dtype)
            std = self._image_std.to(device=inputs.device, dtype=inputs.dtype)
            features = (features - mean) / std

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
