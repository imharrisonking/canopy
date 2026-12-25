"""Pretrained Swin Transformer U-Net for binary building-footprint segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import (
    Swin_T_Weights,
    Swin_V2_T_Weights,
    swin_t,
    swin_v2_t,
)

from canopy.models.resnet_unet import IMAGENET_CHANNEL_MEAN, IMAGENET_CHANNEL_STD
from canopy.models.spec import DEFAULT_SWIN_BACKBONE, SwinBackbone
from canopy.models.unet import DoubleConv, UpBlock

DEFAULT_SWIN_IN_CHANNELS = 3
DEFAULT_SWIN_DECODER_CHANNELS: tuple[int, int, int, int] = (256, 128, 64, 32)


class SwinUNet(nn.Module):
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

    _image_mean: Tensor
    _image_std: Tensor

    def __init__(
        self,
        *,
        backbone: SwinBackbone | str = DEFAULT_SWIN_BACKBONE,
        pretrained: bool = True,
        in_channels: int = DEFAULT_SWIN_IN_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_SWIN_DECODER_CHANNELS,
        normalize_imagenet: bool = True,
    ) -> None:
        """Initialize the Swin Transformer encoder stages, U-Net decoder, and head.

        Args:
            backbone: Swin variant (``swin_v2_t`` or ``swin_t``).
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
        if in_channels != DEFAULT_SWIN_IN_CHANNELS:
            raise ValueError(
                f"SwinUNet requires {DEFAULT_SWIN_IN_CHANNELS} RGB input channels; "
                f"received {in_channels}"
            )
        if len(decoder_channels) != 4 or any(width < 1 for width in decoder_channels):
            raise ValueError(
                "decoder_channels must contain exactly four positive integers"
            )
        resolved_backbone = SwinBackbone(backbone)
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

        if resolved_backbone is SwinBackbone.SWIN_T:
            encoder = swin_t(
                weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
            )
        else:
            encoder = swin_v2_t(
                weights=Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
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

        h1 = self.stage1(features)
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)

        skip1 = h1.permute(0, 3, 1, 2).contiguous()
        skip2 = h2.permute(0, 3, 1, 2).contiguous()
        skip3 = h3.permute(0, 3, 1, 2).contiguous()
        center = h4.permute(0, 3, 1, 2).contiguous()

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
