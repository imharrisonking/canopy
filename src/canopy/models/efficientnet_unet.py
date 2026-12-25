"""Pretrained EfficientNet-backed U-Net for compact building-footprint segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from canopy.models.resnet_unet import IMAGENET_CHANNEL_MEAN, IMAGENET_CHANNEL_STD
from canopy.models.spec import DEFAULT_EFFICIENTNET_BACKBONE, EfficientNetBackbone
from canopy.models.unet import DoubleConv, UpBlock

DEFAULT_EFFICIENTNET_IN_CHANNELS = 3
DEFAULT_EFFICIENTNET_DECODER_CHANNELS: tuple[int, int, int, int] = (256, 128, 64, 32)


class EfficientNetUNet(nn.Module):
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

    _image_mean: Tensor
    _image_std: Tensor

    def __init__(
        self,
        *,
        backbone: EfficientNetBackbone | str = DEFAULT_EFFICIENTNET_BACKBONE,
        pretrained: bool = True,
        in_channels: int = DEFAULT_EFFICIENTNET_IN_CHANNELS,
        decoder_channels: tuple[
            int, int, int, int
        ] = DEFAULT_EFFICIENTNET_DECODER_CHANNELS,
        normalize_imagenet: bool = True,
    ) -> None:
        """Initialize the EfficientNet encoder stages, U-Net decoder, and head.

        Args:
            backbone: EfficientNet variant (currently ``efficientnet_b0``).
            pretrained: Whether to initialize encoder weights from torchvision
                ImageNet-1k checkpoints. Keep ``False`` for offline evaluation,
                inference bundles, and unit tests.
            in_channels: Expected number of input RGB channels (must be 3).
            decoder_channels: Output channel widths for the four U-Net decoder
                stages from deepest (stride 16) to shallowest (stride 2).
            normalize_imagenet: Apply ImageNet mean/std normalization inside
                ``forward`` after dividing raw digital numbers by ``image_scale``.

        Raises:
            ValueError: If ``in_channels`` is not 3, ``backbone`` is unknown,
                or ``decoder_channels`` does not have four positive widths.
        """
        super().__init__()
        if in_channels != DEFAULT_EFFICIENTNET_IN_CHANNELS:
            raise ValueError(
                f"EfficientNetUNet requires {DEFAULT_EFFICIENTNET_IN_CHANNELS} RGB "
                f"input channels; received {in_channels}"
            )
        if len(decoder_channels) != 4 or any(width < 1 for width in decoder_channels):
            raise ValueError(
                "decoder_channels must contain exactly four positive integers"
            )
        resolved_backbone = EfficientNetBackbone(backbone)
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

        encoder = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        features = encoder.features
        self.stage0 = nn.Sequential(features[0], features[1])
        self.stage1 = features[2]
        self.stage2 = features[3]
        self.stage3 = nn.Sequential(features[4], features[5])
        self.stage4 = nn.Sequential(features[6], features[7], features[8])

        self.decoder4 = UpBlock(1280, 112, decoder_channels[0])
        self.decoder3 = UpBlock(decoder_channels[0], 40, decoder_channels[1])
        self.decoder2 = UpBlock(decoder_channels[1], 24, decoder_channels[2])
        self.decoder1 = UpBlock(decoder_channels[2], 16, decoder_channels[3])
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
