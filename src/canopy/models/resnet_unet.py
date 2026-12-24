"""Pretrained ResNet-backed U-Net for binary building-footprint segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    resnet18,
    resnet34,
)

from canopy.models.spec import DEFAULT_RESNET_BACKBONE, ResNetBackbone
from canopy.models.unet import DoubleConv, UpBlock

DEFAULT_RESNET_IN_CHANNELS = 3
DEFAULT_RESNET_DECODER_CHANNELS: tuple[int, int, int, int] = (256, 128, 64, 32)
IMAGENET_CHANNEL_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_CHANNEL_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class ResNetUNet(nn.Module):
    """U-Net with a torchvision ResNet encoder and bilinear skip decoder.

    Accepts arbitrary spatial dimensions (including 650 x 650 SpaceNet 2 tiles)
    by interpolating each decoder stage to match its corresponding encoder skip
    map and upsampling the final stage back to the exact input resolution.

    Attributes:
        backbone: Resolved ResNet backbone identifier.
        in_channels: Expected input band count (must be 3 for RGB ResNet).
        normalize_imagenet: Whether inputs are standardized with ImageNet
            per-channel mean and standard deviation before the encoder stem.
    """

    _image_mean: Tensor
    _image_std: Tensor

    def __init__(
        self,
        *,
        backbone: ResNetBackbone | str = DEFAULT_RESNET_BACKBONE,
        pretrained: bool = True,
        in_channels: int = DEFAULT_RESNET_IN_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_RESNET_DECODER_CHANNELS,
        normalize_imagenet: bool = True,
    ) -> None:
        """Initialize the ResNet encoder stages, U-Net decoder, and output head.

        Args:
            backbone: ResNet variant (``resnet18`` or ``resnet34``).
            pretrained: Whether to load torchvision ImageNet-1k weights. Set
                ``False`` when loading fine-tuned checkpoints or running offline
                tests.
            in_channels: Expected number of RGB input bands (must be 3).
            decoder_channels: Output channel widths for the four U-Net decoder
                stages from deepest (stride 16) to shallowest (stride 2).
            normalize_imagenet: Standardize scaled ``[0, 1]`` RGB inputs using
                ImageNet channel statistics inside ``forward``.

        Raises:
            ValueError: If ``in_channels`` is not 3, ``backbone`` is unknown,
                or ``decoder_channels`` does not have four positive widths.
        """
        super().__init__()
        if in_channels != DEFAULT_RESNET_IN_CHANNELS:
            raise ValueError(
                f"ResNetUNet requires {DEFAULT_RESNET_IN_CHANNELS} RGB input channels; "
                f"received {in_channels}"
            )
        if len(decoder_channels) != 4 or any(width < 1 for width in decoder_channels):
            raise ValueError(
                "decoder_channels must contain exactly four positive integers"
            )
        resolved_backbone = ResNetBackbone(backbone)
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

        if resolved_backbone is ResNetBackbone.RESNET18:
            encoder = resnet18(
                weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
        else:
            encoder = resnet34(
                weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            )

        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.maxpool = encoder.maxpool
        self.encoder1 = encoder.layer1
        self.encoder2 = encoder.layer2
        self.encoder3 = encoder.layer3
        self.encoder4 = encoder.layer4

        self.decoder4 = UpBlock(512, 256, decoder_channels[0])
        self.decoder3 = UpBlock(decoder_channels[0], 128, decoder_channels[1])
        self.decoder2 = UpBlock(decoder_channels[1], 64, decoder_channels[2])
        self.decoder1 = UpBlock(decoder_channels[2], 64, decoder_channels[3])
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

        skip0 = self.stem(features)
        skip1 = self.encoder1(self.maxpool(skip0))
        skip2 = self.encoder2(skip1)
        skip3 = self.encoder3(skip2)
        center = self.encoder4(skip3)

        decoded = self.decoder4(center, skip3)
        decoded = self.decoder3(decoded, skip2)
        decoded = self.decoder2(decoded, skip1)
        decoded = self.decoder1(decoded, skip0)
        upsampled = functional.interpolate(
            decoded, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.output(self.final_refine(upsampled))
