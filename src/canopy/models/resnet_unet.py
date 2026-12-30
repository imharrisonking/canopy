"""Pretrained ResNet-backed U-Net for binary building-footprint segmentation."""

from __future__ import annotations

from typing import assert_never

from torch import Tensor, nn
from torch.nn import functional
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    resnet18,
    resnet34,
)

from canopy.models.base import (
    BINARY_OUTPUT_CHANNELS,
    DEFAULT_DECODER_CHANNELS,
    PretrainedSegmentationModel,
    validate_decoder_channels,
)
from canopy.models.spec import RGB_IN_CHANNELS, ResNetBackbone
from canopy.models.unet import DoubleConv, UpBlock

# ResNet-18 / ResNet-34 stage widths at strides (2, 4, 8, 16, 32).
RESNET_BASIC_STAGE_CHANNELS: tuple[int, int, int, int, int] = (64, 64, 128, 256, 512)


class ResNetUNet(PretrainedSegmentationModel):
    """U-Net with a torchvision ResNet encoder and bilinear skip decoder.

    Accepts arbitrary spatial dimensions (including 650 x 650 SpaceNet 2 tiles)
    by interpolating each decoder stage to match its corresponding encoder skip
    map and upsampling the final stage back to the exact input resolution.

    Attributes:
        backbone: Resolved ResNet backbone identifier.
        in_channels: Expected input band count (must be 3 for RGB ResNet).
        decoder_channels: Channel widths for the four U-Net decoder stages.
        normalize_imagenet: Whether inputs are standardized with ImageNet
            per-channel mean and standard deviation before the encoder stem.
    """

    def __init__(
        self,
        *,
        backbone: ResNetBackbone,
        pretrained: bool,
        normalize_imagenet: bool,
        in_channels: int = RGB_IN_CHANNELS,
        out_channels: int = BINARY_OUTPUT_CHANNELS,
        decoder_channels: tuple[int, int, int, int] = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the ResNet encoder stages, U-Net decoder, and output head.

        Args:
            backbone: ResNet variant (``ResNetBackbone.RESNET18`` or
                ``ResNetBackbone.RESNET34``).
            pretrained: Whether to load torchvision ImageNet-1k weights. Pass
                ``False`` when loading fine-tuned checkpoints or running offline
                tests.
            normalize_imagenet: Standardize scaled ``[0, 1]`` RGB inputs using
                ImageNet channel statistics inside ``forward``.
            in_channels: Expected number of RGB input bands (must be 3).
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
            case ResNetBackbone.RESNET18:
                encoder = resnet18(
                    weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                )
            case ResNetBackbone.RESNET34:
                encoder = resnet34(
                    weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
                )
            case _:
                assert_never(backbone)

        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.maxpool = encoder.maxpool
        self.encoder1 = encoder.layer1
        self.encoder2 = encoder.layer2
        self.encoder3 = encoder.layer3
        self.encoder4 = encoder.layer4

        c0, c1, c2, c3, c4 = RESNET_BASIC_STAGE_CHANNELS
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
