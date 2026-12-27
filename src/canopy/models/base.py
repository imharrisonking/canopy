"""Shared PyTorch base classes, constants, and validation helpers for models."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from canopy.models.spec import RGB_IN_CHANNELS

INPUT_TENSOR_NDIM = 4
BINARY_OUTPUT_CHANNELS = 1
DECODER_STAGE_COUNT = 4
DEFAULT_DECODER_CHANNELS: tuple[int, int, int, int] = (256, 128, 64, 32)
IMAGENET_CHANNEL_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_CHANNEL_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
# Broadcast shape (batch=1, channels=3, height=1, width=1) for NCHW image tensors.
IMAGENET_STATS_SHAPE: tuple[int, int, int, int] = (1, RGB_IN_CHANNELS, 1, 1)


def validate_decoder_channels(decoder_channels: tuple[int, int, int, int]) -> None:
    """Verify that a four-stage U-Net decoder channel schedule is valid.

    Args:
        decoder_channels: Output widths for each of the four decoder stages.

    Raises:
        ValueError: If the tuple length is not ``DECODER_STAGE_COUNT`` or any
            channel width is less than one.
    """
    if len(decoder_channels) != DECODER_STAGE_COUNT or any(
        width < 1 for width in decoder_channels
    ):
        raise ValueError(
            f"decoder_channels must contain exactly {DECODER_STAGE_COUNT} "
            "positive integers"
        )


class SegmentationModel(nn.Module):
    """Base PyTorch module enforcing the 4D NCHW input contract across models.

    Attributes:
        in_channels: Expected number of input image bands.
    """

    def __init__(self, *, in_channels: int) -> None:
        """Initialize the shared input channel contract.

        Args:
            in_channels: Positive number of expected input image channels.

        Raises:
            ValueError: If ``in_channels`` is less than one.
        """
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        self.in_channels = in_channels

    def _validate_inputs(self, inputs: Tensor) -> None:
        """Verify that ``inputs`` is a 4D ``(B, C, H, W)`` batch with expected bands.

        Args:
            inputs: Candidate input image batch tensor.

        Raises:
            ValueError: If rank is not 4 or channel count mismatches
                ``self.in_channels``.
        """
        if inputs.ndim != INPUT_TENSOR_NDIM or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected (batch, {self.in_channels}, height, width) input; "
                f"received {tuple(inputs.shape)}"
            )


class PretrainedSegmentationModel(SegmentationModel):
    """Base class for RGB segmentation models with optional ImageNet normalization.

    Registers non-persistent ImageNet channel statistics buffers once so every
    pretrained backbone shares identical input validation and standardization
    without polluting saved checkpoint ``state_dict`` keys.

    Attributes:
        in_channels: Expected RGB input band count (must be 3).
        normalize_imagenet: Whether ``[0, 1]`` RGB inputs are standardized with
            ImageNet mean and standard deviation before the encoder stem.
    """

    _image_mean: Tensor
    _image_std: Tensor

    def __init__(
        self,
        *,
        in_channels: int,
        normalize_imagenet: bool,
    ) -> None:
        """Validate the 3-band RGB contract and register ImageNet stat buffers.

        Args:
            in_channels: Expected number of input RGB channels (must be 3).
            normalize_imagenet: Apply ImageNet per-channel mean/std
                standardization inside ``_prepare_inputs``.

        Raises:
            ValueError: If ``in_channels`` is not 3.
        """
        if in_channels != RGB_IN_CHANNELS:
            raise ValueError(
                f"{type(self).__name__} requires {RGB_IN_CHANNELS} RGB input "
                f"channels; received {in_channels}"
            )
        super().__init__(in_channels=in_channels)
        self.normalize_imagenet = normalize_imagenet
        self.register_buffer(
            "_image_mean",
            torch.tensor(IMAGENET_CHANNEL_MEAN, dtype=torch.float32).view(
                IMAGENET_STATS_SHAPE
            ),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor(IMAGENET_CHANNEL_STD, dtype=torch.float32).view(
                IMAGENET_STATS_SHAPE
            ),
            persistent=False,
        )

    def _prepare_inputs(self, inputs: Tensor) -> Tensor:
        """Validate input dimensions and apply optional ImageNet standardization.

        Args:
            inputs: Batch of ``[0, 1]`` scaled RGB images with shape
                ``(batch, 3, height, width)``.

        Returns:
            Validated (and optionally ImageNet-standardized) tensor ready for
            the encoder stem.
        """
        self._validate_inputs(inputs)
        if not self.normalize_imagenet:
            return inputs
        mean = self._image_mean.to(device=inputs.device, dtype=inputs.dtype)
        std = self._image_std.to(device=inputs.device, dtype=inputs.dtype)
        return (inputs - mean) / std
