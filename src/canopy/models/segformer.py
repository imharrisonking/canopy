"""Compact SegFormer wrapper for binary building-footprint segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from canopy.models.resnet_unet import IMAGENET_CHANNEL_MEAN, IMAGENET_CHANNEL_STD
from canopy.models.spec import DEFAULT_SEGFORMER_BACKBONE, SegFormerBackbone

DEFAULT_SEGFORMER_IN_CHANNELS = 3


def _build_offline_segformer_config(
    backbone: SegFormerBackbone, *, in_channels: int
) -> SegformerConfig:
    """Build a deterministic offline SegFormer config matching pretrained weights.

    Using explicit architecture dimensions allows checkpoint evaluation,
    ``safetensors`` bundle inference, and CPU smoke tests to instantiate the
    exact SegFormer graph without contacting Hugging Face Hub.
    """
    if backbone is SegFormerBackbone.TINY:
        return SegformerConfig(
            num_channels=in_channels,
            num_encoder_blocks=4,
            depths=[1, 1, 1, 1],
            sr_ratios=[8, 4, 2, 1],
            hidden_sizes=[16, 32, 64, 128],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            num_attention_heads=[1, 2, 4, 8],
            mlp_ratios=[4, 4, 4, 4],
            hidden_act="gelu",
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            classifier_dropout_prob=0.1,
            initializer_range=0.02,
            drop_path_rate=0.0,
            layer_norm_eps=1e-6,
            decoder_hidden_size=64,
            reshape_last_stage=True,
            num_labels=1,
        )

    hidden_sizes = (
        [32, 64, 160, 256]
        if backbone is SegFormerBackbone.MIT_B0
        else [64, 128, 320, 512]
    )
    return SegformerConfig(
        num_channels=in_channels,
        num_encoder_blocks=4,
        depths=[2, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1],
        hidden_sizes=hidden_sizes,
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        classifier_dropout_prob=0.1,
        initializer_range=0.02,
        drop_path_rate=0.1,
        layer_norm_eps=1e-6,
        decoder_hidden_size=256,
        reshape_last_stage=True,
        num_labels=1,
    )


class SegFormerSegmentation(nn.Module):
    """SegFormer semantic segmentation model predicting full-resolution logits.

    Wraps ``transformers.SegformerForSemanticSegmentation`` with a single
    binary output channel, optional built-in ImageNet channel standardization,
    and bilinear upsampling from stride-4 decode logits back to exact input
    spatial dimensions (for example 650 x 650 SpaceNet 2 tiles).

    Attributes:
        backbone: Resolved SegFormer variant identifier.
        in_channels: Expected input band count (3 for RGB).
        normalize_imagenet: Whether ``[0, 1]`` RGB inputs are standardized with
            ImageNet mean/std inside ``forward``.
    """

    _image_mean: Tensor
    _image_std: Tensor

    def __init__(
        self,
        *,
        backbone: SegFormerBackbone | str = DEFAULT_SEGFORMER_BACKBONE,
        pretrained: bool = True,
        in_channels: int = DEFAULT_SEGFORMER_IN_CHANNELS,
        normalize_imagenet: bool = True,
    ) -> None:
        """Initialize the SegFormer Mix-Transformer encoder and All-MLP decoder.

        Args:
            backbone: SegFormer variant (``nvidia/mit-b0``, ``nvidia/mit-b1``,
                or ``tiny`` for offline smoke tests).
            pretrained: Whether to initialize encoder weights from Hugging Face
                Hub. Must be ``False`` for ``tiny`` and when loading saved
                checkpoints offline.
            in_channels: Expected number of input RGB channels (must be 3).
            normalize_imagenet: Apply ImageNet channel standardization inside
                ``forward``.

        Raises:
            ValueError: If ``in_channels`` is not 3, ``backbone`` is unknown,
                or ``pretrained=True`` is requested for ``tiny``.
        """
        super().__init__()
        if in_channels != DEFAULT_SEGFORMER_IN_CHANNELS:
            raise ValueError(
                f"SegFormerSegmentation requires {DEFAULT_SEGFORMER_IN_CHANNELS} RGB "
                f"input channels; received {in_channels}"
            )
        resolved_backbone = SegFormerBackbone(backbone)
        if pretrained and resolved_backbone is SegFormerBackbone.TINY:
            raise ValueError(
                "SegFormer 'tiny' variant does not have pretrained weights"
            )

        self.backbone = resolved_backbone
        self.in_channels = in_channels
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

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                resolved_backbone.value,
                num_labels=1,
                ignore_mismatched_sizes=True,
            )
        else:
            config = _build_offline_segformer_config(
                resolved_backbone, in_channels=in_channels
            )
            self.model = SegformerForSemanticSegmentation(config)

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
        outputs = self.model(pixel_values=features)
        logits: Tensor = outputs.logits
        return functional.interpolate(
            logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
