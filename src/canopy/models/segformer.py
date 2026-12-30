"""Compact SegFormer wrapper for binary building-footprint segmentation."""

from __future__ import annotations

from typing import assert_never

from torch import Tensor
from torch.nn import functional
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from canopy.models.base import BINARY_OUTPUT_CHANNELS, PretrainedSegmentationModel
from canopy.models.spec import RGB_IN_CHANNELS, SegFormerBackbone


def _build_offline_segformer_config(
    backbone: SegFormerBackbone,
    *,
    in_channels: int,
    out_channels: int = BINARY_OUTPUT_CHANNELS,
) -> SegformerConfig:
    """Build a deterministic offline SegFormer config matching pretrained weights.

    Using explicit architecture dimensions allows checkpoint evaluation,
    ``safetensors`` bundle inference, and CPU smoke tests to instantiate the
    exact SegFormer graph without contacting Hugging Face Hub.
    """
    match backbone:
        case SegFormerBackbone.TINY:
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
                num_labels=out_channels,
            )
        case SegFormerBackbone.MIT_B0:
            hidden_sizes = [32, 64, 160, 256]
        case SegFormerBackbone.MIT_B1:
            hidden_sizes = [64, 128, 320, 512]
        case _:
            assert_never(backbone)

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
        num_labels=out_channels,
    )


class SegFormerSegmentation(PretrainedSegmentationModel):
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

    def __init__(
        self,
        *,
        backbone: SegFormerBackbone,
        pretrained: bool,
        normalize_imagenet: bool,
        in_channels: int = RGB_IN_CHANNELS,
        out_channels: int = BINARY_OUTPUT_CHANNELS,
    ) -> None:
        """Initialize the SegFormer Mix-Transformer encoder and All-MLP decoder.

        Args:
            backbone: SegFormer variant (``SegFormerBackbone.MIT_B0``,
                ``SegFormerBackbone.MIT_B1``, or ``SegFormerBackbone.TINY`` for
                offline smoke tests).
            pretrained: Whether to initialize encoder weights from Hugging Face
                Hub. Must be ``False`` for ``tiny`` and when loading saved
                checkpoints offline.
            normalize_imagenet: Apply ImageNet channel standardization inside
                ``forward``.
            in_channels: Expected number of input RGB channels (must be 3).

        Raises:
            ValueError: If ``in_channels`` is not 3 or ``pretrained=True`` is
                requested for ``tiny``.
        """
        super().__init__(
            in_channels=in_channels,
            normalize_imagenet=normalize_imagenet,
        )
        if pretrained and backbone is SegFormerBackbone.TINY:
            raise ValueError(
                "SegFormer 'tiny' variant does not have pretrained weights"
            )
        if out_channels < 1:
            raise ValueError("out_channels must be positive")
        self.backbone = backbone
        self.out_channels = out_channels

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                backbone.value,
                num_labels=out_channels,
                ignore_mismatched_sizes=True,
            )
        else:
            config = _build_offline_segformer_config(
                backbone, in_channels=in_channels, out_channels=out_channels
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
        features = self._prepare_inputs(inputs)
        outputs = self.model(pixel_values=features)
        logits: Tensor = outputs.logits
        return functional.interpolate(
            logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
