"""Loss functions for geospatial segmentation with unobserved pixels."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional

from canopy.training.config import (
    DEFAULT_DICE_SMOOTH,
    BCEDiceLossSpec,
    LossSpec,
    WeightedBCELossSpec,
)


def masked_binary_cross_entropy_sum(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    positive_weight: float,
) -> tuple[Tensor, int]:
    """Sum weighted binary cross entropy over observed pixels only.

    Args:
        logits: Raw model outputs with one channel per pixel.
        target: Binary reference mask with the same shape as the logits.
        valid: Mask identifying observed pixels; nodata pixels are false/zero.
        positive_weight: Weight applied to building pixels.

    Returns:
        Differentiable loss sum and the count of included pixels. A zero count
        returns a zero-valued tensor connected to the logits.

    Raises:
        ValueError: If input shapes differ or the positive weight is invalid.
    """
    if logits.shape != target.shape or logits.shape != valid.shape:
        raise ValueError("logits, target, and valid masks must have identical shapes")
    if positive_weight <= 0:
        raise ValueError("positive_weight must be positive")
    valid_pixels = valid >= 0.5
    valid_count = int(valid_pixels.sum().item())
    if not valid_count:
        return logits.sum() * 0, 0
    logits_fp32 = logits.float()
    target_fp32 = target.float()
    pixel_loss = functional.binary_cross_entropy_with_logits(
        logits_fp32,
        target_fp32,
        pos_weight=torch.tensor(
            [positive_weight], dtype=torch.float32, device=logits.device
        ),
        reduction="none",
    )
    return (pixel_loss * valid_pixels).sum(), valid_count


def masked_soft_dice_terms(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor, int]:
    """Compute soft Dice intersection and cardinality sums over observed pixels.

    Args:
        logits: Raw model outputs with one channel per pixel.
        target: Binary reference mask with the same shape as the logits.
        valid: Mask identifying observed pixels; nodata pixels are false/zero.

    Returns:
        Tuple of ``(intersection, cardinality, valid_count)`` where
        ``cardinality = sum(probs) + sum(target)`` over observed pixels.

    Raises:
        ValueError: If input shapes differ.
    """
    if logits.shape != target.shape or logits.shape != valid.shape:
        raise ValueError("logits, target, and valid masks must have identical shapes")
    valid_pixels = valid >= 0.5
    valid_count = int(valid_pixels.sum().item())
    if not valid_count:
        zero = logits.sum() * 0
        return zero, zero, 0
    valid_fp32 = valid_pixels.float()
    probs = torch.sigmoid(logits.float()) * valid_fp32
    targets = target.float() * valid_fp32
    intersection = (probs * targets).sum()
    cardinality = probs.sum() + targets.sum()
    return intersection, cardinality, valid_count


def masked_soft_dice_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    smooth: float = DEFAULT_DICE_SMOOTH,
) -> tuple[Tensor, int]:
    """Compute batch-micro soft Dice loss over observed pixels only.

    Args:
        logits: Raw model outputs with one channel per pixel.
        target: Binary reference mask with the same shape as the logits.
        valid: Mask identifying observed pixels; nodata pixels are false/zero.
        smooth: Positive Laplace smoothing constant preventing zero division.

    Returns:
        Differentiable soft Dice loss in ``[0, 1]`` and observed pixel count.
        A zero count returns a zero-valued tensor connected to the logits.

    Raises:
        ValueError: If input shapes differ or ``smooth`` is not positive.
    """
    if smooth <= 0:
        raise ValueError("smooth must be positive")
    intersection, cardinality, valid_count = masked_soft_dice_terms(
        logits, target, valid
    )
    if not valid_count:
        return logits.sum() * 0, 0
    dice_score = (2.0 * intersection + smooth) / (cardinality + smooth)
    return 1.0 - dice_score, valid_count


def compute_segmentation_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    loss_spec: LossSpec,
) -> tuple[Tensor, int]:
    """Compute the configured nodata-aware training loss over observed pixels.

    Args:
        logits: Raw model outputs with one channel per pixel.
        target: Binary reference mask with the same shape as the logits.
        valid: Mask identifying observed pixels; nodata pixels are false/zero.
        loss_spec: Validated loss specification.

    Returns:
        Mean batch loss tensor and observed pixel count. A zero count returns
        a zero-valued tensor connected to the logits.

    Raises:
        ValueError: If input shapes or loss hyperparameters are invalid.
    """
    match loss_spec:
        case WeightedBCELossSpec(positive_weight=positive_weight):
            bce_sum, valid_count = masked_binary_cross_entropy_sum(
                logits, target, valid, positive_weight=positive_weight
            )
            if not valid_count:
                return bce_sum, 0
            return bce_sum / valid_count, valid_count
        case BCEDiceLossSpec(
            positive_weight=positive_weight,
            dice_weight=dice_weight,
            smooth=smooth,
        ):
            if not 0.0 < dice_weight <= 1.0:
                raise ValueError("dice_weight must lie in (0, 1]")
            bce_sum, valid_count = masked_binary_cross_entropy_sum(
                logits, target, valid, positive_weight=positive_weight
            )
            if not valid_count:
                return bce_sum, 0
            bce_mean = bce_sum / valid_count
            dice_loss, _ = masked_soft_dice_loss(logits, target, valid, smooth=smooth)
            return (1.0 - dice_weight) * bce_mean + dice_weight * dice_loss, valid_count


class LossAccumulator:
    """Accumulate split-level micro loss consistently across batches.

    For ``weighted_bce_with_logits``, averages pixel BCE over all observed
    pixels in the split. For ``bce_dice``, combines the split-micro BCE mean
    with the split-micro soft Dice loss so validation and test losses are
    independent of evaluation batch size.
    """

    def __init__(self, loss_spec: LossSpec) -> None:
        """Initialize empty accumulators for one split."""
        self._loss_spec = loss_spec
        self._bce_sum = 0.0
        self._valid_count = 0
        self._dice_intersection = 0.0
        self._dice_cardinality = 0.0

    @property
    def valid_count(self) -> int:
        """Total number of observed pixels accumulated so far."""
        return self._valid_count

    def update(self, logits: Tensor, target: Tensor, valid: Tensor) -> int:
        """Accumulate loss statistics from one batch without tracking gradients.

        Args:
            logits: Raw model outputs for the batch.
            target: Binary reference mask for the batch.
            valid: Mask identifying observed pixels.

        Returns:
            Number of observed pixels contributed by this batch.
        """
        with torch.no_grad():
            bce_sum, batch_valid = masked_binary_cross_entropy_sum(
                logits,
                target,
                valid,
                positive_weight=self._loss_spec.positive_weight,
            )
            if not batch_valid:
                return 0
            self._bce_sum += float(bce_sum.item())
            self._valid_count += batch_valid
            if isinstance(self._loss_spec, BCEDiceLossSpec):
                intersection, cardinality, _ = masked_soft_dice_terms(
                    logits, target, valid
                )
                self._dice_intersection += float(intersection.item())
                self._dice_cardinality += float(cardinality.item())
            return batch_valid

    def mean_loss(self) -> float:
        """Compute the aggregate split loss over all accumulated batches.

        Returns:
            Scalar split loss matching the configured ``loss_spec``.

        Raises:
            ValueError: If no observed pixels were accumulated.
        """
        if self._valid_count == 0:
            raise ValueError("Cannot compute loss with zero observed pixels")
        bce_mean = self._bce_sum / self._valid_count
        match self._loss_spec:
            case WeightedBCELossSpec():
                return bce_mean
            case BCEDiceLossSpec(dice_weight=dice_weight, smooth=smooth):
                dice_loss = 1.0 - (
                    (2.0 * self._dice_intersection + smooth)
                    / (self._dice_cardinality + smooth)
                )
                return (1.0 - dice_weight) * bce_mean + dice_weight * dice_loss
