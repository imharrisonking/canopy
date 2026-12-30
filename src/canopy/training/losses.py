"""Loss functions for geospatial segmentation with unobserved pixels."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional

from canopy.training.config import (
    DEFAULT_DICE_SMOOTH,
    BCEDiceLossSpec,
    LossSpec,
    TargetMode,
    TargetSpec,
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


def _boundary_loss_spec(loss_spec: LossSpec, target_spec: TargetSpec) -> LossSpec:
    """Derive the boundary-channel loss spec matching the foreground objective."""
    match loss_spec:
        case WeightedBCELossSpec():
            return WeightedBCELossSpec(
                positive_weight=target_spec.boundary_positive_weight
            )
        case BCEDiceLossSpec(dice_weight=dice_weight, smooth=smooth):
            return BCEDiceLossSpec(
                positive_weight=target_spec.boundary_positive_weight,
                dice_weight=dice_weight,
                smooth=smooth,
            )


def _compute_single_channel_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    loss_spec: LossSpec,
) -> tuple[Tensor, int]:
    """Compute the configured nodata-aware loss on one logit/target channel."""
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


def compute_segmentation_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
) -> tuple[Tensor, int]:
    """Compute the configured nodata-aware training loss over observed pixels.

    Supports both single-channel binary masks and two-channel
    ``foreground_boundary`` targets. For ``foreground_boundary``, computes the
    weighted mean ``(fg_loss + boundary_weight * bnd_loss) / (1 + boundary_weight)``.

    Args:
        logits: Raw model outputs with shape ``(B, C, H, W)``.
        target: Binary reference mask(s) with the same shape as ``logits``.
        valid: Observed-pixel mask of shape ``(B, 1, H, W)``.
        loss_spec: Validated loss specification.
        target_spec: Optional target formulation specification. Defaults to
            single-channel binary mode.

    Returns:
        Mean batch loss tensor and observed pixel count. A zero count returns
        a zero-valued tensor connected to the logits.

    Raises:
        ValueError: If input shapes or loss hyperparameters are invalid.
    """
    resolved_target = target_spec or TargetSpec()
    if resolved_target.mode is TargetMode.BINARY:
        return _compute_single_channel_loss(logits, target, valid, loss_spec=loss_spec)
    if logits.shape != target.shape or logits.shape[1] != 2:
        raise ValueError(
            "foreground_boundary loss requires (B, 2, H, W) logits and targets"
        )
    fg_loss, valid_count = _compute_single_channel_loss(
        logits[:, 0:1], target[:, 0:1], valid, loss_spec=loss_spec
    )
    if not valid_count:
        return fg_loss, 0
    bnd_loss, _ = _compute_single_channel_loss(
        logits[:, 1:2],
        target[:, 1:2],
        valid,
        loss_spec=_boundary_loss_spec(loss_spec, resolved_target),
    )
    weight = resolved_target.boundary_weight
    return (fg_loss + weight * bnd_loss) / (1.0 + weight), valid_count


class _ChannelLossAccumulator:
    """Split-micro loss accumulator for a single binary logit channel."""

    def __init__(self, loss_spec: LossSpec) -> None:
        self._loss_spec = loss_spec
        self._bce_sum = 0.0
        self._valid_count = 0
        self._dice_intersection = 0.0
        self._dice_cardinality = 0.0

    @property
    def valid_count(self) -> int:
        return self._valid_count

    def update(self, logits: Tensor, target: Tensor, valid: Tensor) -> int:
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


class LossAccumulator:
    """Accumulate split-level micro loss consistently across batches.

    For ``weighted_bce_with_logits``, averages pixel BCE over all observed
    pixels in the split. For ``bce_dice``, combines the split-micro BCE mean
    with the split-micro soft Dice loss so validation and test losses are
    independent of evaluation batch size. Supports both binary and
    ``foreground_boundary`` target formulations.
    """

    def __init__(
        self,
        loss_spec: LossSpec,
        *,
        target_spec: TargetSpec | None = None,
    ) -> None:
        """Initialize empty accumulators for one split."""
        self._target_spec = target_spec or TargetSpec()
        self._foreground = _ChannelLossAccumulator(loss_spec)
        self._boundary = (
            _ChannelLossAccumulator(_boundary_loss_spec(loss_spec, self._target_spec))
            if self._target_spec.mode is TargetMode.FOREGROUND_BOUNDARY
            else None
        )

    @property
    def valid_count(self) -> int:
        """Total number of observed pixels accumulated so far."""
        return self._foreground.valid_count

    def update(self, logits: Tensor, target: Tensor, valid: Tensor) -> int:
        """Accumulate loss statistics from one batch without tracking gradients.

        Args:
            logits: Raw model outputs for the batch.
            target: Binary reference mask(s) for the batch.
            valid: Mask identifying observed pixels.

        Returns:
            Number of observed pixels contributed by this batch.
        """
        if self._boundary is None:
            return self._foreground.update(logits, target, valid)
        batch_valid = self._foreground.update(logits[:, 0:1], target[:, 0:1], valid)
        if batch_valid:
            self._boundary.update(logits[:, 1:2], target[:, 1:2], valid)
        return batch_valid

    def mean_loss(self) -> float:
        """Compute the aggregate split loss over all accumulated batches.

        Returns:
            Scalar split loss matching the configured ``loss_spec`` and
            ``target_spec``.

        Raises:
            ValueError: If no observed pixels were accumulated.
        """
        fg_loss = self._foreground.mean_loss()
        if self._boundary is None:
            return fg_loss
        bnd_loss = self._boundary.mean_loss()
        weight = self._target_spec.boundary_weight
        return (fg_loss + weight * bnd_loss) / (1.0 + weight)
