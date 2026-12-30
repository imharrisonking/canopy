"""Run validation or test evaluation on a prepared SpaceNet split."""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from canopy.evaluation.metrics import BinaryCounts
from canopy.evaluation.policy import (
    DEFAULT_GALLERY_COUNT,
    DEFAULT_GALLERY_SEED,
    GALLERY_FOREGROUND_DENOMINATOR,
    GALLERY_FOREGROUND_NUMERATOR,
    GALLERY_SELECTION_STRATEGY,
)
from canopy.models.registry import build_model, count_parameters
from canopy.models.spec import model_spec_from_config
from canopy.resources import check_local_evaluation_resources
from canopy.training.config import (
    ExperimentConfig,
    LossSpec,
    TargetMode,
    TargetSpec,
    loss_spec_from_config,
    target_spec_from_config,
    validate_experiment_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, build_data_loader
from canopy.training.losses import LossAccumulator

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(
    round(0.10 + 0.05 * index, 2) for index in range(17)
)
THRESHOLD_SELECTION_RULE = (
    "Maximize validation micro foreground IoU; break ties by highest Dice, "
    "then closest to 0.50."
)

logger = logging.getLogger(__name__)


class PredictionExample(TypedDict):
    """One tile's imagery, reference and prediction for visual review."""

    tile_id: str
    image: NDArray[np.float32]
    target: NDArray[np.float32]
    valid: NDArray[np.bool_]
    prediction: NDArray[np.bool_]


class ThresholdCandidateRecord(TypedDict):
    """Validation metrics evaluated at one candidate probability threshold."""

    threshold: float
    iou: float
    dice: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int


class ThresholdSweepReport(TypedDict):
    """Reproducible validation threshold sweep results."""

    dataset_snapshot_id: str
    imagery_product: str
    split: Literal["validation"]
    checkpoint: str
    best_epoch: int | None
    device: str
    selection_rule: str
    default_threshold: float
    default_metrics: ThresholdCandidateRecord
    best_threshold: float
    best_metrics: ThresholdCandidateRecord
    candidates: list[ThresholdCandidateRecord]


class EvaluationReport(TypedDict):
    """Metrics and provenance for an evaluated checkpoint."""

    dataset_snapshot_id: str
    training_snapshot_id: NotRequired[str]
    imagery_product: str
    split: Literal["validation", "test"]
    checkpoint: str
    best_epoch: int | None
    device: str
    threshold: float
    threshold_source: NotRequired[str]
    model: NotRequired[dict[str, object]]
    parameter_count: NotRequired[dict[str, int]]
    aggregation: str
    empty_foreground_policy: str
    gallery: GallerySelectionReport
    metrics: dict[str, float | int]
    metrics_by_aoi: NotRequired[dict[str, dict[str, float | int]]]


class GallerySelectionReport(TypedDict):
    """Reproducible selection details for the saved prediction gallery."""

    strategy: str
    seed: int
    selected_tile_ids: list[str]
    foreground_tile_count: int
    empty_tile_count: int


class _GallerySampler:
    """Maintain a deterministic reservoir of foreground and empty examples."""

    def __init__(self, count: int, seed: int) -> None:
        """Configure foreground/empty gallery quotas and deterministic RNG.

        Args:
            count: Maximum number of examples retained across both categories.
            seed: Deterministic seed governing reservoir replacement order.
        """
        foreground_count = (
            count * GALLERY_FOREGROUND_NUMERATOR + GALLERY_FOREGROUND_DENOMINATOR - 1
        ) // GALLERY_FOREGROUND_DENOMINATOR
        self._foreground_limit = foreground_count
        self._empty_limit = count - foreground_count
        self._random = random.Random(seed)
        self._foreground_seen = 0
        self._empty_seen = 0
        self._foreground: list[PredictionExample] = []
        self._empty: list[PredictionExample] = []

    def add(self, example: PredictionExample) -> None:
        """Consider one tile for the foreground or empty gallery quota."""
        observed_target = example["target"][example["valid"]]
        if observed_target.size == 0:
            return
        if np.any(observed_target > 0):
            self._add_to_reservoir(
                example,
                self._foreground,
                self._foreground_limit,
                "foreground",
            )
        else:
            self._add_to_reservoir(example, self._empty, self._empty_limit, "empty")

    def _add_to_reservoir(
        self,
        example: PredictionExample,
        reservoir: list[PredictionExample],
        limit: int,
        category: Literal["foreground", "empty"],
    ) -> None:
        """Apply seeded reservoir sampling within one tile category."""
        if limit == 0:
            return
        if category == "foreground":
            self._foreground_seen += 1
            seen = self._foreground_seen
        else:
            self._empty_seen += 1
            seen = self._empty_seen
        if len(reservoir) < limit:
            reservoir.append(example)
            return
        replacement_index = self._random.randrange(seen)
        if replacement_index < limit:
            reservoir[replacement_index] = example

    def examples(self) -> list[PredictionExample]:
        """Return selected examples in stable category and tile-ID order."""
        foreground = sorted(self._foreground, key=lambda example: example["tile_id"])
        empty = sorted(self._empty, key=lambda example: example["tile_id"])
        return [*foreground, *empty]


def _evaluate_model_with_breakdown(
    model: nn.Module,
    dataset: SpaceNetDataset,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    threshold: float,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
    capture_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    collect_per_aoi: bool = True,
) -> tuple[
    dict[str, float | int],
    dict[str, dict[str, float | int]],
    list[PredictionExample],
]:
    """Evaluate a model returning overall micro metrics, per-AOI metrics, and gallery."""
    if capture_count < 1:
        raise ValueError("capture_count must be at least one")
    resolved_target = target_spec or TargetSpec()
    has_boundary = resolved_target.mode is TargetMode.FOREGROUND_BOUNDARY
    loader = build_data_loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    counts = BinaryCounts()
    boundary_counts = BinaryCounts() if has_boundary else None
    loss_accumulator = LossAccumulator(loss_spec, target_spec=resolved_target)
    raw_aoi_map = getattr(dataset, "aoi_by_tile_id", None) if collect_per_aoi else None
    aoi_by_tile_id: dict[str, str] = (
        dict(raw_aoi_map) if isinstance(raw_aoi_map, dict) else {}
    )
    aoi_counts: dict[str, BinaryCounts] = {}
    aoi_losses: dict[str, LossAccumulator] = {}
    aoi_sample_counts: dict[str, int] = {}
    gallery = _GallerySampler(capture_count, gallery_seed)
    model.eval()
    with torch.inference_mode():
        for images, targets, valid, tile_ids in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            valid = valid.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            loss_accumulator.update(logits, targets, valid)
            counts.update(logits[:, 0:1], targets[:, 0:1], valid, threshold)
            if boundary_counts is not None:
                boundary_counts.update(logits[:, 1:2], targets[:, 1:2], valid, 0.5)
            for index, tile_id in enumerate(tile_ids):
                if collect_per_aoi:
                    aoi = aoi_by_tile_id.get(tile_id)
                    if aoi is not None:
                        if aoi not in aoi_counts:
                            aoi_counts[aoi] = BinaryCounts()
                            aoi_losses[aoi] = LossAccumulator(
                                loss_spec, target_spec=resolved_target
                            )
                            aoi_sample_counts[aoi] = 0
                        tile_logits = logits[index : index + 1]
                        tile_targets = targets[index : index + 1]
                        tile_valid = valid[index : index + 1]
                        aoi_counts[aoi].update(
                            tile_logits[:, 0:1],
                            tile_targets[:, 0:1],
                            tile_valid,
                            threshold,
                        )
                        aoi_losses[aoi].update(tile_logits, tile_targets, tile_valid)
                        aoi_sample_counts[aoi] += 1
                gallery.add(
                    {
                        "tile_id": tile_id,
                        "image": images[index].cpu().numpy(),
                        "target": targets[index, 0].cpu().numpy(),
                        "valid": valid[index, 0].cpu().numpy().astype(bool),
                        "prediction": (torch.sigmoid(logits[index, 0]) >= threshold)
                        .cpu()
                        .numpy(),
                    }
                )
    if loss_accumulator.valid_count == 0:
        raise ValueError(f"The {dataset.split!r} split contains no observed pixels")
    metrics: dict[str, float | int] = {
        "loss": loss_accumulator.mean_loss(),
        "sample_count": len(dataset),
        **counts.as_metrics(),
    }
    if boundary_counts is not None:
        bnd_metrics = boundary_counts.as_metrics()
        metrics["boundary_iou"] = bnd_metrics["iou"]
        metrics["boundary_dice"] = bnd_metrics["dice"]
        metrics["boundary_precision"] = bnd_metrics["precision"]
        metrics["boundary_recall"] = bnd_metrics["recall"]
    metrics_by_aoi: dict[str, dict[str, float | int]] = {}
    for aoi in sorted(aoi_counts):
        aoi_entry: dict[str, float | int] = {
            "sample_count": aoi_sample_counts[aoi],
            **aoi_counts[aoi].as_metrics(),
        }
        if aoi_losses[aoi].valid_count > 0:
            aoi_entry["loss"] = aoi_losses[aoi].mean_loss()
        metrics_by_aoi[aoi] = aoi_entry
    return metrics, metrics_by_aoi, gallery.examples()


def evaluate_model(
    model: nn.Module,
    dataset: SpaceNetDataset,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    threshold: float,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
    capture_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
) -> tuple[dict[str, float | int], list[PredictionExample]]:
    """Evaluate a model using nodata-aware micro-aggregated pixel metrics.

    Args:
        model: Model returning foreground (and optional boundary) logits.
        dataset: Non-augmented validation or test dataset.
        device: Explicit device used for inference.
        batch_size: Number of images per evaluation batch.
        num_workers: Number of data-loader worker processes.
        threshold: Probability threshold used to classify foreground.
        loss_spec: Configured segmentation loss used to compute split loss.
        target_spec: Optional target formulation specification.
        capture_count: Maximum number of examples to retain for a gallery.
        gallery_seed: Seed used to sample foreground and empty tiles reproducibly.

    Returns:
        Aggregate loss/metrics and selected input, target, validity, and
        prediction arrays for the gallery. Metrics always use the full dataset.

    Raises:
        ValueError: If the gallery count is less than one.
    """
    metrics, _, examples = _evaluate_model_with_breakdown(
        model,
        dataset,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        threshold=threshold,
        loss_spec=loss_spec,
        target_spec=target_spec,
        capture_count=capture_count,
        gallery_seed=gallery_seed,
        collect_per_aoi=False,
    )
    return metrics, examples


def evaluate_checkpoint(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    split: Literal["validation", "test"],
    threshold: float | None = None,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    allow_heavy_local: bool = False,
) -> tuple[EvaluationReport, list[PredictionExample]]:
    """Load a saved best model and evaluate it without running training.

    The resolved experiment config is read from the checkpoint's run folder,
    ensuring the architecture, normalization, threshold, and batch settings
    match the original run.

    Args:
        manifest_path: Prepared snapshot manifest to evaluate.
        checkpoint_path: Run-local ``best_model.pt`` state-dictionary file.
        device: Explicit device used for inference.
        split: Validation split, or frozen test split after model selection.
        threshold: Optional validation-selected probability threshold override
            in ``[0, 1]``. Defaults to ``config["training"]["threshold"]``.
        gallery_count: Maximum number of examples to return for review.
        gallery_seed: Seed used to sample foreground and empty tiles reproducibly.
        allow_heavy_local: Bypass the host resource guard for large local CPU runs.

    Returns:
        A report containing snapshot/checkpoint provenance and aggregate
        metrics, plus examples for an optional prediction gallery.

    Raises:
        ResourceGuardError: If a non-smoke CPU evaluation exceeds safe host
            memory limits and ``allow_heavy_local`` is ``False``.
        ValueError: If run metadata, configuration, or split inputs are invalid.
        OSError: If the manifest, checkpoint, config, or raster files cannot be read.
    """
    logger.info(
        "Starting checkpoint evaluation: split=%s checkpoint=%s device=%s",
        split,
        checkpoint_path,
        device,
    )
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between zero and one")
    checkpoint_path = checkpoint_path.resolve(strict=True)
    run_dir = checkpoint_path.parent
    config_path = run_dir / "resolved-config.json"
    if not config_path.is_file():
        raise ValueError(f"Checkpoint run is missing {config_path.name}")
    config = cast(ExperimentConfig, json.loads(config_path.read_text(encoding="utf-8")))
    validate_experiment_config(config)
    validate_spatial_split_matches_manifest(config, manifest_path)
    best_metadata_path = run_dir / "best_model.json"
    best_metadata = (
        json.loads(best_metadata_path.read_text(encoding="utf-8"))
        if best_metadata_path.is_file()
        else None
    )
    run_metadata_path = run_dir / "run.json"
    run_metadata = (
        json.loads(run_metadata_path.read_text(encoding="utf-8"))
        if run_metadata_path.is_file()
        else None
    )
    target_spec = target_spec_from_config(config["training"])
    dataset = SpaceNetDataset(
        manifest_path,
        split,
        image_scale=float(config["dataset"]["image_scale"]),
        augment=False,
        target_mode=target_spec.mode,
        boundary_width_px=target_spec.boundary_width_px,
        contact_gap_px=target_spec.contact_gap_px,
    )
    logger.info(
        "Evaluation data ready: snapshot=%s split=%s tiles=%d",
        dataset.snapshot_id,
        split,
        len(dataset),
    )
    check_local_evaluation_resources(
        device_type=device.type,
        tile_count=len(dataset),
        allow_heavy_local=allow_heavy_local,
    )
    model_spec = model_spec_from_config(config["model"])
    model = build_model(model_spec, load_pretrained=False).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    param_counts = count_parameters(model)
    resolved_threshold = (
        float(config["training"]["threshold"])
        if threshold is None
        else float(threshold)
    )
    metrics, metrics_by_aoi, examples = _evaluate_model_with_breakdown(
        model,
        dataset,
        device=device,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        threshold=resolved_threshold,
        loss_spec=loss_spec_from_config(config["training"]),
        target_spec=target_spec,
        capture_count=gallery_count,
        gallery_seed=gallery_seed,
    )
    foreground_count = sum(
        bool(np.any(example["target"][example["valid"]] > 0)) for example in examples
    )
    report: EvaluationReport = {
        "dataset_snapshot_id": dataset.snapshot_id,
        "imagery_product": dataset.imagery_product,
        "split": split,
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_metadata["epoch"] if best_metadata else None,
        "device": str(device),
        "threshold": resolved_threshold,
        "threshold_source": (
            "override" if threshold is not None else "resolved-config.json"
        ),
        "model": dict(config["model"]),
        "parameter_count": {
            "total": param_counts.total,
            "trainable": param_counts.trainable,
        },
        "aggregation": "micro over all observed pixels in the selected split",
        "empty_foreground_policy": (
            "A zero denominator scores 1.0; nodata pixels are excluded."
        ),
        "gallery": {
            "strategy": GALLERY_SELECTION_STRATEGY,
            "seed": gallery_seed,
            "selected_tile_ids": [example["tile_id"] for example in examples],
            "foreground_tile_count": foreground_count,
            "empty_tile_count": len(examples) - foreground_count,
        },
        "metrics": metrics,
        "metrics_by_aoi": metrics_by_aoi,
    }
    if isinstance(run_metadata, dict) and run_metadata.get("dataset_snapshot_id"):
        report["training_snapshot_id"] = str(run_metadata["dataset_snapshot_id"])
    logger.info(
        "Evaluation complete: split=%s threshold=%.2f samples=%d loss=%.5f "
        "iou=%.5f precision=%.5f recall=%.5f dice=%.5f",
        split,
        resolved_threshold,
        int(metrics["sample_count"]),
        float(metrics["loss"]),
        float(metrics["iou"]),
        float(metrics["precision"]),
        float(metrics["recall"]),
        float(metrics["dice"]),
    )
    if len(metrics_by_aoi) > 1:
        for aoi, aoi_metrics in metrics_by_aoi.items():
            logger.info(
                "  AOI=%s samples=%d iou=%.5f dice=%.5f precision=%.5f recall=%.5f",
                aoi,
                int(aoi_metrics["sample_count"]),
                float(aoi_metrics["iou"]),
                float(aoi_metrics["dice"]),
                float(aoi_metrics["precision"]),
                float(aoi_metrics["recall"]),
            )
    return report, examples


def tune_validation_threshold(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    thresholds: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    allow_heavy_local: bool = False,
) -> ThresholdSweepReport:
    """Sweep probability thresholds on the validation split in a single pass.

    Selects the threshold maximizing micro foreground IoU on the validation
    split (breaking ties by highest Dice, then proximity to 0.50). Never runs
    on the held-out test split.

    Args:
        manifest_path: Prepared snapshot manifest.
        checkpoint_path: Run-local ``best_model.pt`` weights file.
        device: Explicit PyTorch device used for inference.
        thresholds: Candidate probability thresholds in ``[0, 1]``.
        allow_heavy_local: Bypass the host resource guard for large CPU runs.

    Returns:
        Structured sweep report with per-threshold metrics and selected best.

    Raises:
        ValueError: If candidate thresholds are empty or outside ``[0, 1]``,
            or if the run config/manifest is invalid.
    """
    if not thresholds:
        raise ValueError("thresholds must contain at least one candidate value")
    unique_thresholds = sorted({round(float(value), 6) for value in thresholds})
    if any(not 0.0 <= value <= 1.0 for value in unique_thresholds):
        raise ValueError("All candidate thresholds must lie between zero and one")

    checkpoint_path = checkpoint_path.resolve(strict=True)
    run_dir = checkpoint_path.parent
    config_path = run_dir / "resolved-config.json"
    if not config_path.is_file():
        raise ValueError(f"Checkpoint run is missing {config_path.name}")
    config = cast(ExperimentConfig, json.loads(config_path.read_text(encoding="utf-8")))
    validate_experiment_config(config)
    validate_spatial_split_matches_manifest(config, manifest_path)
    default_threshold = round(float(config["training"]["threshold"]), 6)
    if default_threshold not in unique_thresholds:
        unique_thresholds = sorted([*unique_thresholds, default_threshold])

    best_metadata_path = run_dir / "best_model.json"
    best_metadata = (
        json.loads(best_metadata_path.read_text(encoding="utf-8"))
        if best_metadata_path.is_file()
        else None
    )
    target_spec = target_spec_from_config(config["training"])
    dataset = SpaceNetDataset(
        manifest_path,
        "validation",
        image_scale=float(config["dataset"]["image_scale"]),
        augment=False,
        target_mode=target_spec.mode,
        boundary_width_px=target_spec.boundary_width_px,
        contact_gap_px=target_spec.contact_gap_px,
    )
    check_local_evaluation_resources(
        device_type=device.type,
        tile_count=len(dataset),
        allow_heavy_local=allow_heavy_local,
    )
    model_spec = model_spec_from_config(config["model"])
    model = build_model(model_spec, load_pretrained=False).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    loader = build_data_loader(
        dataset,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    accumulators = {value: BinaryCounts() for value in unique_thresholds}
    with torch.inference_mode():
        for images, targets, valid, _ in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            valid = valid.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            for value, counter in accumulators.items():
                counter.update(logits[:, 0:1], targets[:, 0:1], valid, threshold=value)

    candidates: list[ThresholdCandidateRecord] = []
    for value in unique_thresholds:
        score = accumulators[value].as_metrics()
        candidates.append(
            {
                "threshold": value,
                "iou": float(score["iou"]),
                "dice": float(score["dice"]),
                "precision": float(score["precision"]),
                "recall": float(score["recall"]),
                "tp": int(score["true_positive"]),
                "fp": int(score["false_positive"]),
                "fn": int(score["false_negative"]),
            }
        )

    best_candidate = max(
        candidates,
        key=lambda item: (
            item["iou"],
            item["dice"],
            -abs(item["threshold"] - 0.5),
        ),
    )
    default_candidate = next(
        item for item in candidates if item["threshold"] == default_threshold
    )
    logger.info(
        "Validation threshold sweep complete: checkpoint=%s default=%.2f (IoU=%.5f) "
        "best=%.2f (IoU=%.5f, P=%.4f, R=%.4f)",
        checkpoint_path,
        default_threshold,
        default_candidate["iou"],
        best_candidate["threshold"],
        best_candidate["iou"],
        best_candidate["precision"],
        best_candidate["recall"],
    )
    return {
        "dataset_snapshot_id": dataset.snapshot_id,
        "imagery_product": dataset.imagery_product,
        "split": "validation",
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_metadata["epoch"] if best_metadata else None,
        "device": str(device),
        "selection_rule": THRESHOLD_SELECTION_RULE,
        "default_threshold": default_threshold,
        "default_metrics": default_candidate,
        "best_threshold": best_candidate["threshold"],
        "best_metrics": best_candidate,
        "candidates": candidates,
    }
