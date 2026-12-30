"""Controlled multi-model evaluation, inference latency benchmarking, and comparison."""

from __future__ import annotations

import json
import logging
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np
import torch
from numpy.typing import NDArray

from canopy.evaluation.metrics import BinaryCounts
from canopy.evaluation.policy import (
    DEFAULT_GALLERY_COUNT,
    DEFAULT_GALLERY_SEED,
    GALLERY_FOREGROUND_DENOMINATOR,
    GALLERY_FOREGROUND_NUMERATOR,
)
from canopy.models.registry import build_model, count_parameters
from canopy.models.spec import model_spec_from_config
from canopy.resources import check_local_evaluation_resources
from canopy.training.benchmark import (
    BYTES_PER_MIB,
    _collect_environment_metadata,
    _collect_hardware_metadata,
    _cuda_peak_memory_mib,
    _sync_device,
)
from canopy.training.config import (
    ExperimentConfig,
    PrecisionMode,
    TargetMode,
    loss_spec_from_config,
    target_spec_from_config,
    validate_experiment_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, build_data_loader
from canopy.training.engine import _reset_peak_cuda_memory
from canopy.training.losses import LossAccumulator
from canopy.training.run_artifacts import _git_revision, write_json_atomically
from canopy.visualisation.comparison import (
    ComparisonTileRecord,
    ModelTilePrediction,
    render_comparison_pages,
    render_comparison_summary_chart,
    render_model_comparison_grid,
)

DEFAULT_INFERENCE_BENCHMARK_WARMUP = 10
DEFAULT_INFERENCE_BENCHMARK_TILES = 32
DEFAULT_INFERENCE_BENCHMARK_REPEATS = 3
DEFAULT_DISAGREEMENT_TILES = 4
COMPARISON_SCHEMA_VERSION = 1

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComparisonCandidate:
    """One trained model candidate included in a controlled comparison.

    Attributes:
        label: Short display label used in tables and figure captions.
        checkpoint_path: Path to ``best_model.pt`` (or its parent run directory).
        threshold: Optional validation-selected foreground probability threshold.
            Defaults to the value saved in ``resolved-config.json``.
    """

    label: str
    checkpoint_path: Path
    threshold: float | None = None


class InferenceLatencyReport(TypedDict):
    """Comparable single-tile inference latency and peak memory measurements."""

    device: str
    precision: str
    batch_size: int
    input_resolution: list[int]
    warmup_tiles: int
    measure_tiles: int
    repeats: int
    median_ms_per_tile: float
    mean_ms_per_tile: float
    std_ms_per_tile: float
    min_ms_per_tile: float
    max_ms_per_tile: float
    median_tiles_per_second: float
    peak_allocated_mib: float
    peak_reserved_mib: float
    checkpoint_size_mb: float


class TileScoreRecord(TypedDict):
    """Per-tile binary segmentation counts and ratios for one model."""

    tile_id: str
    has_foreground: bool
    iou: float
    dice: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int


class CandidateComparisonSummary(TypedDict):
    """Complete evaluation, provenance, and latency record for one candidate."""

    label: str
    experiment: str
    run_id: str
    checkpoint: str
    training_snapshot_id: NotRequired[str]
    best_epoch: int | None
    git_revision: str
    model: dict[str, object]
    parameter_count: dict[str, int]
    threshold: float
    threshold_source: str
    metrics: dict[str, float | int]
    metrics_by_aoi: NotRequired[dict[str, dict[str, float | int]]]
    inference_benchmark: InferenceLatencyReport


def resolve_checkpoint_path(path: Path) -> Path:
    """Resolve either a training run directory or a direct ``best_model.pt`` path."""
    resolved = path.resolve(strict=True)
    if resolved.is_dir():
        candidate = resolved / "best_model.pt"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Run directory {resolved} is missing best_model.pt"
            )
        return candidate
    return resolved


def benchmark_checkpoint_inference(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    split: Literal["validation", "test"] = "validation",
    precision: PrecisionMode = PrecisionMode.FP32,
    warmup_tiles: int = DEFAULT_INFERENCE_BENCHMARK_WARMUP,
    measure_tiles: int = DEFAULT_INFERENCE_BENCHMARK_TILES,
    repeats: int = DEFAULT_INFERENCE_BENCHMARK_REPEATS,
    allow_heavy_local: bool = False,
) -> InferenceLatencyReport:
    """Measure comparable single-tile inference latency and peak GPU memory.

    Preloads ``measure_tiles`` real split tensors into host memory so timed
    repeats measure H2D transfer + forward pass + sigmoid without disk I/O
    jitter. Uses ``batch_size = 1`` and ``torch.inference_mode()``.

    Args:
        manifest_path: Prepared SpaceNet 2 snapshot manifest.
        checkpoint_path: Training run directory or ``best_model.pt`` file.
        device: Explicit PyTorch device (``cpu``, ``mps``, or ``cuda``).
        split: Dataset split supplying representative input tiles.
        precision: ``fp32`` or ``bf16`` autocast precision.
        warmup_tiles: Number of unmeasured single-tile warm-up passes.
        measure_tiles: Number of tiles timed per repeat (cycles if split is smaller).
        repeats: Number of independent timed repeats.
        allow_heavy_local: Bypass local CPU evaluation guard.

    Returns:
        Structured latency, throughput, and peak memory summary.
    """
    if warmup_tiles < 1 or measure_tiles < 1 or repeats < 1:
        raise ValueError("warmup_tiles, measure_tiles, and repeats must be >= 1")
    if precision is PrecisionMode.FP16 and device.type != "cuda":
        raise ValueError("fp16 inference benchmark requires CUDA")
    if (
        precision is PrecisionMode.BF16
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("bf16 inference benchmark requested on unsupported CUDA GPU")

    resolved_ckpt = resolve_checkpoint_path(checkpoint_path)
    run_dir = resolved_ckpt.parent
    config = cast(
        ExperimentConfig,
        json.loads((run_dir / "resolved-config.json").read_text(encoding="utf-8")),
    )
    validate_experiment_config(config)
    validate_spatial_split_matches_manifest(config, manifest_path)

    dataset = SpaceNetDataset(
        manifest_path,
        split,
        image_scale=float(config["dataset"]["image_scale"]),
        augment=False,
    )
    check_local_evaluation_resources(
        device_type=device.type,
        tile_count=min(len(dataset), measure_tiles),
        allow_heavy_local=allow_heavy_local,
    )

    model_spec = model_spec_from_config(config["model"])
    model = build_model(model_spec, load_pretrained=False).to(device)
    state_dict = torch.load(resolved_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    del state_dict
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sample_count = min(len(dataset), max(warmup_tiles, measure_tiles))
    cached_tiles = [dataset[idx][0].unsqueeze(0) for idx in range(sample_count)]

    autocast_dtype: torch.dtype | None = None
    if precision is PrecisionMode.BF16:
        autocast_dtype = torch.bfloat16
    elif precision is PrecisionMode.FP16:
        autocast_dtype = torch.float16

    def _run_one_tile(tile_tensor: torch.Tensor) -> None:
        gpu_tile = tile_tensor.to(device, non_blocking=device.type == "cuda")
        if autocast_dtype is not None:
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                logits = model(gpu_tile)
        else:
            logits = model(gpu_tile)
        _ = torch.sigmoid(logits)

    with torch.inference_mode():
        for idx in range(warmup_tiles):
            _run_one_tile(cached_tiles[idx % sample_count])
        _sync_device(device)

        ms_per_tile_repeats: list[float] = []
        peak_alloc_max = 0.0
        peak_res_max = 0.0
        for _ in range(repeats):
            _reset_peak_cuda_memory(device)
            _sync_device(device)
            started = time.perf_counter()
            for idx in range(measure_tiles):
                _run_one_tile(cached_tiles[idx % sample_count])
            _sync_device(device)
            elapsed_s = time.perf_counter() - started
            ms_per_tile_repeats.append(1000.0 * elapsed_s / measure_tiles)
            alloc_mib, res_mib = _cuda_peak_memory_mib(device)
            peak_alloc_max = max(peak_alloc_max, alloc_mib)
            peak_res_max = max(peak_res_max, res_mib)

    median_ms = statistics.median(ms_per_tile_repeats)
    mean_ms = statistics.mean(ms_per_tile_repeats)
    std_ms = (
        statistics.stdev(ms_per_tile_repeats) if len(ms_per_tile_repeats) > 1 else 0.0
    )
    return {
        "device": str(device),
        "precision": precision.value,
        "batch_size": 1,
        "input_resolution": list(dataset.resolution or ()),
        "warmup_tiles": warmup_tiles,
        "measure_tiles": measure_tiles,
        "repeats": repeats,
        "median_ms_per_tile": round(median_ms, 3),
        "mean_ms_per_tile": round(mean_ms, 3),
        "std_ms_per_tile": round(std_ms, 3),
        "min_ms_per_tile": round(min(ms_per_tile_repeats), 3),
        "max_ms_per_tile": round(max(ms_per_tile_repeats), 3),
        "median_tiles_per_second": round(1000.0 / median_ms, 3),
        "peak_allocated_mib": round(peak_alloc_max, 2),
        "peak_reserved_mib": round(peak_res_max, 2),
        "checkpoint_size_mb": round(resolved_ckpt.stat().st_size / BYTES_PER_MIB, 2),
    }


def _select_gallery_tile_ids(
    tile_records: Sequence[TileScoreRecord],
    *,
    count: int,
    seed: int,
) -> list[str]:
    """Deterministically sample foreground and empty tiles matching Canopy's policy."""
    import random

    rng = random.Random(seed)
    fg_limit = (
        count * GALLERY_FOREGROUND_NUMERATOR + GALLERY_FOREGROUND_DENOMINATOR - 1
    ) // GALLERY_FOREGROUND_DENOMINATOR
    empty_limit = count - fg_limit

    fg_seen = 0
    empty_seen = 0
    fg_ids: list[str] = []
    empty_ids: list[str] = []
    for record in tile_records:
        tile_id = record["tile_id"]
        if record["has_foreground"]:
            fg_seen += 1
            if len(fg_ids) < fg_limit:
                fg_ids.append(tile_id)
            elif fg_limit > 0:
                idx = rng.randrange(fg_seen)
                if idx < fg_limit:
                    fg_ids[idx] = tile_id
        else:
            empty_seen += 1
            if len(empty_ids) < empty_limit:
                empty_ids.append(tile_id)
            elif empty_limit > 0:
                idx = rng.randrange(empty_seen)
                if idx < empty_limit:
                    empty_ids[idx] = tile_id
    return [*sorted(fg_ids), *sorted(empty_ids)]


def _select_disagreement_tile_ids(
    per_model_tile_scores: dict[str, dict[str, TileScoreRecord]],
    *,
    limit: int = DEFAULT_DISAGREEMENT_TILES,
) -> list[tuple[str, str]]:
    """Surface tiles with largest cross-model disagreement or notable failures.

    Returns ordered ``(tile_id, reason_note)`` pairs:
    - Top foreground tiles ranked by IoU spread (``max(IoU) - min(IoU)``),
    - Hardest shared foreground failure (lowest mean IoU across models),
    - Worst spurious-building empty tile (highest max FP pixels across models,
      if any model predicts false positives on an empty tile).
    """
    model_labels = list(per_model_tile_scores.keys())
    if not model_labels:
        return []
    first_scores = per_model_tile_scores[model_labels[0]]
    all_tile_ids = sorted(first_scores.keys())

    fg_spreads: list[tuple[float, str, str]] = []
    fg_hardest: list[tuple[float, str, str]] = []
    empty_fps: list[tuple[int, str, str]] = []

    for tile_id in all_tile_ids:
        records = [per_model_tile_scores[label][tile_id] for label in model_labels]
        if records[0]["has_foreground"]:
            ious = [rec["iou"] for rec in records]
            spread = max(ious) - min(ious)
            mean_iou = statistics.mean(ious)
            best_label = model_labels[int(np.argmax(ious))]
            worst_label = model_labels[int(np.argmin(ious))]
            fg_spreads.append(
                (
                    spread,
                    tile_id,
                    f"Disagreement ΔIoU={spread:.2f} ({best_label} > {worst_label})",
                )
            )
            fg_hardest.append(
                (
                    mean_iou,
                    tile_id,
                    f"Shared failure (mean IoU={mean_iou:.2f})",
                )
            )
        else:
            max_fp = max(rec["fp"] for rec in records)
            if max_fp > 0:
                worst_label = model_labels[int(np.argmax([r["fp"] for r in records]))]
                empty_fps.append(
                    (
                        max_fp,
                        tile_id,
                        f"Spurious FP on empty tile ({worst_label}: {max_fp:,} px)",
                    )
                )

    fg_spreads.sort(key=lambda item: (-item[0], item[1]))
    fg_hardest.sort(key=lambda item: (item[0], item[1]))
    empty_fps.sort(key=lambda item: (-item[0], item[1]))

    selected: list[tuple[str, str]] = []
    seen: set[str] = set()

    # Reserve up to 2 slots for strongest disagreement, 1 for hardest shared failure,
    # and 1 for worst empty-tile false positives (falling back to more disagreements).
    disagreement_quota = max(1, limit - 2)
    for _, tile_id, note in fg_spreads[:disagreement_quota]:
        if tile_id not in seen and len(selected) < limit:
            selected.append((tile_id, note))
            seen.add(tile_id)
    for _, tile_id, note in fg_hardest:
        if tile_id not in seen and len(selected) < limit:
            selected.append((tile_id, note))
            seen.add(tile_id)
            break
    for _, tile_id, note in empty_fps:
        if tile_id not in seen and len(selected) < limit:
            selected.append((tile_id, note))
            seen.add(tile_id)
            break
    for _, tile_id, note in fg_spreads:
        if tile_id not in seen and len(selected) < limit:
            selected.append((tile_id, note))
            seen.add(tile_id)
    return selected


def render_comparison_markdown(report: dict[str, object]) -> str:
    """Format a structured multi-model comparison report into Markdown."""
    dataset = cast(dict[str, object], report["dataset"])
    hardware = cast(dict[str, object], report["hardware"])
    candidates = cast(list[CandidateComparisonSummary], report["candidates"])
    lines = [
        f"# Model Comparison Summary ({report['split']} split)",
        "",
        f"- **Dataset snapshot:** `{dataset['snapshot_id']}` (`{dataset['imagery_product']}`, resolution `{dataset['input_resolution']}`)",
        f"- **Split:** `{report['split']}` ({dataset['split_tiles']} tiles)",
        f"- **Hardware:** `{report['device']}` ({hardware.get('accelerator', 'unknown')})",
        f"- **Git revision:** `{str(report['git_revision'])[:12]}`",
        "",
        "## Metrics, Parameters, and Inference Cost",
        "",
        "| Model | Architecture | Params | Best Epoch | Threshold | IoU | Dice | Precision | Recall | Loss | Latency (ms/tile) | Peak VRAM (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in candidates:
        metrics = item["metrics"]
        bench = item["inference_benchmark"]
        params_m = float(item["parameter_count"]["total"]) / 1_000_000.0
        arch = str(item["model"].get("architecture", "unknown"))
        backbone = item["model"].get("backbone")
        arch_desc = f"`{arch}` ({backbone})" if backbone else f"`{arch}`"
        lines.append(
            f"| {item['label']} | {arch_desc} | {params_m:.2f}M | "
            f"{item['best_epoch'] if item['best_epoch'] is not None else '—'} | "
            f"{item['threshold']:.2f} | **{float(metrics['iou']):.4f}** | "
            f"{float(metrics['dice']):.4f} | {float(metrics['precision']):.4f} | "
            f"{float(metrics['recall']):.4f} | {float(metrics['loss']):.4f} | "
            f"{bench['median_ms_per_tile']:.2f} | {bench['peak_allocated_mib']:.1f} |"
        )
    if bool(report.get("allow_cross_snapshot")):
        lines.insert(
            5,
            "- **Cross-snapshot comparison:** enabled (`--allow-cross-snapshot`; training snapshots may differ from evaluated split)",
        )
    all_aois = sorted(
        {aoi for item in candidates for aoi in item.get("metrics_by_aoi", {})}
    )
    if len(all_aois) > 1:
        lines.extend(
            [
                "",
                "## Per-AOI Breakdown",
                "",
                "| Model | AOI | Tiles | IoU | Dice | Precision | Recall |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in candidates:
            by_aoi = item.get("metrics_by_aoi", {})
            for aoi in all_aois:
                if aoi not in by_aoi:
                    continue
                aoi_m = by_aoi[aoi]
                lines.append(
                    f"| {item['label']} | `{aoi}` | {int(aoi_m['sample_count'])} | "
                    f"**{float(aoi_m['iou']):.4f}** | {float(aoi_m['dice']):.4f} | "
                    f"{float(aoi_m['precision']):.4f} | {float(aoi_m['recall']):.4f} |"
                )
    disagreements = cast(list[dict[str, str]], report.get("disagreement_tiles", []))
    if disagreements:
        lines.extend(["", "## Surfaced Disagreement & Failure Tiles", ""])
        for entry in disagreements:
            lines.append(f"- `{entry['tile_id']}`: {entry['note']}")
    return "\n".join(lines) + "\n"


def _evaluate_candidate_split(
    dataset: SpaceNetDataset,
    ckpt_path: Path,
    config: ExperimentConfig,
    *,
    device: torch.device,
    threshold: float,
    manifest_path: Path,
) -> tuple[
    dict[str, float | int],
    dict[str, dict[str, float | int]],
    dict[str, TileScoreRecord],
    list[TileScoreRecord],
    dict[str, int],
]:
    """Run full-split evaluation in a self-contained scope so GPU tensors release."""
    target_spec = target_spec_from_config(config["training"])
    eval_dataset = (
        dataset
        if target_spec.mode is TargetMode.BINARY
        else SpaceNetDataset(
            manifest_path,
            dataset.split,
            image_scale=float(config["dataset"]["image_scale"]),
            augment=False,
            target_mode=target_spec.mode,
            boundary_width_px=target_spec.boundary_width_px,
            contact_gap_px=target_spec.contact_gap_px,
        )
    )
    model_spec = model_spec_from_config(config["model"])
    model = build_model(model_spec, load_pretrained=False).to(device)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    del state_dict
    model.eval()
    param_counts = count_parameters(model)

    loader = build_data_loader(
        eval_dataset,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    loss_spec = loss_spec_from_config(config["training"])
    split_counts = BinaryCounts()
    loss_accumulator = LossAccumulator(loss_spec, target_spec=target_spec)
    aoi_by_tile_id = eval_dataset.aoi_by_tile_id
    aoi_counts: dict[str, BinaryCounts] = {}
    aoi_losses: dict[str, LossAccumulator] = {}
    aoi_sample_counts: dict[str, int] = {}
    tile_scores: dict[str, TileScoreRecord] = {}
    ordered_scores: list[TileScoreRecord] = []

    with torch.inference_mode():
        for images, targets, valid, tile_ids in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            valid = valid.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            loss_accumulator.update(logits, targets, valid)
            split_counts.update(
                logits[:, 0:1], targets[:, 0:1], valid, threshold=threshold
            )
            for idx, tile_id in enumerate(tile_ids):
                tile_logits = logits[idx : idx + 1]
                tile_targets = targets[idx : idx + 1]
                tile_valid = valid[idx : idx + 1]
                tile_counter = BinaryCounts()
                tile_counter.update(
                    tile_logits[:, 0:1],
                    tile_targets[:, 0:1],
                    tile_valid,
                    threshold=threshold,
                )
                aoi = aoi_by_tile_id.get(tile_id)
                if aoi is not None:
                    if aoi not in aoi_counts:
                        aoi_counts[aoi] = BinaryCounts()
                        aoi_losses[aoi] = LossAccumulator(
                            loss_spec, target_spec=target_spec
                        )
                        aoi_sample_counts[aoi] = 0
                    aoi_counts[aoi].true_positive += tile_counter.true_positive
                    aoi_counts[aoi].false_positive += tile_counter.false_positive
                    aoi_counts[aoi].false_negative += tile_counter.false_negative
                    aoi_losses[aoi].update(tile_logits, tile_targets, tile_valid)
                    aoi_sample_counts[aoi] += 1
                tile_metrics = tile_counter.as_metrics()
                valid_tile = valid[idx, 0] >= 0.5
                has_fg = bool(torch.any((targets[idx, 0] >= 0.5) & valid_tile).item())
                score_rec: TileScoreRecord = {
                    "tile_id": tile_id,
                    "has_foreground": has_fg,
                    "iou": float(tile_metrics["iou"]),
                    "dice": float(tile_metrics["dice"]),
                    "precision": float(tile_metrics["precision"]),
                    "recall": float(tile_metrics["recall"]),
                    "tp": int(tile_metrics["true_positive"]),
                    "fp": int(tile_metrics["false_positive"]),
                    "fn": int(tile_metrics["false_negative"]),
                }
                tile_scores[tile_id] = score_rec
                ordered_scores.append(score_rec)

    if loss_accumulator.valid_count == 0:
        raise ValueError(f"Split {dataset.split!r} contains no observed pixels")

    metrics: dict[str, float | int] = {
        "loss": loss_accumulator.mean_loss(),
        "sample_count": len(dataset),
        **split_counts.as_metrics(),
    }
    metrics_by_aoi: dict[str, dict[str, float | int]] = {}
    for aoi in sorted(aoi_counts):
        aoi_entry: dict[str, float | int] = {
            "sample_count": aoi_sample_counts[aoi],
            **aoi_counts[aoi].as_metrics(),
        }
        if aoi_losses[aoi].valid_count > 0:
            aoi_entry["loss"] = aoi_losses[aoi].mean_loss()
        metrics_by_aoi[aoi] = aoi_entry
    return (
        metrics,
        metrics_by_aoi,
        tile_scores,
        ordered_scores,
        {"total": param_counts.total, "trainable": param_counts.trainable},
    )


def compare_checkpoints(
    manifest_path: Path,
    candidates: Sequence[ComparisonCandidate],
    *,
    device: torch.device,
    split: Literal["validation", "test"],
    output_dir: Path,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    disagreement_count: int = DEFAULT_DISAGREEMENT_TILES,
    inference_precision: PrecisionMode = PrecisionMode.FP32,
    inference_warmup_tiles: int = DEFAULT_INFERENCE_BENCHMARK_WARMUP,
    inference_measure_tiles: int = DEFAULT_INFERENCE_BENCHMARK_TILES,
    inference_repeats: int = DEFAULT_INFERENCE_BENCHMARK_REPEATS,
    allow_cross_snapshot: bool = False,
    allow_heavy_local: bool = False,
) -> Path:
    """Evaluate and compare multiple trained models on the exact same frozen split.

    Verifies shared snapshot provenance, computes full-split micro metrics and
    per-tile error statistics, benchmarks comparable single-tile inference
    latency and peak memory, and renders side-by-side prediction and
    disagreement grids on identical tile IDs.

    Args:
        manifest_path: Prepared SpaceNet 2 snapshot manifest.
        candidates: Ordered sequence of labeled checkpoints and frozen thresholds.
        device: Explicit PyTorch compute device.
        split: ``validation`` or ``test``.
        output_dir: Directory where ``comparison.json``, Markdown summary,
            charts, and JPEG side-by-side grids are written.
        gallery_count: Number of deterministic gallery tiles rendered side-by-side.
        gallery_seed: Seed for deterministic foreground/empty gallery selection.
        disagreement_count: Number of high-disagreement / failure tiles rendered.
        inference_precision: Numeric precision used during inference latency runs.
        inference_warmup_tiles: Warm-up tiles for each latency benchmark.
        inference_measure_tiles: Timed tiles per repeat for each latency benchmark.
        inference_repeats: Number of repeats for each latency benchmark.
        allow_heavy_local: Bypass local CPU host resource guards.

    Returns:
        Path to the written ``comparison.json`` report.

    Raises:
        ValueError: If fewer than one candidate is supplied, labels duplicate,
            or any candidate was trained on a different snapshot or image scale.
    """
    if not candidates:
        raise ValueError("At least one comparison candidate is required")
    labels = [candidate.label for candidate in candidates]
    if len(set(labels)) != len(labels):
        raise ValueError("Comparison candidate labels must be unique")

    manifest_path = manifest_path.resolve(strict=True)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate shared dataset settings across all candidates before running.
    loaded_configs: list[
        tuple[
            ComparisonCandidate,
            Path,
            ExperimentConfig,
            dict[str, object],
            dict[str, object],
        ]
    ] = []
    shared_image_scale: float | None = None
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_snapshot_id = str(manifest_payload.get("snapshot_id", "unknown"))

    for candidate in candidates:
        ckpt_path = resolve_checkpoint_path(candidate.checkpoint_path)
        run_dir = ckpt_path.parent
        config = cast(
            ExperimentConfig,
            json.loads((run_dir / "resolved-config.json").read_text(encoding="utf-8")),
        )
        validate_experiment_config(config)
        validate_spatial_split_matches_manifest(config, manifest_path)
        run_meta = (
            json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            if (run_dir / "run.json").is_file()
            else {}
        )
        best_meta = (
            json.loads((run_dir / "best_model.json").read_text(encoding="utf-8"))
            if (run_dir / "best_model.json").is_file()
            else {}
        )
        run_snapshot = run_meta.get("dataset_snapshot_id")
        if run_snapshot is not None and str(run_snapshot) != manifest_snapshot_id:
            if not allow_cross_snapshot:
                raise ValueError(
                    f"Candidate {candidate.label!r} trained on snapshot "
                    f"{str(run_snapshot)[:12]}, which differs from manifest "
                    f"{manifest_snapshot_id[:12]} (pass --allow-cross-snapshot to "
                    "explicitly permit cross-snapshot evaluation)"
                )
            logger.warning(
                "Cross-snapshot evaluation enabled: candidate %r trained on %s "
                "evaluated on manifest %s",
                candidate.label,
                str(run_snapshot)[:12],
                manifest_snapshot_id[:12],
            )
        image_scale = float(config["dataset"]["image_scale"])
        if shared_image_scale is None:
            shared_image_scale = image_scale
        elif image_scale != shared_image_scale:
            raise ValueError(
                f"Candidate {candidate.label!r} uses image_scale={image_scale}, "
                f"differing from {shared_image_scale}"
            )
        loaded_configs.append((candidate, ckpt_path, config, run_meta, best_meta))

    assert shared_image_scale is not None
    dataset = SpaceNetDataset(
        manifest_path,
        split,
        image_scale=shared_image_scale,
        augment=False,
    )
    check_local_evaluation_resources(
        device_type=device.type,
        tile_count=len(dataset),
        allow_heavy_local=allow_heavy_local,
    )

    # First pass per candidate: full-split micro metrics + per-tile confusion scores
    # plus comparable single-tile inference latency benchmark.
    candidate_summaries: list[CandidateComparisonSummary] = []
    per_model_tile_scores: dict[str, dict[str, TileScoreRecord]] = {}
    first_tile_order: list[TileScoreRecord] = []

    for candidate, ckpt_path, config, run_meta, best_meta in loaded_configs:
        resolved_threshold = (
            float(config["training"]["threshold"])
            if candidate.threshold is None
            else float(candidate.threshold)
        )
        if not 0.0 <= resolved_threshold <= 1.0:
            raise ValueError(f"Threshold for {candidate.label!r} must be in [0, 1]")

        metrics, metrics_by_aoi, tile_scores, ordered_scores, param_count_dict = (
            _evaluate_candidate_split(
                dataset,
                ckpt_path,
                config,
                device=device,
                threshold=resolved_threshold,
                manifest_path=manifest_path,
            )
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        latency_report = benchmark_checkpoint_inference(
            manifest_path,
            ckpt_path,
            device=device,
            split=split,
            precision=inference_precision,
            warmup_tiles=inference_warmup_tiles,
            measure_tiles=inference_measure_tiles,
            repeats=inference_repeats,
            allow_heavy_local=allow_heavy_local,
        )

        summary_entry: CandidateComparisonSummary = {
            "label": candidate.label,
            "experiment": str(config["experiment"]["name"]),
            "run_id": str(run_meta.get("run_id", ckpt_path.parent.name)),
            "checkpoint": str(ckpt_path),
            "best_epoch": (int(best_meta["epoch"]) if "epoch" in best_meta else None),
            "git_revision": str(run_meta.get("git_revision", "unknown")),
            "model": dict(config["model"]),
            "parameter_count": param_count_dict,
            "threshold": resolved_threshold,
            "threshold_source": (
                "validation-selected"
                if candidate.threshold is not None
                else "resolved-config.json"
            ),
            "metrics": metrics,
            "metrics_by_aoi": metrics_by_aoi,
            "inference_benchmark": latency_report,
        }
        if run_meta.get("dataset_snapshot_id") is not None:
            summary_entry["training_snapshot_id"] = str(run_meta["dataset_snapshot_id"])
        candidate_summaries.append(summary_entry)
        per_model_tile_scores[candidate.label] = tile_scores
        if not first_tile_order:
            first_tile_order = ordered_scores

    # Choose identical held-out tile IDs for gallery and disagreement grids.
    gallery_ids = _select_gallery_tile_ids(
        first_tile_order, count=gallery_count, seed=gallery_seed
    )
    disagreement_pairs = _select_disagreement_tile_ids(
        per_model_tile_scores, limit=disagreement_count
    )
    disagreement_notes = dict(disagreement_pairs)
    disagreement_ids = [tile_id for tile_id, _ in disagreement_pairs]
    needed_tile_ids = set(gallery_ids) | set(disagreement_ids)

    # Second pass: capture pixel arrays ONLY for the selected visual tiles
    # (bounded memory even on large splits).
    tile_index_map = {sample.tile_id: idx for idx, sample in enumerate(dataset.samples)}
    base_tile_arrays: dict[
        str, tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]
    ] = {}
    for tile_id in sorted(needed_tile_ids):
        image_t, target_t, valid_t, _ = dataset[tile_index_map[tile_id]]
        base_tile_arrays[tile_id] = (
            image_t.numpy(),
            target_t[0].numpy(),
            valid_t[0].numpy().astype(bool),
        )

    predictions_by_tile: dict[str, list[ModelTilePrediction]] = {
        tile_id: [] for tile_id in needed_tile_ids
    }
    for candidate, ckpt_path, config, _, _ in loaded_configs:
        resolved_threshold = (
            float(config["training"]["threshold"])
            if candidate.threshold is None
            else float(candidate.threshold)
        )
        model_spec = model_spec_from_config(config["model"])
        model = build_model(model_spec, load_pretrained=False).to(device)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        del state_dict
        model.eval()
        with torch.inference_mode():
            for tile_id in sorted(needed_tile_ids):
                image_np = base_tile_arrays[tile_id][0]
                image_batch = torch.from_numpy(image_np).unsqueeze(0).to(device)
                logits = model(image_batch)
                pred_mask = (
                    (torch.sigmoid(logits[0, 0]) >= resolved_threshold)
                    .cpu()
                    .numpy()
                    .astype(bool)
                )
                score = per_model_tile_scores[candidate.label][tile_id]
                predictions_by_tile[tile_id].append(
                    {
                        "label": candidate.label,
                        "prediction": pred_mask,
                        "iou": score["iou"],
                        "precision": score["precision"],
                        "recall": score["recall"],
                        "fp_pixels": score["fp"],
                        "fn_pixels": score["fn"],
                    }
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _build_tile_records(
        tile_ids: Sequence[str], *, use_disagreement_notes: bool
    ) -> list[ComparisonTileRecord]:
        records: list[ComparisonTileRecord] = []
        for tile_id in tile_ids:
            img_np, tgt_np, valid_np = base_tile_arrays[tile_id]
            has_fg = bool(np.any((tgt_np > 0) & valid_np))
            note = disagreement_notes.get(tile_id, "") if use_disagreement_notes else ""
            records.append(
                {
                    "tile_id": tile_id,
                    "image": img_np,
                    "target": tgt_np,
                    "valid": valid_np,
                    "has_foreground": has_fg,
                    "note": note,
                    "predictions": predictions_by_tile[tile_id],
                }
            )
        return records

    gallery_records = _build_tile_records(gallery_ids, use_disagreement_notes=False)
    gallery_pages = render_comparison_pages(
        gallery_records,
        output_dir,
        prefix="comparison-gallery",
        title=f"SpaceNet 2 {split} model comparison (snapshot {dataset.snapshot_id[:12]})",
    )

    disagreement_path: Path | None = None
    if disagreement_ids:
        disagreement_records = _build_tile_records(
            disagreement_ids, use_disagreement_notes=True
        )
        disagreement_path = render_model_comparison_grid(
            disagreement_records,
            output_dir / "comparison-disagreements.jpg",
            title=f"SpaceNet 2 {split} disagreements & failures (snapshot {dataset.snapshot_id[:12]})",
        )

    chart_path = render_comparison_summary_chart(
        cast(list[dict[str, object]], candidate_summaries),
        output_dir / "comparison-metrics.png",
        title=f"SpaceNet 2 {split} model comparison (snapshot {dataset.snapshot_id[:12]})",
    )

    report: dict[str, object] = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "split": split,
        "device": str(device),
        "allow_cross_snapshot": allow_cross_snapshot,
        "dataset": {
            "snapshot_id": dataset.snapshot_id,
            "manifest_path": str(manifest_path),
            "imagery_product": dataset.imagery_product,
            "aois": list(dataset.aois),
            "split_tiles": len(dataset),
            "split_counts": dataset.split_counts,
            "input_resolution": list(dataset.resolution or ()),
        },
        "hardware": _collect_hardware_metadata(device),
        "environment": _collect_environment_metadata(),
        "candidates": candidate_summaries,
        "gallery_tile_ids": gallery_ids,
        "disagreement_tiles": [
            {"tile_id": tile_id, "note": note} for tile_id, note in disagreement_pairs
        ],
        "artifacts": {
            "gallery_pages": [page.name for page in gallery_pages],
            "disagreement_grid": (
                disagreement_path.name if disagreement_path is not None else None
            ),
            "metrics_chart": chart_path.name,
        },
    }
    report_path = output_dir / "comparison.json"
    write_json_atomically(report, report_path)
    (output_dir / "comparison-summary.md").write_text(
        render_comparison_markdown(report), encoding="utf-8"
    )
    logger.info("Saved model comparison report: %s", report_path)
    return report_path
