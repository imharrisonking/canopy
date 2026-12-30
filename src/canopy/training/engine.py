"""Reproducible single-device U-Net training and resumable checkpoints."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from canopy.evaluation.metrics import BinaryCounts
from canopy.evaluation.runner import evaluate_model
from canopy.models.registry import build_model, count_parameters
from canopy.models.spec import model_spec_from_config
from canopy.resources import check_local_training_resources
from canopy.training.config import (
    DEFAULT_CHANNELS_LAST,
    DEFAULT_COMPILE,
    DEFAULT_COMPILE_MODE,
    DEFAULT_LR_SCHEDULER,
    DEFAULT_PERSISTENT_WORKERS,
    DEFAULT_PRECISION,
    DEFAULT_PREFETCH_FACTOR,
    DEFAULT_WARMUP_EPOCHS,
    ExperimentConfig,
    LossSpec,
    LRSchedulerMode,
    PrecisionMode,
    TargetSpec,
    augmentation_config_from_dataset,
    load_experiment_config,
    loss_spec_from_config,
    target_spec_from_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, SplitName, build_data_loader
from canopy.training.losses import compute_segmentation_loss
from canopy.training.run_artifacts import (
    append_epoch_record,
    create_run_directory,
    save_best_model,
    save_resume_checkpoint,
    write_json_atomically,
)
from canopy.visualisation.training import render_training_curves

logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """Raised when a requested training or evaluation setup is unavailable."""


@dataclass(frozen=True)
class TrainingRuntimeOptions:
    """Resolved execution performance options for training and benchmarking.

    Attributes:
        precision: Numeric precision mode (``fp32``, ``bf16``, or ``fp16``).
        autocast_dtype: PyTorch autocast dtype when mixed precision is active,
            or ``None`` for eager FP32.
        use_grad_scaler: Whether CUDA FP16 gradient scaling is enabled.
        channels_last: Whether 4D image tensors and model weights use NHWC
            ``channels_last`` memory layout.
        compile_enabled: Whether ``torch.compile`` wraps the training model.
        compile_mode: Mode passed to ``torch.compile`` when enabled.
        persistent_workers: Keep DataLoader worker processes alive across epochs.
        prefetch_factor: Batches prefetched per DataLoader worker.
    """

    precision: PrecisionMode
    autocast_dtype: torch.dtype | None
    use_grad_scaler: bool
    channels_last: bool
    compile_enabled: bool
    compile_mode: str
    persistent_workers: bool
    prefetch_factor: int | None


def resolve_runtime_options(
    config: ExperimentConfig, device: torch.device
) -> TrainingRuntimeOptions:
    """Validate and resolve precision, layout, compile, and DataLoader options.

    Args:
        config: Validated experiment configuration.
        device: Resolved PyTorch compute device.

    Returns:
        Concrete runtime options safe for ``device``.

    Raises:
        TrainingError: If a requested precision mode is unsupported on ``device``.
    """
    training = config["training"]
    dataset = config["dataset"]
    precision = PrecisionMode(training.get("precision", DEFAULT_PRECISION.value))
    if precision is PrecisionMode.FP32:
        autocast_dtype: torch.dtype | None = None
        use_grad_scaler = False
    elif precision is PrecisionMode.BF16:
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise TrainingError(
                "training.precision='bf16' was requested, but this CUDA device "
                "does not support bfloat16"
            )
        if device.type == "mps":
            raise TrainingError(
                "training.precision='bf16' is not supported on MPS in Canopy; "
                "use 'fp32' on MPS or 'bf16' on CUDA/CPU"
            )
        autocast_dtype = torch.bfloat16
        use_grad_scaler = False
    else:
        if device.type != "cuda":
            raise TrainingError(
                f"training.precision='fp16' requires CUDA, but device is {device.type!r}"
            )
        autocast_dtype = torch.float16
        use_grad_scaler = True

    return TrainingRuntimeOptions(
        precision=precision,
        autocast_dtype=autocast_dtype,
        use_grad_scaler=use_grad_scaler,
        channels_last=bool(training.get("channels_last", DEFAULT_CHANNELS_LAST)),
        compile_enabled=bool(training.get("compile", DEFAULT_COMPILE)),
        compile_mode=str(training.get("compile_mode", DEFAULT_COMPILE_MODE)),
        persistent_workers=bool(
            dataset.get("persistent_workers", DEFAULT_PERSISTENT_WORKERS)
        ),
        prefetch_factor=dataset.get("prefetch_factor", DEFAULT_PREFETCH_FACTOR),
    )


def autocast_context(
    device: torch.device, options: TrainingRuntimeOptions
) -> AbstractContextManager[None]:
    """Return an AMP autocast context manager matching ``options``."""
    if options.autocast_dtype is None:
        return nullcontext()
    return torch.amp.autocast(
        device_type=device.type,
        dtype=options.autocast_dtype,
        enabled=True,
    )


def create_grad_scaler(
    device: torch.device, options: TrainingRuntimeOptions
) -> torch.amp.GradScaler:
    """Create an enabled CUDA GradScaler for FP16 or a no-op disabled scaler."""
    if device.type == "cuda":
        return torch.amp.GradScaler("cuda", enabled=options.use_grad_scaler)
    return torch.amp.GradScaler("cpu", enabled=False)


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Create the configured per-epoch learning-rate scheduler, if any.

    Supports ``none`` (constant learning rate) and ``cosine`` (optional linear
    warmup followed by cosine annealing down to 1% of the peak learning rate).
    """
    training = config["training"]
    mode = LRSchedulerMode(training.get("lr_scheduler", DEFAULT_LR_SCHEDULER.value))
    if mode is LRSchedulerMode.NONE:
        return None
    total_epochs = int(training["epochs"])
    warmup_epochs = int(training.get("warmup_epochs", DEFAULT_WARMUP_EPOCHS))
    min_factor = 0.01

    def _lr_factor(epoch_index: int) -> float:
        if warmup_epochs > 0 and epoch_index < warmup_epochs:
            return float(epoch_index + 1) / float(warmup_epochs + 1)
        decay_span = max(1, total_epochs - warmup_epochs - 1)
        progress = min(1.0, max(0.0, (epoch_index - warmup_epochs) / decay_span))
        return min_factor + (1.0 - min_factor) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_factor)


def prepare_model_for_training(
    raw_model: nn.Module, options: TrainingRuntimeOptions
) -> tuple[nn.Module, float]:
    """Apply optional ``channels_last`` layout and ``torch.compile`` wrapper.

    Args:
        raw_model: Unwrapped model already moved to the target device and
            loaded with any resumed weights.
        options: Resolved runtime options.

    Returns:
        Tuple of ``(execution_model, compile_call_seconds)`` where
        ``execution_model`` is either ``raw_model`` or its compiled wrapper.
    """
    if options.channels_last:
        raw_model.to(memory_format=torch.channels_last)
    if not options.compile_enabled:
        return raw_model, 0.0
    compile_started = time.perf_counter()
    compiled_model = torch.compile(raw_model, mode=options.compile_mode)
    compile_call_seconds = time.perf_counter() - compile_started
    return compiled_model, compile_call_seconds


def _reset_peak_cuda_memory(device: torch.device) -> None:
    """Reset CUDA high-water marks before measuring a training run."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _log_peak_cuda_memory(device: torch.device) -> None:
    """Log CUDA allocator high-water memory in GiB when training on CUDA."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    gib = 1024**3
    logger.info(
        "CUDA peak memory so far: allocated=%.2f GiB reserved=%.2f GiB",
        torch.cuda.max_memory_allocated(device) / gib,
        torch.cuda.max_memory_reserved(device) / gib,
    )


def resolve_device(name: str) -> torch.device:
    """Validate and return an explicitly requested PyTorch device.

    Args:
        name: ``cpu``, ``mps``, ``cuda``, or an indexed CUDA device name.

    Returns:
        The requested device when it is available.

    Raises:
        TrainingError: If the device name is invalid or unavailable.
    """
    try:
        device = torch.device(name)
    except (RuntimeError, ValueError) as error:
        raise TrainingError(f"Unsupported device {name!r}") from error
    if device.type == "cuda" and not torch.cuda.is_available():
        raise TrainingError(
            f"CUDA device {name!r} was requested, but CUDA is unavailable; "
            "choose --device cpu explicitly for a CPU run"
        )
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise TrainingError(
            "MPS device was requested, but PyTorch MPS is unavailable; "
            "choose --device cpu explicitly for a CPU run"
        )
    if device.type not in {"cpu", "cuda", "mps"}:
        raise TrainingError(f"Unsupported device type {device.type!r}")
    return device


def train_model(
    manifest_path: Path,
    config_path: Path,
    *,
    device_name: str,
    runs_dir: Path,
    resume_checkpoint: Path | None = None,
    checkpoint_callback: Callable[[Path], None] | None = None,
    allow_heavy_local: bool = False,
) -> Path:
    """Train the configured binary U-Net and save a traceable run directory.

    Validation is performed after every epoch. The best weights are selected
    by validation IoU (with lower validation loss as a tie-break), while the
    latest checkpoint separately preserves optimizer and resume state.

    Args:
        manifest_path: Prepared snapshot manifest used for all data splits.
        config_path: Versioned TOML experiment configuration.
        device_name: Explicit CPU, MPS, or CUDA device name.
        runs_dir: Parent directory for newly created training runs.
        resume_checkpoint: Optional latest checkpoint from an existing run.
        checkpoint_callback: Optional storage hook called after each resume
            checkpoint is written.
        allow_heavy_local: Bypass the host resource guard for large local CPU runs.

    Returns:
        The run directory containing configs, metadata, history, and weights.

    Raises:
        ResourceGuardError: If a non-smoke CPU run exceeds safe host limits and
            ``allow_heavy_local`` is ``False``.
        TrainingError: If the selected device is unavailable or resume state
            does not match the requested run.
        ValueError: If the config, manifest, or data splits are invalid.
        OSError: If source data or run outputs cannot be read or written.
    """
    training_started = time.perf_counter()
    logger.info(
        "Starting training setup: manifest=%s config=%s requested_device=%s",
        manifest_path,
        config_path,
        device_name,
    )
    config = load_experiment_config(config_path)
    config_path = config_path.resolve(strict=True)
    device = resolve_device(device_name)
    seed = int(config["experiment"]["seed"])
    _seed_random_generators(seed, device)
    manifest_path = manifest_path.resolve(strict=True)
    validate_spatial_split_matches_manifest(config, manifest_path)
    logger.info("Loading training and validation tiles from %s", manifest_path)
    train_dataset = _make_dataset(manifest_path, "train", config)
    validation_dataset = _make_dataset(manifest_path, "validation", config)
    logger.info(
        "Dataset ready: snapshot=%s train_tiles=%d validation_tiles=%d",
        train_dataset.snapshot_id,
        len(train_dataset),
        len(validation_dataset),
    )
    model_spec = model_spec_from_config(config["model"])
    check_local_training_resources(
        device_type=device.type,
        tile_count=len(train_dataset) + len(validation_dataset),
        epochs=int(config["training"]["epochs"]),
        model_spec=model_spec,
        allow_heavy_local=allow_heavy_local,
    )

    train_generator = torch.Generator().manual_seed(seed)
    runtime_options = resolve_runtime_options(config, device)
    train_loader = build_data_loader(
        train_dataset,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        shuffle=True,
        generator=train_generator,
        pin_memory=device.type == "cuda",
        persistent_workers=runtime_options.persistent_workers,
        prefetch_factor=runtime_options.prefetch_factor,
    )
    raw_model = build_model(model_spec, load_pretrained=resume_checkpoint is None).to(
        device
    )
    param_counts = count_parameters(raw_model)

    if resume_checkpoint is None:
        run_dir = create_run_directory(
            runs_dir,
            config,
            config_path,
            train_dataset,
            device,
            parameter_count={
                "total": param_counts.total,
                "trainable": param_counts.trainable,
            },
        )
    else:
        resume_checkpoint = resume_checkpoint.resolve(strict=True)
        run_dir = resume_checkpoint.parent
        saved_config_path = run_dir / "resolved-config.json"
        if not saved_config_path.is_file():
            raise TrainingError(f"Resume run is missing {saved_config_path.name}")
        saved_config = json.loads(saved_config_path.read_text(encoding="utf-8"))
        if saved_config != config:
            raise TrainingError("Resume config differs from the original run config")
        run_metadata_path = run_dir / "run.json"
        run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        if run_metadata.get("dataset_snapshot_id") != train_dataset.snapshot_id:
            raise TrainingError(
                "Resume manifest does not match the original dataset snapshot"
            )

    if runtime_options.channels_last:
        raw_model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    scheduler = create_lr_scheduler(optimizer, config)
    grad_scaler = create_grad_scaler(device, runtime_options)
    start_epoch = 1
    best_iou = -1.0
    best_loss = float("inf")
    if resume_checkpoint is not None:
        logger.info("Resuming training from checkpoint: %s", resume_checkpoint)
        checkpoint = torch.load(
            resume_checkpoint, map_location=device, weights_only=True
        )
        required_state = {
            "model_state_dict",
            "optimizer_state_dict",
            "epoch",
            "best_validation_iou",
            "best_validation_loss",
            "data_loader_rng_state",
            "torch_rng_state",
        }
        if not required_state.issubset(checkpoint):
            raise TrainingError(
                "Resume file is not a Canopy latest training checkpoint"
            )
        raw_model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if grad_scaler.is_enabled() and "grad_scaler_state_dict" in checkpoint:
            grad_scaler.load_state_dict(checkpoint["grad_scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_iou = float(checkpoint["best_validation_iou"])
        best_loss = float(checkpoint["best_validation_loss"])
        train_generator.set_state(checkpoint["data_loader_rng_state"].cpu())
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_states" in checkpoint:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_states"]]
            )

    train_model_handle, compile_call_seconds = prepare_model_for_training(
        raw_model, runtime_options
    )
    total_epochs = int(config["training"]["epochs"])
    logger.info(
        "Training run ready: run_dir=%s model=%s params=%d device=%s epochs=%d "
        "batch_size=%d num_workers=%d precision=%s channels_last=%s compile=%s "
        "(%.2fs) resume=%s",
        run_dir,
        model_spec.architecture.value,
        param_counts.total,
        device,
        total_epochs,
        int(config["dataset"]["batch_size"]),
        int(config["dataset"]["num_workers"]),
        runtime_options.precision.value,
        runtime_options.channels_last,
        runtime_options.compile_enabled,
        compile_call_seconds,
        resume_checkpoint is not None,
    )
    if start_epoch > total_epochs:
        raise TrainingError(
            f"Checkpoint is already at epoch {start_epoch - 1}, which reaches "
            f"the configured total of {total_epochs} epochs"
        )

    _reset_peak_cuda_memory(device)
    loss_spec = loss_spec_from_config(config["training"])
    target_spec = target_spec_from_config(config["training"])
    history_path = run_dir / "history.jsonl"
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_started = time.perf_counter()
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        logger.info("Epoch %d/%d started (lr=%.6g)", epoch, total_epochs, epoch_lr)
        train_metrics = _train_epoch(
            train_model_handle,
            train_loader,
            optimizer,
            device,
            loss_spec=loss_spec,
            target_spec=target_spec,
            threshold=float(config["training"]["threshold"]),
            runtime_options=runtime_options,
            grad_scaler=grad_scaler,
        )
        if scheduler is not None:
            scheduler.step()
        validation_metrics, _ = evaluate_model(
            raw_model,
            validation_dataset,
            device=device,
            batch_size=int(config["dataset"]["batch_size"]),
            num_workers=int(config["dataset"]["num_workers"]),
            threshold=float(config["training"]["threshold"]),
            loss_spec=loss_spec,
            target_spec=target_spec,
        )
        val_iou = float(validation_metrics["iou"])
        val_loss = float(validation_metrics["loss"])
        is_best = val_iou > best_iou or (val_iou == best_iou and val_loss < best_loss)
        if is_best:
            best_iou, best_loss = val_iou, val_loss
            save_best_model(raw_model, run_dir / "best_model.pt")
            write_json_atomically(
                {
                    "epoch": epoch,
                    "selection_metric": "validation_iou",
                    "selection_tiebreak": "validation_loss",
                    "validation": validation_metrics,
                },
                run_dir / "best_model.json",
            )
            logger.info(
                "New best model: epoch=%d validation_iou=%.5f validation_loss=%.5f",
                epoch,
                val_iou,
                val_loss,
            )

        epoch_record = {
            "epoch": epoch,
            "learning_rate": epoch_lr,
            "train": train_metrics,
            "validation": validation_metrics,
            "best_model_updated": is_best,
        }
        append_epoch_record(history_path, epoch_record)
        checkpoint_interval = int(config["training"]["checkpoint_interval"])
        if epoch % checkpoint_interval == 0 or epoch == total_epochs:
            checkpoint_path = run_dir / "latest_checkpoint.pt"
            save_resume_checkpoint(
                checkpoint_path,
                raw_model,
                optimizer,
                epoch,
                best_iou,
                best_loss,
                train_generator,
                grad_scaler=grad_scaler,
                scheduler=scheduler,
            )
            logger.info(
                "Saved resume checkpoint: epoch=%d path=%s", epoch, checkpoint_path
            )
            if checkpoint_callback is not None:
                checkpoint_callback(checkpoint_path)
        logger.info(
            "Epoch %d/%d complete in %.1fs: train_loss=%.5f validation_loss=%.5f "
            "validation_iou=%.5f",
            epoch,
            total_epochs,
            time.perf_counter() - epoch_started,
            float(train_metrics["loss"]),
            val_loss,
            val_iou,
        )
        _log_peak_cuda_memory(device)
    render_training_curves(
        history_path,
        run_dir / "training-curves.png",
        loss_title=loss_spec.display_name,
    )
    logger.info("Saved training curves: %s", run_dir / "training-curves.png")
    logger.info(
        "Training complete: run_dir=%s epochs=%d elapsed=%.1fs",
        run_dir,
        total_epochs,
        time.perf_counter() - training_started,
    )
    return run_dir


def _make_dataset(
    manifest_path: Path, split: SplitName, config: ExperimentConfig
) -> SpaceNetDataset:
    """Create a split dataset using the experiment's fixed normalization.

    Args:
        manifest_path: Prepared snapshot manifest.
        split: Split name to load.
        config: Validated experiment configuration.

    Returns:
        Dataset configured with the saved normalization, augmentation, and
        target formulation policy.
    """
    target_spec = target_spec_from_config(config["training"])
    return SpaceNetDataset(
        manifest_path,
        split,
        image_scale=float(config["dataset"]["image_scale"]),
        augmentation=augmentation_config_from_dataset(config["dataset"]),
        target_mode=target_spec.mode,
        boundary_width_px=target_spec.boundary_width_px,
        contact_gap_px=target_spec.contact_gap_px,
    )


def _train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]
    ],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
    threshold: float,
    runtime_options: TrainingRuntimeOptions,
    grad_scaler: torch.amp.GradScaler,
) -> dict[str, float | int]:
    """Run one optimizer epoch and return valid-pixel-weighted loss.

    Args:
        model: Segmentation model to update.
        loader: Training samples and their valid-pixel masks.
        optimizer: Optimizer that updates model weights.
        device: Explicit compute device.
        loss_spec: Configured nodata-aware training objective.
        target_spec: Optional target formulation specification.
        threshold: Probability threshold used for epoch metrics.
        runtime_options: Resolved AMP, layout, and compile settings.
        grad_scaler: Active or disabled AMP gradient scaler.

    Returns:
        Valid-pixel-weighted loss and micro-aggregated foreground counts/metrics.

    Raises:
        ValueError: If the split contains no observed pixels.
    """
    resolved_target = target_spec or TargetSpec()
    model.train()
    loss_total = 0.0
    valid_total = 0
    counts = BinaryCounts()
    non_blocking = device.type == "cuda"
    for images, targets, valid, _ in loader:
        if runtime_options.channels_last:
            images = images.to(
                device, memory_format=torch.channels_last, non_blocking=non_blocking
            )
        else:
            images = images.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        valid = valid.to(device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, runtime_options):
            logits = model(images)
            loss, valid_count = compute_segmentation_loss(
                logits,
                targets,
                valid,
                loss_spec=loss_spec,
                target_spec=resolved_target,
            )
            if not valid_count:
                continue
        if grad_scaler.is_enabled():
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            optimizer.step()
        loss_total += float(loss.detach().item()) * valid_count
        valid_total += valid_count
        counts.update(
            logits.detach().float()[:, 0:1],
            targets[:, 0:1],
            valid,
            threshold=threshold,
        )
    if not valid_total:
        raise ValueError("Training split contains no observed pixels")
    return {"loss": loss_total / valid_total, **counts.as_metrics()}


def _seed_random_generators(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, and PyTorch random number generators.

    Args:
        seed: Non-negative seed recorded in the experiment configuration.
        device: Selected compute device; accelerator generators are seeded only
            when that accelerator is selected.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
