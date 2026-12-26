"""Create and persist portable training-run artifacts."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict

import torch
from torch import nn

from canopy.training.config import ExperimentConfig
from canopy.training.data import SpaceNetDataset


class ResumeCheckpoint(TypedDict):
    """State required to resume training after a completed epoch."""

    epoch: int
    model_state_dict: dict[str, torch.Tensor]
    optimizer_state_dict: dict[str, object]
    best_validation_iou: float
    best_validation_loss: float
    data_loader_rng_state: torch.Tensor
    torch_rng_state: torch.Tensor
    cuda_rng_states: NotRequired[list[torch.Tensor]]
    grad_scaler_state_dict: NotRequired[dict[str, object]]
    scheduler_state_dict: NotRequired[dict[str, object]]


def create_run_directory(
    runs_dir: Path,
    config: ExperimentConfig,
    config_path: Path,
    dataset: SpaceNetDataset,
    device: torch.device,
    *,
    parameter_count: dict[str, int] | None = None,
) -> Path:
    """Create a uniquely named run folder and record its provenance.

    Args:
        runs_dir: Parent directory for run artifacts.
        config: Validated resolved experiment settings.
        config_path: Original versioned TOML configuration.
        dataset: Training split used to identify the prepared snapshot.
        device: Device on which training is requested.

    Returns:
        Newly created run directory containing configs and run metadata.
    """
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    name = re.sub(r"[^a-z0-9]+", "-", str(config["experiment"]["name"]).lower()).strip(
        "-"
    )
    run_id = f"{timestamp}-{name}"
    run_dir = runs_dir.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "resolved-config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "source-config.toml").write_bytes(config_path.read_bytes())
    hardware = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }
    if device.type == "cuda":
        hardware["accelerator"] = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        hardware["accelerator"] = "Apple Metal Performance Shaders"
    else:
        hardware["accelerator"] = "CPU"
    run_metadata = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "seed": int(config["experiment"]["seed"]),
        "experiment": config["experiment"]["name"],
        "model": config["model"],
        "loss": config["training"]["loss"],
        "optimizer": config["training"]["optimizer"],
        "dataset_snapshot_id": dataset.snapshot_id,
        "dataset_manifest": str(dataset.root / "manifest.json"),
        "imagery_product": dataset.imagery_product,
        "split_counts": dataset.split_counts,
        "input_resolution": list(dataset.resolution or ()),
        "device": str(device),
        "cloud_provider": os.environ.get("CANOPY_CLOUD_PROVIDER", "local"),
        "cloud_compute": os.environ.get("CANOPY_CLOUD_COMPUTE"),
        "hardware": hardware,
        "environment": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
    }
    if parameter_count is not None:
        run_metadata["parameter_count"] = parameter_count
    (run_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return run_dir


def unwrap_compiled_model(model: nn.Module) -> nn.Module:
    """Return the underlying module when ``model`` was wrapped by ``torch.compile``."""
    orig_mod = getattr(model, "_orig_mod", None)
    return orig_mod if isinstance(orig_mod, nn.Module) else model


def save_best_model(model: nn.Module, path: Path) -> None:
    """Save the selected model weights as portable contiguous CPU tensors.

    Args:
        model: Model whose current parameters were selected on validation.
        path: Destination for the weights-only state dictionary.

    Raises:
        OSError: If the checkpoint cannot be written.
    """
    unwrapped = unwrap_compiled_model(model)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in unwrapped.state_dict().items()
    }
    _atomic_torch_save(state, path)


def save_resume_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_iou: float,
    best_loss: float,
    data_loader_generator: torch.Generator,
    *,
    grad_scaler: torch.amp.GradScaler | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> None:
    """Atomically save model, optimizer, progress, and random-generator state.

    Args:
        path: Destination for the latest resumable checkpoint.
        model: Current model state.
        optimizer: Optimizer state needed to continue the run.
        epoch: Most recently completed epoch.
        best_iou: Best validation IoU observed so far.
        best_loss: Validation loss associated with the selected model.
        data_loader_generator: Generator controlling training sample order.
        grad_scaler: Optional enabled AMP gradient scaler whose state should
            be preserved across resumes.

    Raises:
        OSError: If the checkpoint cannot be written.
    """
    unwrapped = unwrap_compiled_model(model)
    checkpoint: ResumeCheckpoint = {
        "epoch": epoch,
        "model_state_dict": unwrapped.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_validation_iou": best_iou,
        "best_validation_loss": best_loss,
        "data_loader_rng_state": data_loader_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if next(unwrapped.parameters()).device.type == "cuda":
        checkpoint["cuda_rng_states"] = torch.cuda.get_rng_state_all()
    if grad_scaler is not None and grad_scaler.is_enabled():
        checkpoint["grad_scaler_state_dict"] = grad_scaler.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    _atomic_torch_save(checkpoint, path)


def append_epoch_record(path: Path, record: dict[str, object]) -> None:
    """Append one machine-readable epoch record to the training history.

    Args:
        path: JSON Lines history file.
        record: Epoch, losses, metrics, and model-selection result.

    Raises:
        OSError: If the history file cannot be appended.
    """
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def write_json_atomically(value: dict[str, object], path: Path) -> None:
    """Atomically write a JSON record to its destination path.

    Args:
        value: JSON-serializable metadata.
        path: Destination JSON path.

    Raises:
        OSError: If the temporary file cannot be written or replaced.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _atomic_torch_save(
    value: dict[str, torch.Tensor] | ResumeCheckpoint, path: Path
) -> None:
    """Replace a PyTorch artifact only after the temporary save succeeds."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _git_revision() -> str:
    """Return the checked-out or explicitly supplied Git revision.

    Returns:
        Full commit hash from ``CANOPY_GIT_REVISION`` or the local Git checkout,
        or ``unknown`` if neither source is available.
    """
    revision = os.environ.get("CANOPY_GIT_REVISION")
    if revision:
        return revision
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"
