"""Reproducible single-device training profiling and steady-state benchmarks."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import re
import statistics
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import numpy as np
import rasterio
import torch
from torch import Tensor

from canopy.evaluation.metrics import BinaryCounts
from canopy.models.registry import build_model, count_parameters
from canopy.models.spec import PretrainedBackboneSpec, model_spec_from_config
from canopy.resources import (
    BYTES_PER_GIB,
    SMOKE_MAX_TRAINING_TILES,
    check_local_training_resources,
)
from canopy.training.benchmark_policy import (
    BENCHMARK_SCHEMA_VERSION,
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_PROFILER_ACTIVE_STEPS,
    DEFAULT_PROFILER_TOP_OPS,
    DEFAULT_PROFILER_WAIT_STEPS,
    DEFAULT_PROFILER_WARMUP_STEPS,
)
from canopy.training.config import (
    ExperimentConfig,
    LossSpec,
    TargetSpec,
    augmentation_config_from_dataset,
    load_experiment_config,
    loss_spec_from_config,
    target_spec_from_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, build_data_loader
from canopy.training.engine import (
    TrainingRuntimeOptions,
    _reset_peak_cuda_memory,
    _seed_random_generators,
    autocast_context,
    create_grad_scaler,
    prepare_model_for_training,
    resolve_device,
    resolve_runtime_options,
)
from canopy.training.losses import compute_segmentation_loss
from canopy.training.run_artifacts import _git_revision, write_json_atomically

logger = logging.getLogger(__name__)

BYTES_PER_MIB = 1024**2

type TrainingBatch = tuple[Tensor, Tensor, Tensor, list[str]]


class BenchmarkRepeatRecord(TypedDict):
    """Measured steady-state metrics for one timed repeat."""

    repeat: int
    steps: int
    tiles: int
    elapsed_seconds: float
    steps_per_second: float
    tiles_per_second: float
    ms_per_step: float
    ms_per_tile: float
    dataloader_wait_seconds: float
    dataloader_wait_fraction: float
    peak_allocated_mib: float
    peak_reserved_mib: float


class BenchmarkSteadyStateSummary(TypedDict):
    """Aggregated steady-state throughput and memory across repeats."""

    repeats: int
    steps_per_repeat: int
    tiles_per_repeat: int
    min_tiles_per_repeat: int
    max_tiles_per_repeat: int
    median_tiles_per_second: float
    mean_tiles_per_second: float
    std_tiles_per_second: float
    min_tiles_per_second: float
    max_tiles_per_second: float
    median_steps_per_second: float
    median_ms_per_step: float
    median_ms_per_tile: float
    estimated_train_epoch_seconds: float
    median_dataloader_wait_fraction: float
    max_peak_allocated_mib: float
    max_peak_reserved_mib: float
    overall_peak_allocated_mib: float
    overall_peak_reserved_mib: float


class BenchmarkPhaseBreakdown(TypedDict):
    """Synchronized per-step timing attribution across pipeline phases."""

    steps: int
    tiles: int
    data_load_ms: float
    h2d_transfer_ms: float
    forward_loss_ms: float
    backward_step_ms: float
    metric_sync_ms: float
    total_serialized_ms: float
    data_load_pct: float
    h2d_transfer_pct: float
    forward_loss_pct: float
    backward_step_pct: float
    metric_sync_pct: float


class ProfilerOperatorRecord(TypedDict):
    """Summary timing for one PyTorch profiler operator entry."""

    name: str
    count: int
    self_cpu_ms: float
    cpu_ms: float
    self_device_ms: float
    device_ms: float


class BenchmarkProfilerReport(TypedDict):
    """Structured summary of an optional ``torch.profiler`` capture."""

    wait_steps: int
    warmup_steps: int
    active_steps: int
    self_cpu_time_total_ms: float
    self_device_time_total_ms: float
    summary_file: str
    trace_file: str
    top_ops: list[ProfilerOperatorRecord]


class BenchmarkStartupMetrics(TypedDict):
    """One-time initialization, compile, and warm-up timings."""

    dataset_init_seconds: float
    model_init_seconds: float
    compile_call_seconds: float
    first_step_seconds: float
    warmup_steps: int
    warmup_seconds: float
    total_startup_seconds: float


class BenchmarkReport(TypedDict):
    """Complete reproducible report written to ``benchmark.json``."""

    schema_version: int
    benchmark_id: str
    created_at: str
    git_revision: str
    experiment: str
    config_file: str
    resolved_config: ExperimentConfig
    dataset: dict[str, object]
    hardware: dict[str, object]
    environment: dict[str, object]
    settings: dict[str, object]
    startup: BenchmarkStartupMetrics
    steady_state_repeats: list[BenchmarkRepeatRecord]
    steady_state: BenchmarkSteadyStateSummary
    phase_breakdown: BenchmarkPhaseBreakdown
    profiler: NotRequired[BenchmarkProfilerReport]


def _sync_device(device: torch.device) -> None:
    """Block until queued accelerator work finishes."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _cuda_peak_memory_mib(device: torch.device) -> tuple[float, float]:
    """Return peak CUDA allocated and reserved memory in MiB."""
    if device.type != "cuda":
        return 0.0, 0.0
    torch.cuda.synchronize(device)
    return (
        torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB,
        torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB,
    )


def _detect_total_ram_gib() -> float | None:
    """Return total system memory in GiB when detectable on Linux."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return (int(parts[1]) * 1024) / BYTES_PER_GIB
    except OSError, ValueError:
        return None
    return None


def _collect_hardware_metadata(device: torch.device) -> dict[str, object]:
    """Capture host CPU, RAM, and accelerator details for reproducibility."""
    hardware: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "memory_total_gib": _detect_total_ram_gib(),
        "cloud_provider": os.environ.get("CANOPY_CLOUD_PROVIDER", "local"),
        "cloud_compute": os.environ.get("CANOPY_CLOUD_COMPUTE"),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        hardware["accelerator"] = torch.cuda.get_device_name(device)
        hardware["cuda_device_count"] = torch.cuda.device_count()
        hardware["cuda_capability"] = f"{props.major}.{props.minor}"
        hardware["cuda_total_memory_gib"] = round(props.total_memory / BYTES_PER_GIB, 2)
    elif device.type == "mps":
        hardware["accelerator"] = "Apple Metal Performance Shaders"
    else:
        hardware["accelerator"] = "CPU"
    return hardware


def _collect_environment_metadata() -> dict[str, object]:
    """Capture Python, PyTorch, CUDA/cuDNN, NumPy, and Rasterio versions."""
    cudnn_version: int | None = None
    if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
        cudnn_version = torch.backends.cudnn.version()
    return {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": cudnn_version,
        "numpy": np.__version__,
        "rasterio": rasterio.__version__,
    }


def _cycle_batches(
    loader: torch.utils.data.DataLoader[TrainingBatch],
) -> Iterator[TrainingBatch]:
    """Yield batches endlessly across epochs so short datasets can be timed."""
    while True:
        yield from loader


def _run_training_step(
    model: torch.nn.Module,
    batch: TrainingBatch,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
    threshold: float,
    counts: BinaryCounts,
    runtime_options: TrainingRuntimeOptions,
    grad_scaler: torch.amp.GradScaler,
) -> int:
    """Execute one training step matching ``canopy.training.engine``.

    Args:
        model: Segmentation model under test.
        batch: Collated images, targets, validity masks, and tile IDs.
        optimizer: Optimizer updating model parameters.
        device: Selected compute device.
        loss_spec: Configured nodata-aware training objective.
        threshold: Foreground probability threshold.
        counts: Confusion-count accumulator updated each step.
        runtime_options: Resolved AMP, layout, and compile settings.
        grad_scaler: Active or disabled AMP gradient scaler.

    Returns:
        Number of tiles processed in this batch.
    """
    images, targets, valid, _ = batch
    non_blocking = device.type == "cuda"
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
        loss_tensor, valid_count = compute_segmentation_loss(
            logits,
            targets,
            valid,
            loss_spec=loss_spec,
            target_spec=target_spec,
        )
        loss = loss_tensor if valid_count else None
    if loss is not None:
        if grad_scaler.is_enabled():
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            optimizer.step()
        _ = float(loss.detach().item())
        counts.update(
            logits.detach().float()[:, 0:1],
            targets[:, 0:1],
            valid,
            threshold=threshold,
        )
    return int(images.shape[0])


def _measure_phase_breakdown(
    model: torch.nn.Module,
    batch_iter: Iterator[TrainingBatch],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    steps: int,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
    threshold: float,
    runtime_options: TrainingRuntimeOptions,
    grad_scaler: torch.amp.GradScaler,
) -> BenchmarkPhaseBreakdown:
    """Attribute average per-step latency across data load, H2D, compute, and sync.

    Synchronizes device execution at phase boundaries so GPU work is attributed
    to the phase that launched it. Steady-state repeats measure true overlapped
    end-to-end throughput without these extra barriers.
    """
    counts = BinaryCounts()
    non_blocking = device.type == "cuda"
    data_load_s = 0.0
    h2d_s = 0.0
    forward_loss_s = 0.0
    backward_step_s = 0.0
    metric_sync_s = 0.0
    total_tiles = 0

    _sync_device(device)
    for _ in range(steps):
        t0 = time.perf_counter()
        images, targets, valid, _ = next(batch_iter)
        t1 = time.perf_counter()
        data_load_s += t1 - t0
        total_tiles += int(images.shape[0])

        if runtime_options.channels_last:
            images = images.to(
                device, memory_format=torch.channels_last, non_blocking=non_blocking
            )
        else:
            images = images.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        valid = valid.to(device, non_blocking=non_blocking)
        _sync_device(device)
        t2 = time.perf_counter()
        h2d_s += t2 - t1

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, runtime_options):
            logits = model(images)
            loss_tensor, valid_count = compute_segmentation_loss(
                logits,
                targets,
                valid,
                loss_spec=loss_spec,
                target_spec=target_spec,
            )
            loss = loss_tensor if valid_count else None
        _sync_device(device)
        t3 = time.perf_counter()
        forward_loss_s += t3 - t2

        if loss is not None:
            if grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                optimizer.step()
        _sync_device(device)
        t4 = time.perf_counter()
        backward_step_s += t4 - t3

        if loss is not None:
            _ = float(loss.detach().item())
            counts.update(
                logits.detach().float()[:, 0:1],
                targets[:, 0:1],
                valid,
                threshold=threshold,
            )
        _sync_device(device)
        t5 = time.perf_counter()
        metric_sync_s += t5 - t4

    scale = 1000.0 / steps
    data_ms = data_load_s * scale
    h2d_ms = h2d_s * scale
    fwd_ms = forward_loss_s * scale
    bwd_ms = backward_step_s * scale
    sync_ms = metric_sync_s * scale
    total_ms = data_ms + h2d_ms + fwd_ms + bwd_ms + sync_ms
    denom = total_ms if total_ms > 0.0 else 1.0
    return {
        "steps": steps,
        "tiles": total_tiles,
        "data_load_ms": round(data_ms, 3),
        "h2d_transfer_ms": round(h2d_ms, 3),
        "forward_loss_ms": round(fwd_ms, 3),
        "backward_step_ms": round(bwd_ms, 3),
        "metric_sync_ms": round(sync_ms, 3),
        "total_serialized_ms": round(total_ms, 3),
        "data_load_pct": round(100.0 * data_ms / denom, 2),
        "h2d_transfer_pct": round(100.0 * h2d_ms / denom, 2),
        "forward_loss_pct": round(100.0 * fwd_ms / denom, 2),
        "backward_step_pct": round(100.0 * bwd_ms / denom, 2),
        "metric_sync_pct": round(100.0 * sync_ms / denom, 2),
    }


def _event_device_time_us(event: object, *, self_time: bool) -> float:
    """Read CUDA/device microsecond timing across PyTorch 2.x profiler APIs."""
    primary = "self_device_time_total" if self_time else "device_time_total"
    fallback = "self_cuda_time_total" if self_time else "cuda_time_total"
    raw = getattr(event, primary, None)
    if raw is None:
        raw = getattr(event, fallback, 0.0)
    return float(raw) if isinstance(raw, (int, float)) else 0.0


def _run_torch_profiler(
    model: torch.nn.Module,
    batch_iter: Iterator[TrainingBatch],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    output_dir: Path,
    *,
    loss_spec: LossSpec,
    target_spec: TargetSpec | None = None,
    threshold: float,
    runtime_options: TrainingRuntimeOptions,
    grad_scaler: torch.amp.GradScaler,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    top_ops_limit: int = DEFAULT_PROFILER_TOP_OPS,
) -> BenchmarkProfilerReport:
    """Capture operator-level CPU/CUDA profile summary and Chrome trace."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    total_steps = wait_steps + warmup_steps + active_steps
    schedule = torch.profiler.schedule(
        wait=wait_steps,
        warmup=warmup_steps,
        active=active_steps,
        repeat=1,
    )
    trace_path = output_dir / "profiler-trace.json"
    summary_path = output_dir / "profiler-summary.txt"
    counts = BinaryCounts()

    _sync_device(device)
    with torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(total_steps):
            batch = next(batch_iter)
            _run_training_step(
                model,
                batch,
                optimizer,
                device,
                loss_spec=loss_spec,
                target_spec=target_spec,
                threshold=threshold,
                counts=counts,
                runtime_options=runtime_options,
                grad_scaler=grad_scaler,
            )
            _sync_device(device)
            prof.step()

    prof.export_chrome_trace(str(trace_path))
    averages = prof.key_averages()
    sort_key = (
        "self_device_time_total" if device.type == "cuda" else "self_cpu_time_total"
    )
    try:
        table = averages.table(sort_by=sort_key, row_limit=top_ops_limit)
    except ValueError:
        fallback_sort = (
            "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
        )
        table = averages.table(sort_by=fallback_sort, row_limit=top_ops_limit)
    summary_path.write_text(table + "\n", encoding="utf-8")

    records: list[ProfilerOperatorRecord] = []
    self_cpu_total_us = 0.0
    self_device_total_us = 0.0
    for event in averages:
        name = str(getattr(event, "key", "unknown"))
        if name.startswith("ProfilerStep"):
            continue
        event_device = getattr(event, "device_type", None)
        self_cpu_us = float(getattr(event, "self_cpu_time_total", 0.0))
        cpu_us = float(getattr(event, "cpu_time_total", 0.0))
        self_dev_us = _event_device_time_us(event, self_time=True)
        dev_us = _event_device_time_us(event, self_time=False)
        if event_device == torch.autograd.DeviceType.CPU:
            self_cpu_total_us += self_cpu_us
        if event_device == torch.autograd.DeviceType.CUDA:
            self_device_total_us += self_dev_us
        records.append(
            {
                "name": name,
                "count": int(getattr(event, "count", 0)),
                "self_cpu_ms": round(self_cpu_us / 1000.0, 3),
                "cpu_ms": round(cpu_us / 1000.0, 3),
                "self_device_ms": round(self_dev_us / 1000.0, 3),
                "device_ms": round(dev_us / 1000.0, 3),
            }
        )

    records.sort(
        key=lambda item: (
            item["self_device_ms"] if device.type == "cuda" else item["self_cpu_ms"]
        ),
        reverse=True,
    )
    return {
        "wait_steps": wait_steps,
        "warmup_steps": warmup_steps,
        "active_steps": active_steps,
        "self_cpu_time_total_ms": round(self_cpu_total_us / 1000.0, 3),
        "self_device_time_total_ms": round(self_device_total_us / 1000.0, 3),
        "summary_file": summary_path.name,
        "trace_file": trace_path.name,
        "top_ops": records[:top_ops_limit],
    }


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    """Format a structured benchmark report as a concise Markdown summary.

    Args:
        report: Completed benchmark report dictionary.

    Returns:
        Markdown text summarizing environment, startup, steady-state throughput,
        phase breakdown, and top profiler operators.
    """
    hw = report["hardware"]
    env = report["environment"]
    ds = report["dataset"]
    settings = report["settings"]
    startup = report["startup"]
    steady = report["steady_state"]
    phases = report["phase_breakdown"]

    ram_raw = hw.get("memory_total_gib")
    ram_text = f"{ram_raw:.1f} GiB" if isinstance(ram_raw, (int, float)) else "unknown"
    cloud_compute = hw.get("cloud_compute")
    compute_text = f", compute=({cloud_compute})" if cloud_compute else ""

    lines = [
        f"# Benchmark: `{report['experiment']}`",
        "",
        f"- **Benchmark ID:** `{report['benchmark_id']}`",
        f"- **Git revision:** `{str(report['git_revision'])[:12]}`",
        f"- **Device / GPU:** `{settings['device']}` ({hw.get('accelerator', 'unknown')})",
        f"- **Host:** CPUs={hw.get('cpu_count')}, RAM={ram_text}, provider={hw.get('cloud_provider')}{compute_text}",
        f"- **Software:** Python {env.get('python')}, PyTorch {env.get('pytorch')}, CUDA {env.get('cuda_runtime')}, cuDNN {env.get('cudnn_version')}, Rasterio {env.get('rasterio')}",
        f"- **Dataset:** snapshot `{str(ds.get('snapshot_id', 'unknown'))[:12]}`, train_tiles={ds.get('train_tiles')}, resolution={ds.get('input_resolution')}",
        (
            f"- **Config:** batch_size={settings['batch_size']}, "
            f"num_workers={settings['num_workers']}, "
            f"persistent_workers={settings.get('persistent_workers', False)}, "
            f"prefetch_factor={settings.get('prefetch_factor')}, "
            f"pin_memory={settings['pin_memory']}, "
            f"precision={settings.get('precision', 'fp32')}, "
            f"channels_last={settings.get('channels_last', False)}, "
            f"compile={settings.get('compile', False)}, "
            f"warmup_steps={startup['warmup_steps']}, "
            f"repeats={steady['repeats']} x {steady['steps_per_repeat']} steps"
        ),
        "",
        "## Startup vs steady-state throughput",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Dataset init | {startup['dataset_init_seconds']:.2f} s |",
        f"| Model + optimizer init | {startup['model_init_seconds']:.2f} s |",
        f"| `torch.compile()` call | {startup['compile_call_seconds']:.3f} s |",
        f"| First step (lazy init/compile) | {startup['first_step_seconds']:.3f} s |",
        f"| Warm-up ({startup['warmup_steps']} steps) | {startup['warmup_seconds']:.2f} s |",
        f"| Steady-state throughput (median) | {steady['median_tiles_per_second']:.2f} tiles/s |",
        f"| Steady-state throughput (mean +/- std) | {steady['mean_tiles_per_second']:.2f} +/- {steady['std_tiles_per_second']:.2f} tiles/s |",
        f"| Steady-state range (min - max) | {steady['min_tiles_per_second']:.2f} - {steady['max_tiles_per_second']:.2f} tiles/s |",
        f"| Median latency | {steady['median_ms_per_step']:.2f} ms/step ({steady['median_ms_per_tile']:.2f} ms/tile) |",
        f"| Estimated train epoch ({ds.get('train_tiles')} tiles) | {steady['estimated_train_epoch_seconds']:.1f} s |",
        f"| Median DataLoader wait fraction | {100.0 * steady['median_dataloader_wait_fraction']:.1f}% |",
        f"| Peak CUDA memory (steady-state) | {steady['max_peak_allocated_mib']:.1f} MiB alloc / {steady['max_peak_reserved_mib']:.1f} MiB reserved |",
        f"| Peak CUDA memory (overall) | {steady['overall_peak_allocated_mib']:.1f} MiB alloc / {steady['overall_peak_reserved_mib']:.1f} MiB reserved |",
        "",
        f"## Synchronized phase breakdown ({phases['steps']} steps)",
        "",
        "| Phase | Mean ms/step | Share |",
        "| --- | ---: | ---: |",
        f"| Data loading (Rasterio + augment + collate) | {phases['data_load_ms']:.2f} | {phases['data_load_pct']:.1f}% |",
        f"| Host-to-device transfer | {phases['h2d_transfer_ms']:.2f} | {phases['h2d_transfer_pct']:.1f}% |",
        f"| Forward + masked BCE loss | {phases['forward_loss_ms']:.2f} | {phases['forward_loss_pct']:.1f}% |",
        f"| Backward + AdamW step | {phases['backward_step_ms']:.2f} | {phases['backward_step_pct']:.1f}% |",
        f"| Metric & loss host sync | {phases['metric_sync_ms']:.2f} | {phases['metric_sync_pct']:.1f}% |",
        f"| **Total (serialized)** | **{phases['total_serialized_ms']:.2f}** | **100.0%** |",
    ]

    if "profiler" in report:
        prof = report["profiler"]
        lines.extend(
            [
                "",
                f"## PyTorch profiler top operators ({prof['active_steps']} active steps)",
                "",
                f"- Self CPU total: {prof['self_cpu_time_total_ms']:.2f} ms",
                f"- Self CUDA/device total: {prof['self_device_time_total_ms']:.2f} ms",
                "",
                "| Operator | Calls | Self CPU (ms) | Self Device (ms) | Total Device (ms) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for op in prof["top_ops"][:10]:
            lines.append(
                f"| `{op['name']}` | {op['count']} | {op['self_cpu_ms']:.2f} | "
                f"{op['self_device_ms']:.2f} | {op['device_ms']:.2f} |"
            )

    return "\n".join(lines) + "\n"


def benchmark_training(
    manifest_path: Path,
    config_path: Path,
    *,
    device_name: str,
    output_dir: Path = DEFAULT_BENCHMARKS_DIR,
    warmup_steps: int = DEFAULT_BENCHMARK_WARMUP_STEPS,
    measure_steps: int = DEFAULT_BENCHMARK_MEASURE_STEPS,
    measure_tiles: int | None = None,
    repeats: int = DEFAULT_BENCHMARK_REPEATS,
    phase_steps: int = DEFAULT_BENCHMARK_PHASE_STEPS,
    enable_profiler: bool = True,
    profiler_wait_steps: int = DEFAULT_PROFILER_WAIT_STEPS,
    profiler_warmup_steps: int = DEFAULT_PROFILER_WARMUP_STEPS,
    profiler_active_steps: int = DEFAULT_PROFILER_ACTIVE_STEPS,
    allow_heavy_local: bool = False,
) -> Path:
    """Profile and benchmark steady-state single-device U-Net training.

    Separates startup and warm-up from repeated steady-state throughput runs,
    records peak GPU memory, captures a synchronized per-phase breakdown
    (data load, H2D, forward+loss, backward+step, host sync), and optionally
    collects a ``torch.profiler`` operator summary and trace.

    Args:
        manifest_path: Prepared SpaceNet 2 snapshot manifest.
        config_path: Versioned experiment TOML configuration.
        device_name: Explicit PyTorch device (``cpu``, ``mps``, or ``cuda``).
        output_dir: Parent directory where the uniquely named benchmark folder
            is created.
        warmup_steps: Number of unmeasured warm-up training steps before timing.
        measure_steps: Steps per steady-state repeat when ``measure_tiles`` is
            not provided.
        measure_tiles: Optional target tile count per repeat; overrides
            ``measure_steps`` as ``ceil(measure_tiles / batch_size)`` so
            different batch sizes process matched tile counts.
        repeats: Number of independent steady-state timing repeats.
        phase_steps: Number of synchronized steps used for phase attribution.
        enable_profiler: Whether to run an additional ``torch.profiler`` pass.
        profiler_wait_steps: Wait steps in the ``torch.profiler`` schedule.
        profiler_warmup_steps: Warm-up steps in the ``torch.profiler`` schedule.
        profiler_active_steps: Active profiled steps in ``torch.profiler``.
        allow_heavy_local: Bypass local CPU host resource guards.

    Returns:
        Path to the created benchmark directory containing ``benchmark.json``
        and ``benchmark-summary.md``.

    Raises:
        ValueError: If benchmark counts or config settings are invalid.
        TrainingError: If the requested device is unavailable.
        ResourceGuardError: If a heavy local CPU benchmark exceeds host limits.
    """
    if warmup_steps < 1:
        raise ValueError("warmup_steps must be at least 1")
    if measure_steps < 1:
        raise ValueError("measure_steps must be at least 1")
    if measure_tiles is not None and measure_tiles < 1:
        raise ValueError("measure_tiles must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if phase_steps < 1:
        raise ValueError("phase_steps must be at least 1")
    if enable_profiler and (
        profiler_wait_steps < 0
        or profiler_warmup_steps < 0
        or profiler_active_steps < 1
    ):
        raise ValueError(
            "profiler wait/warmup must be non-negative and active_steps must be >= 1"
        )

    config = load_experiment_config(config_path)
    config_path = config_path.resolve(strict=True)
    manifest_path = manifest_path.resolve(strict=True)
    validate_spatial_split_matches_manifest(config, manifest_path)
    device = resolve_device(device_name)

    seed = int(config["experiment"]["seed"])
    _seed_random_generators(seed, device)

    logger.info(
        "Starting benchmark: manifest=%s config=%s device=%s repeats=%d",
        manifest_path,
        config_path.name,
        device,
        repeats,
    )
    target_spec = target_spec_from_config(config["training"])
    dataset_started = time.perf_counter()
    train_dataset = SpaceNetDataset(
        manifest_path,
        "train",
        image_scale=float(config["dataset"]["image_scale"]),
        augmentation=augmentation_config_from_dataset(config["dataset"]),
        target_mode=target_spec.mode,
        boundary_width_px=target_spec.boundary_width_px,
        contact_gap_px=target_spec.contact_gap_px,
    )
    dataset_init_seconds = time.perf_counter() - dataset_started

    batch_size = int(config["dataset"]["batch_size"])
    num_workers = int(config["dataset"]["num_workers"])
    pin_memory = device.type == "cuda"
    effective_batch_tiles = min(batch_size, len(train_dataset))
    estimated_repeat_tiles = (
        measure_tiles
        if measure_tiles is not None
        else measure_steps * effective_batch_tiles
    )
    profiler_steps = (
        profiler_wait_steps + profiler_warmup_steps + profiler_active_steps
        if enable_profiler
        else 0
    )
    estimated_total_tiles = (
        warmup_steps + phase_steps + profiler_steps
    ) * effective_batch_tiles + repeats * estimated_repeat_tiles
    effective_epochs = max(
        1, math.ceil(estimated_total_tiles / SMOKE_MAX_TRAINING_TILES)
    )

    model_spec = model_spec_from_config(config["model"])
    check_local_training_resources(
        device_type=device.type,
        tile_count=len(train_dataset),
        epochs=effective_epochs,
        model_spec=model_spec,
        allow_heavy_local=allow_heavy_local,
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    slug = re.sub(r"[^a-z0-9]+", "-", str(config["experiment"]["name"]).lower()).strip(
        "-"
    )
    benchmark_id = f"{timestamp}-{slug}"
    benchmark_dir = output_dir.resolve() / benchmark_id
    benchmark_dir.mkdir(parents=True, exist_ok=False)
    (benchmark_dir / "resolved-config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (benchmark_dir / "source-config.toml").write_bytes(config_path.read_bytes())

    train_generator = torch.Generator().manual_seed(seed)
    runtime_options = resolve_runtime_options(config, device)
    train_loader = build_data_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        generator=train_generator,
        pin_memory=pin_memory,
        persistent_workers=runtime_options.persistent_workers,
        prefetch_factor=runtime_options.prefetch_factor,
    )

    model_started = time.perf_counter()
    raw_model = build_model(model_spec, load_pretrained=False).to(device)
    param_counts = count_parameters(raw_model)
    if runtime_options.channels_last:
        raw_model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    grad_scaler = create_grad_scaler(device, runtime_options)
    _sync_device(device)
    model_init_seconds = time.perf_counter() - model_started
    model, compile_call_seconds = prepare_model_for_training(raw_model, runtime_options)

    loss_spec = loss_spec_from_config(config["training"])
    threshold = float(config["training"]["threshold"])
    model.train()
    batch_iter = _cycle_batches(train_loader)

    _reset_peak_cuda_memory(device)
    warmup_counts = BinaryCounts()
    warmup_started = time.perf_counter()
    first_step_seconds = 0.0
    for step_idx in range(warmup_steps):
        step_start = time.perf_counter()
        batch = next(batch_iter)
        _run_training_step(
            model,
            batch,
            optimizer,
            device,
            loss_spec=loss_spec,
            target_spec=target_spec,
            threshold=threshold,
            counts=warmup_counts,
            runtime_options=runtime_options,
            grad_scaler=grad_scaler,
        )
        if step_idx == 0:
            _sync_device(device)
            first_step_seconds = time.perf_counter() - step_start
    _sync_device(device)
    warmup_seconds = time.perf_counter() - warmup_started
    overall_peak_alloc, overall_peak_reserved = _cuda_peak_memory_mib(device)

    logger.info(
        "Warm-up complete: compile_call=%.3fs first_step=%.3fs warmup=%d steps in %.2fs",
        compile_call_seconds,
        first_step_seconds,
        warmup_steps,
        warmup_seconds,
    )

    repeat_records: list[BenchmarkRepeatRecord] = []
    for repeat_idx in range(1, repeats + 1):
        _reset_peak_cuda_memory(device)
        repeat_counts = BinaryCounts()
        dataloader_wait_s = 0.0
        steps_processed = 0
        tiles_processed = 0
        _sync_device(device)
        repeat_started = time.perf_counter()
        if measure_tiles is not None:
            while tiles_processed < measure_tiles:
                wait_start = time.perf_counter()
                batch = next(batch_iter)
                dataloader_wait_s += time.perf_counter() - wait_start
                tiles_processed += _run_training_step(
                    model,
                    batch,
                    optimizer,
                    device,
                    loss_spec=loss_spec,
                    target_spec=target_spec,
                    threshold=threshold,
                    counts=repeat_counts,
                    runtime_options=runtime_options,
                    grad_scaler=grad_scaler,
                )
                steps_processed += 1
        else:
            for _ in range(measure_steps):
                wait_start = time.perf_counter()
                batch = next(batch_iter)
                dataloader_wait_s += time.perf_counter() - wait_start
                tiles_processed += _run_training_step(
                    model,
                    batch,
                    optimizer,
                    device,
                    loss_spec=loss_spec,
                    target_spec=target_spec,
                    threshold=threshold,
                    counts=repeat_counts,
                    runtime_options=runtime_options,
                    grad_scaler=grad_scaler,
                )
                steps_processed += 1
        _sync_device(device)
        elapsed_s = time.perf_counter() - repeat_started
        peak_alloc, peak_reserved = _cuda_peak_memory_mib(device)
        overall_peak_alloc = max(overall_peak_alloc, peak_alloc)
        overall_peak_reserved = max(overall_peak_reserved, peak_reserved)

        steps_per_s = steps_processed / elapsed_s
        tiles_per_s = tiles_processed / elapsed_s
        record: BenchmarkRepeatRecord = {
            "repeat": repeat_idx,
            "steps": steps_processed,
            "tiles": tiles_processed,
            "elapsed_seconds": round(elapsed_s, 4),
            "steps_per_second": round(steps_per_s, 3),
            "tiles_per_second": round(tiles_per_s, 3),
            "ms_per_step": round(1000.0 * elapsed_s / steps_processed, 3),
            "ms_per_tile": round(1000.0 * elapsed_s / tiles_processed, 3),
            "dataloader_wait_seconds": round(dataloader_wait_s, 4),
            "dataloader_wait_fraction": round(dataloader_wait_s / elapsed_s, 4),
            "peak_allocated_mib": round(peak_alloc, 2),
            "peak_reserved_mib": round(peak_reserved, 2),
        }
        repeat_records.append(record)
        logger.info(
            "Repeat %d/%d: %.2f tiles/s (%.2f ms/step, data_wait=%.1f%%, peak=%.1f MiB)",
            repeat_idx,
            repeats,
            tiles_per_s,
            record["ms_per_step"],
            100.0 * record["dataloader_wait_fraction"],
            peak_alloc,
        )

    phase_breakdown = _measure_phase_breakdown(
        model,
        batch_iter,
        optimizer,
        device,
        steps=phase_steps,
        loss_spec=loss_spec,
        target_spec=target_spec,
        threshold=threshold,
        runtime_options=runtime_options,
        grad_scaler=grad_scaler,
    )
    logger.info(
        "Phase breakdown (%d steps): data=%.2fms (%.1f%%) h2d=%.2fms (%.1f%%) "
        "fwd+loss=%.2fms (%.1f%%) bwd+opt=%.2fms (%.1f%%) sync=%.2fms (%.1f%%)",
        phase_steps,
        phase_breakdown["data_load_ms"],
        phase_breakdown["data_load_pct"],
        phase_breakdown["h2d_transfer_ms"],
        phase_breakdown["h2d_transfer_pct"],
        phase_breakdown["forward_loss_ms"],
        phase_breakdown["forward_loss_pct"],
        phase_breakdown["backward_step_ms"],
        phase_breakdown["backward_step_pct"],
        phase_breakdown["metric_sync_ms"],
        phase_breakdown["metric_sync_pct"],
    )

    profiler_report: BenchmarkProfilerReport | None = None
    if enable_profiler:
        profiler_report = _run_torch_profiler(
            model,
            batch_iter,
            optimizer,
            device,
            benchmark_dir,
            loss_spec=loss_spec,
            target_spec=target_spec,
            threshold=threshold,
            runtime_options=runtime_options,
            grad_scaler=grad_scaler,
            wait_steps=profiler_wait_steps,
            warmup_steps=profiler_warmup_steps,
            active_steps=profiler_active_steps,
        )

    tiles_per_s_values = [item["tiles_per_second"] for item in repeat_records]
    steps_per_s_values = [item["steps_per_second"] for item in repeat_records]
    ms_per_step_values = [item["ms_per_step"] for item in repeat_records]
    ms_per_tile_values = [item["ms_per_tile"] for item in repeat_records]
    wait_fractions = [item["dataloader_wait_fraction"] for item in repeat_records]
    steps_counts = [item["steps"] for item in repeat_records]
    tiles_counts = [item["tiles"] for item in repeat_records]
    median_tiles_per_s = statistics.median(tiles_per_s_values)

    steady_summary: BenchmarkSteadyStateSummary = {
        "repeats": repeats,
        "steps_per_repeat": round(statistics.median(steps_counts)),
        "tiles_per_repeat": round(statistics.median(tiles_counts)),
        "min_tiles_per_repeat": min(tiles_counts),
        "max_tiles_per_repeat": max(tiles_counts),
        "median_tiles_per_second": round(median_tiles_per_s, 3),
        "mean_tiles_per_second": round(statistics.mean(tiles_per_s_values), 3),
        "std_tiles_per_second": round(
            statistics.stdev(tiles_per_s_values)
            if len(tiles_per_s_values) > 1
            else 0.0,
            3,
        ),
        "min_tiles_per_second": round(min(tiles_per_s_values), 3),
        "max_tiles_per_second": round(max(tiles_per_s_values), 3),
        "median_steps_per_second": round(statistics.median(steps_per_s_values), 3),
        "median_ms_per_step": round(statistics.median(ms_per_step_values), 3),
        "median_ms_per_tile": round(statistics.median(ms_per_tile_values), 3),
        "estimated_train_epoch_seconds": round(
            len(train_dataset) / median_tiles_per_s, 2
        ),
        "median_dataloader_wait_fraction": round(statistics.median(wait_fractions), 4),
        "max_peak_allocated_mib": round(
            max(item["peak_allocated_mib"] for item in repeat_records), 2
        ),
        "max_peak_reserved_mib": round(
            max(item["peak_reserved_mib"] for item in repeat_records), 2
        ),
        "overall_peak_allocated_mib": round(overall_peak_alloc, 2),
        "overall_peak_reserved_mib": round(overall_peak_reserved, 2),
    }

    startup_metrics: BenchmarkStartupMetrics = {
        "dataset_init_seconds": round(dataset_init_seconds, 4),
        "model_init_seconds": round(model_init_seconds, 4),
        "compile_call_seconds": round(compile_call_seconds, 4),
        "first_step_seconds": round(first_step_seconds, 4),
        "warmup_steps": warmup_steps,
        "warmup_seconds": round(warmup_seconds, 4),
        "total_startup_seconds": round(
            dataset_init_seconds
            + model_init_seconds
            + compile_call_seconds
            + warmup_seconds,
            4,
        ),
    }

    report: BenchmarkReport = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "benchmark_id": benchmark_id,
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "experiment": str(config["experiment"]["name"]),
        "config_file": config_path.name,
        "resolved_config": config,
        "dataset": {
            "snapshot_id": train_dataset.snapshot_id,
            "manifest_path": str(manifest_path),
            "imagery_product": train_dataset.imagery_product,
            "split_counts": train_dataset.split_counts,
            "train_tiles": len(train_dataset),
            "batches_per_epoch": len(train_loader),
            "input_resolution": list(train_dataset.resolution or ()),
        },
        "hardware": _collect_hardware_metadata(device),
        "environment": _collect_environment_metadata(),
        "settings": {
            "device": str(device),
            "model_architecture": model_spec.architecture.value,
            "model_backbone": (
                model_spec.backbone.value
                if isinstance(model_spec, PretrainedBackboneSpec)
                else None
            ),
            "parameter_count_total": param_counts.total,
            "parameter_count_trainable": param_counts.trainable,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "persistent_workers": runtime_options.persistent_workers,
            "prefetch_factor": runtime_options.prefetch_factor,
            "pin_memory": pin_memory,
            "augment": bool(config["dataset"].get("augment", False)),
            "precision": runtime_options.precision.value,
            "channels_last": runtime_options.channels_last,
            "compile": runtime_options.compile_enabled,
            "compile_mode": (
                runtime_options.compile_mode
                if runtime_options.compile_enabled
                else None
            ),
            "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
            "cudnn_deterministic": bool(
                getattr(torch.backends.cudnn, "deterministic", False)
            ),
            "warmup_steps": warmup_steps,
            "measure_steps": None if measure_tiles is not None else measure_steps,
            "measure_tiles": measure_tiles,
            "repeats": repeats,
            "phase_steps": phase_steps,
            "profiler_enabled": enable_profiler,
        },
        "startup": startup_metrics,
        "steady_state_repeats": repeat_records,
        "steady_state": steady_summary,
        "phase_breakdown": phase_breakdown,
    }
    if profiler_report is not None:
        report["profiler"] = profiler_report

    write_json_atomically(
        cast(dict[str, object], report), benchmark_dir / "benchmark.json"
    )
    summary_markdown = render_benchmark_markdown(report)
    (benchmark_dir / "benchmark-summary.md").write_text(
        summary_markdown, encoding="utf-8"
    )
    logger.info("Saved benchmark report: %s", benchmark_dir / "benchmark.json")
    return benchmark_dir
