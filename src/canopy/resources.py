"""Preflight host resource guards for local Canopy data and CPU workloads."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BYTES_PER_GIB = 1024**3

SMOKE_MAX_PREPARATION_TILES = 32
SMOKE_MAX_TRAINING_TILES = 16
SMOKE_MAX_TRAINING_EPOCHS = 2
SMOKE_MAX_TRAINING_BASE_CHANNELS = 8
SMOKE_MAX_EVALUATION_TILES = 16
SMOKE_MAX_INFERENCE_PIXELS = 4_000_000

MIN_PREPARATION_RAM_GIB = 4.0
MIN_PREPARATION_DISK_GIB = 4.0
PREPARATION_DISK_MULTIPLIER = 2.5
DOWNLOAD_DISK_MULTIPLIER = 1.25
MIN_DOWNLOAD_DISK_GIB = 2.0

MIN_CPU_TRAINING_RAM_GIB = 8.0
MIN_CPU_TRAINING_CORES = 4
MIN_CPU_EVALUATION_RAM_GIB = 4.0
MIN_CPU_INFERENCE_RAM_GIB = 4.0

OVERRIDE_FLAG = "--allow-heavy-local"


class ResourceGuardError(RuntimeError):
    """Raised when a local workload exceeds safe host resource thresholds."""


@dataclass(frozen=True)
class HostResources:
    """Snapshot of locally available compute, memory, and disk capacity.

    Attributes:
        cpu_count: Logical CPU count reported by the OS, or ``None`` if unknown.
        available_ram_gib: Currently available host memory in GiB, or ``None``
            if unavailable on the current platform.
        free_disk_gib: Free disk space in GiB on the target filesystem, or
            ``None`` if no disk path was checked or inspection failed.
    """

    cpu_count: int | None
    available_ram_gib: float | None
    free_disk_gib: float | None


def detect_host_resources(*, disk_path: Path | None = None) -> HostResources:
    """Inspect current host CPU count, available RAM, and optional free disk.

    Uses standard-library and OS facilities only so Canopy core remains free of
    platform monitoring dependencies.

    Args:
        disk_path: Optional target path (file or not-yet-created directory)
            whose mounted filesystem free space should be inspected.

    Returns:
        Detected host resources with ``None`` for any unavailable metric.
    """
    return HostResources(
        cpu_count=os.cpu_count(),
        available_ram_gib=_detect_available_ram_gib(),
        free_disk_gib=_detect_free_disk_gib(disk_path)
        if disk_path is not None
        else None,
    )


def check_local_download_resources(
    *,
    download_bytes: int,
    target_dir: Path,
    allow_heavy_local: bool = False,
    host: HostResources | None = None,
) -> None:
    """Block large local raw-data downloads when free disk space is insufficient.

    Args:
        download_bytes: Estimated total bytes remaining to download.
        target_dir: Local root directory receiving raw files.
        allow_heavy_local: When ``True``, bypass the guard explicitly.
        host: Optional pre-inspected host resources (primarily for testing).

    Raises:
        ResourceGuardError: If free disk space cannot safely accommodate the download.
    """
    if allow_heavy_local or download_bytes <= 0:
        return
    measured = host if host is not None else detect_host_resources(disk_path=target_dir)
    if measured.free_disk_gib is None:
        return
    required_disk_gib = max(
        (download_bytes * DOWNLOAD_DISK_MULTIPLIER) / BYTES_PER_GIB,
        MIN_DOWNLOAD_DISK_GIB if download_bytes >= 100 * 1024 * 1024 else 0.0,
    )
    if measured.free_disk_gib < required_disk_gib:
        download_gib = download_bytes / BYTES_PER_GIB
        raise ResourceGuardError(
            _format_guard_error(
                operation="local raw SpaceNet 2 download",
                workload=f"{download_gib:.2f} GiB pending",
                reasons=[
                    (
                        f"free disk space is {measured.free_disk_gib:.2f} GiB "
                        f"(need at least {required_disk_gib:.2f} GiB)"
                    )
                ],
                guidance=(
                    "Download raw AOIs directly onto the Modal Volume "
                    "(compute.backend = 'modal' with `canopy-workflow download <experiment>`), "
                    f"free local disk space, or pass {OVERRIDE_FLAG} to override."
                ),
            )
        )


def check_local_preparation_resources(
    *,
    tile_count: int,
    estimated_source_bytes: int,
    output_dir: Path,
    allow_heavy_local: bool = False,
    host: HostResources | None = None,
) -> None:
    """Block heavy local dataset preparation on memory- or disk-constrained hosts.

    Small smoke subsets (at most ``SMOKE_MAX_PREPARATION_TILES`` tiles) skip
    the RAM floor and only verify that the target filesystem has enough space
    for the staged copy. Larger local preparations require both minimum
    available RAM and sufficient free disk space unless explicitly overridden.

    Args:
        tile_count: Number of paired tiles planned for the snapshot.
        estimated_source_bytes: Combined byte size of source imagery and labels
            for the planned tiles.
        output_dir: Destination directory for the prepared snapshot.
        allow_heavy_local: When ``True``, bypass the guard explicitly.
        host: Optional pre-inspected host resources (primarily for testing).

    Raises:
        ResourceGuardError: If the host falls below safe resource thresholds.
    """
    if allow_heavy_local:
        return
    measured = host if host is not None else detect_host_resources(disk_path=output_dir)
    estimated_disk_gib = (
        max(0, estimated_source_bytes) * PREPARATION_DISK_MULTIPLIER
    ) / BYTES_PER_GIB
    is_smoke = tile_count <= SMOKE_MAX_PREPARATION_TILES
    required_disk_gib = (
        estimated_disk_gib
        if is_smoke
        else max(estimated_disk_gib, MIN_PREPARATION_DISK_GIB)
    )

    reasons: list[str] = []
    if (
        not is_smoke
        and measured.available_ram_gib is not None
        and measured.available_ram_gib < MIN_PREPARATION_RAM_GIB
    ):
        reasons.append(
            f"available RAM is {measured.available_ram_gib:.2f} GiB "
            f"(minimum {MIN_PREPARATION_RAM_GIB:.1f} GiB for >"
            f"{SMOKE_MAX_PREPARATION_TILES} tiles)"
        )
    if (
        measured.free_disk_gib is not None
        and required_disk_gib > 0.0
        and measured.free_disk_gib < required_disk_gib
    ):
        reasons.append(
            f"free disk space is {measured.free_disk_gib:.2f} GiB "
            f"(need at least {required_disk_gib:.2f} GiB for staging and snapshot)"
        )
    if reasons:
        raise ResourceGuardError(
            _format_guard_error(
                operation="local dataset preparation",
                workload=f"{tile_count} tiles",
                reasons=reasons,
                guidance=(
                    "Use a smaller --max-tiles subset, prepare on a larger host "
                    "(or Modal once remote data preparation is available), "
                    f"or pass {OVERRIDE_FLAG} to override."
                ),
            )
        )


def check_local_training_resources(
    *,
    device_type: str,
    tile_count: int,
    epochs: int,
    base_channels: int | None = None,
    model_architecture: str = "unet",
    model_backbone: str | None = None,
    allow_heavy_local: bool = False,
    host: HostResources | None = None,
) -> None:
    """Block heavy local CPU training on resource-constrained hosts.

    Accelerator runs (``cuda`` and ``mps``) and smoke-scale CPU runs are always
    permitted so CI and Modal GPU workers are never blocked.

    Args:
        device_type: Resolved PyTorch device type (for example ``cpu`` or ``cuda``).
        tile_count: Combined training and validation tile count.
        epochs: Total configured training epochs.
        base_channels: Base U-Net channel width from the experiment config, or
            ``None`` for backbone-based architectures.
        model_architecture: Configured segmentation architecture identifier.
        model_backbone: Optional encoder backbone name for smoke-size detection.
        allow_heavy_local: When ``True``, bypass the guard explicitly.
        host: Optional pre-inspected host resources (primarily for testing).

    Raises:
        ResourceGuardError: If a non-smoke CPU run exceeds host limits.
    """
    if allow_heavy_local or device_type != "cpu":
        return
    small_model = (
        (
            model_architecture == "unet"
            and base_channels is not None
            and base_channels <= SMOKE_MAX_TRAINING_BASE_CHANNELS
        )
        or (model_architecture == "segformer" and model_backbone == "tiny")
        or (model_architecture == "resnet_unet" and model_backbone == "resnet18")
        or (
            model_architecture == "efficientnet_unet"
            and model_backbone == "efficientnet_b0"
        )
    )
    is_smoke = (
        tile_count <= SMOKE_MAX_TRAINING_TILES
        and epochs <= SMOKE_MAX_TRAINING_EPOCHS
        and small_model
    )
    if is_smoke:
        return

    measured = host if host is not None else detect_host_resources()
    reasons: list[str] = []
    if (
        measured.available_ram_gib is not None
        and measured.available_ram_gib < MIN_CPU_TRAINING_RAM_GIB
    ):
        reasons.append(
            f"available RAM is {measured.available_ram_gib:.2f} GiB "
            f"(minimum {MIN_CPU_TRAINING_RAM_GIB:.1f} GiB for non-smoke CPU training)"
        )
    if measured.cpu_count is not None and measured.cpu_count < MIN_CPU_TRAINING_CORES:
        reasons.append(
            f"CPU count is {measured.cpu_count} "
            f"(minimum {MIN_CPU_TRAINING_CORES} for non-smoke CPU training)"
        )
    if reasons:
        model_label = (
            f"base_channels={base_channels}"
            if model_architecture == "unet"
            else f"model={model_architecture}:{model_backbone or 'default'}"
        )
        raise ResourceGuardError(
            _format_guard_error(
                operation="local CPU training",
                workload=(f"{tile_count} tiles, {epochs} epochs, {model_label}"),
                reasons=reasons,
                guidance=(
                    "Run full or pilot training on Modal (compute.backend = 'modal' "
                    "or `modal run src/workflows/backends/modal.py`), "
                    f"or pass {OVERRIDE_FLAG} to override."
                ),
            )
        )


def check_local_evaluation_resources(
    *,
    device_type: str,
    tile_count: int,
    allow_heavy_local: bool = False,
    host: HostResources | None = None,
) -> None:
    """Block heavy local CPU evaluation on memory-constrained hosts.

    Accelerator runs (``cuda`` and ``mps``) and smoke-scale CPU evaluations are
    always permitted.

    Args:
        device_type: Resolved PyTorch device type (for example ``cpu`` or ``cuda``).
        tile_count: Number of tiles in the evaluated split.
        allow_heavy_local: When ``True``, bypass the guard explicitly.
        host: Optional pre-inspected host resources (primarily for testing).

    Raises:
        ResourceGuardError: If a non-smoke CPU evaluation exceeds host RAM limits.
    """
    if allow_heavy_local or device_type != "cpu":
        return
    if tile_count <= SMOKE_MAX_EVALUATION_TILES:
        return

    measured = host if host is not None else detect_host_resources()
    if (
        measured.available_ram_gib is not None
        and measured.available_ram_gib < MIN_CPU_EVALUATION_RAM_GIB
    ):
        raise ResourceGuardError(
            _format_guard_error(
                operation="local CPU evaluation",
                workload=f"{tile_count} tiles",
                reasons=[
                    (
                        f"available RAM is {measured.available_ram_gib:.2f} GiB "
                        f"(minimum {MIN_CPU_EVALUATION_RAM_GIB:.1f} GiB for "
                        f">{SMOKE_MAX_EVALUATION_TILES} tiles on CPU)"
                    )
                ],
                guidance=(
                    "Run evaluation on Modal (compute.backend = 'modal' or "
                    "`modal run src/workflows/backends/modal.py --action evaluate`), "
                    f"or pass {OVERRIDE_FLAG} to override."
                ),
            )
        )


def check_local_inference_resources(
    *,
    device_type: str,
    width: int,
    height: int,
    allow_heavy_local: bool = False,
    host: HostResources | None = None,
) -> None:
    """Block very large local CPU raster inference on memory-constrained hosts.

    Accelerator runs (``cuda`` and ``mps``) and single-tile / small-mosaic CPU
    rasters (up to ``SMOKE_MAX_INFERENCE_PIXELS``) are always permitted.

    Args:
        device_type: Resolved PyTorch device type (for example ``cpu`` or ``cuda``).
        width: Input raster width in pixels.
        height: Input raster height in pixels.
        allow_heavy_local: When ``True``, bypass the guard explicitly.
        host: Optional pre-inspected host resources (primarily for testing).

    Raises:
        ResourceGuardError: If a large CPU inference exceeds host RAM limits.
    """
    if allow_heavy_local or device_type != "cpu":
        return
    pixel_count = width * height
    if pixel_count <= SMOKE_MAX_INFERENCE_PIXELS:
        return

    measured = host if host is not None else detect_host_resources()
    if (
        measured.available_ram_gib is not None
        and measured.available_ram_gib < MIN_CPU_INFERENCE_RAM_GIB
    ):
        raise ResourceGuardError(
            _format_guard_error(
                operation="local CPU inference",
                workload=f"{width}x{height} raster ({pixel_count:,} pixels)",
                reasons=[
                    (
                        f"available RAM is {measured.available_ram_gib:.2f} GiB "
                        f"(minimum {MIN_CPU_INFERENCE_RAM_GIB:.1f} GiB for "
                        f">{SMOKE_MAX_INFERENCE_PIXELS:,} pixels on CPU)"
                    )
                ],
                guidance=(
                    "Use a smaller GeoTIFF crop, run on a machine with more RAM/GPU, "
                    f"or pass {OVERRIDE_FLAG} to override."
                ),
            )
        )


def _format_guard_error(
    *, operation: str, workload: str, reasons: list[str], guidance: str
) -> str:
    """Format a clear, actionable resource-guard error message."""
    joined = "; ".join(reasons)
    return f"Blocked {operation} ({workload}): {joined}. {guidance}"


def _detect_available_ram_gib() -> float | None:
    """Return currently available host RAM in GiB when detectable."""
    if sys.platform.startswith("linux"):
        return _read_linux_available_ram_gib(Path("/proc/meminfo"))
    if sys.platform == "darwin":
        return _read_macos_available_ram_gib()
    return None


def _read_linux_available_ram_gib(meminfo_path: Path) -> float | None:
    """Parse ``MemAvailable`` (falling back to ``MemFree``) from ``/proc/meminfo``."""
    try:
        content = meminfo_path.read_text(encoding="utf-8")
    except OSError:
        return None
    values_kib: dict[str, int] = {}
    for line in content.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            key = parts[0][:-1]
            if key in {"MemAvailable", "MemFree"}:
                try:
                    values_kib[key] = int(parts[1])
                except ValueError:
                    continue
    kib = values_kib.get("MemAvailable", values_kib.get("MemFree"))
    if kib is None:
        return None
    return (kib * 1024) / BYTES_PER_GIB


def _read_macos_available_ram_gib() -> float | None:
    """Estimate available macOS RAM from ``vm_stat`` free + inactive + speculative pages."""
    try:
        result = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2.0,
        )
    except OSError, subprocess.SubprocessError:
        return None
    output = result.stdout
    page_size_match = re.search(r"page size of (\d+) bytes", output)
    if page_size_match is None:
        return None
    page_size = int(page_size_match.group(1))
    available_pages = 0
    for label in ("Pages free", "Pages inactive", "Pages speculative"):
        match = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", output, re.MULTILINE)
        if match is not None:
            available_pages += int(match.group(1))
    if available_pages == 0:
        return None
    return (available_pages * page_size) / BYTES_PER_GIB


def _detect_free_disk_gib(target_path: Path) -> float | None:
    """Return free disk space in GiB for ``target_path`` or its nearest existing parent."""
    candidate = target_path.resolve()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return None
        candidate = parent
    try:
        usage = shutil.disk_usage(candidate)
    except OSError:
        return None
    return usage.free / BYTES_PER_GIB
