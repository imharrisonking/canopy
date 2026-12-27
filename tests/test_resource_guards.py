"""Offline unit tests for Canopy's local host resource guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from canopy.cli import build_parser
from canopy.models.spec import UNetSpec
from canopy.resources import (
    BYTES_PER_GIB,
    OVERRIDE_FLAG,
    HostResources,
    ResourceGuardError,
    _detect_free_disk_gib,
    _read_linux_available_ram_gib,
    check_local_evaluation_resources,
    check_local_inference_resources,
    check_local_preparation_resources,
    check_local_training_resources,
)
from workflows.backends.local import LocalBackend
from workflows.backends.protocol import BackendType
from workflows.cli import build_parser as build_workflow_parser
from workflows.runner import create_backend

CONSTRAINED_HOST = HostResources(cpu_count=2, available_ram_gib=1.6, free_disk_gib=20.0)
WORKSTATION_HOST = HostResources(
    cpu_count=8, available_ram_gib=16.0, free_disk_gib=100.0
)


def test_read_linux_available_ram_parses_memavailable_and_fallback(
    tmp_path: Path,
) -> None:
    """Parse MemAvailable first, then MemFree, and return None when missing."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       4000000 kB\n"
        "MemFree:         524288 kB\n"
        "MemAvailable:   2097152 kB\n",
        encoding="utf-8",
    )
    assert _read_linux_available_ram_gib(meminfo) == pytest.approx(2.0)

    meminfo.write_text("MemFree:        1048576 kB\n", encoding="utf-8")
    assert _read_linux_available_ram_gib(meminfo) == pytest.approx(1.0)

    assert _read_linux_available_ram_gib(tmp_path / "missing") is None


def test_detect_free_disk_walks_up_to_existing_parent(tmp_path: Path) -> None:
    """Inspect free space for a not-yet-created snapshot directory."""
    nested = tmp_path / "prepared" / "new-snapshot"
    free_gib = _detect_free_disk_gib(nested)
    assert free_gib is not None
    assert free_gib > 0.0


def test_preparation_guard_allows_smoke_subset_on_constrained_host(
    tmp_path: Path,
) -> None:
    """Smoke-sized local preparation passes on low-RAM hosts when disk suffices."""
    check_local_preparation_resources(
        tile_count=4,
        estimated_source_bytes=10 * 1024 * 1024,
        output_dir=tmp_path / "smoke",
        host=CONSTRAINED_HOST,
    )


def test_preparation_guard_blocks_low_disk_even_for_smoke_subset(
    tmp_path: Path,
) -> None:
    """Reject preparation when free disk cannot cover the staged snapshot copy."""
    tiny_disk_host = HostResources(
        cpu_count=4, available_ram_gib=8.0, free_disk_gib=0.05
    )
    with pytest.raises(ResourceGuardError, match=OVERRIDE_FLAG):
        check_local_preparation_resources(
            tile_count=4,
            estimated_source_bytes=50 * 1024 * 1024,
            output_dir=tmp_path / "smoke",
            host=tiny_disk_host,
        )


def test_preparation_guard_blocks_large_run_on_low_ram_and_allows_override(
    tmp_path: Path,
) -> None:
    """Block >32-tile local preparation on low RAM unless overridden."""
    with pytest.raises(ResourceGuardError, match="available RAM") as exc_info:
        check_local_preparation_resources(
            tile_count=128,
            estimated_source_bytes=512 * 1024 * 1024,
            output_dir=tmp_path / "pilot",
            host=CONSTRAINED_HOST,
        )
    assert OVERRIDE_FLAG in str(exc_info.value)

    check_local_preparation_resources(
        tile_count=128,
        estimated_source_bytes=512 * 1024 * 1024,
        output_dir=tmp_path / "pilot",
        allow_heavy_local=True,
        host=CONSTRAINED_HOST,
    )


def test_preparation_guard_blocks_large_run_on_tight_disk_and_allows_workstation(
    tmp_path: Path,
) -> None:
    """Require >= max(2.5x source size, 4 GiB) free disk for large snapshots."""
    tight_disk = HostResources(cpu_count=8, available_ram_gib=16.0, free_disk_gib=3.5)
    with pytest.raises(ResourceGuardError, match="free disk space"):
        check_local_preparation_resources(
            tile_count=200,
            estimated_source_bytes=2 * BYTES_PER_GIB,
            output_dir=tmp_path / "full",
            host=tight_disk,
        )

    check_local_preparation_resources(
        tile_count=200,
        estimated_source_bytes=2 * BYTES_PER_GIB,
        output_dir=tmp_path / "full",
        host=WORKSTATION_HOST,
    )


def test_training_guard_allows_smoke_and_accelerators_on_constrained_host() -> None:
    """Never block smoke CPU runs or CUDA/MPS accelerator runs."""
    check_local_training_resources(
        device_type="cpu",
        tile_count=3,
        epochs=1,
        model_spec=UNetSpec(base_channels=4),
        host=CONSTRAINED_HOST,
    )
    check_local_training_resources(
        device_type="cuda",
        tile_count=1002,
        epochs=30,
        model_spec=UNetSpec(base_channels=16),
        host=CONSTRAINED_HOST,
    )
    check_local_training_resources(
        device_type="mps",
        tile_count=1002,
        epochs=30,
        model_spec=UNetSpec(base_channels=16),
        host=CONSTRAINED_HOST,
    )


@pytest.mark.parametrize(
    ("tile_count", "epochs", "base_channels"),
    [
        (32, 1, 4),
        (4, 5, 4),
        (4, 1, 16),
        (1002, 30, 16),
    ],
)
def test_training_guard_blocks_non_smoke_cpu_on_constrained_host(
    tile_count: int, epochs: int, base_channels: int
) -> None:
    """Block any non-smoke CPU training workload on low-RAM or low-CPU hosts."""
    with pytest.raises(ResourceGuardError, match="Modal") as exc_info:
        check_local_training_resources(
            device_type="cpu",
            tile_count=tile_count,
            epochs=epochs,
            model_spec=UNetSpec(base_channels=base_channels),
            host=CONSTRAINED_HOST,
        )
    message = str(exc_info.value)
    assert "available RAM" in message
    assert "CPU count" in message
    assert OVERRIDE_FLAG in message

    check_local_training_resources(
        device_type="cpu",
        tile_count=tile_count,
        epochs=epochs,
        model_spec=UNetSpec(base_channels=base_channels),
        allow_heavy_local=True,
        host=CONSTRAINED_HOST,
    )
    check_local_training_resources(
        device_type="cpu",
        tile_count=tile_count,
        epochs=epochs,
        model_spec=UNetSpec(base_channels=base_channels),
        host=WORKSTATION_HOST,
    )


def test_evaluation_guard_blocks_large_cpu_split_and_allows_cuda_or_override() -> None:
    """Allow smoke CPU, CUDA, workstation, and explicit override; block heavy low-RAM CPU."""
    check_local_evaluation_resources(
        device_type="cpu",
        tile_count=2,
        host=CONSTRAINED_HOST,
    )
    check_local_evaluation_resources(
        device_type="cuda",
        tile_count=200,
        host=CONSTRAINED_HOST,
    )
    check_local_evaluation_resources(
        device_type="cpu",
        tile_count=200,
        host=WORKSTATION_HOST,
    )

    with pytest.raises(ResourceGuardError, match="available RAM") as exc_info:
        check_local_evaluation_resources(
            device_type="cpu",
            tile_count=200,
            host=CONSTRAINED_HOST,
        )
    assert OVERRIDE_FLAG in str(exc_info.value)

    check_local_evaluation_resources(
        device_type="cpu",
        tile_count=200,
        allow_heavy_local=True,
        host=CONSTRAINED_HOST,
    )


def test_inference_guard_allows_single_tile_and_blocks_huge_cpu_raster() -> None:
    """Allow normal single-tile CPU inference and block huge CPU rasters on low RAM."""
    check_local_inference_resources(
        device_type="cpu",
        width=650,
        height=650,
        host=CONSTRAINED_HOST,
    )
    check_local_inference_resources(
        device_type="cuda",
        width=8192,
        height=8192,
        host=CONSTRAINED_HOST,
    )
    check_local_inference_resources(
        device_type="cpu",
        width=8192,
        height=8192,
        host=WORKSTATION_HOST,
    )

    with pytest.raises(ResourceGuardError, match="available RAM") as exc_info:
        check_local_inference_resources(
            device_type="cpu",
            width=4096,
            height=4096,
            host=CONSTRAINED_HOST,
        )
    assert OVERRIDE_FLAG in str(exc_info.value)

    check_local_inference_resources(
        device_type="cpu",
        width=4096,
        height=4096,
        allow_heavy_local=True,
        host=CONSTRAINED_HOST,
    )


def test_cli_parses_allow_heavy_local_flag_across_subcommands() -> None:
    """Expose --allow-heavy-local on prepare-spacenet2, train, and evaluate."""
    parser = build_parser()

    prep_default = parser.parse_args(
        [
            "prepare-spacenet2",
            "--images-dir",
            "img",
            "--labels-dir",
            "lbl",
            "--output-dir",
            "out",
            "--aoi",
            "AOI_3_Paris",
        ]
    )
    assert prep_default.allow_heavy_local is False
    prep_override = parser.parse_args(
        [
            "prepare-spacenet2",
            "--images-dir",
            "img",
            "--labels-dir",
            "lbl",
            "--output-dir",
            "out",
            "--aoi",
            "AOI_3_Paris",
            OVERRIDE_FLAG,
        ]
    )
    assert prep_override.allow_heavy_local is True

    train_override = parser.parse_args(
        [
            "train",
            "--manifest",
            "m.json",
            "--config",
            "c.toml",
            "--device",
            "cpu",
            OVERRIDE_FLAG,
        ]
    )
    assert train_override.allow_heavy_local is True

    eval_override = parser.parse_args(
        [
            "evaluate",
            "--manifest",
            "m.json",
            "--checkpoint",
            "best.pt",
            "--device",
            "cpu",
            OVERRIDE_FLAG,
        ]
    )
    assert eval_override.allow_heavy_local is True

    infer_override = parser.parse_args(
        [
            "infer",
            "--image",
            "tile.tif",
            "--artifact",
            "bundle",
            "--output-dir",
            "out",
            OVERRIDE_FLAG,
        ]
    )
    assert infer_override.allow_heavy_local is True


def test_cli_returns_exit_code_2_on_resource_guard_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Surface ResourceGuardError cleanly with status code 2 on the CLI."""

    def raise_guard(*args: object, **kwargs: object) -> object:
        raise ResourceGuardError("Blocked local dataset preparation")

    monkeypatch.setattr("canopy.cli.prepare_spacenet2", raise_guard)
    parser = build_parser()
    args = parser.parse_args(
        [
            "prepare-spacenet2",
            "--images-dir",
            "img",
            "--labels-dir",
            "lbl",
            "--output-dir",
            "out",
            "--aoi",
            "AOI_3_Paris",
        ]
    )
    assert args.handler(args) == 2
    assert "Blocked local dataset preparation" in capsys.readouterr().err


def test_workflow_cli_and_runner_propagate_allow_heavy_local() -> None:
    """Verify canopy-workflow CLI flags and create_backend propagate the override."""
    parser = build_workflow_parser()

    download_default = parser.parse_args(["download", "spacenet2-unet-smoke"])
    assert download_default.allow_heavy_local is False
    download_override = parser.parse_args(
        ["download", "spacenet2-unet-smoke", OVERRIDE_FLAG]
    )
    assert download_override.allow_heavy_local is True

    run_default = parser.parse_args(["run", "spacenet2-unet-smoke"])
    assert run_default.allow_heavy_local is False
    run_override = parser.parse_args(["run", "spacenet2-unet-smoke", OVERRIDE_FLAG])
    assert run_override.allow_heavy_local is True

    eval_override = parser.parse_args(
        [
            "evaluate-test",
            "spacenet2-unet-smoke",
            "--run",
            "runs/example",
            OVERRIDE_FLAG,
        ]
    )
    assert eval_override.allow_heavy_local is True

    default_backend = create_backend(backend=BackendType.LOCAL)
    assert isinstance(default_backend, LocalBackend)
    assert default_backend.allow_heavy_local is False

    override_backend = create_backend(backend=BackendType.LOCAL, allow_heavy_local=True)
    assert isinstance(override_backend, LocalBackend)
    assert override_backend.allow_heavy_local is True
