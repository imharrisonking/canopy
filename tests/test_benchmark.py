"""Offline CPU tests for Canopy's training profiling and benchmark harness."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from canopy.training.benchmark import benchmark_training, render_benchmark_markdown
from canopy.training.config import (
    PrecisionMode,
    load_experiment_config,
    validate_experiment_config,
)
from canopy.training.engine import TrainingError, resolve_runtime_options, train_model
from canopy.training.run_artifacts import save_best_model, unwrap_compiled_model
from workflows.cli import main as workflow_cli_main


def _prepare_smoke_snapshot(tmp_path: Path) -> Path:
    """Prepare the committed real SpaceNet subset for offline benchmark tests."""
    fixture_root = Path(__file__).parent / "fixtures" / "spacenet2" / "paris-tiny"
    source_root = tmp_path / "source"
    source_root.mkdir()
    with ZipFile(fixture_root / "smoke-data.zip") as archive:
        root = source_root.resolve()
        for member in archive.infolist():
            assert (source_root / member.filename).resolve().is_relative_to(root)
        archive.extractall(source_root)

    output_dir = tmp_path / "prepared"
    executable = shutil.which("canopy")
    assert executable is not None
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    subprocess.run(
        [
            executable,
            "prepare-spacenet2",
            "--config",
            str(config_path),
            "--images-dir",
            str(source_root / "PS-RGB"),
            "--labels-dir",
            str(source_root / "geojson_buildings"),
            "--output-dir",
            str(output_dir),
            "--aoi",
            "AOI_3_Paris",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return output_dir / "manifest.json"


@pytest.mark.integration
def test_cpu_benchmark_cli_and_profiler_artifacts(tmp_path: Path) -> None:
    """Run ``canopy benchmark`` on CPU smoke data and validate all outputs."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    executable = shutil.which("canopy")
    assert executable is not None

    out_dir = tmp_path / "benchmarks"
    result = subprocess.run(
        [
            executable,
            "benchmark",
            "--manifest",
            str(manifest_path),
            "--config",
            str(config_path),
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
            "--warmup-steps",
            "1",
            "--measure-steps",
            "2",
            "--repeats",
            "2",
            "--phase-steps",
            "2",
            "--profiler-wait-steps",
            "0",
            "--profiler-warmup-steps",
            "1",
            "--profiler-active-steps",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Steady-state throughput:" in result.stdout
    bench_dirs = list(out_dir.iterdir())
    assert len(bench_dirs) == 1
    bench_dir = bench_dirs[0]

    report_path = bench_dir / "benchmark.json"
    summary_path = bench_dir / "benchmark-summary.md"
    assert report_path.is_file()
    assert summary_path.is_file()
    assert (bench_dir / "resolved-config.json").is_file()
    assert (bench_dir / "source-config.toml").is_file()
    assert (bench_dir / "profiler-summary.txt").is_file()
    assert (bench_dir / "profiler-trace.json").is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["experiment"] == "spacenet2-unet-smoke"
    assert report["dataset"]["input_resolution"] == [650, 650]
    assert report["settings"]["device"] == "cpu"
    assert report["settings"]["batch_size"] == 1
    assert report["startup"]["warmup_steps"] == 1
    assert report["startup"]["first_step_seconds"] > 0.0
    assert len(report["steady_state_repeats"]) == 2
    assert report["steady_state"]["median_tiles_per_second"] > 0.0
    assert report["steady_state"]["estimated_train_epoch_seconds"] > 0.0

    phases = report["phase_breakdown"]
    assert phases["steps"] == 2
    assert phases["total_serialized_ms"] > 0.0
    pct_sum = (
        phases["data_load_pct"]
        + phases["h2d_transfer_pct"]
        + phases["forward_loss_pct"]
        + phases["backward_step_pct"]
        + phases["metric_sync_pct"]
    )
    assert abs(pct_sum - 100.0) < 0.2

    profiler = report["profiler"]
    assert profiler["active_steps"] == 1
    assert profiler["top_ops"]

    rendered = render_benchmark_markdown(report)
    assert "Startup vs steady-state throughput" in rendered
    assert "Synchronized phase breakdown" in rendered
    assert "PyTorch profiler top operators" in rendered


@pytest.mark.integration
def test_benchmark_measure_tiles_and_workflow_cli(tmp_path: Path) -> None:
    """Verify ``--measure-tiles`` calculation and ``canopy-workflow benchmark``."""
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    runs_dir = tmp_path / "runs"

    assert (
        workflow_cli_main(
            ["download", "spacenet2-unet-smoke", "--raw-dir", str(raw_dir)]
        )
        == 0
    )
    assert (
        workflow_cli_main(
            [
                "benchmark",
                "spacenet2-unet-smoke",
                "--raw-dir",
                str(raw_dir),
                "--prepared-dir",
                str(prepared_dir),
                "--runs-dir",
                str(runs_dir),
                "--warmup-steps",
                "1",
                "--measure-tiles",
                "3",
                "--repeats",
                "2",
                "--phase-steps",
                "1",
                "--no-profiler",
            ]
        )
        == 0
    )
    bench_dirs = list((runs_dir / "benchmarks").iterdir())
    assert len(bench_dirs) == 1
    report = json.loads((bench_dirs[0] / "benchmark.json").read_text(encoding="utf-8"))
    # batch_size=1 -> ceil(3 / 1) = 3 steps per repeat
    assert report["steady_state"]["steps_per_repeat"] == 3
    assert "profiler" not in report


def test_benchmark_rejects_invalid_counts(tmp_path: Path) -> None:
    """Reject non-positive warmup, measure, or repeat counts."""
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    dummy_manifest = tmp_path / "manifest.json"
    dummy_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="warmup_steps"):
        benchmark_training(
            dummy_manifest,
            config_path,
            device_name="cpu",
            warmup_steps=0,
        )
    with pytest.raises(ValueError, match="repeats"):
        benchmark_training(
            dummy_manifest,
            config_path,
            device_name="cpu",
            repeats=0,
        )
    with pytest.raises(ValueError, match="measure_tiles"):
        benchmark_training(
            dummy_manifest,
            config_path,
            device_name="cpu",
            measure_tiles=0,
        )


def test_optimization_experiment_configs_load_and_validate() -> None:
    """Every versioned optimization experiment TOML validates cleanly."""
    experiments_dir = Path(__file__).parents[1] / "configs" / "experiments"
    names = [
        "spacenet2-unet-opt-dataloader.toml",
        "spacenet2-unet-opt-bf16.toml",
        "spacenet2-unet-opt-channels-last.toml",
        "spacenet2-unet-opt-compile.toml",
        "spacenet2-unet-opt-eager.toml",
        "spacenet2-unet-opt-combined.toml",
    ]
    for name in names:
        config = load_experiment_config(experiments_dir / name)
        assert config["dataset"]["batch_size"] == 2
        assert config["training"]["epochs"] == 30


def test_optimization_config_validation_and_runtime_guards() -> None:
    """Reject invalid DataLoader, precision, and compile config combinations."""
    import copy

    import torch

    baseline_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    baseline = load_experiment_config(baseline_path)

    bad_persistent = copy.deepcopy(baseline)
    bad_persistent["dataset"]["persistent_workers"] = True
    with pytest.raises(ValueError, match="persistent_workers"):
        validate_experiment_config(bad_persistent)

    bad_prefetch = copy.deepcopy(baseline)
    bad_prefetch["dataset"]["prefetch_factor"] = 2
    with pytest.raises(ValueError, match="prefetch_factor"):
        validate_experiment_config(bad_prefetch)

    bad_precision = copy.deepcopy(baseline)
    bad_precision["training"]["precision"] = "fp8"
    with pytest.raises(ValueError, match="training.precision"):
        validate_experiment_config(bad_precision)

    bad_compile_mode = copy.deepcopy(baseline)
    bad_compile_mode["training"]["compile_mode"] = "turbo"
    with pytest.raises(ValueError, match="training.compile_mode"):
        validate_experiment_config(bad_compile_mode)

    fp16_config = copy.deepcopy(baseline)
    fp16_config["training"]["precision"] = "fp16"
    validate_experiment_config(fp16_config)
    with pytest.raises(TrainingError, match="requires CUDA"):
        resolve_runtime_options(fp16_config, torch.device("cpu"))

    bf16_config = copy.deepcopy(baseline)
    bf16_config["training"]["precision"] = "bf16"
    bf16_config["training"]["channels_last"] = True
    resolved = resolve_runtime_options(bf16_config, torch.device("cpu"))
    assert resolved.precision is PrecisionMode.BF16
    assert resolved.autocast_dtype is torch.bfloat16
    assert not resolved.use_grad_scaler
    assert resolved.channels_last is True


def test_save_best_model_unwraps_compiled_wrapper(tmp_path: Path) -> None:
    """Compiled models still save portable unwrapped ``UNet`` state dicts."""
    import torch

    from canopy.models.unet import UNet

    class _FakeCompiledWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    raw = UNet(base_channels=4)
    wrapped = _FakeCompiledWrapper(raw)
    assert unwrap_compiled_model(wrapped) is raw
    out_path = tmp_path / "best_model.pt"
    save_best_model(wrapped, out_path)
    loaded = torch.load(out_path, map_location="cpu", weights_only=True)
    assert set(loaded.keys()) == set(raw.state_dict().keys())
    assert all(not key.startswith("_orig_mod.") for key in loaded)


@pytest.mark.integration
def test_cpu_bf16_and_channels_last_training_and_benchmark(tmp_path: Path) -> None:
    """Train and benchmark with BF16 autocast and channels_last on CPU smoke data."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    smoke_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    opt_config_path = tmp_path / "smoke-bf16-nhwc.toml"
    base_text = smoke_path.read_text(encoding="utf-8").replace(
        "checkpoint_interval = 1",
        'checkpoint_interval = 1\nprecision = "bf16"\nchannels_last = true',
    )
    opt_config_path.write_text(base_text, encoding="utf-8")

    run_dir = train_model(
        manifest_path,
        opt_config_path,
        device_name="cpu",
        runs_dir=tmp_path / "runs",
    )
    assert (run_dir / "best_model.pt").is_file()

    bench_dir = benchmark_training(
        manifest_path,
        opt_config_path,
        device_name="cpu",
        output_dir=tmp_path / "benchmarks",
        warmup_steps=1,
        measure_steps=2,
        repeats=2,
        phase_steps=1,
        enable_profiler=False,
    )
    report = json.loads((bench_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert report["settings"]["precision"] == "bf16"
    assert report["settings"]["channels_last"] is True


@pytest.mark.integration
def test_measure_tiles_meets_target_across_short_epoch_boundary_batch(
    tmp_path: Path,
) -> None:
    """Count actual tiles per repeat when crossing a short final batch."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Reassign 3 tiles to train so batch_size=2 yields [2, 1] per epoch.
    for index, sample in enumerate(manifest["samples"]):
        sample["split"] = "train" if index < 3 else "validation"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    smoke_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    config_path = tmp_path / "smoke-bs2.toml"
    config_path.write_text(
        smoke_path.read_text(encoding="utf-8").replace(
            "batch_size = 1", "batch_size = 2"
        ),
        encoding="utf-8",
    )

    bench_dir = benchmark_training(
        manifest_path,
        config_path,
        device_name="cpu",
        output_dir=tmp_path / "benchmarks",
        warmup_steps=1,
        measure_tiles=2,
        repeats=3,
        phase_steps=1,
        enable_profiler=False,
    )
    report = json.loads((bench_dir / "benchmark.json").read_text(encoding="utf-8"))
    repeat_tiles = [item["tiles"] for item in report["steady_state_repeats"]]
    assert all(tiles >= 2 for tiles in repeat_tiles), repeat_tiles
    assert report["steady_state"]["min_tiles_per_repeat"] >= 2
    assert report["steady_state"]["max_tiles_per_repeat"] == max(repeat_tiles)


@pytest.mark.integration
def test_long_cpu_benchmark_trips_resource_guard_on_constrained_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Long CPU benchmarks on tiny datasets cannot bypass the resource guard."""
    from canopy import resources

    manifest_path = _prepare_smoke_snapshot(tmp_path)
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    constrained = resources.HostResources(
        cpu_count=2, available_ram_gib=2.0, free_disk_gib=20.0
    )
    monkeypatch.setattr(resources, "detect_host_resources", lambda **_: constrained)

    with pytest.raises(resources.ResourceGuardError, match="local CPU training"):
        benchmark_training(
            manifest_path,
            config_path,
            device_name="cpu",
            output_dir=tmp_path / "benchmarks",
            warmup_steps=10,
            measure_steps=100,
            repeats=3,
            phase_steps=16,
            enable_profiler=False,
        )
