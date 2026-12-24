"""Offline CPU tests for Canopy's training profiling and benchmark harness."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from canopy.training.benchmark import benchmark_training, render_benchmark_markdown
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
