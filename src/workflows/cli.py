"""Command-line entry point for Canopy's lightweight workflow runner."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from canopy.data.spacenet2 import (
    DEFAULT_SEED,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
)
from canopy.data.spacenet_download import DEFAULT_DOWNLOAD_CONCURRENCY
from canopy.data.spacenet_tiles import RawDataSource
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.resources import OVERRIDE_FLAG, ResourceGuardError
from canopy.training.benchmark_policy import (
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
)
from workflows.backends.protocol import BackendType, DeviceType
from workflows.config import (
    DEFAULT_PREPARED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RUNS_DIR,
    DEFAULT_VOLUME_NAME,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.runner import (
    benchmark_workflow,
    download_raw_workflow,
    evaluate_test_workflow,
    launch_detached_modal_pipeline,
    list_experiments,
    sync_modal_run,
    train_and_validate_workflow,
)


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach shared backend and local guard flags to a subcommand parser."""
    parser.add_argument(
        "--backend",
        choices=[item.value for item in BackendType],
        default=None,
        help="Execution backend override (defaults to [compute].backend in TOML).",
    )
    parser.add_argument(
        "--device",
        choices=[item.value for item in DeviceType],
        default=None,
        help="Local PyTorch device override (defaults to [compute].device in TOML).",
    )
    parser.add_argument(
        "--volume-name",
        default=DEFAULT_VOLUME_NAME,
        help="Modal Volume name when using the modal backend.",
    )
    parser.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        default=False,
        help="Bypass local host RAM/CPU/disk resource guards.",
    )


def _handle_list(args: argparse.Namespace) -> int:
    del args
    experiments = list_experiments()
    if not experiments:
        print("No experiment configs found under configs/experiments/.")
        return 0
    for item in experiments:
        aois = ",".join(aoi.value for aoi in item.aois)
        dataset = item.dataset_name or item.name
        cap = f" max_tiles={item.max_tiles}" if item.max_tiles is not None else ""
        print(
            f"{item.name:<28} backend={item.backend.value:<5} "
            f"dataset={dataset:<20} aois={aois} source={item.raw_source.value}{cap}"
        )
    return 0


def _handle_download(args: argparse.Namespace) -> int:
    result = download_raw_workflow(
        args.experiment,
        backend=BackendType(args.backend) if args.backend is not None else None,
        device=DeviceType(args.device) if args.device is not None else None,
        aois=tuple(args.aoi) if args.aoi else None,
        raw_source=(
            RawDataSource(args.raw_source) if args.raw_source is not None else None
        ),
        raw_dir=Path(args.raw_dir),
        max_concurrency=args.max_concurrency,
        volume_name=args.volume_name,
        allow_heavy_local=args.allow_heavy_local,
    )
    aois = ",".join(aoi.value for aoi in result.aois)
    print(
        f"Raw data ready ({result.backend.value}, {result.raw_source.value}): "
        f"aois={aois} downloaded={result.downloaded_files} "
        f"skipped={result.skipped_files} dir={result.raw_dir}"
    )
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    backend_override = BackendType(args.backend) if args.backend is not None else None
    config_path = resolve_experiment_config_path(args.experiment)
    settings = load_workflow_experiment_settings(config_path)
    resolved_backend = backend_override or settings.backend

    if args.detach:
        if resolved_backend is not BackendType.MODAL:
            raise ValueError(
                "--detach is only supported with --backend modal "
                "(or an experiment configured with [compute].backend = 'modal')"
            )
        detached = launch_detached_modal_pipeline(
            args.experiment,
            dataset_name=args.dataset_name,
            aois=tuple(args.aoi) if args.aoi else None,
            raw_source=(
                RawDataSource(args.raw_source) if args.raw_source is not None else None
            ),
            runs_dir=Path(args.runs_dir),
            volume_name=args.volume_name,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
            max_tiles=args.max_tiles,
            reuse_existing=not args.no_reuse_existing,
            run_id=args.run_id,
            gallery_count=args.gallery_count,
            gallery_seed=args.gallery_seed,
        )
        print(f"Submitted detached Modal pipeline: run_id={detached.run_id}")
        print(
            f"Dataset: {detached.dataset_name} | Config: {detached.experiment_name} "
            f"| Revision: {detached.source_revision[:12]}"
        )
        print(f"Monitor logs: modal app logs {detached.app_name}")
        print(
            f"Sync finished run: uv run --locked --extra workflows canopy-workflow "
            f"sync runs/{detached.run_id}"
        )
        return 0

    result = train_and_validate_workflow(
        args.experiment,
        backend=backend_override,
        device=DeviceType(args.device) if args.device is not None else None,
        dataset_name=args.dataset_name,
        aois=tuple(args.aoi) if args.aoi else None,
        raw_source=(
            RawDataSource(args.raw_source) if args.raw_source is not None else None
        ),
        raw_dir=Path(args.raw_dir),
        prepared_dir=Path(args.prepared_dir),
        runs_dir=Path(args.runs_dir),
        volume_name=args.volume_name,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_tiles=args.max_tiles,
        reuse_existing=not args.no_reuse_existing,
        run_id=args.run_id,
        gallery_count=args.gallery_count,
        gallery_seed=args.gallery_seed,
        allow_heavy_local=args.allow_heavy_local,
    )
    print(
        f"Snapshot ready: {result.snapshot.dataset_name} "
        f"({result.snapshot.snapshot_id[:12]}, reused={result.snapshot.reused})"
    )
    print(
        f"Trained run: {result.training.run_id} "
        f"(best_epoch={result.training.best_epoch}, "
        f"val_iou={result.training.best_validation_iou:.4f}) -> "
        f"{result.training.local_run_dir}"
    )
    print(
        f"Validation evaluation: iou={result.validation.iou:.4f} "
        f"dice={result.validation.dice:.4f} "
        f"precision={result.validation.precision:.4f} "
        f"recall={result.validation.recall:.4f} "
        f"report={result.validation.local_report_path}"
    )
    return 0


def _handle_evaluate_test(args: argparse.Namespace) -> int:
    result = evaluate_test_workflow(
        args.experiment,
        run_ref=args.run,
        backend=BackendType(args.backend) if args.backend is not None else None,
        device=DeviceType(args.device) if args.device is not None else None,
        dataset_name=args.dataset_name,
        manifest=args.manifest,
        prepared_dir=Path(args.prepared_dir),
        runs_dir=Path(args.runs_dir),
        volume_name=args.volume_name,
        threshold=args.threshold,
        gallery_count=args.gallery_count,
        gallery_seed=args.gallery_seed,
        allow_heavy_local=args.allow_heavy_local,
    )
    print(
        f"Held-out test evaluation ({result.backend.value}): "
        f"iou={result.iou:.4f} dice={result.dice:.4f} "
        f"precision={result.precision:.4f} recall={result.recall:.4f} "
        f"report={result.local_report_path}"
    )
    return 0


def _handle_sync(args: argparse.Namespace) -> int:
    result = sync_modal_run(
        args.remote_run_path,
        runs_dir=Path(args.runs_dir),
        volume_name=args.volume_name,
    )
    print(
        f"Synced Modal run {result.run_id} "
        f"(best_epoch={result.best_epoch}, val_iou={result.best_validation_iou:.4f}) "
        f"-> {result.local_run_dir}"
    )
    return 0


def _handle_benchmark(args: argparse.Namespace) -> int:
    result = benchmark_workflow(
        args.experiment,
        backend=BackendType(args.backend) if args.backend is not None else None,
        device=DeviceType(args.device) if args.device is not None else None,
        dataset_name=args.dataset_name,
        aois=tuple(args.aoi) if args.aoi else None,
        raw_source=(
            RawDataSource(args.raw_source) if args.raw_source is not None else None
        ),
        raw_dir=Path(args.raw_dir),
        prepared_dir=Path(args.prepared_dir),
        runs_dir=Path(args.runs_dir),
        volume_name=args.volume_name,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_tiles=args.max_tiles,
        reuse_existing=not args.no_reuse_existing,
        run_id=args.run_id,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        measure_tiles=args.measure_tiles,
        repeats=args.repeats,
        phase_steps=args.phase_steps,
        enable_profiler=not bool(args.no_profiler),
        allow_heavy_local=args.allow_heavy_local,
    )
    print(
        f"Benchmark {result.benchmark_id} ({result.backend.value}): "
        f"median={result.median_tiles_per_second:.2f} tiles/s, "
        f"{result.median_ms_per_step:.2f} ms/step, "
        f"peak={result.max_peak_allocated_mib:.1f} MiB alloc / "
        f"{result.max_peak_reserved_mib:.1f} MiB reserved -> "
        f"{result.local_benchmark_dir}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``canopy-workflow`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="canopy-workflow",
        description=(
            "Lightweight workflow CLI for Canopy data preparation, training, "
            "validation evaluation, detached Modal pipelines, and manual held-out "
            "test evaluation."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="List discovered experiment configs under configs/experiments/.",
    )
    list_parser.set_defaults(handler=_handle_list)

    download_parser = subparsers.add_parser(
        "download",
        help="Manual-only raw SpaceNet 2 download or smoke-fixture extraction.",
    )
    download_parser.add_argument(
        "experiment",
        help="Experiment name, TOML filename, or path.",
    )
    _add_backend_arguments(download_parser)
    download_parser.add_argument(
        "--raw-dir",
        default=DEFAULT_RAW_DIR,
        help="Local root directory for raw AOI downloads.",
    )
    download_parser.add_argument(
        "--aoi",
        action="append",
        default=None,
        help="Optional SpaceNet 2 AOI override (repeatable or comma-separated).",
    )
    download_parser.add_argument(
        "--raw-source",
        choices=[item.value for item in RawDataSource],
        default=None,
        help="Raw source override (spacenet-s3 or smoke-fixture).",
    )
    download_parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_DOWNLOAD_CONCURRENCY,
        help="Maximum concurrent HTTPS downloads for SpaceNet S3.",
    )
    download_parser.set_defaults(handler=_handle_download)

    run_parser = subparsers.add_parser(
        "run",
        help="Prepare (or reuse) dataset, stage, train, and evaluate validation split.",
    )
    run_parser.add_argument(
        "experiment",
        help="Experiment name, TOML filename, or path.",
    )
    _add_backend_arguments(run_parser)
    run_parser.add_argument(
        "--raw-dir",
        default=DEFAULT_RAW_DIR,
        help="Local root directory containing raw SpaceNet 2 AOI folders.",
    )
    run_parser.add_argument(
        "--prepared-dir",
        default=DEFAULT_PREPARED_DIR,
        help="Local root directory for prepared snapshots or Modal summaries.",
    )
    run_parser.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Local parent directory for saved or downloaded run outputs.",
    )
    run_parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional logical dataset snapshot name override.",
    )
    run_parser.add_argument(
        "--aoi",
        action="append",
        default=None,
        help="Optional SpaceNet 2 AOI override (repeatable or comma-separated).",
    )
    run_parser.add_argument(
        "--raw-source",
        choices=[item.value for item in RawDataSource],
        default=None,
        help="Raw source override (spacenet-s3 or smoke-fixture).",
    )
    run_parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
        help="Fraction of spatial blocks assigned to validation.",
    )
    run_parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help="Fraction of spatial blocks assigned to the held-out test split.",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic seed for spatial block splitting.",
    )
    run_parser.add_argument(
        "--max-tiles",
        type=int,
        default=None,
        help="Optional stratified tile cap override.",
    )
    run_parser.add_argument(
        "--no-reuse-existing",
        action="store_true",
        default=False,
        help="Rebuild the prepared snapshot instead of reusing an existing one.",
    )
    run_parser.add_argument(
        "--run-id",
        default=None,
        help="Optional stable Modal invocation ID for starting or resuming.",
    )
    run_parser.add_argument(
        "--gallery-count",
        type=int,
        default=DEFAULT_GALLERY_COUNT,
        help="Maximum validation tiles to render in the prediction gallery.",
    )
    run_parser.add_argument(
        "--gallery-seed",
        type=int,
        default=DEFAULT_GALLERY_SEED,
        help="Seed for deterministic foreground/empty gallery sampling.",
    )
    run_parser.add_argument(
        "--detach",
        action="store_true",
        default=False,
        help="Submit prepare -> train -> validation detached on Modal and exit.",
    )
    run_parser.set_defaults(handler=_handle_run)

    eval_test_parser = subparsers.add_parser(
        "evaluate-test",
        help="Manual-only held-out test evaluation against a frozen checkpoint.",
    )
    eval_test_parser.add_argument(
        "experiment",
        help="Experiment name, TOML filename, or path.",
    )
    eval_test_parser.add_argument(
        "--run",
        required=True,
        help=(
            "Explicit local run directory (for local backend) or Modal Volume "
            "run path (for modal backend)."
        ),
    )
    _add_backend_arguments(eval_test_parser)
    eval_test_parser.add_argument(
        "--prepared-dir",
        default=DEFAULT_PREPARED_DIR,
        help="Local root directory containing prepared snapshots.",
    )
    eval_test_parser.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Local parent directory for downloaded Modal evaluation artifacts.",
    )
    eval_test_parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional logical dataset snapshot name override.",
    )
    eval_test_parser.add_argument(
        "--manifest",
        default=None,
        help="Optional explicit manifest path (local path or Modal Volume path).",
    )
    eval_test_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional frozen validation-selected probability threshold override.",
    )
    eval_test_parser.add_argument(
        "--gallery-count",
        type=int,
        default=DEFAULT_GALLERY_COUNT,
        help="Maximum test tiles to render in the prediction gallery.",
    )
    eval_test_parser.add_argument(
        "--gallery-seed",
        type=int,
        default=DEFAULT_GALLERY_SEED,
        help="Seed for deterministic foreground/empty gallery sampling.",
    )
    eval_test_parser.set_defaults(handler=_handle_evaluate_test)

    sync_parser = subparsers.add_parser(
        "sync",
        help="Download a completed Modal run directory into local runs/.",
    )
    sync_parser.add_argument(
        "remote_run_path",
        help="Modal Volume path to a run directory (for example runs/<run_id>).",
    )
    sync_parser.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Local parent directory for downloaded Modal run outputs.",
    )
    sync_parser.add_argument(
        "--volume-name",
        default=DEFAULT_VOLUME_NAME,
        help="Modal Volume name containing the completed run.",
    )
    sync_parser.set_defaults(handler=_handle_sync)

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Profile and benchmark steady-state training on local or Modal compute.",
    )
    bench_parser.add_argument(
        "experiment",
        help="Experiment name, TOML filename, or path.",
    )
    _add_backend_arguments(bench_parser)
    bench_parser.add_argument(
        "--raw-dir",
        default=DEFAULT_RAW_DIR,
        help="Local root directory containing raw SpaceNet 2 AOI folders.",
    )
    bench_parser.add_argument(
        "--prepared-dir",
        default=DEFAULT_PREPARED_DIR,
        help="Local root directory for prepared snapshots or Modal summaries.",
    )
    bench_parser.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Local parent directory for saved or downloaded benchmark outputs.",
    )
    bench_parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional logical dataset snapshot name override.",
    )
    bench_parser.add_argument(
        "--aoi",
        action="append",
        default=None,
        help="Optional SpaceNet 2 AOI override (repeatable or comma-separated).",
    )
    bench_parser.add_argument(
        "--raw-source",
        choices=[item.value for item in RawDataSource],
        default=None,
        help="Raw source override (spacenet-s3 or smoke-fixture).",
    )
    bench_parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
        help="Fraction of spatial blocks assigned to validation.",
    )
    bench_parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help="Fraction of spatial blocks assigned to the held-out test split.",
    )
    bench_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic seed for spatial block splitting.",
    )
    bench_parser.add_argument(
        "--max-tiles",
        type=int,
        default=None,
        help="Optional stratified tile cap override.",
    )
    bench_parser.add_argument(
        "--no-reuse-existing",
        action="store_true",
        default=False,
        help="Rebuild the prepared snapshot instead of reusing an existing one.",
    )
    bench_parser.add_argument(
        "--run-id",
        default=None,
        help="Optional stable Modal benchmark invocation ID.",
    )
    bench_parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_BENCHMARK_WARMUP_STEPS,
        help="Unmeasured warm-up training steps before steady-state repeats.",
    )
    bench_parser.add_argument(
        "--measure-steps",
        type=int,
        default=DEFAULT_BENCHMARK_MEASURE_STEPS,
        help="Steps per steady-state repeat when --measure-tiles is not set.",
    )
    bench_parser.add_argument(
        "--measure-tiles",
        type=int,
        default=None,
        help="Optional target tile count per repeat (overrides --measure-steps).",
    )
    bench_parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_BENCHMARK_REPEATS,
        help="Number of repeated steady-state timing measurements.",
    )
    bench_parser.add_argument(
        "--phase-steps",
        type=int,
        default=DEFAULT_BENCHMARK_PHASE_STEPS,
        help="Number of synchronized steps used for phase attribution.",
    )
    bench_parser.add_argument(
        "--no-profiler",
        action="store_true",
        default=False,
        help="Skip the torch.profiler operator summary and trace pass.",
    )
    bench_parser.set_defaults(handler=_handle_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``canopy-workflow`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ResourceGuardError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
