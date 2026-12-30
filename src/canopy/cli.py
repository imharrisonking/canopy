"""Command-line entry point for Canopy workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tomllib
from pathlib import Path

from canopy.data.instances import (
    DEFAULT_ADJOINING_DISTANCE_M,
    DEFAULT_MIN_INSTANCE_AREA_M2,
)
from canopy.data.spacenet2 import (
    DEFAULT_BLOCK_SIZE_M,
    DEFAULT_IMAGE_PRODUCT,
    DEFAULT_SEED,
    DEFAULT_SOURCE_SPLIT,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
    RawDataSource,
    SpaceNetPreparationError,
    prepare_spacenet2,
    prepare_spacenet2_from_raw,
)
from canopy.data.spacenet2 import (
    DEFAULT_GALLERY_COUNT as DEFAULT_PREPARATION_GALLERY_COUNT,
)
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.inference.config import (
    DEFAULT_MIN_AREA_M2,
    DEFAULT_OVERLAP,
    DEFAULT_TILE_SIZE,
    resolve_regularization_override,
)
from canopy.inference.regularize import DEFAULT_SIMPLIFY_TOLERANCE_M
from canopy.resources import OVERRIDE_FLAG, ResourceGuardError
from canopy.training.benchmark_policy import (
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_PROFILER_ACTIVE_STEPS,
    DEFAULT_PROFILER_WAIT_STEPS,
    DEFAULT_PROFILER_WARMUP_STEPS,
)
from canopy.training.config import PrecisionMode

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PREPARED_DIR = Path("data/prepared")
DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_INFERENCE_DEVICE = "cpu"
DEFAULT_COMPARE_DISAGREEMENT_COUNT = 4
DEFAULT_COMPARE_INFERENCE_WARMUP = 10
DEFAULT_COMPARE_INFERENCE_TILES = 32
DEFAULT_COMPARE_INFERENCE_REPEATS = 3


def _train(args: argparse.Namespace) -> int:
    """Train the U-Net configured for a local prepared snapshot.

    Args:
        args: Parsed manifest, config, device, run-directory, and resume options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.training.engine import train_model
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        run_dir = train_model(
            manifest_path=args.manifest,
            config_path=args.config,
            device_name=args.device,
            runs_dir=args.runs_dir,
            resume_checkpoint=args.resume_checkpoint,
            allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    print(f"Training run: {run_dir}")
    print(f"Best model: {run_dir / 'best_model.pt'}")
    print(f"Resume checkpoint: {run_dir / 'latest_checkpoint.pt'}")
    print(f"History: {run_dir / 'history.jsonl'}")
    print(f"Training curves: {run_dir / 'training-curves.png'}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    """Profile and benchmark steady-state single-device U-Net training.

    Args:
        args: Parsed manifest, config, device, repeat, and profiler options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.training.benchmark import benchmark_training
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        benchmark_dir = benchmark_training(
            manifest_path=args.manifest,
            config_path=args.config,
            device_name=args.device,
            output_dir=args.output_dir,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            measure_tiles=args.measure_tiles,
            repeats=args.repeats,
            phase_steps=args.phase_steps,
            enable_profiler=not bool(args.no_profiler),
            profiler_wait_steps=args.profiler_wait_steps,
            profiler_warmup_steps=args.profiler_warmup_steps,
            profiler_active_steps=args.profiler_active_steps,
            allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    report = json.loads((benchmark_dir / "benchmark.json").read_text(encoding="utf-8"))
    steady = report["steady_state"]
    print(f"Benchmark directory: {benchmark_dir}")
    print(
        f"Steady-state throughput: median={steady['median_tiles_per_second']:.2f} "
        f"tiles/s (mean={steady['mean_tiles_per_second']:.2f} +/- "
        f"{steady['std_tiles_per_second']:.2f}, "
        f"median={steady['median_ms_per_step']:.2f} ms/step)"
    )
    print(
        f"Peak CUDA memory: steady={steady['max_peak_allocated_mib']:.1f} MiB alloc / "
        f"{steady['max_peak_reserved_mib']:.1f} MiB reserved"
    )
    print(f"Report: {benchmark_dir / 'benchmark.json'}")
    print(f"Summary: {benchmark_dir / 'benchmark-summary.md'}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved best model and write metrics and prediction examples.

    Args:
        args: Parsed manifest, checkpoint, device, split, gallery, and output options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.evaluation.runner import (
            evaluate_checkpoint,
            tune_validation_threshold,
        )
        from canopy.training.engine import resolve_device
        from canopy.visualisation.training import render_prediction_gallery
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        checkpoint = args.checkpoint.resolve(strict=True)
        output_dir = args.output_dir or checkpoint.parent / "evaluation" / args.split
        device = resolve_device(args.device)
        resolved_threshold: float | None = args.threshold
        sweep_path: Path | None = None
        if args.tune_threshold:
            if args.split != "validation":
                raise ValueError(
                    "--tune-threshold is only permitted on the validation split"
                )
            if resolved_threshold is not None:
                raise ValueError(
                    "Specify either --threshold or --tune-threshold, not both"
                )
            sweep_report = tune_validation_threshold(
                args.manifest,
                checkpoint,
                device=device,
                allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            sweep_path = output_dir / "threshold-sweep.json"
            sweep_path.write_text(
                json.dumps(sweep_report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            resolved_threshold = float(sweep_report["best_threshold"])

        report, examples = evaluate_checkpoint(
            args.manifest,
            checkpoint,
            device=device,
            split=args.split,
            threshold=resolved_threshold,
            gallery_count=args.gallery_count,
            gallery_seed=args.gallery_seed,
            allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "metrics.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        gallery_pages = render_prediction_gallery(
            examples, output_dir, split=args.split
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    metrics = report["metrics"]
    print(
        f"Evaluated {report['split']} split from snapshot "
        f"{report['dataset_snapshot_id']} (threshold={report['threshold']:.2f})"
    )
    print(
        "Metrics: "
        + ", ".join(
            f"{name}={metrics[name]:.4f}"
            for name in ("iou", "precision", "recall", "dice")
        )
    )
    metrics_by_aoi = report.get("metrics_by_aoi", {})
    if len(metrics_by_aoi) > 1:
        print("Per-AOI metrics:")
        for aoi, aoi_metrics in metrics_by_aoi.items():
            print(
                f"  {aoi} (n={int(aoi_metrics['sample_count'])}): "
                + ", ".join(
                    f"{name}={float(aoi_metrics[name]):.4f}"
                    for name in ("iou", "precision", "recall", "dice")
                )
            )
    if sweep_path is not None:
        print(f"Threshold sweep: {sweep_path}")
    print(f"Report: {report_path}")
    print(f"Prediction gallery ({len(gallery_pages)} pages): {gallery_pages[0]}")
    return 0


def _parse_compare_candidate(raw: str) -> tuple[str, Path, float | None]:
    """Parse ``label=path`` or ``label=path@threshold`` CLI candidate spec."""
    if "=" not in raw:
        raise ValueError(
            f"Candidate {raw!r} must have format 'label=path' or 'label=path@threshold'"
        )
    label, remainder = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Candidate label must be non-empty in {raw!r}")
    threshold: float | None = None
    path_str = remainder
    if "@" in remainder:
        path_str, threshold_raw = remainder.rsplit("@", 1)
        try:
            threshold = float(threshold_raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid threshold {threshold_raw!r} in candidate {raw!r}"
            ) from exc
    return label, Path(path_str.strip()), threshold


def _compare(args: argparse.Namespace) -> int:
    """Compare multiple trained models on the same frozen SpaceNet 2 split."""
    try:
        from canopy.evaluation.compare import ComparisonCandidate, compare_checkpoints
        from canopy.training.engine import resolve_device
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        candidates = [
            ComparisonCandidate(label=label, checkpoint_path=path, threshold=threshold)
            for label, path, threshold in (
                _parse_compare_candidate(item) for item in args.candidate
            )
        ]
        report_path = compare_checkpoints(
            args.manifest,
            candidates,
            device=resolve_device(args.device),
            split=args.split,
            output_dir=args.output_dir,
            gallery_count=args.gallery_count,
            gallery_seed=args.gallery_seed,
            disagreement_count=args.disagreement_count,
            inference_precision=PrecisionMode(args.inference_precision),
            inference_warmup_tiles=args.inference_warmup_tiles,
            inference_measure_tiles=args.inference_measure_tiles,
            inference_repeats=args.inference_repeats,
            allow_cross_snapshot=bool(getattr(args, "allow_cross_snapshot", False)),
            allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    print(f"Comparison report: {report_path}")
    print(f"Comparison summary: {report_path.parent / 'comparison-summary.md'}")
    return 0


def _infer(args: argparse.Namespace) -> int:
    """Run tiled GeoTIFF inference and write georeferenced mask and footprints.

    Args:
        args: Parsed image, artifact, output directory, device, and tiling options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.inference.predictor import predict_geotiff
    except ModuleNotFoundError as error:
        if error.name in {"torch", "safetensors"}:
            print(
                "canopy: inference dependencies are not installed; run "
                "`uv sync --locked --extra inference`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        result = predict_geotiff(
            image_path=args.image,
            artifact_path=args.artifact,
            output_dir=args.output_dir,
            device=args.device,
            tile_size=args.tile_size,
            overlap=args.overlap,
            threshold=args.threshold,
            image_scale=args.image_scale,
            min_area_m2=args.min_area_m2,
            regularize_polygons=args.regularize,
            regularize_tolerance_m=args.regularize_tolerance_m,
            save_probabilities=bool(args.save_probabilities),
            allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
        )
    except (
        OSError,
        ResourceGuardError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    print(
        f"Inferred {result.feature_count} building footprint(s) "
        f"({result.total_building_area_m2:.1f} m^2) in {result.elapsed_seconds:.2f}s "
        f"across {result.window_count} window(s) on {result.device}"
    )
    print(
        f"Artifact ({result.provenance.artifact_format.value}): {result.provenance.artifact_path}"
    )
    print(f"Mask ({result.source_crs}): {result.mask_path}")
    print(
        f"Footprints (EPSG:4326, area in {result.metric_crs}): {result.footprints_path}"
    )
    print(f"Quick-look overlay: {result.overlay_path}")
    if result.probabilities_path is not None:
        print(f"Probabilities ({result.source_crs}): {result.probabilities_path}")
    print(f"Metadata: {result.metadata_path}")
    return 0


def _export_bundle(args: argparse.Namespace) -> int:
    """Export a Canopy training run into a portable safetensors inference bundle.

    Args:
        args: Parsed run directory, output directory, and default inference options.

    Returns:
        The process status code: zero on success and two on export failure.
    """
    try:
        from canopy.inference.adapters import (
            export_inference_bundle,
            package_bundle_archive,
        )
    except ModuleNotFoundError as error:
        if error.name in {"torch", "safetensors"}:
            print(
                "canopy: inference dependencies are not installed; run "
                "`uv sync --locked --extra inference`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        if args.checksum_file is not None and args.archive is None:
            raise ValueError("--checksum-file requires --archive")
        bundle_regularization = resolve_regularization_override(
            None,
            regularize_polygons=bool(args.regularize),
            regularize_tolerance_m=args.regularize_tolerance_m,
        )
        exported = export_inference_bundle(
            run_dir=args.run_dir,
            output_dir=args.output_dir,
            threshold=args.threshold,
            tile_size=args.tile_size,
            overlap=args.overlap,
            min_area_m2=args.min_area_m2,
            regularization=bundle_regularization,
            model_card_path=args.model_card,
            notice_paths=tuple(args.notice_file or ()),
        )
        explicit_members = [exported.weights_path, exported.config_path]
        if exported.model_card_path is not None:
            explicit_members.append(exported.model_card_path)
        explicit_members.extend(exported.notice_paths)
        packaged = (
            package_bundle_archive(
                exported.bundle_dir,
                args.archive,
                checksum_path=args.checksum_file,
                include_files=explicit_members,
            )
            if args.archive is not None
            else None
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    print(f"Exported inference bundle: {exported.bundle_dir}")
    print(
        f"Weights: {exported.weights_path} (sha256={exported.weights_sha256[:12]}...)"
    )
    print(f"Config: {exported.config_path}")
    if exported.model_card_path is not None:
        print(f"Model card: {exported.model_card_path}")
    for notice in exported.notice_paths:
        print(f"Notice: {notice}")
    if packaged is not None:
        print(
            f"Archive: {packaged.archive_path} "
            f"(sha256={packaged.archive_sha256[:12]}...)"
        )
        print(f"Checksums: {packaged.checksum_path}")
    return 0


def _read_config_dataset_name(config_path: Path) -> str | None:
    """Read optional ``dataset.name`` from a TOML experiment config."""
    with config_path.open("rb") as stream:
        raw: object = tomllib.load(stream)
    if isinstance(raw, dict):
        dataset = raw.get("dataset")
        if isinstance(dataset, dict) and isinstance(dataset.get("name"), str):
            name = str(dataset["name"]).strip()
            return name or None
    return None


def _prepare_spacenet2(args: argparse.Namespace) -> int:
    """Run SpaceNet preparation and report the resulting snapshot.

    Convert expected preparation and filesystem errors into a concise CLI
    message. On success, print the snapshot ID, split counts, and preview paths.

    Args:
        args: Parsed command-line options for the preparation subcommand.

    Returns:
        The process status code: zero on success and two on preparation failure.
    """
    try:
        block_size_m = args.block_size_m
        config_aois: list[str] | None = None
        config_raw_source: RawDataSource | None = None
        config_dataset_name: str | None = None
        if args.config is not None:
            from canopy.training.config import load_experiment_config

            config = load_experiment_config(args.config)
            if block_size_m is None:
                block_size_m = config["dataset"].get("block_size_m")
            if "aois" in config["dataset"]:
                config_aois = list(config["dataset"]["aois"])
            if "raw_source" in config["dataset"]:
                config_raw_source = RawDataSource(config["dataset"]["raw_source"])
            config_dataset_name = _read_config_dataset_name(args.config)
        if block_size_m is None:
            block_size_m = DEFAULT_BLOCK_SIZE_M

        output_dir: Path | None = args.output_dir
        if output_dir is None:
            if config_dataset_name is None:
                raise SpaceNetPreparationError(
                    "--output-dir is required unless --config defines dataset.name"
                )
            output_dir = DEFAULT_PREPARED_DIR / config_dataset_name

        raw_aoi_arg = getattr(args, "aoi", None)
        if isinstance(raw_aoi_arg, str):
            cli_aois: list[str] = [raw_aoi_arg]
        elif isinstance(raw_aoi_arg, list):
            cli_aois = [str(item) for item in raw_aoi_arg]
        else:
            cli_aois = []
        selected_aois = cli_aois or config_aois or []
        if not selected_aois:
            raise SpaceNetPreparationError(
                "At least one --aoi is required unless --config defines dataset.aois"
            )

        images_dir: Path | None = getattr(args, "images_dir", None)
        labels_dir: Path | None = getattr(args, "labels_dir", None)
        if (images_dir is None) != (labels_dir is None):
            raise SpaceNetPreparationError(
                "Specify both --images-dir and --labels-dir together, or omit both to use --raw-dir"
            )

        allow_heavy_local = bool(getattr(args, "allow_heavy_local", False))
        if images_dir is not None and labels_dir is not None:
            if len(selected_aois) > 1:
                raise SpaceNetPreparationError(
                    "Multiple --aoi values require --raw-dir instead of --images-dir/--labels-dir"
                )
            manifest = prepare_spacenet2(
                images_dir=images_dir,
                labels_dir=labels_dir,
                output_dir=output_dir,
                aoi=selected_aois[0],
                image_product=args.image_product,
                source_split=args.source_split,
                block_size_m=float(block_size_m),
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                seed=args.seed,
                gallery_count=args.gallery_count,
                max_tiles=args.max_tiles,
                allow_heavy_local=allow_heavy_local,
            )
        else:
            raw_dir: Path = getattr(args, "raw_dir", DEFAULT_RAW_DIR)
            raw_source_arg = getattr(args, "raw_source", None)
            raw_source = (
                RawDataSource(raw_source_arg)
                if raw_source_arg is not None
                else (config_raw_source or RawDataSource.SPACENET_S3)
            )
            manifest = prepare_spacenet2_from_raw(
                raw_dir=raw_dir,
                output_dir=output_dir,
                aois=selected_aois,
                raw_source=raw_source,
                image_product=args.image_product,
                source_split=args.source_split,
                block_size_m=float(block_size_m),
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                seed=args.seed,
                gallery_count=args.gallery_count,
                max_tiles=args.max_tiles,
                allow_heavy_local=allow_heavy_local,
            )
    except (
        OSError,
        ResourceGuardError,
        SpaceNetPreparationError,
        TypeError,
        ValueError,
    ) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    counts = {
        split: sum(sample["split"] == split for sample in manifest["samples"])
        for split in ("train", "validation", "test")
    }
    print(f"Prepared {len(manifest['samples'])} tiles for {manifest['aoi']}")
    print(f"Snapshot: {manifest['snapshot_id']}")
    print(f"Output: {output_dir}")
    print("Splits: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    print(f"Split map: {output_dir / manifest['visualisations']['split_map']}")
    print(
        "Satellite split map: "
        f"{output_dir / manifest['visualisations']['split_map_satellite']}"
    )
    print(f"Label gallery: {output_dir / manifest['visualisations']['label_gallery']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for Canopy's command-line interface.

    Returns:
        A parser with the available subcommands and their options.
    """
    parser = argparse.ArgumentParser(prog="canopy")
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser(
        "prepare-spacenet2",
        help="build a versioned RGB imagery and footprint-mask snapshot",
    )
    prepare.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="root directory containing raw SpaceNet 2 AOI folders (default: data/raw)",
    )
    prepare.add_argument(
        "--raw-source",
        choices=tuple(member.value for member in RawDataSource),
        help="raw source layout ('spacenet-s3' or 'smoke-fixture'); defaults to config or spacenet-s3",
    )
    prepare.add_argument(
        "--images-dir",
        type=Path,
        help="explicit RGB imagery directory (single-AOI override for --raw-dir)",
    )
    prepare.add_argument(
        "--labels-dir",
        type=Path,
        help="explicit building GeoJSON directory (single-AOI override for --raw-dir)",
    )
    prepare.add_argument(
        "--output-dir",
        type=Path,
        help="snapshot output directory (defaults to data/prepared/<dataset.name> when --config defines dataset.name)",
    )
    prepare.add_argument(
        "--config",
        type=Path,
        help="experiment TOML; reads dataset.aois, dataset.name, dataset.raw_source, and dataset.block_size_m",
    )
    prepare.add_argument(
        "--aoi",
        action="append",
        help="SpaceNet 2 AOI to include (repeatable, e.g. --aoi AOI_3_Paris --aoi AOI_2_Vegas)",
    )
    prepare.add_argument("--image-product", default=DEFAULT_IMAGE_PRODUCT)
    prepare.add_argument(
        "--source-split", default=DEFAULT_SOURCE_SPLIT, choices=("train", "test")
    )
    prepare.add_argument(
        "--block-size-m",
        type=float,
        help=(
            f"override dataset.block_size_m from --config "
            f"(default: {DEFAULT_BLOCK_SIZE_M:g} m)"
        ),
    )
    prepare.add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    prepare.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument(
        "--gallery-count", type=int, default=DEFAULT_PREPARATION_GALLERY_COUNT
    )
    prepare.add_argument(
        "--max-tiles",
        type=int,
        help="deterministically sample across splits for a quick local preparation run",
    )
    prepare.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host RAM and disk resource guard",
    )
    prepare.set_defaults(handler=_prepare_spacenet2)

    train = subcommands.add_parser("train", help="train the SpaceNet 2 U-Net baseline")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    train.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    train.add_argument("--resume-checkpoint", type=Path)
    train.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host resource guard for heavy CPU training",
    )
    train.set_defaults(handler=_train)

    benchmark = subcommands.add_parser(
        "benchmark",
        help="profile and benchmark steady-state single-device U-Net training",
    )
    benchmark.add_argument("--manifest", type=Path, required=True)
    benchmark.add_argument("--config", type=Path, required=True)
    benchmark.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    benchmark.add_argument("--output-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    benchmark.add_argument(
        "--warmup-steps", type=int, default=DEFAULT_BENCHMARK_WARMUP_STEPS
    )
    benchmark.add_argument(
        "--measure-steps", type=int, default=DEFAULT_BENCHMARK_MEASURE_STEPS
    )
    benchmark.add_argument(
        "--measure-tiles",
        type=int,
        help="target tile count per repeat (overrides --measure-steps to match across batch sizes)",
    )
    benchmark.add_argument("--repeats", type=int, default=DEFAULT_BENCHMARK_REPEATS)
    benchmark.add_argument(
        "--phase-steps", type=int, default=DEFAULT_BENCHMARK_PHASE_STEPS
    )
    benchmark.add_argument(
        "--no-profiler",
        action="store_true",
        help="skip the torch.profiler operator trace pass",
    )
    benchmark.add_argument(
        "--profiler-wait-steps", type=int, default=DEFAULT_PROFILER_WAIT_STEPS
    )
    benchmark.add_argument(
        "--profiler-warmup-steps", type=int, default=DEFAULT_PROFILER_WARMUP_STEPS
    )
    benchmark.add_argument(
        "--profiler-active-steps", type=int, default=DEFAULT_PROFILER_ACTIVE_STEPS
    )
    benchmark.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host resource guard for heavy CPU benchmarks",
    )
    benchmark.set_defaults(handler=_benchmark)

    evaluate = subcommands.add_parser(
        "evaluate", help="evaluate a saved model without retraining"
    )
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    evaluate.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.add_argument(
        "--threshold",
        type=float,
        help="optional foreground probability threshold override in [0, 1]",
    )
    evaluate.add_argument(
        "--tune-threshold",
        action="store_true",
        help="validation-only: sweep thresholds to select best IoU before evaluating",
    )
    evaluate.add_argument("--gallery-count", type=int, default=DEFAULT_GALLERY_COUNT)
    evaluate.add_argument("--gallery-seed", type=int, default=DEFAULT_GALLERY_SEED)
    evaluate.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host resource guard for heavy CPU evaluation",
    )
    evaluate.set_defaults(handler=_evaluate)

    compare = subcommands.add_parser(
        "compare",
        help="compare multiple trained checkpoints on the same frozen split",
    )
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="repeatable candidate in format 'Label=/path/to/run[@threshold]'",
    )
    compare.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    compare.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    compare.add_argument("--output-dir", type=Path, required=True)
    compare.add_argument("--gallery-count", type=int, default=DEFAULT_GALLERY_COUNT)
    compare.add_argument("--gallery-seed", type=int, default=DEFAULT_GALLERY_SEED)
    compare.add_argument(
        "--disagreement-count",
        type=int,
        default=DEFAULT_COMPARE_DISAGREEMENT_COUNT,
    )
    compare.add_argument(
        "--inference-precision",
        choices=("fp32", "bf16", "fp16"),
        default=PrecisionMode.FP32.value,
    )
    compare.add_argument(
        "--inference-warmup-tiles",
        type=int,
        default=DEFAULT_COMPARE_INFERENCE_WARMUP,
    )
    compare.add_argument(
        "--inference-measure-tiles",
        type=int,
        default=DEFAULT_COMPARE_INFERENCE_TILES,
    )
    compare.add_argument(
        "--inference-repeats",
        type=int,
        default=DEFAULT_COMPARE_INFERENCE_REPEATS,
    )
    compare.add_argument(
        "--allow-cross-snapshot",
        action="store_true",
        help="permit comparing checkpoints trained on a different snapshot against this manifest",
    )
    compare.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host resource guard for heavy CPU comparison",
    )
    compare.set_defaults(handler=_compare)

    infer = subcommands.add_parser(
        "infer",
        help="run tiled GeoTIFF inference and write georeferenced mask and footprints",
    )
    infer.add_argument(
        "--image",
        type=Path,
        required=True,
        help="input 3-band georeferenced GeoTIFF",
    )
    infer.add_argument(
        "--artifact",
        type=Path,
        required=True,
        help="local portable inference bundle directory or Canopy training run directory",
    )
    infer.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for mask.tif, footprints.geojson, quicklook-overlay.png, and metadata",
    )
    infer.add_argument(
        "--device",
        default=DEFAULT_INFERENCE_DEVICE,
        choices=("cpu", "mps", "cuda"),
        help="explicit PyTorch device (default: cpu; fails if unavailable)",
    )
    infer.add_argument(
        "--tile-size",
        type=int,
        help=f"sliding-window tile size in pixels (default: artifact config or {DEFAULT_TILE_SIZE})",
    )
    infer.add_argument(
        "--overlap",
        type=int,
        help=f"overlap between adjacent windows in pixels (default: artifact config or {DEFAULT_OVERLAP})",
    )
    infer.add_argument(
        "--threshold",
        type=float,
        help="optional foreground probability threshold override (0.0 to 1.0)",
    )
    infer.add_argument(
        "--image-scale",
        type=float,
        help="optional positive normalization divisor override",
    )
    infer.add_argument(
        "--min-area-m2",
        type=float,
        help=f"drop predicted polygons smaller than this area in m^2 (default: artifact config or {DEFAULT_MIN_AREA_M2:g})",
    )
    infer.add_argument(
        "--regularize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "simplify and orthogonalize predicted polygons in local UTM metres "
            "(leaves mask.tif pixel-exact; default: inherit artifact config or disabled)"
        ),
    )
    infer.add_argument(
        "--regularize-tolerance-m",
        type=float,
        help=(
            "maximum perpendicular deviation in metres for Douglas-Peucker "
            "simplification during polygon regularization "
            f"(requires regularization enabled; default: {DEFAULT_SIMPLIFY_TOLERANCE_M:g} m)"
        ),
    )
    infer.add_argument(
        "--save-probabilities",
        action="store_true",
        help="also write blended float32 probabilities.tif in the source CRS",
    )
    infer.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host RAM guard for very large CPU rasters",
    )
    infer.set_defaults(handler=_infer)

    export_bundle = subcommands.add_parser(
        "export-bundle",
        help="export a training run to a portable weights-only safetensors bundle",
    )
    export_bundle.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Canopy training run directory containing best_model.pt and resolved-config.json",
    )
    export_bundle.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="destination directory for model.safetensors and inference-config.json",
    )
    export_bundle.add_argument(
        "--threshold",
        type=float,
        help="optional validation-selected threshold override to bake into the bundle",
    )
    export_bundle.add_argument(
        "--tile-size",
        type=int,
        default=DEFAULT_TILE_SIZE,
        help=f"default inference tile size recorded in bundle (default: {DEFAULT_TILE_SIZE})",
    )
    export_bundle.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"default inference window overlap recorded in bundle (default: {DEFAULT_OVERLAP})",
    )
    export_bundle.add_argument(
        "--min-area-m2",
        type=float,
        default=DEFAULT_MIN_AREA_M2,
        help=f"default minimum polygon area filter recorded in bundle (default: {DEFAULT_MIN_AREA_M2:g})",
    )
    export_bundle.add_argument(
        "--regularize",
        action="store_true",
        help="enable metric-UTM polygon regularization by default in the exported bundle",
    )
    export_bundle.add_argument(
        "--regularize-tolerance-m",
        type=float,
        help=(
            "default Douglas-Peucker simplification tolerance in metres recorded in "
            f"the bundle (requires --regularize; default: {DEFAULT_SIMPLIFY_TOLERANCE_M:g} m)"
        ),
    )
    export_bundle.add_argument(
        "--model-card",
        type=Path,
        help="optional Markdown model card copied into the bundle as MODEL_CARD.md",
    )
    export_bundle.add_argument(
        "--notice-file",
        action="append",
        type=Path,
        help="repeatable license or third-party notice file copied into the bundle root",
    )
    export_bundle.add_argument(
        "--archive",
        type=Path,
        help="optional .tar.gz path to package the exported bundle and write SHA256SUMS.txt",
    )
    export_bundle.add_argument(
        "--checksum-file",
        type=Path,
        help="optional SHA-256 checksum output path (requires --archive; default: SHA256SUMS.txt beside archive)",
    )
    export_bundle.set_defaults(handler=_export_bundle)

    eval_instances = subcommands.add_parser(
        "evaluate-instances",
        help=(
            "evaluate building instance separation, merge/split errors, "
            "validation threshold tuning, or paired baseline-vs-boundary comparison"
        ),
    )
    eval_instances.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="prepared SpaceNet snapshot manifest.json",
    )
    eval_instances.add_argument(
        "--checkpoint",
        type=Path,
        help="single checkpoint best_model.pt to evaluate or tune on validation",
    )
    eval_instances.add_argument(
        "--baseline-checkpoint",
        type=Path,
        help="binary baseline best_model.pt for paired comparison with --boundary-checkpoint",
    )
    eval_instances.add_argument(
        "--boundary-checkpoint",
        type=Path,
        help="2-channel foreground_boundary best_model.pt for paired comparison",
    )
    eval_instances.add_argument(
        "--device",
        required=True,
        help="explicit PyTorch device (cpu, mps, cuda, or cuda:<index>)",
    )
    eval_instances.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="dataset split to evaluate (use validation for tuning, test once frozen)",
    )
    eval_instances.add_argument(
        "--tune-thresholds",
        action="store_true",
        help="sweep foreground/boundary thresholds on --split validation only",
    )
    eval_instances.add_argument(
        "--fg-threshold",
        type=float,
        help="foreground probability threshold for single-checkpoint evaluation",
    )
    eval_instances.add_argument(
        "--baseline-fg-threshold",
        type=float,
        help="foreground threshold for --baseline-checkpoint in paired comparison",
    )
    eval_instances.add_argument(
        "--boundary-fg-threshold",
        type=float,
        help="foreground threshold for --boundary-checkpoint in paired comparison",
    )
    eval_instances.add_argument(
        "--boundary-threshold",
        type=float,
        help="boundary probability threshold for seed-and-grow separation",
    )
    eval_instances.add_argument(
        "--min-area-m2",
        type=float,
        default=DEFAULT_MIN_INSTANCE_AREA_M2,
        help=(
            "minimum building area in m^2 retained for instance matching and "
            f"border-sliver exclusion (default: {DEFAULT_MIN_INSTANCE_AREA_M2:g})"
        ),
    )
    eval_instances.add_argument(
        "--adjoining-distance-m",
        type=float,
        default=DEFAULT_ADJOINING_DISTANCE_M,
        help=(
            "UTM distance threshold in metres defining verified adjoining "
            f"buildings (default: {DEFAULT_ADJOINING_DISTANCE_M:g})"
        ),
    )
    eval_instances.add_argument(
        "--preview-count",
        type=int,
        default=8,
        help="number of paired qualitative tiles to render (default: 8)",
    )
    eval_instances.add_argument(
        "--output-dir",
        type=Path,
        help="output directory for JSON reports and paired qualitative figures",
    )
    eval_instances.add_argument(
        "--allow-cross-snapshot",
        action="store_true",
        help="permit evaluating a checkpoint on a different dataset snapshot than it trained on",
    )
    eval_instances.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host RAM guard for large CPU evaluations",
    )
    eval_instances.set_defaults(handler=_evaluate_instances)
    return parser


def _evaluate_instances(args: argparse.Namespace) -> int:
    """Run single-checkpoint instance evaluation, threshold tuning, or paired comparison."""
    try:
        from canopy.evaluation.instances import (
            compare_instance_checkpoints,
            evaluate_instance_checkpoint,
            tune_instance_thresholds,
        )
        from canopy.training.engine import resolve_device
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training/inference dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        device = resolve_device(args.device)
        paired_mode = (
            args.baseline_checkpoint is not None or args.boundary_checkpoint is not None
        )
        if paired_mode:
            if args.baseline_checkpoint is None or args.boundary_checkpoint is None:
                raise ValueError(
                    "Both --baseline-checkpoint and --boundary-checkpoint are "
                    "required for paired instance comparison"
                )
            if args.tune_thresholds:
                raise ValueError(
                    "--tune-thresholds applies to a single --checkpoint; tune each "
                    "checkpoint on validation before running paired comparison"
                )
            output_dir = (
                args.output_dir
                if args.output_dir is not None
                else DEFAULT_RUNS_DIR / "instance-comparison" / args.split
            )
            report_path = compare_instance_checkpoints(
                args.manifest,
                args.baseline_checkpoint,
                args.boundary_checkpoint,
                device=device,
                split=args.split,
                output_dir=output_dir,
                baseline_fg_threshold=args.baseline_fg_threshold,
                boundary_fg_threshold=args.boundary_fg_threshold,
                boundary_threshold=args.boundary_threshold,
                min_area_m2=args.min_area_m2,
                adjoining_distance_m=args.adjoining_distance_m,
                preview_count=args.preview_count,
                allow_cross_snapshot=bool(args.allow_cross_snapshot),
                allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
            )
            print(f"Paired instance comparison: {report_path}")
            return 0

        if args.checkpoint is None:
            raise ValueError(
                "Provide --checkpoint or both --baseline-checkpoint and "
                "--boundary-checkpoint"
            )
        if args.tune_thresholds:
            if args.split != "validation":
                raise ValueError(
                    "--tune-thresholds is restricted to --split validation"
                )
            sweep = tune_instance_thresholds(
                args.manifest,
                args.checkpoint,
                device=device,
                min_area_m2=args.min_area_m2,
                adjoining_distance_m=args.adjoining_distance_m,
                allow_cross_snapshot=bool(args.allow_cross_snapshot),
                allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
            )
            output_dir = (
                args.output_dir
                if args.output_dir is not None
                else args.checkpoint.resolve().parent / "evaluation" / "instances"
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            out_path = output_dir / "instance-threshold-sweep.json"
            out_path.write_text(
                json.dumps(sweep, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            best = sweep["best_candidate"]
            print(f"Instance threshold sweep: {out_path}")
            print(
                f"Best: fg={best['fg_threshold']:.2f} "
                f"bnd={best['boundary_threshold']} "
                f"F1@50={best['f1_50']:.4f} adj_F1@50={best['adjoining_f1_50']:.4f} "
                f"merges={best['merge_events']} splits={best['split_events']}"
            )
            return 0

        report = evaluate_instance_checkpoint(
            args.manifest,
            args.checkpoint,
            device=device,
            split=args.split,
            fg_threshold=args.fg_threshold,
            boundary_threshold=args.boundary_threshold,
            min_area_m2=args.min_area_m2,
            adjoining_distance_m=args.adjoining_distance_m,
            allow_cross_snapshot=bool(args.allow_cross_snapshot),
            allow_heavy_local=bool(getattr(args, "allow_heavy_local", False)),
        )
        output_dir = (
            args.output_dir
            if args.output_dir is not None
            else args.checkpoint.resolve().parent
            / "evaluation"
            / "instances"
            / args.split
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "instance-metrics.json"
        out_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        all_m = report["all_tiles"]
        adj_m = report["adjoining_tiles"]
        print(f"Instance metrics: {out_path}")
        print(
            f"All tiles F1@50={all_m['f1_50']:.4f} (P={all_m['precision_50']:.4f}, "
            f"R={all_m['recall_50']:.4f}) | Adjoining F1@50={adj_m['f1_50']:.4f} | "
            f"Merges={all_m['merge_events']} Splits={all_m['split_events']} | "
            f"Sem IoU={float(report['semantic_metrics']['iou']):.4f}"
        )
        return 0
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2


def main() -> int:
    """Parse command-line arguments and dispatch to the selected command.

    Returns:
        The selected command's process status code.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
