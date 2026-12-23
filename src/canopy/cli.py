"""Command-line entry point for Canopy workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tomllib
from pathlib import Path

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
from canopy.resources import OVERRIDE_FLAG, ResourceGuardError

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PREPARED_DIR = Path("data/prepared")
DEFAULT_RUNS_DIR = Path("runs")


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


def _evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved best model and write metrics and prediction examples.

    Args:
        args: Parsed manifest, checkpoint, device, split, gallery, and output options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.evaluation.runner import evaluate_checkpoint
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
        report, examples = evaluate_checkpoint(
            args.manifest,
            checkpoint,
            device=resolve_device(args.device),
            split=args.split,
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
        f"Evaluated {report['split']} split from snapshot {report['dataset_snapshot_id']}"
    )
    print(
        "Metrics: "
        + ", ".join(
            f"{name}={metrics[name]:.4f}"
            for name in ("iou", "precision", "recall", "dice")
        )
    )
    print(f"Report: {report_path}")
    print(f"Prediction gallery ({len(gallery_pages)} pages): {gallery_pages[0]}")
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
    evaluate.add_argument("--gallery-count", type=int, default=DEFAULT_GALLERY_COUNT)
    evaluate.add_argument("--gallery-seed", type=int, default=DEFAULT_GALLERY_SEED)
    evaluate.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        help="bypass the local host resource guard for heavy CPU evaluation",
    )
    evaluate.set_defaults(handler=_evaluate)
    return parser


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
