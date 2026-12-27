"""Local CPU/MPS/CUDA implementation of the workflow execution backend."""

from __future__ import annotations

import json
from pathlib import Path

from canopy.data.spacenet2 import prepare_spacenet2, prepare_spacenet2_from_raw
from canopy.data.spacenet_download import (
    DEFAULT_DOWNLOAD_CONCURRENCY,
    download_spacenet2_aois,
    extract_smoke_fixture,
)
from canopy.data.spacenet_tiles import (
    RawDataSource,
    SpaceNetAOI,
    SpaceNetPreparationError,
)
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.training.benchmark_policy import (
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
)
from workflows.backends.protocol import (
    BackendType,
    BenchmarkResult,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    PreparedSnapshot,
    RawDataResult,
    StagedDataset,
    TrainingResult,
    read_benchmark_result,
    read_evaluation_result,
    read_prepared_snapshot,
    read_training_result,
)
from workflows.config import (
    DEFAULT_ALLOW_HEAVY_LOCAL,
    DEFAULT_DEVICE,
    DEFAULT_RUNS_DIR,
    SMOKE_FIXTURE_ARCHIVE,
)


class LocalBackend:
    """Execute Canopy training and evaluation directly on the local machine."""

    def __init__(
        self,
        *,
        device: DeviceType = DEFAULT_DEVICE,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL,
    ) -> None:
        """Configure local execution device, run output root, and resource guards.

        Args:
            device: Explicit PyTorch device (``cpu``, ``mps``, or ``cuda``).
            runs_dir: Parent directory where local training runs are created.
            allow_heavy_local: Bypass local host RAM/CPU/disk resource guards.
        """
        self.device = device
        self.runs_dir = runs_dir
        self.allow_heavy_local = allow_heavy_local

    def download_raw_data(
        self,
        *,
        aois: tuple[SpaceNetAOI, ...],
        raw_source: RawDataSource,
        raw_dir: Path,
        max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    ) -> RawDataResult:
        """Populate local ``data/raw/<AOI>/`` or extract the committed smoke zip."""
        if raw_source is RawDataSource.SMOKE_FIXTURE:
            summary = extract_smoke_fixture(raw_dir, archive_path=SMOKE_FIXTURE_ARCHIVE)
        else:
            summary = download_spacenet2_aois(
                aois,
                raw_dir,
                max_concurrency=max_concurrency,
                allow_heavy_local=self.allow_heavy_local,
            )
        return RawDataResult(
            aois=summary.aois,
            raw_source=raw_source,
            raw_dir=str(summary.raw_dir),
            downloaded_files=summary.downloaded_files,
            skipped_files=summary.skipped_files,
            downloaded_bytes=summary.downloaded_bytes,
            backend=BackendType.LOCAL,
        )

    def prepare_dataset(
        self,
        *,
        dataset_name: str,
        aois: tuple[SpaceNetAOI, ...],
        raw_source: RawDataSource,
        raw_dir: Path,
        prepared_dir: Path,
        block_size_m: float,
        validation_fraction: float,
        test_fraction: float,
        seed: int,
        max_tiles: int | None,
        reuse_existing: bool,
        images_dir: Path | None = None,
        labels_dir: Path | None = None,
    ) -> PreparedSnapshot:
        """Prepare (or reuse) a local SpaceNet 2 snapshot under ``prepared_dir``."""
        output_dir = (prepared_dir / dataset_name).resolve()
        manifest_path = output_dir / "manifest.json"
        reused = False

        if reuse_existing and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual_block = float(
                manifest["preparation"]["spatial_split"]["block_size_m"]
            )
            if actual_block != float(block_size_m):
                raise ValueError(
                    f"Existing snapshot {manifest_path} has block_size_m="
                    f"{actual_block:g}, expected {float(block_size_m):g}"
                )
            missing_assets = [
                sample["tile_id"]
                for sample in manifest["samples"]
                if not (output_dir / sample["image"]).is_file()
                or not (output_dir / sample["mask"]).is_file()
            ]
            if missing_assets:
                raise SpaceNetPreparationError(
                    f"Existing snapshot at {output_dir} is missing local image/mask "
                    f"files for {len(missing_assets)} tiles (for example "
                    f"{missing_assets[0]}); prepare a complete local snapshot instead "
                    "of reusing a summary-only directory"
                )
            reused = True
        elif (images_dir is None) != (labels_dir is None):
            raise SpaceNetPreparationError(
                "Specify both images_dir and labels_dir together, or omit both to use raw_dir"
            )
        elif images_dir is not None and labels_dir is not None:
            if len(aois) > 1:
                raise SpaceNetPreparationError(
                    "Multiple AOIs require raw_dir rather than explicit images_dir/labels_dir"
                )
            prepare_spacenet2(
                images_dir=images_dir,
                labels_dir=labels_dir,
                output_dir=output_dir,
                aoi=aois[0].value,
                block_size_m=block_size_m,
                validation_fraction=validation_fraction,
                test_fraction=test_fraction,
                seed=seed,
                max_tiles=max_tiles,
                allow_heavy_local=self.allow_heavy_local,
            )
        else:
            prepare_spacenet2_from_raw(
                raw_dir=raw_dir,
                output_dir=output_dir,
                aois=aois,
                raw_source=raw_source,
                block_size_m=block_size_m,
                validation_fraction=validation_fraction,
                test_fraction=test_fraction,
                seed=seed,
                max_tiles=max_tiles,
                allow_heavy_local=self.allow_heavy_local,
            )

        return read_prepared_snapshot(
            manifest_path,
            dataset_name=dataset_name,
            execution_manifest=str(manifest_path),
            backend=BackendType.LOCAL,
            reused=reused,
        )

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Validate a local snapshot manifest without copying files.

        Args:
            local_manifest_path: Local path to ``manifest.json``.
            dataset_name: Logical dataset identifier.

        Returns:
            Staged dataset handle pointing to the local manifest.
        """
        resolved_manifest = local_manifest_path.resolve(strict=True)
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        return StagedDataset(
            snapshot_id=str(manifest["snapshot_id"]),
            dataset_name=dataset_name,
            local_manifest=resolved_manifest,
            execution_manifest=str(resolved_manifest),
            backend=BackendType.LOCAL,
            uploaded=False,
        )

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Train through Canopy's provider-neutral ``train_model`` engine.

        Args:
            staged_dataset: Local staged dataset handle.
            config_path: Path to the versioned experiment TOML.
            run_id: Unused for local runs; Canopy creates a timestamped run folder.

        Returns:
            Summary of the completed local run.
        """
        del run_id
        from canopy.training.engine import train_model

        run_dir = train_model(
            manifest_path=staged_dataset.local_manifest,
            config_path=config_path,
            device_name=self.device,
            runs_dir=self.runs_dir,
            allow_heavy_local=self.allow_heavy_local,
        )
        return read_training_result(
            run_dir,
            execution_run_path=str(run_dir),
            backend=BackendType.LOCAL,
        )

    def evaluate(
        self,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        threshold: float | None = None,
        tune_threshold: bool = False,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
    ) -> EvaluationResult:
        """Evaluate saved best weights locally and write metrics plus gallery.

        Args:
            staged_dataset: Local staged dataset handle.
            training_result: Completed training run.
            split: ``validation`` or ``test``.
            threshold: Optional validation-selected threshold override.
            tune_threshold: Validation-only threshold sweep before evaluating.
            gallery_count: Maximum tiles to render in the prediction gallery.
            gallery_seed: Seed for deterministic foreground/empty gallery sampling.

        Returns:
            Evaluation metrics and local artifact paths.
        """
        from canopy.evaluation.runner import (
            evaluate_checkpoint,
            tune_validation_threshold,
        )
        from canopy.training.engine import resolve_device
        from canopy.visualisation.training import render_prediction_gallery

        output_dir = training_result.local_run_dir / "evaluation" / split
        device = resolve_device(self.device)
        checkpoint_path = training_result.local_run_dir / "best_model.pt"
        resolved_threshold = threshold
        if tune_threshold:
            if split is not EvaluationSplit.VALIDATION:
                raise ValueError(
                    "tune_threshold is only permitted on the validation split"
                )
            sweep = tune_validation_threshold(
                staged_dataset.local_manifest,
                checkpoint_path,
                device=device,
                allow_heavy_local=self.allow_heavy_local,
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "threshold-sweep.json").write_text(
                json.dumps(sweep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            resolved_threshold = float(sweep["best_threshold"])

        report, examples = evaluate_checkpoint(
            staged_dataset.local_manifest,
            checkpoint_path,
            device=device,
            split=split,
            threshold=resolved_threshold,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
            allow_heavy_local=self.allow_heavy_local,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "metrics.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        render_prediction_gallery(examples, output_dir, split=split)
        return read_evaluation_result(
            report_path,
            execution_report_path=str(report_path),
            split=split,
            backend=BackendType.LOCAL,
        )

    def benchmark(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
        warmup_steps: int = DEFAULT_BENCHMARK_WARMUP_STEPS,
        measure_steps: int = DEFAULT_BENCHMARK_MEASURE_STEPS,
        measure_tiles: int | None = None,
        repeats: int = DEFAULT_BENCHMARK_REPEATS,
        phase_steps: int = DEFAULT_BENCHMARK_PHASE_STEPS,
        enable_profiler: bool = True,
    ) -> BenchmarkResult:
        """Profile and benchmark steady-state training locally."""
        del run_id
        from canopy.training.benchmark import benchmark_training

        benchmark_dir = benchmark_training(
            manifest_path=staged_dataset.local_manifest,
            config_path=config_path,
            device_name=self.device,
            output_dir=self.runs_dir / "benchmarks",
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            measure_tiles=measure_tiles,
            repeats=repeats,
            phase_steps=phase_steps,
            enable_profiler=enable_profiler,
            allow_heavy_local=self.allow_heavy_local,
        )
        return read_benchmark_result(
            benchmark_dir,
            execution_benchmark_path=str(benchmark_dir),
            backend=BackendType.LOCAL,
        )
