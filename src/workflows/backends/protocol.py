"""Typed execution backend protocol, enums, defaults, and result records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from canopy.data.spacenet_download import DEFAULT_DOWNLOAD_CONCURRENCY
from canopy.data.spacenet_tiles import RawDataSource, SpaceNetAOI
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.training.benchmark_policy import (
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
)


class BackendType(StrEnum):
    """Supported workflow execution backends."""

    LOCAL = "local"
    MODAL = "modal"


class DeviceType(StrEnum):
    """Supported PyTorch execution devices."""

    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class EvaluationSplit(StrEnum):
    """Dataset splits eligible for checkpoint evaluation."""

    VALIDATION = "validation"
    TEST = "test"


class ModalAction(StrEnum):
    """Supported standalone Modal CLI entrypoint actions."""

    DOWNLOAD_RAW = "download-raw"
    PREPARE = "prepare"
    TRAIN = "train"
    EVALUATE = "evaluate"
    EVALUATE_INSTANCES = "evaluate-instances"
    BENCHMARK = "benchmark"
    COMPARE = "compare"
    PIPELINE = "pipeline"


@dataclass(frozen=True)
class RawDataResult:
    """Summary of raw SpaceNet 2 AOI files populated on a compute backend.

    Attributes:
        aois: SpaceNet 2 AOIs requested for download or fixture extraction.
        raw_source: Origin of the raw files (``spacenet-s3`` or ``smoke-fixture``).
        raw_dir: Root raw directory (local path or Modal Volume-relative POSIX path).
        downloaded_files: Count of newly downloaded or extracted files.
        skipped_files: Count of existing files skipped because sizes matched.
        downloaded_bytes: Total bytes written for newly fetched/extracted files.
        backend: Backend that populated the raw files.
    """

    aois: tuple[SpaceNetAOI, ...]
    raw_source: RawDataSource
    raw_dir: str
    downloaded_files: int
    skipped_files: int
    downloaded_bytes: int
    backend: BackendType


@dataclass(frozen=True)
class PreparedSnapshot:
    """Metadata for a prepared SpaceNet 2 snapshot (local or Modal Volume).

    Attributes:
        dataset_name: Logical dataset directory name under the prepared root.
        snapshot_id: Content hash written into ``manifest.json``.
        aoi: Display AOI label recorded in ``manifest.json``.
        aois: Ordered SpaceNet 2 AOIs included in the snapshot.
        block_size_m: Spatial split block size in metres.
        train_tiles: Number of tiles assigned to the train split.
        validation_tiles: Number of tiles assigned to the validation split.
        test_tiles: Number of tiles assigned to the held-out test split.
        manifest_path: Absolute path to the local ``manifest.json`` copy.
        execution_manifest: Manifest path used by the backend (local path or
            volume-relative POSIX path).
        backend: Backend that prepared or reused this snapshot.
        reused: Whether an existing snapshot was reused without re-preparing.
    """

    dataset_name: str
    snapshot_id: str
    aoi: str
    aois: tuple[str, ...]
    block_size_m: float
    train_tiles: int
    validation_tiles: int
    test_tiles: int
    manifest_path: Path
    execution_manifest: str
    backend: BackendType
    reused: bool


@dataclass(frozen=True)
class StagedDataset:
    """Dataset reference ready for training and evaluation on a compute backend.

    Attributes:
        snapshot_id: Content hash of the prepared snapshot.
        dataset_name: Logical dataset identifier used on local disk or remote storage.
        local_manifest: Path to the local ``manifest.json``.
        execution_manifest: Manifest path used by the backend (local path or
            volume-relative POSIX path).
        backend: Backend that staged this dataset.
        uploaded: Whether data was transferred to remote storage during staging.
    """

    snapshot_id: str
    dataset_name: str
    local_manifest: Path
    execution_manifest: str
    backend: BackendType
    uploaded: bool


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training run and its persisted artifacts.

    Attributes:
        run_id: Unique Canopy run directory name (``<UTC-timestamp>-<experiment>``).
        experiment_name: Experiment name from the versioned TOML config.
        snapshot_id: Content hash of the dataset snapshot used for training.
        git_revision: Git commit recorded in ``run.json``.
        best_epoch: Epoch selected by validation IoU (loss breaks ties).
        best_validation_iou: Foreground validation IoU at ``best_epoch``.
        local_run_dir: Local directory containing downloaded or local run artifacts.
        execution_run_path: Run directory path in the backend's execution storage.
        backend: Backend that executed training.
    """

    run_id: str
    experiment_name: str
    snapshot_id: str
    git_revision: str
    best_epoch: int
    best_validation_iou: float
    local_run_dir: Path
    execution_run_path: str
    backend: BackendType


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics and artifact paths produced by evaluating a saved checkpoint.

    Attributes:
        split: Evaluated split (``validation`` or ``test``).
        snapshot_id: Content hash of the evaluated snapshot.
        iou: Micro-aggregated foreground IoU over observed pixels.
        dice: Micro-aggregated foreground Dice score over observed pixels.
        precision: Micro-aggregated foreground precision over observed pixels.
        recall: Micro-aggregated foreground recall over observed pixels.
        loss: Mean masked binary cross-entropy loss on the split.
        local_report_path: Local path to ``metrics.json``.
        execution_report_path: Report path in the backend's execution storage.
        gallery_pages: Ordered local paths to rendered prediction gallery pages.
        backend: Backend that executed evaluation.
    """

    split: EvaluationSplit
    snapshot_id: str
    iou: float
    dice: float
    precision: float
    recall: float
    loss: float
    local_report_path: Path
    execution_report_path: str
    gallery_pages: tuple[Path, ...]
    backend: BackendType


@dataclass(frozen=True)
class DetachedPipelineResult:
    """Summary of a detached end-to-end remote Modal pipeline submission.

    Attributes:
        run_id: Stable Modal invocation ID under ``runs/<run_id>/``.
        dataset_name: Logical dataset directory name on the Modal Volume.
        experiment_name: Experiment TOML filename baked into the Modal image.
        source_revision: Clean local Git commit hash recorded for the run.
        volume_name: Persistent Modal Volume name where outputs are written.
        app_name: Modal app name for log monitoring.
        backend: Execution backend (``BackendType.MODAL``).
    """

    run_id: str
    dataset_name: str
    experiment_name: str
    source_revision: str
    volume_name: str
    app_name: str
    backend: BackendType


@dataclass(frozen=True)
class BenchmarkResult:
    """Summary of a completed profiling and steady-state benchmark run.

    Attributes:
        benchmark_id: Unique benchmark folder name.
        experiment_name: Experiment name from the versioned TOML config.
        snapshot_id: Content hash of the dataset snapshot benchmarked.
        git_revision: Git commit recorded in ``benchmark.json``.
        median_tiles_per_second: Median steady-state throughput across repeats.
        median_ms_per_step: Median steady-state step latency in milliseconds.
        max_peak_allocated_mib: Peak steady-state CUDA allocated memory in MiB.
        max_peak_reserved_mib: Peak steady-state CUDA reserved memory in MiB.
        local_benchmark_dir: Local directory containing downloaded or local
            benchmark outputs.
        execution_benchmark_path: Benchmark path in the backend's storage.
        backend: Backend that executed the benchmark.
    """

    benchmark_id: str
    experiment_name: str
    snapshot_id: str
    git_revision: str
    median_tiles_per_second: float
    median_ms_per_step: float
    max_peak_allocated_mib: float
    max_peak_reserved_mib: float
    local_benchmark_dir: Path
    execution_benchmark_path: str
    backend: BackendType


class ExecutionBackend(Protocol):
    """Provider-neutral compute contract composed by workflow runners."""

    def download_raw_data(
        self,
        *,
        aois: tuple[SpaceNetAOI, ...],
        raw_source: RawDataSource,
        raw_dir: Path,
        max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    ) -> RawDataResult:
        """Populate raw SpaceNet 2 AOI directories on the backend's storage."""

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
        """Prepare (or reuse) a versioned SpaceNet 2 snapshot on the backend."""

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Make a locally prepared snapshot available to the compute backend.

        Args:
            local_manifest_path: Local path to the prepared ``manifest.json``.
            dataset_name: Logical dataset name used to key remote storage.

        Returns:
            Staged dataset handle for downstream training and evaluation.
        """

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Train a model from a staged snapshot and versioned experiment config.

        Args:
            staged_dataset: Dataset handle returned by ``stage_dataset``.
            config_path: Path to a versioned experiment TOML file.
            run_id: Optional stable invocation ID for remote resume support.

        Returns:
            Summary of the completed run and local artifact location.
        """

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
        """Evaluate a trained run's best weights on one split without retraining.

        Args:
            staged_dataset: Dataset handle matching the training snapshot.
            training_result: Completed run produced by ``train``.
            split: ``validation`` during iteration or ``test`` once frozen.
            gallery_count: Maximum tiles to render in the prediction gallery.
            gallery_seed: Seed for deterministic foreground/empty gallery sampling.

        Returns:
            Evaluation metrics and local artifact paths.
        """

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
        """Profile and benchmark steady-state training on the compute backend."""


def read_prepared_snapshot(
    local_manifest_path: Path,
    *,
    dataset_name: str,
    execution_manifest: str,
    backend: BackendType,
    reused: bool,
) -> PreparedSnapshot:
    """Build a typed ``PreparedSnapshot`` from a local ``manifest.json`` file.

    Args:
        local_manifest_path: Local path to the snapshot's ``manifest.json``.
        dataset_name: Logical dataset directory name.
        execution_manifest: Backend manifest path (local or Volume-relative).
        backend: Backend that prepared or reused this snapshot.
        reused: Whether an existing snapshot was reused.

    Returns:
        Typed summary of the prepared snapshot.
    """
    resolved_manifest = local_manifest_path.resolve(strict=True)
    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    counts = {
        split: sum(sample["split"] == split for sample in manifest["samples"])
        for split in ("train", "validation", "test")
    }
    raw_aois = manifest.get("aois")
    aois = (
        tuple(str(item) for item in raw_aois)
        if isinstance(raw_aois, list) and raw_aois
        else (str(manifest["aoi"]),)
    )
    return PreparedSnapshot(
        dataset_name=dataset_name,
        snapshot_id=str(manifest["snapshot_id"]),
        aoi=str(manifest["aoi"]),
        aois=aois,
        block_size_m=float(manifest["preparation"]["spatial_split"]["block_size_m"]),
        train_tiles=counts["train"],
        validation_tiles=counts["validation"],
        test_tiles=counts["test"],
        manifest_path=resolved_manifest,
        execution_manifest=execution_manifest,
        backend=backend,
        reused=reused,
    )


def read_training_result(
    local_run_dir: Path,
    *,
    execution_run_path: str,
    backend: BackendType,
) -> TrainingResult:
    """Build a typed ``TrainingResult`` from persisted Canopy run metadata.

    Args:
        local_run_dir: Local directory containing ``run.json`` and ``best_model.json``.
        execution_run_path: Run directory path in the backend's storage.
        backend: Backend that produced the run.

    Returns:
        Typed summary of the training run.
    """
    run_metadata = json.loads((local_run_dir / "run.json").read_text(encoding="utf-8"))
    best_metadata = json.loads(
        (local_run_dir / "best_model.json").read_text(encoding="utf-8")
    )
    return TrainingResult(
        run_id=str(run_metadata["run_id"]),
        experiment_name=str(run_metadata["experiment"]),
        snapshot_id=str(run_metadata["dataset_snapshot_id"]),
        git_revision=str(run_metadata["git_revision"]),
        best_epoch=int(best_metadata["epoch"]),
        best_validation_iou=float(best_metadata["validation"]["iou"]),
        local_run_dir=local_run_dir,
        execution_run_path=execution_run_path,
        backend=backend,
    )


def read_evaluation_result(
    local_report_path: Path,
    *,
    execution_report_path: str,
    split: EvaluationSplit,
    backend: BackendType,
) -> EvaluationResult:
    """Build a typed ``EvaluationResult`` from a saved ``metrics.json`` report.

    Args:
        local_report_path: Local path to the evaluation ``metrics.json``.
        execution_report_path: Report path in the backend's storage.
        split: Split that was evaluated.
        backend: Backend that produced the report.

    Returns:
        Typed summary of the evaluation metrics and gallery pages.
    """
    report = json.loads(local_report_path.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    gallery_pages = tuple(
        sorted(local_report_path.parent.glob("prediction-gallery-preview-*.jpg"))
    )
    return EvaluationResult(
        split=split,
        snapshot_id=str(report["dataset_snapshot_id"]),
        iou=float(metrics["iou"]),
        dice=float(metrics["dice"]),
        precision=float(metrics["precision"]),
        recall=float(metrics["recall"]),
        loss=float(metrics["loss"]),
        local_report_path=local_report_path,
        execution_report_path=execution_report_path,
        gallery_pages=gallery_pages,
        backend=backend,
    )


def read_benchmark_result(
    local_benchmark_dir: Path,
    *,
    execution_benchmark_path: str,
    backend: BackendType,
) -> BenchmarkResult:
    """Build a typed ``BenchmarkResult`` from a saved ``benchmark.json`` report."""
    report = json.loads(
        (local_benchmark_dir / "benchmark.json").read_text(encoding="utf-8")
    )
    steady = report["steady_state"]
    return BenchmarkResult(
        benchmark_id=str(report["benchmark_id"]),
        experiment_name=str(report["experiment"]),
        snapshot_id=str(report["dataset"]["snapshot_id"]),
        git_revision=str(report["git_revision"]),
        median_tiles_per_second=float(steady["median_tiles_per_second"]),
        median_ms_per_step=float(steady["median_ms_per_step"]),
        max_peak_allocated_mib=float(steady["max_peak_allocated_mib"]),
        max_peak_reserved_mib=float(steady["max_peak_reserved_mib"]),
        local_benchmark_dir=local_benchmark_dir,
        execution_benchmark_path=execution_benchmark_path,
        backend=backend,
    )
