"""Imperative workflow runner composed over the provider-neutral ExecutionBackend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from canopy.data.spacenet2 import (
    DEFAULT_BLOCK_SIZE_M,
    DEFAULT_SEED,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
)
from canopy.data.spacenet_download import DEFAULT_DOWNLOAD_CONCURRENCY
from canopy.data.spacenet_tiles import RawDataSource, SpaceNetAOI, parse_spacenet_aoi
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.training.benchmark_policy import (
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
)
from canopy.training.config import load_experiment_config
from workflows.backends.local import LocalBackend
from workflows.backends.protocol import (
    BackendType,
    BenchmarkResult,
    DetachedPipelineResult,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    ExecutionBackend,
    PreparedSnapshot,
    RawDataResult,
    StagedDataset,
    TrainingResult,
    read_training_result,
)
from workflows.config import (
    DEFAULT_ALLOW_HEAVY_LOCAL,
    DEFAULT_DEVICE,
    DEFAULT_EXPERIMENTS_DIR,
    DEFAULT_PREPARED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RUNS_DIR,
    DEFAULT_VOLUME_NAME,
    discover_experiment_names,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)

if TYPE_CHECKING:
    from workflows.backends.modal import ModalBackend


@dataclass(frozen=True)
class ExperimentSummary:
    """Discovered experiment TOML summary for ``canopy-workflow list``."""

    name: str
    config_path: Path
    dataset_name: str | None
    aois: tuple[SpaceNetAOI, ...]
    raw_source: RawDataSource
    max_tiles: int | None
    backend: BackendType
    device: DeviceType


@dataclass(frozen=True)
class WorkflowRunResult:
    """Outputs of a synchronous ``canopy-workflow run`` execution."""

    experiment_name: str
    snapshot: PreparedSnapshot
    staged: StagedDataset
    training: TrainingResult
    validation: EvaluationResult


def _create_modal_backend(*, runs_dir: Path, volume_name: str) -> ModalBackend:
    """Import and instantiate ``ModalBackend`` with an actionable missing-extra error."""
    try:
        from workflows.backends.modal import ModalBackend
    except ModuleNotFoundError as exc:
        if exc.name == "modal":
            raise RuntimeError(
                "Modal backend requires the workflows extra. "
                "Install it with: uv sync --locked --extra workflows"
            ) from exc
        raise
    return ModalBackend(runs_dir=runs_dir, volume_name=volume_name)


def create_backend(
    *,
    backend: BackendType,
    device: DeviceType = DEFAULT_DEVICE,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL,
) -> ExecutionBackend:
    """Instantiate the configured provider-neutral execution backend."""
    if backend is BackendType.LOCAL:
        return LocalBackend(
            device=device,
            runs_dir=runs_dir,
            allow_heavy_local=allow_heavy_local,
        )
    return _create_modal_backend(runs_dir=runs_dir, volume_name=volume_name)


def _resolve_aois(
    override: tuple[str, ...] | list[str] | None,
    default_aois: tuple[SpaceNetAOI, ...],
) -> tuple[SpaceNetAOI, ...]:
    """Normalize optional CLI AOI overrides or fall back to experiment TOML AOIs."""
    if not override:
        return default_aois
    parsed: list[SpaceNetAOI] = []
    for raw_item in override:
        for token in raw_item.split(","):
            stripped = token.strip()
            if stripped:
                parsed.append(parse_spacenet_aoi(stripped))
    if not parsed:
        return default_aois
    return tuple(dict.fromkeys(parsed))


def list_experiments(
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> tuple[ExperimentSummary, ...]:
    """Discover and summarize all versioned experiment TOML files."""
    summaries: list[ExperimentSummary] = []
    for name in discover_experiment_names(experiments_dir):
        config_path = (experiments_dir / f"{name}.toml").resolve(strict=True)
        settings = load_workflow_experiment_settings(config_path)
        summaries.append(
            ExperimentSummary(
                name=name,
                config_path=config_path,
                dataset_name=settings.dataset_name,
                aois=settings.aois,
                raw_source=settings.raw_source,
                max_tiles=settings.max_tiles,
                backend=settings.backend,
                device=settings.device,
            )
        )
    return tuple(summaries)


def download_raw_workflow(
    experiment: str,
    *,
    backend: BackendType | None = None,
    device: DeviceType | None = None,
    aois: tuple[str, ...] | None = None,
    raw_source: RawDataSource | None = None,
    raw_dir: Path = Path(DEFAULT_RAW_DIR),
    max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL,
) -> RawDataResult:
    """Execute the manual-only raw SpaceNet 2 download or smoke-fixture extraction."""
    config_path = resolve_experiment_config_path(experiment)
    settings = load_workflow_experiment_settings(config_path)
    selected_backend = backend or settings.backend
    selected_device = device or settings.device
    resolved_aois = _resolve_aois(aois, settings.aois)
    resolved_source = raw_source or settings.raw_source

    executor = create_backend(
        backend=selected_backend,
        device=selected_device,
        runs_dir=runs_dir,
        volume_name=volume_name,
        allow_heavy_local=allow_heavy_local,
    )
    return executor.download_raw_data(
        aois=resolved_aois,
        raw_source=resolved_source,
        raw_dir=raw_dir,
        max_concurrency=max_concurrency,
    )


def train_and_validate_workflow(
    experiment: str,
    *,
    backend: BackendType | None = None,
    device: DeviceType | None = None,
    dataset_name: str | None = None,
    aois: tuple[str, ...] | None = None,
    raw_source: RawDataSource | None = None,
    raw_dir: Path = Path(DEFAULT_RAW_DIR),
    prepared_dir: Path = Path(DEFAULT_PREPARED_DIR),
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    max_tiles: int | None = None,
    reuse_existing: bool = True,
    run_id: str | None = None,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL,
) -> WorkflowRunResult:
    """Run prepare -> stage -> train -> validation evaluation (never held-out test)."""
    config_path = resolve_experiment_config_path(experiment)
    settings = load_workflow_experiment_settings(config_path)
    experiment_config = load_experiment_config(config_path)

    selected_backend = backend or settings.backend
    selected_device = device or settings.device
    resolved_dataset_name = dataset_name or settings.dataset_name or config_path.stem
    resolved_aois = _resolve_aois(aois, settings.aois)
    resolved_source = raw_source or settings.raw_source
    resolved_max_tiles = max_tiles if max_tiles is not None else settings.max_tiles
    block_size_m = float(
        experiment_config["dataset"].get("block_size_m", DEFAULT_BLOCK_SIZE_M)
    )

    executor = create_backend(
        backend=selected_backend,
        device=selected_device,
        runs_dir=runs_dir,
        volume_name=volume_name,
        allow_heavy_local=allow_heavy_local,
    )
    snapshot = executor.prepare_dataset(
        dataset_name=resolved_dataset_name,
        aois=resolved_aois,
        raw_source=resolved_source,
        raw_dir=raw_dir,
        prepared_dir=prepared_dir,
        block_size_m=block_size_m,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
        max_tiles=resolved_max_tiles,
        reuse_existing=reuse_existing,
    )
    staged = executor.stage_dataset(snapshot.manifest_path, snapshot.dataset_name)
    training = executor.train(staged, config_path, run_id=run_id)
    validation = executor.evaluate(
        staged,
        training,
        split=EvaluationSplit.VALIDATION,
        gallery_count=gallery_count,
        gallery_seed=gallery_seed,
    )
    return WorkflowRunResult(
        experiment_name=config_path.stem,
        snapshot=snapshot,
        staged=staged,
        training=training,
        validation=validation,
    )


def launch_detached_modal_pipeline(
    experiment: str,
    *,
    dataset_name: str | None = None,
    aois: tuple[str, ...] | None = None,
    raw_source: RawDataSource | None = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    max_tiles: int | None = None,
    reuse_existing: bool = True,
    run_id: str | None = None,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
) -> DetachedPipelineResult:
    """Launch a detached end-to-end prepare -> train -> validation pipeline on Modal."""
    config_path = resolve_experiment_config_path(experiment)
    settings = load_workflow_experiment_settings(config_path)
    experiment_config = load_experiment_config(config_path)

    resolved_dataset_name = dataset_name or settings.dataset_name or config_path.stem
    resolved_aois = _resolve_aois(aois, settings.aois)
    resolved_source = raw_source or settings.raw_source
    resolved_max_tiles = max_tiles if max_tiles is not None else settings.max_tiles
    block_size_m = float(
        experiment_config["dataset"].get("block_size_m", DEFAULT_BLOCK_SIZE_M)
    )

    modal_backend = _create_modal_backend(runs_dir=runs_dir, volume_name=volume_name)
    return modal_backend.run_detached_pipeline(
        dataset_name=resolved_dataset_name,
        aois=resolved_aois,
        config_path=config_path,
        raw_source=resolved_source,
        block_size_m=block_size_m,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
        max_tiles=resolved_max_tiles,
        reuse_existing=reuse_existing,
        gallery_count=gallery_count,
        gallery_seed=gallery_seed,
        run_id=run_id,
    )


def evaluate_test_workflow(
    experiment: str,
    *,
    run_ref: str,
    backend: BackendType | None = None,
    device: DeviceType | None = None,
    dataset_name: str | None = None,
    manifest: str | None = None,
    prepared_dir: Path = Path(DEFAULT_PREPARED_DIR),
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
    threshold: float | None = None,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL,
) -> EvaluationResult:
    """Evaluate a frozen checkpoint once on the held-out test split (manual-only)."""
    config_path = resolve_experiment_config_path(experiment)
    settings = load_workflow_experiment_settings(config_path)
    selected_backend = backend or settings.backend
    selected_device = device or settings.device
    resolved_dataset_name = dataset_name or settings.dataset_name or config_path.stem

    executor = create_backend(
        backend=selected_backend,
        device=selected_device,
        runs_dir=runs_dir,
        volume_name=volume_name,
        allow_heavy_local=allow_heavy_local,
    )

    if selected_backend is BackendType.LOCAL:
        local_run_dir = Path(run_ref).resolve(strict=True)
        training_result = read_training_result(
            local_run_dir,
            execution_run_path=str(local_run_dir),
            backend=BackendType.LOCAL,
        )
        manifest_path = (
            Path(manifest).resolve(strict=True)
            if manifest is not None
            else (prepared_dir / resolved_dataset_name / "manifest.json").resolve(
                strict=True
            )
        )
        staged = executor.stage_dataset(manifest_path, resolved_dataset_name)
        if staged.snapshot_id != training_result.snapshot_id:
            raise ValueError(
                f"Snapshot mismatch: manifest {manifest_path} has "
                f"snapshot_id={staged.snapshot_id!r}, but run {local_run_dir} "
                f"was trained on dataset_snapshot_id={training_result.snapshot_id!r}"
            )
        return executor.evaluate(
            staged,
            training_result,
            split=EvaluationSplit.TEST,
            threshold=threshold,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
        )

    normalized_run_path = run_ref.strip().strip("/")
    remote_run_posix = PurePosixPath(normalized_run_path)
    if (
        not normalized_run_path
        or remote_run_posix.is_absolute()
        or ".." in remote_run_posix.parts
    ):
        raise ValueError(
            "For Modal test evaluation, --run must be a relative Modal Volume path "
            "(for example 'runs/<run_id>/<timestamp>-<experiment>')"
        )
    execution_manifest = (
        manifest.strip().lstrip("/")
        if manifest is not None
        else f"datasets/{resolved_dataset_name}/manifest.json"
    )
    local_run_dir = (runs_dir / remote_run_posix.name).resolve()
    if (local_run_dir / "run.json").is_file() and (
        local_run_dir / "best_model.json"
    ).is_file():
        training_result = read_training_result(
            local_run_dir,
            execution_run_path=normalized_run_path,
            backend=BackendType.MODAL,
        )
        snapshot_id = training_result.snapshot_id
    else:
        snapshot_id = ""
        training_result = TrainingResult(
            run_id=remote_run_posix.name,
            experiment_name=config_path.stem,
            snapshot_id=snapshot_id,
            git_revision="",
            best_epoch=0,
            best_validation_iou=0.0,
            local_run_dir=local_run_dir,
            execution_run_path=normalized_run_path,
            backend=BackendType.MODAL,
        )

    staged = StagedDataset(
        snapshot_id=snapshot_id,
        dataset_name=resolved_dataset_name,
        local_manifest=(
            prepared_dir / "modal" / resolved_dataset_name / "manifest.json"
        ).resolve(),
        execution_manifest=execution_manifest,
        backend=BackendType.MODAL,
        uploaded=False,
    )
    return executor.evaluate(
        staged,
        training_result,
        split=EvaluationSplit.TEST,
        threshold=threshold,
        gallery_count=gallery_count,
        gallery_seed=gallery_seed,
    )


def sync_modal_run(
    remote_run_path: str,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
) -> TrainingResult:
    """Download a completed Modal run directory into local ``runs/``."""
    modal_backend = _create_modal_backend(runs_dir=runs_dir, volume_name=volume_name)
    return modal_backend.sync_run(remote_run_path)


def benchmark_workflow(
    experiment: str,
    *,
    backend: BackendType | None = None,
    device: DeviceType | None = None,
    dataset_name: str | None = None,
    aois: tuple[str, ...] | None = None,
    raw_source: RawDataSource | None = None,
    raw_dir: Path = Path(DEFAULT_RAW_DIR),
    prepared_dir: Path = Path(DEFAULT_PREPARED_DIR),
    runs_dir: Path = DEFAULT_RUNS_DIR,
    volume_name: str = DEFAULT_VOLUME_NAME,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    max_tiles: int | None = None,
    reuse_existing: bool = True,
    run_id: str | None = None,
    warmup_steps: int = DEFAULT_BENCHMARK_WARMUP_STEPS,
    measure_steps: int = DEFAULT_BENCHMARK_MEASURE_STEPS,
    measure_tiles: int | None = None,
    repeats: int = DEFAULT_BENCHMARK_REPEATS,
    phase_steps: int = DEFAULT_BENCHMARK_PHASE_STEPS,
    enable_profiler: bool = True,
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL,
) -> BenchmarkResult:
    """Prepare/reuse a snapshot, stage it, and run steady-state training benchmarks."""
    config_path = resolve_experiment_config_path(experiment)
    settings = load_workflow_experiment_settings(config_path)
    experiment_config = load_experiment_config(config_path)

    selected_backend = backend or settings.backend
    selected_device = device or settings.device
    resolved_dataset_name = dataset_name or settings.dataset_name or config_path.stem
    resolved_aois = _resolve_aois(aois, settings.aois)
    resolved_source = raw_source or settings.raw_source
    resolved_max_tiles = max_tiles if max_tiles is not None else settings.max_tiles
    block_size_m = float(
        experiment_config["dataset"].get("block_size_m", DEFAULT_BLOCK_SIZE_M)
    )

    executor = create_backend(
        backend=selected_backend,
        device=selected_device,
        runs_dir=runs_dir,
        volume_name=volume_name,
        allow_heavy_local=allow_heavy_local,
    )
    snapshot = executor.prepare_dataset(
        dataset_name=resolved_dataset_name,
        aois=resolved_aois,
        raw_source=resolved_source,
        raw_dir=raw_dir,
        prepared_dir=prepared_dir,
        block_size_m=block_size_m,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
        max_tiles=resolved_max_tiles,
        reuse_existing=reuse_existing,
    )
    staged = executor.stage_dataset(snapshot.manifest_path, snapshot.dataset_name)
    return executor.benchmark(
        staged,
        config_path,
        run_id=run_id,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        measure_tiles=measure_tiles,
        repeats=repeats,
        phase_steps=phase_steps,
        enable_profiler=enable_profiler,
    )
