"""Consolidated workflow defaults, enums, partitions, and Dagster config schemas."""

import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from dagster import Config, StaticPartitionsDefinition

from canopy.data.spacenet2 import (
    DEFAULT_SEED,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
)
from canopy.data.spacenet_download import DEFAULT_DOWNLOAD_CONCURRENCY
from canopy.data.spacenet_tiles import (
    RawDataSource,
    SpaceNetAOI,
    parse_spacenet_aoi,
)
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from workflows.backends.protocol import (
    BackendType,
    DeviceType,
    EvaluationSplit,
    ModalAction,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "configs" / "experiments"
SMOKE_FIXTURE_ARCHIVE = (
    PROJECT_ROOT / "tests" / "fixtures" / "spacenet2" / "paris-tiny" / "smoke-data.zip"
)

DEFAULT_BACKEND = BackendType.LOCAL
DEFAULT_DEVICE = DeviceType.CPU
DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_VOLUME_NAME = "canopy-spacenet"
DEFAULT_ALLOW_HEAVY_LOCAL = False

DEFAULT_AOI = SpaceNetAOI.PARIS
DEFAULT_AOIS = (SpaceNetAOI.PARIS,)
DEFAULT_RAW_SOURCE = RawDataSource.SPACENET_S3
DEFAULT_RAW_DIR = "data/raw"
DEFAULT_PREPARED_DIR = "data/prepared"
DEFAULT_EXPERIMENT_CONFIG = "spacenet2-unet-baseline.toml"

DEFAULT_MODAL_ACTION = ModalAction.TRAIN
DEFAULT_MODAL_MANIFEST = "datasets/paris-full-1km/manifest.json"
DEFAULT_MODAL_CONFIG = DEFAULT_EXPERIMENT_CONFIG
DEFAULT_MODAL_SPLIT = EvaluationSplit.VALIDATION


class AssetGroup(StrEnum):
    """Dagster UI asset groups for Canopy workflows."""

    DATA = "data"
    TRAINING = "training"
    EVALUATION = "evaluation"


@dataclass(frozen=True)
class WorkflowExperimentSettings:
    """Workflow-level dataset and compute defaults read from an experiment TOML.

    Attributes:
        dataset_name: Optional logical dataset name under ``dataset.name``.
        aois: Ordered SpaceNet 2 AOIs from ``dataset.aois`` (defaults to Paris).
        raw_source: Raw data origin from ``dataset.raw_source``.
        max_tiles: Optional stratified tile cap under ``dataset.max_tiles``.
        backend: Execution backend from ``[compute].backend`` (defaults to ``local``).
        device: Local PyTorch device from ``[compute].device`` (defaults to ``cpu``).
    """

    dataset_name: str | None
    aois: tuple[SpaceNetAOI, ...]
    raw_source: RawDataSource
    max_tiles: int | None
    backend: BackendType
    device: DeviceType


def load_workflow_experiment_settings(config_path: Path) -> WorkflowExperimentSettings:
    """Read optional workflow settings (``dataset.*`` and ``[compute]``).

    Core ``canopy.training.config`` validates the portable ML sections and remains
    unaware of orchestrator or cloud provider settings.

    Args:
        config_path: Resolved path to a versioned experiment TOML file.

    Returns:
        Parsed dataset name, AOIs, raw source, optional tile cap, and compute defaults.

    Raises:
        TypeError: If ``dataset`` or ``[compute]`` fields have invalid types.
        ValueError: If ``dataset.name`` is empty, ``aois`` is empty/invalid,
            ``max_tiles < 3``, or enum values are invalid.
    """
    with config_path.open("rb") as stream:
        raw: object = tomllib.load(stream)
    if not isinstance(raw, dict):
        raise TypeError("Experiment config must be a TOML table")

    dataset_name: str | None = None
    aois: tuple[SpaceNetAOI, ...] = DEFAULT_AOIS
    raw_source = DEFAULT_RAW_SOURCE
    max_tiles: int | None = None
    dataset_section = raw.get("dataset")
    if isinstance(dataset_section, dict):
        if "name" in dataset_section:
            raw_name = dataset_section["name"]
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("dataset.name must be a non-empty string")
            dataset_name = raw_name
        if "aois" in dataset_section:
            raw_aois = dataset_section["aois"]
            if not isinstance(raw_aois, list) or not all(
                isinstance(item, str) for item in raw_aois
            ):
                raise TypeError("dataset.aois must be a list of AOI strings")
            if not raw_aois:
                raise ValueError("dataset.aois must contain at least one AOI")
            aois = tuple(dict.fromkeys(parse_spacenet_aoi(item) for item in raw_aois))
        if "raw_source" in dataset_section:
            raw_source_value = dataset_section["raw_source"]
            if not isinstance(raw_source_value, str):
                raise TypeError("dataset.raw_source must be a string")
            raw_source = RawDataSource(raw_source_value)
        if "max_tiles" in dataset_section:
            raw_max_tiles = dataset_section["max_tiles"]
            if isinstance(raw_max_tiles, bool) or not isinstance(raw_max_tiles, int):
                raise TypeError("dataset.max_tiles must be an integer")
            if raw_max_tiles < 3:
                raise ValueError("dataset.max_tiles must be at least three")
            max_tiles = raw_max_tiles

    backend = DEFAULT_BACKEND
    device = DEFAULT_DEVICE
    compute_section = raw.get("compute")
    if compute_section is not None:
        if not isinstance(compute_section, dict):
            raise TypeError("[compute] must be a TOML table")
        if "backend" in compute_section:
            raw_backend = compute_section["backend"]
            if not isinstance(raw_backend, str):
                raise TypeError("compute.backend must be a string")
            backend = BackendType(raw_backend)
        if "device" in compute_section:
            raw_device = compute_section["device"]
            if not isinstance(raw_device, str):
                raise TypeError("compute.device must be a string")
            device = DeviceType(raw_device)

    return WorkflowExperimentSettings(
        dataset_name=dataset_name,
        aois=aois,
        raw_source=raw_source,
        max_tiles=max_tiles,
        backend=backend,
        device=device,
    )


def discover_experiment_names(
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> list[str]:
    """Return sorted experiment names discovered from ``configs/experiments/*.toml``.

    Args:
        experiments_dir: Directory containing versioned experiment TOML files.

    Returns:
        Sorted file stems (for example ``spacenet2-unet-baseline``).
    """
    return sorted(path.stem for path in experiments_dir.glob("*.toml"))


EXPERIMENT_PARTITIONS = StaticPartitionsDefinition(discover_experiment_names())


def resolve_experiment_config_path(config_ref: str) -> Path:
    """Resolve an experiment partition key, filename, or path to a TOML file.

    Accepts a partition key (``spacenet2-unet-baseline``), a bare filename
    (``spacenet2-unet-baseline.toml``), or an explicit filesystem path.

    Args:
        config_ref: Experiment partition key, TOML filename, or path.

    Returns:
        Resolved path to the experiment configuration file.

    Raises:
        FileNotFoundError: If the referenced TOML file does not exist.
    """
    candidate = Path(config_ref)
    if candidate.is_file():
        return candidate.resolve(strict=True)
    in_experiments = DEFAULT_EXPERIMENTS_DIR / config_ref
    if in_experiments.is_file():
        return in_experiments.resolve(strict=True)
    with_suffix = DEFAULT_EXPERIMENTS_DIR / f"{config_ref}.toml"
    if with_suffix.is_file():
        return with_suffix.resolve(strict=True)
    raise FileNotFoundError(
        f"Experiment config not found: {config_ref!r} "
        f"(checked direct path and {DEFAULT_EXPERIMENTS_DIR})"
    )


class RawDataConfig(Config):
    """Inputs for the manual raw SpaceNet 2 download/extraction job."""

    aois: list[str] | None = None
    raw_source: str | None = None
    raw_dir: str = DEFAULT_RAW_DIR
    max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL


class DatasetConfig(Config):
    """Inputs for preparing (or reusing) a versioned SpaceNet 2 snapshot."""

    dataset_name: str | None = None
    aois: list[str] | None = None
    raw_source: str | None = None
    raw_dir: str = DEFAULT_RAW_DIR
    images_dir: str | None = None
    labels_dir: str | None = None
    prepared_dir: str = DEFAULT_PREPARED_DIR
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION
    test_fraction: float = DEFAULT_TEST_FRACTION
    seed: int = DEFAULT_SEED
    max_tiles: int | None = None
    reuse_existing: bool = True
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL


class TrainingConfig(Config):
    """Optional stable run ID for resuming a remote training run."""

    run_id: str | None = None


class EvaluationConfig(Config):
    """Prediction gallery sampling settings for evaluation."""

    gallery_count: int = DEFAULT_GALLERY_COUNT
    gallery_seed: int = DEFAULT_GALLERY_SEED
