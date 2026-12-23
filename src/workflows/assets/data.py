"""Raw data download, dataset preparation, and backend staging assets."""

from pathlib import Path

from dagster import AssetExecutionContext, MetadataValue, asset

from canopy.data.spacenet2 import DEFAULT_BLOCK_SIZE_M
from canopy.data.spacenet_tiles import RawDataSource, SpaceNetAOI, parse_spacenet_aoi
from canopy.training.config import load_experiment_config
from workflows.backends.protocol import PreparedSnapshot, RawDataResult, StagedDataset
from workflows.config import (
    EXPERIMENT_PARTITIONS,
    AssetGroup,
    DatasetConfig,
    RawDataConfig,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.resources import ComputeResource


def _resolve_aois(
    override: list[str] | None, default_aois: tuple[SpaceNetAOI, ...]
) -> tuple[SpaceNetAOI, ...]:
    """Normalize optional Launchpad AOI overrides or fall back to experiment TOML AOIs."""
    if override is None:
        return default_aois
    return tuple(dict.fromkeys(parse_spacenet_aoi(item) for item in override))


@asset(group_name=AssetGroup.DATA.value, partitions_def=EXPERIMENT_PARTITIONS)
def raw_spacenet2_data(
    context: AssetExecutionContext,
    config: RawDataConfig,
    compute: ComputeResource,
) -> RawDataResult:
    """Download or extract raw SpaceNet 2 AOIs via the manual download job."""
    experiment_name = context.partition_key
    config_path = resolve_experiment_config_path(experiment_name)
    workflow_settings = load_workflow_experiment_settings(config_path)
    aois = _resolve_aois(config.aois, workflow_settings.aois)
    raw_source = (
        RawDataSource(config.raw_source)
        if config.raw_source is not None
        else workflow_settings.raw_source
    )
    result = compute.download_raw_data(
        aois=aois,
        raw_source=raw_source,
        raw_dir=Path(config.raw_dir),
        max_concurrency=config.max_concurrency,
        backend=workflow_settings.backend,
        device=workflow_settings.device,
        allow_heavy_local=config.allow_heavy_local,
    )
    context.add_output_metadata(
        {
            "experiment": MetadataValue.text(experiment_name),
            "aois": MetadataValue.text(", ".join(aoi.value for aoi in result.aois)),
            "raw_source": MetadataValue.text(result.raw_source.value),
            "raw_dir": MetadataValue.text(result.raw_dir),
            "downloaded_files": MetadataValue.int(result.downloaded_files),
            "skipped_files": MetadataValue.int(result.skipped_files),
            "downloaded_bytes": MetadataValue.int(result.downloaded_bytes),
            "backend": MetadataValue.text(result.backend.value),
        }
    )
    context.log.info(
        "Raw SpaceNet 2 data ready (%s, %s): aois=%s downloaded=%d skipped=%d dir=%s",
        result.backend,
        result.raw_source,
        ",".join(aoi.value for aoi in result.aois),
        result.downloaded_files,
        result.skipped_files,
        result.raw_dir,
    )
    return result


@asset(group_name=AssetGroup.DATA.value, partitions_def=EXPERIMENT_PARTITIONS)
def spacenet2_snapshot(
    context: AssetExecutionContext,
    config: DatasetConfig,
    compute: ComputeResource,
) -> PreparedSnapshot:
    """Prepare (or reuse) a hashed SpaceNet 2 snapshot for an experiment partition."""
    experiment_name = context.partition_key
    config_path = resolve_experiment_config_path(experiment_name)
    workflow_settings = load_workflow_experiment_settings(config_path)
    dataset_name = (
        config.dataset_name or workflow_settings.dataset_name or experiment_name
    )
    aois = _resolve_aois(config.aois, workflow_settings.aois)
    raw_source = (
        RawDataSource(config.raw_source)
        if config.raw_source is not None
        else workflow_settings.raw_source
    )
    max_tiles = (
        config.max_tiles
        if config.max_tiles is not None
        else workflow_settings.max_tiles
    )
    experiment_config = load_experiment_config(config_path)
    block_size_m = float(
        experiment_config["dataset"].get("block_size_m", DEFAULT_BLOCK_SIZE_M)
    )

    snapshot = compute.prepare_dataset(
        dataset_name=dataset_name,
        aois=aois,
        raw_source=raw_source,
        raw_dir=Path(config.raw_dir),
        prepared_dir=Path(config.prepared_dir),
        block_size_m=block_size_m,
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
        max_tiles=max_tiles,
        reuse_existing=config.reuse_existing,
        images_dir=Path(config.images_dir) if config.images_dir is not None else None,
        labels_dir=Path(config.labels_dir) if config.labels_dir is not None else None,
        backend=workflow_settings.backend,
        device=workflow_settings.device,
        allow_heavy_local=config.allow_heavy_local,
    )
    context.add_output_metadata(
        {
            "experiment": MetadataValue.text(experiment_name),
            "dataset_name": MetadataValue.text(snapshot.dataset_name),
            "snapshot_id": MetadataValue.text(snapshot.snapshot_id),
            "aoi": MetadataValue.text(snapshot.aoi),
            "aois": MetadataValue.text(", ".join(snapshot.aois)),
            "block_size_m": MetadataValue.float(snapshot.block_size_m),
            "train_tiles": MetadataValue.int(snapshot.train_tiles),
            "validation_tiles": MetadataValue.int(snapshot.validation_tiles),
            "test_tiles": MetadataValue.int(snapshot.test_tiles),
            "manifest_path": MetadataValue.path(str(snapshot.manifest_path)),
            "execution_manifest": MetadataValue.text(snapshot.execution_manifest),
            "backend": MetadataValue.text(snapshot.backend.value),
            "reused": MetadataValue.bool(snapshot.reused),
        }
    )
    context.log.info(
        "SpaceNet 2 snapshot ready %s (%s, %s, reused=%s): train=%d validation=%d test=%d",
        snapshot.dataset_name,
        snapshot.snapshot_id[:12],
        snapshot.backend,
        snapshot.reused,
        snapshot.train_tiles,
        snapshot.validation_tiles,
        snapshot.test_tiles,
    )
    return snapshot


@asset(group_name=AssetGroup.DATA.value, partitions_def=EXPERIMENT_PARTITIONS)
def staged_dataset(
    context: AssetExecutionContext,
    spacenet2_snapshot: PreparedSnapshot,
    compute: ComputeResource,
) -> StagedDataset:
    """Stage the prepared snapshot onto the configured execution backend."""
    config_path = resolve_experiment_config_path(context.partition_key)
    workflow_settings = load_workflow_experiment_settings(config_path)
    staged = compute.stage_dataset(
        spacenet2_snapshot.manifest_path,
        spacenet2_snapshot.dataset_name,
        backend=workflow_settings.backend,
        device=workflow_settings.device,
    )
    context.add_output_metadata(
        {
            "dataset_name": MetadataValue.text(staged.dataset_name),
            "snapshot_id": MetadataValue.text(staged.snapshot_id),
            "backend": MetadataValue.text(staged.backend.value),
            "uploaded": MetadataValue.bool(staged.uploaded),
            "execution_manifest": MetadataValue.text(staged.execution_manifest),
        }
    )
    context.log.info(
        "Staged dataset %s on %s (uploaded=%s): %s",
        staged.dataset_name,
        staged.backend,
        staged.uploaded,
        staged.execution_manifest,
    )
    return staged
