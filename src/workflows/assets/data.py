"""Data preparation and backend staging assets."""

import json
from pathlib import Path

from dagster import AssetExecutionContext, MetadataValue, asset

from canopy.data.spacenet2 import DEFAULT_BLOCK_SIZE_M, prepare_spacenet2
from canopy.training.config import (
    load_experiment_config,
    validate_spatial_split_matches_manifest,
)
from workflows.backends.protocol import PreparedSnapshot, StagedDataset
from workflows.config import (
    EXPERIMENT_PARTITIONS,
    AssetGroup,
    DatasetConfig,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.resources import ComputeResource


@asset(group_name=AssetGroup.DATA.value, partitions_def=EXPERIMENT_PARTITIONS)
def spacenet2_snapshot(
    context: AssetExecutionContext,
    config: DatasetConfig,
) -> PreparedSnapshot:
    """Prepare (or reuse) a hashed SpaceNet 2 snapshot for an experiment partition."""
    experiment_name = context.partition_key
    config_path = resolve_experiment_config_path(experiment_name)
    workflow_settings = load_workflow_experiment_settings(config_path)
    dataset_name = (
        config.dataset_name or workflow_settings.dataset_name or experiment_name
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
    output_dir = (Path(config.prepared_dir) / dataset_name).resolve()
    manifest_path = output_dir / "manifest.json"

    if config.reuse_existing and manifest_path.is_file():
        validate_spatial_split_matches_manifest(experiment_config, manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        context.log.info(
            "Reusing existing SpaceNet 2 snapshot %s (%s)",
            dataset_name,
            str(manifest["snapshot_id"])[:12],
        )
    else:
        manifest = prepare_spacenet2(
            images_dir=Path(config.images_dir),
            labels_dir=Path(config.labels_dir),
            output_dir=output_dir,
            aoi=config.aoi,
            block_size_m=block_size_m,
            validation_fraction=config.validation_fraction,
            test_fraction=config.test_fraction,
            seed=config.seed,
            max_tiles=max_tiles,
            allow_heavy_local=config.allow_heavy_local,
        )

    counts = {
        split: sum(sample["split"] == split for sample in manifest["samples"])
        for split in ("train", "validation", "test")
    }
    snapshot = PreparedSnapshot(
        dataset_name=dataset_name,
        snapshot_id=str(manifest["snapshot_id"]),
        aoi=str(manifest["aoi"]),
        block_size_m=block_size_m,
        train_tiles=counts["train"],
        validation_tiles=counts["validation"],
        test_tiles=counts["test"],
        manifest_path=manifest_path,
    )
    context.add_output_metadata(
        {
            "experiment": MetadataValue.text(experiment_name),
            "dataset_name": MetadataValue.text(snapshot.dataset_name),
            "snapshot_id": MetadataValue.text(snapshot.snapshot_id),
            "aoi": MetadataValue.text(snapshot.aoi),
            "block_size_m": MetadataValue.float(snapshot.block_size_m),
            "train_tiles": MetadataValue.int(snapshot.train_tiles),
            "validation_tiles": MetadataValue.int(snapshot.validation_tiles),
            "test_tiles": MetadataValue.int(snapshot.test_tiles),
            "manifest_path": MetadataValue.path(str(snapshot.manifest_path)),
        }
    )
    context.log.info(
        "SpaceNet 2 snapshot ready %s (%s): train=%d validation=%d test=%d",
        snapshot.dataset_name,
        snapshot.snapshot_id[:12],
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
