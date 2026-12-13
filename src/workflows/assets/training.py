"""Model training asset."""

from dagster import AssetExecutionContext, MetadataValue, asset

from workflows.backends.protocol import StagedDataset, TrainingResult
from workflows.config import (
    EXPERIMENT_PARTITIONS,
    AssetGroup,
    TrainingConfig,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.resources import ComputeResource


@asset(group_name=AssetGroup.TRAINING.value, partitions_def=EXPERIMENT_PARTITIONS)
def trained_model(
    context: AssetExecutionContext,
    staged_dataset: StagedDataset,
    config: TrainingConfig,
    compute: ComputeResource,
) -> TrainingResult:
    """Train a segmentation model for the selected experiment partition."""
    config_path = resolve_experiment_config_path(context.partition_key)
    workflow_settings = load_workflow_experiment_settings(config_path)
    result = compute.train(
        staged_dataset,
        config_path,
        run_id=config.run_id,
        backend=workflow_settings.backend,
        device=workflow_settings.device,
    )
    context.add_output_metadata(
        {
            "run_id": MetadataValue.text(result.run_id),
            "experiment_name": MetadataValue.text(result.experiment_name),
            "snapshot_id": MetadataValue.text(result.snapshot_id),
            "git_revision": MetadataValue.text(result.git_revision),
            "best_epoch": MetadataValue.int(result.best_epoch),
            "best_validation_iou": MetadataValue.float(result.best_validation_iou),
            "local_run_dir": MetadataValue.path(str(result.local_run_dir)),
            "execution_run_path": MetadataValue.text(result.execution_run_path),
            "backend": MetadataValue.text(result.backend.value),
        }
    )
    context.log.info(
        "Completed training run %s (%s): best_epoch=%d best_validation_iou=%.4f "
        "saved_to=%s",
        result.run_id,
        result.backend,
        result.best_epoch,
        result.best_validation_iou,
        result.local_run_dir,
    )
    return result
