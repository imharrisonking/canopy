"""Validation and manual held-out test evaluation assets."""

from dagster import AssetExecutionContext, MetadataValue, asset

from workflows.backends.protocol import (
    EvaluationResult,
    EvaluationSplit,
    StagedDataset,
    TrainingResult,
)
from workflows.config import (
    EXPERIMENT_PARTITIONS,
    AssetGroup,
    EvaluationConfig,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.resources import ComputeResource


def _record_evaluation_metadata(
    context: AssetExecutionContext, result: EvaluationResult
) -> None:
    """Attach evaluation metrics and artifact paths to the Dagster materialization."""
    context.add_output_metadata(
        {
            "split": MetadataValue.text(result.split.value),
            "snapshot_id": MetadataValue.text(result.snapshot_id),
            "iou": MetadataValue.float(result.iou),
            "dice": MetadataValue.float(result.dice),
            "precision": MetadataValue.float(result.precision),
            "recall": MetadataValue.float(result.recall),
            "loss": MetadataValue.float(result.loss),
            "report_path": MetadataValue.path(str(result.local_report_path)),
            "gallery_pages": MetadataValue.int(len(result.gallery_pages)),
            "backend": MetadataValue.text(result.backend.value),
        }
    )


@asset(group_name=AssetGroup.EVALUATION.value, partitions_def=EXPERIMENT_PARTITIONS)
def validation_evaluation(
    context: AssetExecutionContext,
    staged_dataset: StagedDataset,
    trained_model: TrainingResult,
    config: EvaluationConfig,
    compute: ComputeResource,
) -> EvaluationResult:
    """Evaluate the selected checkpoint on the validation split."""
    config_path = resolve_experiment_config_path(context.partition_key)
    workflow_settings = load_workflow_experiment_settings(config_path)
    result = compute.evaluate(
        staged_dataset,
        trained_model,
        split=EvaluationSplit.VALIDATION,
        gallery_count=config.gallery_count,
        gallery_seed=config.gallery_seed,
        backend=workflow_settings.backend,
        device=workflow_settings.device,
    )
    _record_evaluation_metadata(context, result)
    context.log.info(
        "Validation evaluation (%s): iou=%.4f dice=%.4f precision=%.4f recall=%.4f "
        "saved_to=%s",
        result.backend,
        result.iou,
        result.dice,
        result.precision,
        result.recall,
        result.local_report_path.parent,
    )
    return result


@asset(group_name=AssetGroup.EVALUATION.value, partitions_def=EXPERIMENT_PARTITIONS)
def test_evaluation(
    context: AssetExecutionContext,
    staged_dataset: StagedDataset,
    trained_model: TrainingResult,
    config: EvaluationConfig,
    compute: ComputeResource,
) -> EvaluationResult:
    """Evaluate a frozen model once on the held-out test split (manual job only)."""
    config_path = resolve_experiment_config_path(context.partition_key)
    workflow_settings = load_workflow_experiment_settings(config_path)
    result = compute.evaluate(
        staged_dataset,
        trained_model,
        split=EvaluationSplit.TEST,
        gallery_count=config.gallery_count,
        gallery_seed=config.gallery_seed,
        backend=workflow_settings.backend,
        device=workflow_settings.device,
    )
    _record_evaluation_metadata(context, result)
    context.log.info(
        "Held-out test evaluation (%s): iou=%.4f dice=%.4f precision=%.4f recall=%.4f "
        "saved_to=%s",
        result.backend,
        result.iou,
        result.dice,
        result.precision,
        result.recall,
        result.local_report_path.parent,
    )
    return result
