"""Dagster jobs separating manual raw download, iterative validation, and held-out test."""

from dagster import AssetSelection, define_asset_job

from workflows.assets.data import (
    raw_spacenet2_data,
    spacenet2_snapshot,
    staged_dataset,
)
from workflows.assets.evaluation import test_evaluation, validation_evaluation
from workflows.assets.training import trained_model

download_raw_data_job = define_asset_job(
    name="download_raw_data_job",
    selection=AssetSelection.assets(raw_spacenet2_data),
    description=(
        "Manually download requested SpaceNet 2 AOIs from public S3 HTTPS (or "
        "extract the committed smoke fixture) into local data/raw/ or the Modal "
        "Volume. Never runs implicitly during training."
    ),
)

train_and_validate_job = define_asset_job(
    name="train_and_validate_job",
    selection=AssetSelection.assets(
        spacenet2_snapshot,
        staged_dataset,
        trained_model,
        validation_evaluation,
    ),
    description=(
        "Prepare (or reuse) SpaceNet 2 data, stage to the selected compute "
        "backend, train with validation-based selection, and evaluate on the "
        "validation split."
    ),
)

evaluate_test_job = define_asset_job(
    name="evaluate_test_job",
    selection=AssetSelection.assets(test_evaluation),
    description=(
        "Manually evaluate a frozen trained model once on the held-out test split. "
        "Do not schedule or include in iterative training runs."
    ),
)
