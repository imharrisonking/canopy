"""Dagster definitions entry point for Canopy workflows."""

from dagster import Definitions

from workflows.assets.data import spacenet2_snapshot, staged_dataset
from workflows.assets.evaluation import test_evaluation, validation_evaluation
from workflows.assets.training import trained_model
from workflows.jobs import evaluate_test_job, train_and_validate_job
from workflows.resources import ComputeResource

defs = Definitions(
    assets=[
        spacenet2_snapshot,
        staged_dataset,
        trained_model,
        validation_evaluation,
        test_evaluation,
    ],
    jobs=[train_and_validate_job, evaluate_test_job],
    resources={"compute": ComputeResource()},
)
