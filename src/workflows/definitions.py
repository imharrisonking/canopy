"""Dagster definitions entry point for Canopy workflows."""

from dagster import Definitions, load_assets_from_modules

from workflows.assets import data, evaluation, training
from workflows.jobs import (
    download_raw_data_job,
    evaluate_test_job,
    train_and_validate_job,
)
from workflows.resources import ComputeResource

defs = Definitions(
    assets=load_assets_from_modules([data, training, evaluation]),
    jobs=[download_raw_data_job, train_and_validate_job, evaluate_test_job],
    resources={"compute": ComputeResource()},
)
