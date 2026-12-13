# Canopy workflows

This package orchestrates Canopy's data preparation, staging, training, and
evaluation pipelines with [Dagster](https://docs.dagster.io/) while keeping all
geospatial, model, training, and metric logic in [`src/canopy/`](../canopy/).

## How experiments connect to Dagster

Versioned experiment TOML files in [`configs/experiments/`](../../configs/experiments/README.md)
are the shared source of truth across the `canopy` CLI, Dagster, and Modal:

- Every `configs/experiments/*.toml` file is automatically discovered as a
  **Dagster experiment partition** (`spacenet2-unet-baseline`,
  `spacenet2-unet-pilot-128`, `spacenet2-unet-pilot-256`, `spacenet2-unet-smoke`).
- Each TOML's optional `dataset.name` selects the prepared snapshot under
  `data/spacenet/prepared/<dataset.name>/` (reusing it if already prepared, or
  generating it if missing).
- Each TOML's optional `[compute]` section selects `local` or `modal` execution
  (overridable in Dagster Launchpad).
- Run outputs and evaluation reports are written to `runs/<timestamp>-<experiment>/`.

## Package layout

- `definitions.py` — Dagster `defs` entry point (configured in `pyproject.toml` so `dagster dev` loads it automatically).
- `config.py` — consolidated workflow defaults, `AssetGroup` enum, experiment
  partition discovery, and Dagster `Config` schemas.
- `resources.py` — `ComputeResource` composing the selected `ExecutionBackend`.
- `jobs.py` — `train_and_validate_job` (validation only) and manual-only
  `evaluate_test_job` (held-out test split).
- `assets/` — `spacenet2_snapshot`, `staged_dataset`, `trained_model`,
  `validation_evaluation`, and `test_evaluation`.
- `backends/` — `protocol.py` (`ExecutionBackend` Protocol, enums, result
  dataclasses), `local.py` (`LocalBackend`), and `modal.py` (`ModalBackend` and
  Modal GPU worker functions).

## Quick start

```sh
uv sync --extra workflows
uv run --extra workflows dagster dev
```

See the [Workflows manual](../../docs/WORKFLOWS.md) for architecture diagrams,
CLI execution, Launchpad overrides, and adding new execution backends.
