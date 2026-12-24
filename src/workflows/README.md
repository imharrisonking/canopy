# Canopy workflows

This package provides the lightweight **`canopy-workflow` CLI**, typed workflow
runner, and composed execution backends (`LocalBackend` and `ModalBackend`)
while keeping all geospatial, model, training, and metric logic in
[`src/canopy/`](../canopy/).

## How experiments connect to `canopy-workflow`

Versioned experiment TOML files in [`configs/experiments/`](../../configs/experiments/README.md)
are the shared source of truth across the `canopy` CLI, `canopy-workflow`, and Modal:

- Every `configs/experiments/*.toml` file is automatically discovered by
  `canopy-workflow list` (`spacenet2-unet-baseline`, `spacenet2-unet-pilot-128`,
  `spacenet2-unet-pilot-256`, `spacenet2-unet-smoke`, `unet-smoke`).
- Each TOML's `dataset.aois`, `dataset.raw_source`, and `dataset.name` select
  the raw AOIs (`data/raw/<AOI>/` locally or `/mnt/canopy/raw/<AOI>/` on Modal)
  and prepared snapshot (`data/prepared/<dataset.name>/` locally or
  `/mnt/canopy/datasets/<dataset.name>/` on Modal).
- Each TOML's optional `[compute]` section selects `local` or `modal` execution
  (overridable via `--backend` and `--device`). On Modal, raw download and
  dataset preparation run on a CPU-only Modal worker and download only
  `manifest.json` and `previews/` locally.
- Run outputs and evaluation reports are written to `runs/<timestamp>-<experiment>/`.

## Package layout

- `cli.py` (and `__main__.py`) — `canopy-workflow` console entry point (`list`,
  `download`, `run`, `benchmark`, `evaluate-test`, `sync`).
- `runner.py` — `create_backend(...)` factory and imperative workflow functions
  (`download_raw_workflow`, `train_and_validate_workflow`,
  `launch_detached_modal_pipeline`, `benchmark_workflow`,
  `evaluate_test_workflow`, `sync_modal_run`).
- `config.py` — consolidated workflow defaults, experiment discovery, and
  `WorkflowExperimentSettings` TOML loader.
- `backends/` — `protocol.py` (`ExecutionBackend` Protocol, enums, result
  dataclasses), `local.py` (`LocalBackend`), and `modal.py` (`ModalBackend`,
  detached `run_pipeline_remote` coordinator, and Modal CPU/GPU worker functions).

## Quick start

```sh
uv sync --locked --extra workflows
uv run --locked --extra workflows canopy-workflow list
uv run --locked --extra workflows canopy-workflow download spacenet2-unet-smoke
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-smoke
```

See the [Workflows manual](../../docs/WORKFLOWS.md) for architecture diagrams,
detached Modal runs, `sync`, held-out test evaluation, and adding new execution
backends.
