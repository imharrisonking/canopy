# Canopy workflows

Canopy uses [Dagster](https://docs.dagster.io/) to orchestrate SpaceNet 2 data
preparation, backend staging, model training, and evaluation while keeping all
geospatial, model, training, and metric logic in the provider-neutral
`src/canopy/` package. Core `canopy-geo` has zero Dagster or Modal dependencies
or imports; orchestration lives under `src/workflows/` behind the
optional `workflows` extra.

## Asset lineage and held-out test boundary

```mermaid
flowchart LR
    s3["Public SpaceNet 2 S3 / smoke zip"] -. manual only .-> raw["raw_spacenet2_data · download_raw_data_job"]
    raw -. "data/raw/<AOI>/ or Volume raw/<AOI>/" .-> snap["spacenet2_snapshot"]
    exp["Versioned experiment TOML"] --> snap
    snap --> staged["staged_dataset"]
    staged --> trained["trained_model"]
    exp --> trained
    staged --> val["validation_evaluation"]
    trained --> val
    val --> select["Review metrics & gallery"]
    select -. selection frozen .-> test["test_evaluation · evaluate_test_job (manual only)"]
    staged -. same snapshot .-> test
    trained -. selected checkpoint .-> test
```

- **`download_raw_data_job`** is manual-only and materializes `raw_spacenet2_data` — downloading requested SpaceNet 2 AOIs via concurrent `asyncio` HTTPS from public S3 (no AWS account required) or extracting the committed smoke fixture zip. It never runs implicitly during training.
- **`train_and_validate_job`** materializes `spacenet2_snapshot → staged_dataset → trained_model → validation_evaluation`. If a requested raw AOI is missing, `spacenet2_snapshot` fails fast instead of downloading implicitly. It never evaluates the test split.
- **`evaluate_test_job`** selects only `test_evaluation`. It has no schedule or sensor and must be launched manually once model and threshold selection are frozen. Because it consumes the materialized `staged_dataset` and `trained_model` assets, you do not need to copy timestamped run paths by hand.

## Compute composition (`ExecutionBackend` + `ComputeResource`)

```mermaid
flowchart TD
    assets["Dagster assets & jobs"] --> resource["ComputeResource"]
    resource --> proto["ExecutionBackend Protocol"]
    proto --> local["LocalBackend (CPU / MPS / CUDA)"]
    proto --> modal["ModalBackend (Modal Volume + CPU data prep + A10 GPU)"]
    local --> core["src/canopy/ (provider-neutral core)"]
    modal --> volume["Modal Volume (raw/<AOI>/ & datasets/<name>/)"]
    modal --> remote_cpu["modal.py CPU worker (download_raw_remote & prepare_remote)"]
    modal --> remote_gpu["modal.py GPU worker (train_remote & evaluate_remote)"]
    remote_cpu --> core
    remote_gpu --> core
```

Assets only call `compute.download_raw_data(...)`, `compute.prepare_dataset(...)`,
`compute.stage_dataset(...)`, `compute.train(...)`, and `compute.evaluate(...)`.
Adding a new backend (such as a two-node distributed AWS runner for
[issue #12](https://github.com/imharrisonking/canopy/issues/12)) means adding
one class implementing `ExecutionBackend` in `src/workflows/backends/` and
wiring it into `ComputeResource`, with no asset changes.

## Install and launch Dagster

Install the `workflows` extra (which includes `training`) from the repository
root, then start the local Dagster UI:

```sh
uv sync --extra workflows
uv run --extra workflows dagster dev
```

Open the printed local URL (default `http://127.0.0.1:3000`). Every TOML file in
`configs/experiments/` is automatically discovered as a **Dagster partition**
(for example `spacenet2-unet-baseline`, `spacenet2-unet-pilot-128`,
`spacenet2-unet-pilot-256`, `spacenet2-unet-smoke`). Select an experiment
partition in **Assets** or **Jobs → `train_and_validate_job`** and click
**Materialize** (or **Launch Run**). Materialization metadata (`snapshot_id`,
split counts, `git_revision`, `best_epoch`, `best_validation_iou`, `iou`,
`dice`, `precision`, `recall`, and artifact paths) is tracked per experiment.

## Running from the CLI

You can also execute a partitioned job directly from the terminal without
opening the UI:

```sh
uv run --extra workflows dagster job execute \
  -m workflows.definitions \
  -j train_and_validate_job \
  --tags '{"dagster/partition": "spacenet2-unet-smoke"}' \
  -c run-config.yaml
```

### Example run config (`train_and_validate_job`)

The selected partition chooses the experiment TOML automatically, including its
`dataset.name`, `dataset.aois`, `dataset.raw_source`, and `[compute].backend`
(`local` for `spacenet2-unet-smoke`, `modal` for `spacenet2-unet-baseline`,
pilots, and `unet-smoke`). Run `download_raw_data_job` first on a fresh clone to
populate `data/raw/` (locally) or `/mnt/canopy/raw/` (on Modal). You only need
to open Launchpad when overriding paths or temporarily switching backends:

```yaml
ops:
  spacenet2_snapshot:
    config:
      raw_dir: data/raw
      prepared_dir: data/prepared
      reuse_existing: true
      allow_heavy_local: false # set true to override RAM/disk guard for large local prep
  validation_evaluation:
    config:
      gallery_count: 16
      gallery_seed: 42
resources:
  compute:
    config:
      backend: local # optional override; defaults to [compute].backend in TOML
      device: cpu # optional override when backend is "local"
      runs_dir: runs
      volume_name: canopy-spacenet
      allow_heavy_local: false # set true to override CPU/RAM guard on LocalBackend
```

### Example run config (`evaluate_test_job`, manual only)

After reviewing validation metrics and freezing the model and threshold, launch
`evaluate_test_job` once from the Dagster UI Launchpad (or CLI) against the
materialized `staged_dataset` and `trained_model`:

```yaml
ops:
  test_evaluation:
    config:
      gallery_count: 16
      gallery_seed: 42
resources:
  compute:
    config:
      backend: local # match the backend used for training
      device: cpu
      runs_dir: runs
      volume_name: canopy-spacenet
      allow_heavy_local: false
```

## Modal backend behaviour

When `compute.backend` is set to `"modal"`:

1. `download_raw_data_job` (manual only) invokes `download_raw_remote` on a
   CPU-only Modal worker (4 CPUs, 16 GiB RAM, lightweight `CPU_IMAGE` without
   PyTorch/CUDA) to sync `PS-RGB/` and `geojson_buildings/` from public SpaceNet
   2 S3 HTTPS into `/mnt/canopy/raw/<AOI>/` on the `canopy-spacenet` Volume (or
   uploads the 10 MB committed smoke fixture into `/mnt/canopy/raw/paris-tiny/`).
2. `spacenet2_snapshot` checks `datasets/<dataset_name>/manifest.json` on the
   Volume first. If present and `reuse_existing` is true, it reuses the remote
   snapshot; otherwise it invokes `prepare_remote` on the CPU-only Modal worker
   to run `prepare_spacenet2_from_raw` directly against `/mnt/canopy/raw/` and
   commit the Volume. Only the lightweight `manifest.json` and `previews/` are
   downloaded into local `data/prepared/modal/<dataset_name>/` for inspection
   (kept separate from complete local snapshots under `data/prepared/<dataset_name>/`).
3. `staged_dataset` checks `datasets/<dataset_name>/manifest.json` on the
   `canopy-spacenet` Modal Volume. When `spacenet2_snapshot` prepared or reused
   the snapshot remotely on Modal, the `snapshot_id` already matches and upload
   is skipped (`uploaded=False`).
4. `trained_model` invokes `train_remote` on a Modal A10 GPU (using
   `modal.Image.uv_sync(extras=["training"])` so Dagster is never installed on
   the GPU worker) and downloads the finished run folder into local `runs/`.
5. `validation_evaluation` (and later `test_evaluation`) invokes
   `evaluate_remote` and downloads `metrics.json` and the prediction gallery
   pages into `runs/<run-id>/evaluation/<split>/`.

See [Cloud training](CLOUD_TRAINING.md) for Modal account setup, Volume
creation, spend guardrails, and standalone `modal run` usage.

## Adding a new execution backend

1. Create a new module under `src/workflows/backends/` implementing the
   `ExecutionBackend` methods: `download_raw_data()`, `prepare_dataset()`,
   `stage_dataset()`, `train()`, and `evaluate()`, returning `RawDataResult`,
   `PreparedSnapshot`, `StagedDataset`, `TrainingResult`, and `EvaluationResult`.
2. Add the backend literal and constructor branch to `ComputeResource` in
   `src/workflows/resources.py`.
3. Add offline unit tests in `tests/test_workflows.py` covering staging,
   training, and evaluation without external credentials.
