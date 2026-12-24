# Canopy workflows

Canopy provides a lightweight **`canopy-workflow` CLI** (`src/workflows/`)
built directly on top of a provider-neutral `ExecutionBackend` protocol
(`LocalBackend` and `ModalBackend`), keeping all geospatial, model, training,
and metric logic in `src/canopy/`. Core `canopy-geo` has zero workflow or Modal
dependencies or imports; cloud execution lives behind the optional `workflows`
extra.

## Workflow stages and held-out test boundary

```mermaid
flowchart LR
    s3["Public SpaceNet 2 S3 / smoke zip"] -. "manual: canopy-workflow download" .-> raw["data/raw/<AOI>/ or Volume raw/<AOI>/"]
    raw --> prep["Prepare / reuse snapshot"]
    exp["Versioned experiment TOML"] --> prep
    prep --> stage["Stage dataset"]
    stage --> train["Train model"]
    exp --> train
    stage --> val["Validation evaluation"]
    train --> val
    val --> select["Review metrics & gallery"]
    select -. "selection frozen (manual: evaluate-test --run)" .-> test["Held-out test evaluation"]
    stage -. same snapshot .-> test
    train -. selected checkpoint .-> test
```

- **`canopy-workflow download <experiment>`** is manual-only — downloading requested SpaceNet 2 AOIs via concurrent `asyncio` HTTPS from public S3 (no AWS account required) or extracting the committed smoke fixture zip. It never runs implicitly during `run`.
- **`canopy-workflow run <experiment>`** runs `prepare → stage → train → validation evaluation`. If a requested raw AOI is missing, preparation fails fast instead of downloading implicitly. It never evaluates the held-out test split.
- **`canopy-workflow evaluate-test <experiment> --run <path>`** is manual-only and requires an explicit local run directory or Modal Volume run path so a checkpoint is only evaluated on held-out test once model and threshold selection are frozen.

## Compute composition (`canopy-workflow` + `ExecutionBackend`)

```mermaid
flowchart TD
    cli["canopy-workflow CLI"] --> runner["Workflow Runner (runner.py)"]
    runner --> proto["ExecutionBackend Protocol"]
    proto --> local["LocalBackend (CPU / MPS / CUDA)"]
    proto --> modal["ModalBackend (Modal Volume + CPU data prep + A10 GPU)"]
    local --> core["src/canopy/ (provider-neutral core)"]
    modal --> volume["Modal Volume (raw/<AOI>/ & datasets/<name>/)"]
    modal --> remote_cpu["modal.py CPU worker (download_raw_remote, prepare_remote, run_pipeline_remote)"]
    modal --> remote_gpu["modal.py GPU worker (train_remote & evaluate_remote)"]
    remote_cpu --> core
    remote_gpu --> core
```

The runner only calls `download_raw_data(...)`, `prepare_dataset(...)`,
`stage_dataset(...)`, `train(...)`, `evaluate(...)`, and `benchmark(...)` on
the composed `ExecutionBackend`. Adding a new backend (such as a two-node
distributed AWS runner for [issue #12](https://github.com/imharrisonking/canopy/issues/12))
means adding one class implementing `ExecutionBackend` in
`src/workflows/backends/` and wiring it into `create_backend(...)` in
`src/workflows/runner.py`.

## Install and discover experiments

Install the `workflows` extra (which includes `training` and `modal`) from the
repository root, then list discovered experiments:

```sh
uv sync --locked --extra workflows
uv run --locked --extra workflows canopy-workflow list
```

Every TOML file in `configs/experiments/` is discovered automatically (for
example `spacenet2-unet-baseline`, `spacenet2-unet-pilot-128`,
`spacenet2-unet-pilot-256`, `spacenet2-unet-smoke`, `unet-smoke`). Each TOML
defines `dataset.name`, `dataset.aois`, `dataset.raw_source`, and optional
`[compute].backend` / `[compute].device` defaults, all overridable via CLI
flags.

## Running workflows from the CLI

### 1. Manual raw data download or smoke extraction

```sh
# Local smoke fixture extraction
uv run --locked --extra workflows canopy-workflow download spacenet2-unet-smoke

# Remote SpaceNet 2 S3 download onto the Modal Volume (CPU worker)
uv run --locked --extra workflows canopy-workflow download spacenet2-unet-baseline
```

### 2. Iterative prepare, train, and validation evaluation

```sh
# Local CPU smoke run
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-smoke

# Synchronous Modal GPU run (downloads finished artifacts into runs/)
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-pilot-128

# Detached end-to-end Modal pipeline (prepare -> train -> validation on Modal)
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-baseline --detach
```

When `--detach` is passed, `canopy-workflow run` submits `run_pipeline_remote`
on a lightweight CPU Modal coordinator (`prepare_remote` → `train_remote` →
`evaluate_remote(split="validation")`), prints the `run_id`, `modal app logs`
command, and `canopy-workflow sync` command, and exits immediately so the full
cloud pipeline finishes even if your terminal disconnects.

Common flags for `canopy-workflow run`:

- `--backend local|modal` and `--device cpu|mps|cuda`: override `[compute]` in TOML.
- `--run-id <id>`: supply a stable Modal invocation ID for starting or resuming.
- `--max-tiles <n>` and `--no-reuse-existing`: override dataset preparation defaults.
- `--gallery-count <n>` and `--gallery-seed <n>`: control prediction gallery sampling.
- `--allow-heavy-local`: explicitly bypass local host RAM/CPU/disk resource guards.

### 3. Syncing completed detached Modal runs

```sh
uv run --locked --extra workflows canopy-workflow sync runs/<run-id>
```

`sync` accepts either the parent invocation folder (`runs/<run-id>`) or a
specific run directory (`runs/<run-id>/<timestamp>-<experiment>`) and downloads
`run.json`, checkpoints, curves, metrics, and galleries into local `runs/`.

### 4. Manual held-out test evaluation

After reviewing validation metrics and freezing the checkpoint and threshold,
run `evaluate-test` once with an explicit `--run` path:

```sh
# Local run directory
uv run --locked --extra workflows canopy-workflow evaluate-test spacenet2-unet-smoke \
  --run runs/<timestamp>-spacenet2-unet-smoke

# Remote Modal Volume run path
uv run --locked --extra workflows canopy-workflow evaluate-test spacenet2-unet-baseline \
  --run runs/<run-id>/<timestamp>-spacenet2-unet-baseline
```

### 5. Single-GPU profiling and steady-state benchmarking

```sh
# Profile and benchmark a config on Modal A10 (3 repeats x 200 tiles + torch.profiler)
uv run --locked --extra workflows canopy-workflow benchmark \
  spacenet2-unet-opt-eager \
  --measure-tiles 200 \
  --warmup-steps 10 \
  --repeats 3 \
  --phase-steps 20
```

See [Single-GPU benchmarking](BENCHMARKING.md) for measurement conventions,
bottleneck evidence, and Modal A10 optimisation results.

## Modal backend behaviour

When the resolved backend is `modal`:

1. `download` (manual only) invokes `download_raw_remote` on a CPU-only Modal
   worker (4 CPUs, 16 GiB RAM, lightweight `CPU_IMAGE` without PyTorch/CUDA) to
   sync `PS-RGB/` and `geojson_buildings/` from public SpaceNet 2 S3 HTTPS into
   `/mnt/canopy/raw/<AOI>/` on the `canopy-spacenet` Volume (or uploads the
   committed 10 MB smoke fixture into `/mnt/canopy/raw/paris-tiny/`).
2. `run` checks `datasets/<dataset_name>/manifest.json` on the Volume first. If
   present and reuse is enabled, it reuses the remote snapshot; otherwise it
   invokes `prepare_remote` on the CPU-only Modal worker and commits the Volume.
   In synchronous mode, only the lightweight `manifest.json` and `previews/`
   are downloaded into local `data/prepared/modal/<dataset_name>/` (kept
   separate from complete local snapshots under `data/prepared/<dataset_name>/`).
3. `stage_dataset` verifies `datasets/<dataset_name>/manifest.json` on the
   Volume and skips upload (`uploaded=False`) when the remote `snapshot_id`
   already matches.
4. `train` invokes `train_remote` on a Modal A10 GPU (using
   `modal.Image.uv_sync(extras=["training"])`) and downloads the finished run
   folder into local `runs/` (or stays on the Volume until `sync` when using
   `--detach`).
5. Validation evaluation (and later manual `evaluate-test`) invokes
   `evaluate_remote` and downloads `metrics.json` and the prediction gallery
   pages into `runs/<run-id>/evaluation/<split>/`.

See [Cloud training](CLOUD_TRAINING.md) for Modal account setup, Volume
creation, spend guardrails, and standalone `modal run` usage.

## Adding a new execution backend

1. Create a new module under `src/workflows/backends/` implementing the
   `ExecutionBackend` methods: `download_raw_data()`, `prepare_dataset()`,
   `stage_dataset()`, `train()`, `evaluate()`, and `benchmark()`, returning
   `RawDataResult`, `PreparedSnapshot`, `StagedDataset`, `TrainingResult`,
   `EvaluationResult`, and `BenchmarkResult`.
2. Add the backend enum value in `src/workflows/backends/protocol.py` and the
   constructor branch in `create_backend()` in `src/workflows/runner.py`.
3. Add offline unit tests in `tests/test_workflows.py` covering staging,
   training, and evaluation without external credentials.
