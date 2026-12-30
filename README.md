# Canopy

Canopy prepares SpaceNet 2 satellite imagery and building labels, trains segmentation models, and is developing area-based solar PV screening. The current reproducible baseline and workflow status are documented in the [project manual](docs/CONTENTS.md), and step-by-step walkthroughs live under [tutorials](tutorials/README.md).

## Development setup

Use uv 0.13 or newer. The project uses Python 3.15; uv can install it if needed.

```sh
uv python install 3.15
uv sync --extra workflows
uv run python -c 'import canopy'
uv run ruff format --check .
uv run ruff check .
uv run --extra workflows pytest tests
uv build
```

The Python distribution is `canopy-geo` because `canopy` is already taken on PyPI. In Python, use `import canopy`.

- `src/canopy/`: reusable data preparation, training, evaluation, tiled GeoTIFF inference, and visualisation code (zero workflow or Modal dependencies).
- `src/workflows/`: lightweight `canopy-workflow` CLI, runner, and composed Local/Modal execution backends; see [`src/workflows/README.md`](src/workflows/README.md) and [Workflows](docs/WORKFLOWS.md).
- `configs/experiments/`: shared versioned experiment TOML files used by the `canopy` CLI, `canopy-workflow`, and Modal; see [`configs/experiments/README.md`](configs/experiments/README.md).
- `tests/`: package smoke test, unit tests, workflow tests, and real SpaceNet integration tests. CI uses the committed 10 MB fixture; no GPU or full dataset is required.
- `notebooks/`: future interactive inspection notebooks that use the same manifests and package code as the CLI.

Enable the repository's pre-commit hook once per clone:

```sh
git config --local core.hooksPath .githooks
```

The hook checks the working tree with Ruff formatting and linting, then runs pytest. GitHub Actions shows the same three checks as named steps on pull requests to `main` and pushes to `main`.

For interactive notebook work, launch JupyterLab from the repository root:

```sh
uv sync --extra notebooks
uv run --extra notebooks jupyter lab
```

## Prepare a SpaceNet 2 snapshot

`canopy prepare-spacenet2` pairs 3-band SpaceNet 2 RGB GeoTIFFs with their per-tile building GeoJSON by AOI and `img` index. It reprojects polygon labels to each image CRS, rasterizes masks on the exact image transform, preserves nodata as mask value `255`, and writes a portable snapshot containing images, source labels, masks, a SHA-256 manifest, a coordinate split map, an RGB-backed split map, and a label gallery. Each tile is assigned by its centroid to a projected spatial block, and complete blocks are stratified by building density across train, validation, and test. Pass `--config configs/experiments/<experiment>.toml` to use its `dataset.block_size_m`; an explicit `--block-size-m` overrides that value (default: 1000 m).

## Real SpaceNet smoke fixture

The repository includes four real Paris image/label pairs (about 9.8 MB compressed) in [`tests/fixtures/spacenet2/paris-tiny/smoke-data.zip`](tests/fixtures/spacenet2/paris-tiny/README.md). Their source URLs, SHA-256 checksums, attribution, and CC BY-SA 4.0 license are recorded alongside them. CI and local pytest use this fixture offline; tests do not fetch SpaceNet at runtime.

To inspect the prepared snapshot yourself without downloading the full archive, extract the fixture and run the CLI:

```sh
python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip \
  data/raw/paris-tiny
uv run canopy prepare-spacenet2 \
  --config configs/experiments/spacenet2-unet-smoke.toml
```

The four tiles cover three 5 km spatial blocks (one train, one test, two validation) and write the snapshot to `data/prepared/paris-tiny-smoke/`. They exercise real file pairing, reprojection, mask generation, spatial splitting, and saved visualizations; they are **not** enough for model evaluation.

## Prepare a larger SpaceNet 2 snapshot

SpaceNet 2's `PS-RGB/` imagery and `geojson_buildings/` labels for all four AOIs (`AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, `AOI_5_Khartoum`) are hosted publicly on `spacenet-dataset.s3.amazonaws.com` (CC BY-SA 4.0). Run the manual `canopy-workflow download <experiment>` command (or `modal run -m workflows.backends.modal --action download-raw --aois AOI_3_Paris`) to populate `data/raw/<AOI>/` locally or `/mnt/canopy/raw/<AOI>/` on the Modal Volume via concurrent `asyncio` HTTPS downloads — no AWS account or `awscli` required.

Once raw AOIs exist under `data/raw/<AOI>/`, prepare a single- or multi-AOI snapshot into `data/prepared/<dataset.name>/`:

```sh
uv run canopy prepare-spacenet2 \
  --config configs/experiments/spacenet2-unet-baseline.toml \
  --max-tiles 30
```

You can also pass repeatable `--aoi` flags (for example `--aoi AOI_3_Paris --aoi AOI_2_Vegas`) against `--raw-dir data/raw` to build one combined multi-AOI snapshot with independent per-AOI UTM spatial splits, or override inputs explicitly with `--images-dir` and `--labels-dir`. The RGB product folder may be named `PS-RGB` or `RGB-PanSharpen`; both SpaceNet naming conventions are recognized. `--max-tiles` limits the prepared snapshot after inputs are indexed. If source GeoJSON omits a legacy CRS declaration, Canopy treats it as WGS 84 longitude/latitude as specified by RFC 7946. Images must share a CRS and have exactly three bands. Rasterization uses the image CRS and grid; spatial blocks use a projected metre CRS, deriving AOI-local UTM when imagery is geographic. Missing raw AOIs, missing labels, ambiguous tile IDs, and CRS mismatches fail fast rather than silently falling back to background. Change the 1 km block size explicitly with `--block-size-m` if the AOI's tiling requires it.

Inspect `manifest.json`, `previews/split-map.png`, `previews/split-map-satellite.png`, and `previews/label-gallery.png` in the output snapshot. The manifest contains source checksums, relative artifact paths, and the spatial split. A labelled empty GeoJSON remains a valid all-background sample; a missing GeoJSON is an error. Review both split maps and the label gallery before treating a split as suitable for model benchmarking.

## Train and evaluate the SpaceNet 2 baseline

See [Training and evaluation](docs/TRAINING.md) for metric definitions, loss functions (`weighted_bce_with_logits` and `bce_dice`), example training curves, and prediction previews, [Model comparison](docs/MODEL_COMPARISON.md) for the controlled six-architecture SpaceNet 2 Paris comparison, #41 `bce_dice` upgrade, and #42 4-AOI multi-city scaling across Plain U-Net (`0.4967` Paris test IoU), EfficientNet-B0 (`0.6798`), SegFormer-B0 (`0.6913`, NC ref), ResNet-34 (`0.6918`), Swin-V2-Tiny (`0.7013`), and **ConvNeXt-Tiny (`0.7180` Paris WBCE → `0.7263` Paris BCE+Dice → `0.7330` Paris / `0.8003` 4-AOI BCE+Dice)**, and [Boundary targets](docs/BOUNDARY_TARGETS.md) for the controlled #7 instance-separation study (`canopy evaluate-instances`: `+3.52 pp` all-tile F1@0.50, `+4.55 pp` adjoining-tile F1@0.50, `-40.2%` merged GT buildings, `0.7321` Paris test semantic IoU).

Install the optional training dependency once:

```sh
uv sync --extra training
```

The checked-in [`configs/experiments/spacenet2-unet-baseline.toml`](configs/experiments/spacenet2-unet-baseline.toml) defines the four-level binary U-Net baseline, [`spacenet2-convnext-tiny-unet-bce-dice.toml`](configs/experiments/spacenet2-convnext-tiny-unet-bce-dice.toml) defines the single-city Paris ConvNeXt-Tiny recipe, and [`spacenet2-convnext-tiny-unet-all4-bce-dice.toml`](configs/experiments/spacenet2-convnext-tiny-unet-all4-bce-dice.toml) trains the same ConvNeXt-Tiny recipe across all four SpaceNet 2 AOIs (see [`configs/experiments/README.md`](configs/experiments/README.md) for creating new configs and enabling `bce_dice` or opt-in photometric/scale augmentations). Training runs on full-resolution RGB tiles, excludes nodata pixels (`255`) from loss and metrics, and selects `best_model.pt` by validation IoU (validation loss breaks ties). Each run records the resolved config, Git revision, snapshot ID, split counts, image resolution, device, hardware, software environment and per-epoch history. `latest_checkpoint.pt` separately includes model, optimizer, scheduler, and RNG resume state.

### Local CPU smoke check

For a one-epoch CPU workflow check on the bundled four-tile fixture, prepare the snapshot as above, then run:

```sh
uv run --extra training canopy train \
  --manifest data/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-smoke.toml \
  --device cpu
```

This verifies data loading, masked training, checkpoint writing and validation; it is **not** a model benchmark. The command prints a unique run directory named `<UTC-timestamp>-<experiment>` under `runs/`, containing `best_model.pt`, `latest_checkpoint.pt`, `history.jsonl`, and `training-curves.png`. Evaluate the selected model separately:

```sh
uv run --extra training canopy evaluate \
  --manifest data/prepared/paris-tiny-smoke/manifest.json \
  --checkpoint runs/<run-id>/best_model.pt \
  --device cpu \
  --split validation
```

Evaluation writes micro-aggregated foreground IoU, precision, recall and Dice over all observed pixels in the split—plus per-AOI micro breakdowns (`metrics_by_aoi`) for multi-AOI snapshots—alongside a prediction gallery with tile IDs and error overlays (default: a deterministic seeded mix of up to 12 foreground tiles and 4 empty controls). Pass `--tune-threshold` on `--split validation` to sweep thresholds (`0.10`–`0.90`) in a single pass and write `threshold-sweep.json`, or `--threshold <value>` to evaluate at a frozen validation-selected threshold. Pass `--gallery-count` or `--gallery-seed` to adjust the gallery without changing full-split metrics. Use `canopy compare` (or `modal run -m workflows.backends.modal --action compare`, passing `--allow-cross-snapshot` when comparing checkpoints trained on different snapshots) to evaluate multiple checkpoints on identical held-out tile IDs with per-AOI tables, comparable latency/memory benchmarks, and side-by-side disagreement grids. Use validation to select the model and threshold; evaluate `--split test` only once after selection is frozen.

Open `prediction-gallery-preview-01.jpg` first. Each 4800 × 4800 JPEG shows up to four tiles in four columns; the default 16-tile gallery has four pages. No combined prediction PNG is generated.

### Local host resource guards

To prevent low-memory or low-CPU machines from swap-thrashing or filling disk on accidental full-AOI local runs, `canopy prepare-spacenet2`, `canopy train`, and `canopy evaluate` run preflight checks before touching raster data or allocating models:

- Smoke-scale runs (such as the four-tile fixture and `spacenet2-unet-smoke.toml`) and CUDA/MPS runs proceed without interruption.
- Larger local preparations (`> 32` tiles) require at least 4 GiB available RAM and `max(2.5 × source size, 4 GiB)` free disk space.
- Larger local CPU training runs (`> 16` tiles, `> 2` epochs, or `base_channels > 8`) require at least 8 GiB available RAM and 4 CPUs; larger local CPU evaluations (`> 16` tiles) and very large CPU inference rasters (`> 4,000,000` pixels) require at least 4 GiB available RAM.
- Pass `--allow-heavy-local` on any of those `canopy` or `canopy-workflow` CLI subcommands to override a block intentionally, or run full experiments on Modal.

### Lightweight workflow CLI (`canopy-workflow`)

To run preparation, staging, training, and validation end-to-end (locally on CPU/GPU or remotely on Modal), install the `workflows` extra (which includes `training` and `modal`) and use `canopy-workflow`:

```sh
uv sync --locked --extra workflows
uv run --locked --extra workflows canopy-workflow list
```

Every TOML file in `configs/experiments/` is discovered automatically (`spacenet2-unet-baseline`, `spacenet2-unet-opt-eager`, `spacenet2-unet-pilot-128`, `spacenet2-unet-pilot-256`, `spacenet2-unet-smoke`, `unet-smoke`, plus single-GPU ablation configs):

- **`canopy-workflow download <experiment>` (manual only):** populates `data/raw/<AOI>/` (or `data/raw/paris-tiny/` for `raw_source = "smoke-fixture"`) locally, or downloads public SpaceNet 2 AOIs directly into `/mnt/canopy/raw/<AOI>/` on a CPU-only Modal worker when `[compute].backend = "modal"`.
- **`canopy-workflow run <experiment>`:** checks for an existing prepared snapshot under `data/prepared/<dataset.name>/` (or `/mnt/canopy/datasets/<dataset.name>/` on Modal), otherwise prepares from raw AOIs (failing fast if absent), runs training, and evaluates validation. Add `--detach` on Modal to run `prepare → train → validation` hands-free in the cloud, then pull finished artifacts with **`canopy-workflow sync runs/<run-id>`**.
- **`canopy-workflow benchmark <experiment>`:** profiles and benchmarks steady-state training throughput, peak GPU memory, synchronized per-phase latency, and `torch.profiler` operators locally or on Modal (also available provider-neutrally via `canopy benchmark`). See [Single-GPU benchmarking](docs/BENCHMARKING.md) for measurement conventions and Modal A10 results (`spacenet2-unet-opt-eager.toml`: **2.84×** throughput, **9.2 min** vs ~24 min 30-epoch wall-clock).
- **`canopy-workflow evaluate-test <experiment> --run <path>` (manual only):** evaluates the held-out test split once against an explicit local or Modal Volume run path after selection is frozen.

```sh
# Local CPU smoke workflow
uv run --locked --extra workflows canopy-workflow download spacenet2-unet-smoke
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-smoke

# Detached Modal GPU workflow + sync
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-baseline --detach
uv run --locked --extra workflows canopy-workflow sync runs/<run-id>
```

See [`src/workflows/README.md`](src/workflows/README.md) and [Workflows](docs/WORKFLOWS.md) for architecture diagrams, flags, and backend composition.

### Modal account and CLI setup

Cloud GPU runs use [Modal](https://modal.com/) through the [`src/workflows/backends/modal.py`](src/workflows/backends/modal.py) adapter (either via `canopy-workflow` or directly via `modal run`, calling the same Canopy training and evaluation functions as the local CLI). See the [cloud training plan](docs/CLOUD_TRAINING.md) for pricing, spend guardrails, and the EC2 alternative.

1. Create a Modal account, confirm your workspace, and set a monthly usage/spend limit in the Modal dashboard.
2. Install the `workflows` extra and authenticate the Modal CLI:

```sh
uv sync --extra workflows
uv run --extra workflows modal setup
```

3. Create the persistent version-2 Modal Volume once, then populate raw AOIs directly on Modal (or run `canopy-workflow download spacenet2-unet-baseline`):

```sh
uv run --extra workflows modal volume create canopy-spacenet --version=2
uv run --extra workflows modal run -m workflows.backends.modal \
  --action download-raw \
  --aois AOI_3_Paris
uv run --extra workflows modal run -m workflows.backends.modal \
  --action prepare \
  --dataset-name paris-full-1km \
  --aois AOI_3_Paris
```

### Run training on Modal

Commit your changes first (the adapter requires a clean Git checkout so the exact revision is recorded). Launch training on a Modal A10 GPU—add `--detach` so the run continues even if your terminal disconnects:

```sh
uv run --extra workflows modal run --detach -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-unet-baseline.toml \
  --run-id modal-paris-full-1km-baseline
```

Monitor a detached run or inspect completed logs and spend:

```sh
uv run --extra workflows modal app list
uv run --extra workflows modal app logs <APP_ID> -f
uv run --extra workflows modal billing summary
```

### Evaluate and inspect results

List the saved run folder in the Volume and run **validation** evaluation first:

```sh
uv run --extra workflows modal volume ls canopy-spacenet runs/modal-paris-full-1km-baseline

uv run --extra workflows modal run -m workflows.backends.modal \
  --action evaluate \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/modal-paris-full-1km-baseline/<RUN-FOLDER> \
  --split validation
```

Pass `--gallery-seed <N>` to sample a different set of 12 foreground + 4 empty tiles for visual inspection without retraining. Download the run artifacts locally (into the gitignored `runs/` directory) to inspect `run.json`, `history.jsonl`, `training-curves.png`, `evaluation/validation/metrics.json`, and the numbered JPEG pages alongside the metrics:

```sh
uv run --extra workflows modal volume get canopy-spacenet \
  runs/modal-paris-full-1km-baseline/<RUN-FOLDER> \
  runs/modal-paris-full-1km-results
```

`best_model.pt` stores the best validation weights; `latest_checkpoint.pt` stores optimizer and RNG state for resuming. Only run `--split test` once after model and threshold selection are frozen. Do not commit downloaded run artifacts.

## Local tiled GeoTIFF inference

Install the lightweight optional `inference` extra (`torch`, `torchvision`, `transformers`, and `safetensors`, no Modal or workflow deps):

```sh
uv sync --locked --extra inference
```

### Run the published 4-AOI model bundle

Download the reviewed 4-AOI `ConvNeXt-Tiny U-Net` weights-only bundle (`0.8003` held-out 4-AOI test IoU, `CC-BY-SA-4.0` weights bundle, `canopy-geo >= 0.7.0`; see [Model card](docs/MODEL_CARD.md)) from the [`v0.7.0` GitHub Release](https://github.com/imharrisonking/canopy/releases/tag/v0.7.0), verify its checksum, and run local CPU inference without any cloud credentials:

```sh
mkdir -p models
curl -fL -o models/canopy-convnext-v1.tar.gz \
  https://github.com/imharrisonking/canopy/releases/download/v0.7.0/canopy-convnext-v1.tar.gz
curl -fL -o models/SHA256SUMS.txt \
  https://github.com/imharrisonking/canopy/releases/download/v0.7.0/SHA256SUMS.txt
(cd models && sha256sum -c SHA256SUMS.txt)
tar -xzf models/canopy-convnext-v1.tar.gz -C models

uv run --locked python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip data/raw/paris-tiny
uv run --locked --extra inference canopy infer \
  --image data/raw/paris-tiny/PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif \
  --artifact models/canopy-convnext-v1 \
  --output-dir runs/infer-paris-img1648 \
  --device cpu \
  --min-area-m2 10
```

### Export a local training run

You can also export any completed training run into a portable weights-only `safetensors` bundle (with optional `--model-card`, `--notice-file`, and `--archive` flags), or pass a training run directory directly to `canopy infer`:

```sh
uv run --locked --extra inference canopy export-bundle \
  --run-dir runs/<run-id> \
  --output-dir models/paris-unet-baseline
```

Inference writes a georeferenced `mask.tif` (`0/1/255` in the source CRS), RFC 7946 `footprints.geojson` (`EPSG:4326` with metric `area_m2`, `mean_probability`, and `pixel_count`), `quicklook-overlay.png`, and `inference-metadata.json`. Pass `--regularize` (with optional `--regularize-tolerance-m`, default `0.5 m`) to simplify and orthogonalize predicted polygons in local UTM metres while preserving curved roofs and keeping `mask.tif` pixel-exact (`-92.9%` vertices, `-0.27%` area drift on held-out Paris test tiles). See [Local inference](docs/INFERENCE.md) for adapter details, tiling/overlap blending, polygon regularization benchmarks, Python API usage, observed CPU latency, and QGIS inspection instructions.

## Releases

[Release Please](https://github.com/googleapis/release-please) reads Conventional Commits on `main` and opens or updates a release PR with the changelog and version changes. Review and merge that PR to publish a `vMAJOR.MINOR.PATCH` tag and a [GitHub Release](https://github.com/imharrisonking/canopy/releases). This workflow publishes code releases to GitHub only and never publishes model checkpoints automatically; reviewed weights-only inference bundles and `SHA256SUMS.txt` are attached deliberately after evaluation (see [Model card](docs/MODEL_CARD.md)).

The workflow uses the repository's built-in token. GitHub's **Allow GitHub Actions to create and approve pull requests** setting must be enabled under **Settings → Actions → General** for it to open release PRs.
