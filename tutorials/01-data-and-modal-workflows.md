# Building Canopy: SpaceNet 2 Data Prep, Modal GPU Training, and Lightweight Workflows

Canopy starts with a concrete geospatial ML question: **given high-resolution RGB satellite imagery, can we segment building footprints accurately enough to estimate area-based solar PV potential downstream?**

Rather than jumping straight to model tuning in ad-hoc notebooks, we spent the first four releases (`v0.1.0` through `v0.4.0`, plus follow-up workflow hardening) building a reproducible, cloud-ready foundation:

1. **Provider-neutral geospatial & ML core** (`src/canopy/`) with zero workflow or cloud dependencies.
2. **Hashed SpaceNet 2 snapshots** with exact pixel-grid alignment and 1 km density-stratified spatial splits.
3. **A reproducible PyTorch U-Net baseline** verified on both local CPU smoke tests and a Modal NVIDIA A10 GPU.
4. **Host resource guards & a lightweight `canopy-workflow` CLI** (`src/workflows/`) with CPU-only Modal data-preparation workers and detached end-to-end Modal pipelines so constrained development machines never crash or store multi-gigabyte archives locally.

This tutorial walks through how those pieces fit together, why we made each design choice, and what the actual data previews and baseline results look like.

---

## Architecture at a Glance

A core design rule in Canopy is keeping **geospatial/ML logic** completely separate from **workflow invocation and cloud compute**. The same core functions run locally on CPU for CI smoke tests and remotely on Modal for full-AOI data prep and GPU training.

```mermaid
flowchart LR
    s3["Public SpaceNet 2 S3 (HTTPS)"] -. "manual: canopy-workflow download" .-> raw["Modal Volume raw/<AOI>/"]
    raw --> prep["CPU Modal Worker (prepare_remote)"]
    prep --> vol["Modal Volume datasets/<name>/"]
    vol -. "manifest.json + previews/ only" .-> local["Local Machine (inspect & review)"]
    vol --> train["GPU Modal Worker (A10 · train_remote)"]
    train --> eval["Validation Evaluation (metrics & gallery)"]
    eval -. "freeze checkpoint" .-> test["Manual Held-Out Test (evaluate-test --run)"]
```

Under the hood, the `canopy-workflow` CLI and its runner do not care whether an experiment runs on a local laptop or Modal — they talk to a typed `ExecutionBackend` protocol (`LocalBackend` vs `ModalBackend`) composed by a single factory (`create_backend`):

```mermaid
flowchart TD
    cli["canopy-workflow CLI"] --> runner["Workflow Runner (runner.py)"]
    runner --> proto["ExecutionBackend Protocol"]
    proto --> local["LocalBackend (CPU / MPS / CUDA)"]
    proto --> modal["ModalBackend (Volume + CPU & A10 GPU workers)"]
    local --> core["canopy core (data, models, training, evaluation)"]
    modal --> core
```

---

## Step 1: Turning Satellite Tiles and Polygons into Safe Snapshots

Satellite imagery (`PS-RGB` GeoTIFFs) and building labels (per-tile GeoJSON polygons) cannot simply be dumped into a generic image folder. Three geospatial failure modes break naive pipelines:

- **Coordinate misalignment:** SpaceNet 2 RGB GeoTIFFs are stored in geographic coordinates (`EPSG:4326`), while building GeoJSONs default to WGS 84 (`RFC 7946`) unless an explicit CRS is declared. Canopy reprojects polygons into each GeoTIFF's exact CRS and rasterizes onto the tile's affine transform using pixel-center inclusion.
- **Nodata masquerading as background:** Satellite scenes frequently contain black border wedges with no valid observations. Canopy preserves `255` (and the raster's `dataset_mask`) as **nodata** so training loss and evaluation IoU ignore unobserved pixels, keeping `0` strictly for observed background and `1` for buildings.
- **Spatial data leakage:** Randomly splitting nearby tiles lets a model memorize neighborhood rooftops across train and validation. Canopy derives the local UTM zone (for Paris, `EPSG:32631`), assigns each tile by its bounding-box centroid to a **1 km × 1 km grid block**, ranks blocks by building annotation density, and stratifies whole blocks across `train`, `validation`, and `test`.

### Inspecting a Prepared Snapshot (`paris-pilot-128`)

Every prepared snapshot generates a content-hashed `manifest.json` (`snapshot_id`) plus three QA figures before a single gradient step runs. Below are outputs from our 128-tile Paris 1 km pilot snapshot (`124e3cc318c0`):

- **Tiles:** 128 total (`90` train / `22` validation / `16` test) across `66` 1 km blocks (`46` train / `10` validation / `10` test), covering `3.3 km²` with `1,616` annotated building polygons.

![Paris 128-tile 1 km density-stratified spatial split backed by RGB imagery](images/paris-pilot-128-split-map-satellite.jpg)

Notice how adjacent tiles inside a single 1 km square share the same color (`green = train`, `amber = validation`, `red = test`) and mix dense central blocks with sparser outer blocks.

To verify mask alignment and nodata handling, Canopy also renders a label QA gallery comparing RGB imagery, rasterized masks, and overlays side by side:

![Three-tile excerpt from the paris-pilot-128 label QA gallery](images/paris-pilot-128-label-gallery-excerpt.jpg)

- **`img1817` (top):** A partial-nodata edge tile (`0` polygons). The black wedge is excluded via `dataset_mask` rather than counted as background.
- **`img100` & `img1082` (middle & bottom):** Residential Paris blocks (`27` and `29` building polygons) confirming tight alignment between red roof overlays and green rasterized masks.

---

## Step 2: Scaling Safely on a Small Machine (Resource Guards + Modal Remote Prep)

A practical snag showed up as soon as we switched to a lightweight development box (`2` vCPUs, `3.7 GiB` RAM, no GPU): preparing or training a full 1,148-tile SpaceNet AOI locally would exhaust RAM and thrash swap.

We solved this in two complementary layers:

1. **Preflight host resource guards (`src/canopy/resources.py`):** Before copying rasters, allocating a PyTorch model on CPU, or downloading multi-gigabyte archives, Canopy inspects available RAM, CPU count, and free disk space using Python standard-library primitives. Small 4-tile smoke checks (`spacenet2-unet-smoke.toml`) and GPU/MPS runs always proceed; heavy local CPU workloads fail fast unless explicitly overridden with `--allow-heavy-local`.
2. **Scalable `asyncio` S3 downloader + CPU-only Modal data preparation:** SpaceNet 2's `PS-RGB/` and `geojson_buildings/` folders are publicly readable over HTTPS on `spacenet-dataset.s3.amazonaws.com` (no AWS credentials or `awscli` required). We built an `asyncio` downloader using a keep-alive `HTTPSConnection` pool, exact byte-size verification, unique per-attempt temp files, and exponential-backoff retries.

When an experiment TOML sets `[compute].backend = "modal"`, both raw download and snapshot preparation execute remotely on a **CPU-only Modal container** against the persistent `canopy-spacenet` Volume — pulling only the lightweight `manifest.json` (`136 KiB`) and `previews/` back locally (or running the entire `prepare → train → validation` pipeline detached on Modal with `--detach` and pulling finished runs later with `canopy-workflow sync`):

```mermaid
sequenceDiagram
    participant Dev as Local Machine (canopy-workflow CLI)
    participant Vol as Modal Volume (canopy-spacenet)
    participant CPU as Modal CPU Worker (4 vCPU, 16 GiB)
    participant S3 as SpaceNet 2 Public S3 (HTTPS)

    Dev->>CPU: canopy-workflow download (manual)
    CPU->>S3: Asyncio concurrent GET (PS-RGB + geojson_buildings)
    S3-->>CPU: 2,296 files (2.72 GiB)
    CPU->>Vol: Commit /raw/AOI_3_Paris/
    Dev->>CPU: canopy-workflow run (or --detach)
    CPU->>Vol: Read /raw/AOI_3_Paris/, rasterize & split
    CPU->>Vol: Commit /datasets/paris-pilot-128/
    Vol-->>Dev: Sync manifest.json + previews/ (or finished run via sync)
```

### Observed Modal CPU Data-Prep Run (`AOI_3_Paris`)

Executing the Modal CPU worker functions (`download_raw_remote` and `prepare_remote`) for `spacenet2-unet-pilot-128`:

- **`download_raw_remote`:** Downloaded **2,296 files (`2.72 GiB`)** for `AOI_3_Paris` in **20.4 seconds** (`~137 MiB/s`, `1m 21s` end-to-end including initial container image build).
- **`prepare_remote`:** Built `datasets/paris-pilot-128` (`124e3cc318c0`) remotely in **7m 48s** and synced only `manifest.json` plus previews locally, leaving all GeoTIFFs and masks on the Modal Volume.

> **Why keep `download` and `evaluate-test` manual (and skip a heavy orchestrator)?**
> Iterative work runs `canopy-workflow run <experiment>` (`prepare → stage → train → validation evaluation`). Separating raw downloads prevents accidental multi-gigabyte fetches during training, and requiring an explicit `canopy-workflow evaluate-test <experiment> --run <path>` enforces held-out test discipline until a checkpoint and threshold are frozen. We initially prototyped a Dagster wrapper and retired it because ML experiments are append-only (`runs/<timestamp>-<experiment>/`), multiple experiments share the same prepared dataset snapshots, and a lightweight CLI with detached Modal execution gives the same backend abstraction without maintaining an orchestrator UI or ephemeral local state.

---

## Step 3: Reproducible U-Net Baseline on Modal A10

With the snapshot staged on `canopy-spacenet`, the GPU worker (`train_remote`) calls the exact same `train_model` engine used locally, committing `latest_checkpoint.pt` (optimizer + RNG state) to the Volume after every epoch and selecting `best_model.pt` strictly on validation IoU (with validation loss as tie-break).

### Full `AOI_3_Paris` 1 km Baseline Results

- **Snapshot:** `a8145f16dfbe` (`1,148` tiles: `802` train / `200` validation / `146` test across `66` × 1 km blocks)
- **Model & Training:** 4-level binary U-Net (`base_channels = 16`, ~1.96M parameters), `650 × 650` RGB inputs, `batch_size = 2`, AdamW (`lr = 1e-3`), positive-weighted masked BCE (`pos_weight = 10.0`), `30` epochs, threshold `0.5`
- **Hardware & Runtime:** Modal NVIDIA A10 (`2` vCPUs, `16 GiB` RAM), ~24 minutes wall-clock, peak CUDA memory `1.38 GiB` allocated / `1.76 GiB` reserved

| Split | Tiles | Foreground IoU | Dice (F1) | Precision | Recall | Weighted BCE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation** (epoch 28 selected) | 200 | **0.5099** | 0.6754 | 0.5740 | 0.8201 | 0.5020 |
| **Held-out Test** (evaluated once) | 146 | **0.4744** | 0.6435 | 0.5475 | 0.7805 | 0.5977 |

![Training loss and validation foreground metrics across 30 epochs](images/paris-1km-training-curves.png)

Training loss decreases steadily, while validation scores oscillate across epochs — which is why selecting `best_model.pt` at **epoch 28** rather than taking the final epoch matters. Positive class weighting (`10.0`) also favors **recall** (`0.82` val / `0.78` test) over **precision** (`0.57` val / `0.55` test), visible directly in the validation prediction gallery (`green = TP`, `red = FP`, `blue = FN`):

![Four validation tile predictions from the frozen Paris 1 km baseline](images/paris-1km-validation-examples.jpg)

Looking closely at the error overlays highlights both what already works and what to improve next:
- **Nodata masking works (`img1308`):** The black nodata region produces zero false positives.
- **Excess halo & merged buildings (`img1354`):** Dense blocks show green rooftop centers surrounded by red over-prediction halos, merging neighboring buildings into single blobs — acceptable for initial pixel overlap, but something we need to inspect carefully before deriving per-building solar PV capacity.

---

## Running This Workflow Yourself

```sh
# 1. Install dependencies & authenticate Modal
uv sync --locked --extra workflows
uv run --locked --extra workflows modal setup

# 2. Create the persistent v2 Modal Volume once in your workspace
uv run --locked --extra workflows modal volume create canopy-spacenet --version=2

# 3. Inspect discovered experiment configs
uv run --locked --extra workflows canopy-workflow list

# 4. Populate raw SpaceNet 2 AOIs on Modal (manual-only)
uv run --locked --extra workflows canopy-workflow download spacenet2-unet-pilot-128

# 5. Run prepare -> train -> validation evaluation (add --detach for hands-free cloud runs)
uv run --locked --extra workflows canopy-workflow run spacenet2-unet-pilot-128 --detach

# 6. Monitor logs and pull the finished run artifacts into local runs/
uv run --locked --extra workflows modal app logs canopy-spacenet-training
uv run --locked --extra workflows canopy-workflow sync runs/<run-id>

# 7. Only after freezing your checkpoint and threshold, evaluate held-out test once
uv run --locked --extra workflows canopy-workflow evaluate-test spacenet2-unet-pilot-128 \
  --run runs/<run-id>/<timestamp>-spacenet2-unet-pilot-128
```

For an offline local CPU smoke check without Modal credentials, run `download` and `run` with `spacenet2-unet-smoke` instead.

---

## What's Next

With the data pipeline, Modal workers, resource guards, and baseline metrics in place, the roadmap branches into two tracks:
- **Faster & stronger segmentation:** Profile single-GPU throughput and add mixed precision / `DataLoader` workers, then compare the plain U-Net against a pretrained ResNet-backed U-Net and compact SegFormer on the exact same `a8145f16dfbe` Paris split.
- **Downstream product slice:** Build tiled GeoTIFF CLI inference (writing georeferenced masks and GeoJSON footprints) followed by an area-based solar PV screening pilot comparing estimates on reference vs predicted footprints.

---

## Data Attribution

All satellite imagery and building footprint figures are derived from **SpaceNet 2 Building Detection v2** (`AOI_3_Paris`), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. arXiv:1807.01232 (`https://arxiv.org/abs/1807.01232`).
