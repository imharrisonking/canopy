# Building Canopy: End-to-End Rooftop Segmentation (Data Prep, Modal GPU Training, and Local Inference)

Canopy starts with a concrete geospatial ML question: **given high-resolution RGB satellite imagery, can we segment building footprints accurately enough to estimate area-based solar PV potential downstream?**

Before scaling up to multi-city datasets or tuning heavier model architectures, we set out to complete **one full, reproducible end-to-end pass** through the CLI — from raw SpaceNet 2 satellite imagery all the way to georeferenced building footprint polygons produced offline on a local CPU:

1. **Provider-neutral geospatial & ML core** (`src/canopy/`) with zero workflow or cloud dependencies.
2. **Hashed SpaceNet 2 snapshots** with exact pixel-grid alignment and 1 km density-stratified spatial splits.
3. **A reproducible PyTorch U-Net baseline** trained and evaluated on a Modal NVIDIA A10 GPU via the lightweight `canopy-workflow` CLI (`src/workflows/`), with host resource guards and detached cloud pipelines so constrained development machines never crash or store multi-gigabyte archives locally.
4. **Offline tiled GeoTIFF inference** (`canopy export-bundle` + `canopy infer`) loading portable `safetensors` bundles or raw run directories through a clean adapter interface and outputting georeferenced masks, RFC 7946 GeoJSON footprints, and quick-look overlays on CPU with no cloud credentials.

This tutorial walks through how those four stages connect, why we made each design choice, and what the actual data previews, baseline metrics, and local inference outputs look like.

---

## Architecture at a Glance

A core design rule in Canopy is keeping **geospatial/ML logic** completely separate from **workflow invocation and cloud compute**. The same core functions run locally on CPU for CI smoke tests and offline GeoTIFF inference, and remotely on Modal for full-AOI data prep and GPU training.

```mermaid
flowchart LR
    s3["Public SpaceNet 2 S3 (HTTPS)"] -. "manual: canopy-workflow download" .-> raw["Modal Volume raw/<AOI>/"]
    raw --> prep["CPU Modal Worker (prepare_remote)"]
    prep --> vol["Modal Volume datasets/<name>/"]
    vol -. "manifest.json + previews/ only" .-> local["Local Machine (inspect & review)"]
    vol --> train["GPU Modal Worker (A10 · train_remote)"]
    train --> eval["Validation Evaluation (metrics & gallery)"]
    eval -. "freeze checkpoint" .-> test["Manual Held-Out Test (evaluate-test --run)"]
    train -. "canopy-workflow sync" .-> bundle["Portable Bundle (canopy export-bundle)"]
    bundle --> infer["Local CPU/GPU Inference (canopy infer)"]
    infer --> outputs["mask.tif + footprints.geojson + quicklook-overlay.png"]
```

Under the hood, the `canopy-workflow` CLI and its runner do not care whether training runs on a local laptop or Modal — they talk to a typed `ExecutionBackend` protocol (`LocalBackend` vs `ModalBackend`) composed by a single factory (`create_backend`):

```mermaid
flowchart TD
    cli["canopy-workflow CLI"] --> runner["Workflow Runner (runner.py)"]
    runner --> proto["ExecutionBackend Protocol"]
    proto --> local["LocalBackend (CPU / MPS / CUDA)"]
    proto --> modal["ModalBackend (Volume + CPU & A10 GPU workers)"]
    local --> core["canopy core (data, models, training, evaluation, inference)"]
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

1. **Preflight host resource guards (`src/canopy/resources.py`):** Before copying rasters, allocating a PyTorch model on CPU, or downloading multi-gigabyte archives, Canopy inspects available RAM, CPU count, and free disk space using Python standard-library primitives. Small 4-tile smoke checks (`spacenet2-unet-smoke.toml`), single-tile CPU inference (up to 4M pixels), and GPU/MPS runs always proceed; heavy local CPU workloads fail fast unless explicitly overridden with `--allow-heavy-local`.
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

## Step 4: Exporting a Portable Bundle and Running Offline Tiled GeoTIFF Inference

Training a model in the cloud is only half the story — downstream geospatial users need to point Canopy at any compatible RGB GeoTIFF on their own machine (without Modal credentials or training dependencies) and get back georeferenced masks and building footprint polygons.

We built `src/canopy/inference/` behind a lightweight optional **`inference`** extra (`torch` + `safetensors`, with `training` depending on `canopy-geo[inference]`) using three core design choices:

1. **Adapter pattern for model artifacts (`InferenceArtifactAdapter`):** `canopy infer` and `FootprintPredictor.from_artifact(...)` accept both raw Canopy training run directories (`runs/<run-id>/`) via `TrainingRunArtifactAdapter` and portable weights-only bundles (`model.safetensors` + versioned `inference-config.json` with SHA-256 digest verification) via `BundleArtifactAdapter`. `canopy export-bundle` converts any completed run into a portable 7.6 MB bundle ready for offline sharing.
2. **Sliding-window tiling with raised-cosine overlap blending:** Real GeoTIFFs can be much larger (or smaller) than a `650 × 650` training tile. Canopy slides `tile_size × tile_size` windows with `overlap` pixels, keeps outer raster borders at full weight `1.0`, and blends internal seams smoothly with a 2D raised-cosine ramp so buildings crossing window boundaries merge cleanly with no block edges. Input band count, CRS presence, and `image_scale` normalization are validated strictly, and raster nodata (`dataset_mask() == 0`) stays `255` in `mask.tif` (and `NaN` in optional `probabilities.tif`).
3. **Georeferenced raster + RFC 7946 GeoJSON vector outputs:** `mask.tif` stays on the input raster's exact CRS and affine grid for pixel-perfect GIS alignment, while `footprints.geojson` polygonizes `mask == 1`, computes metric `area_m2` in the local UTM zone (`EPSG:32631` for Paris) alongside `mean_probability` and `pixel_count`, filters tiny specks via `--min-area-m2`, and reprojects to standard `EPSG:4326`.

```mermaid
flowchart LR
    artifact["Bundle (model.safetensors) or Run Dir"] --> adapter["InferenceArtifactAdapter"]
    tif["Input 3-band GeoTIFF"] --> tile["Tiled Inference (raised-cosine overlap blend)"]
    adapter --> tile
    tile --> mask["mask.tif (source CRS · 0/1/255)"]
    tile --> prob["probabilities.tif (optional float32)"]
    tile --> vec["Polygonize + UTM area_m2 + min-area filter"]
    vec --> geojson["footprints.geojson (RFC 7946 EPSG:4326)"]
    mask --> png["quicklook-overlay.png (RGB + mask + outlines)"]
```

### Observed Local CPU Inference Results (`AOI_3_Paris` Baseline)

After pulling the completed Paris baseline (`20261211T111516.687867Z-spacenet2-unet-baseline`, epoch 28) with `canopy-workflow sync` and exporting it to a 7.6 MB `safetensors` bundle, we ran `canopy infer --device cpu --min-area-m2 10` offline on our 2-vCPU Linux `x86_64` host:

| Tile (`650 × 650` `PS-RGB`) | Windowing | Windows | Retained Polygons (`>= 10 m²`) | Total Building Area | End-to-End CPU Latency |
| --- | --- | ---: | ---: | ---: | ---: |
| `AOI_3_Paris_img300` | `tile_size=650, overlap=64` | 1 | 23 | 6,900.7 m² | **6.84 s** |
| `AOI_3_Paris_img1648` | `tile_size=650, overlap=64` | 1 | 23 | 5,620.3 m² | **7.60 s** |
| `AOI_3_Paris_img1648` | `tile_size=320, overlap=64` | 9 | 23 | 5,532.8 m² | **8.30 s** |

![Paris baseline quick-look inference overlay on AOI_3_Paris_img1648](images/paris-baseline-inference-quicklook.jpg)

Notice two useful takeaways straight from the quick-look overlay and table:
- **Seamless multi-window tiling:** Running `img1648` across 9 overlapping `320 × 320` windows detects the exact same **23 polygons** within 1.6% total area (`5,532.8 m²` vs `5,620.3 m²`) and zero visible seam lines.
- **Clear visual cue for semantic merging:** Individual detached houses in the upper half of `img1648` trace cleanly into separate polygons, while closely spaced terraced houses in the lower-right block merge into connected polygons — confirming why pixel-area totals work well today while per-building counting will benefit from stronger models and boundary-aware targets later.

---

## Running This Full End-to-End Workflow Yourself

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

# 8. Extract the committed 4-tile Paris fixture locally, export the synced run to a
#    portable safetensors bundle, and run local CPU GeoTIFF inference
python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip data/raw/paris-tiny

uv run --locked --extra inference canopy export-bundle \
  --run-dir runs/<run-id>/<timestamp>-spacenet2-unet-pilot-128 \
  --output-dir models/paris-unet

uv run --locked --extra inference canopy infer \
  --image data/raw/paris-tiny/PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif \
  --artifact models/paris-unet \
  --output-dir runs/infer-paris-img1648 \
  --device cpu \
  --min-area-m2 10
```

For an offline local CPU smoke check without Modal credentials, run `download` and `run` with `spacenet2-unet-smoke` and then pass the local run directory directly to `canopy export-bundle` and `canopy infer`.

---

## What's Next

With the full end-to-end rooftop segmentation pipeline verified from raw SpaceNet 2 imagery to offline GeoTIFF footprint polygons, the next stages build directly on this foundation:
- **Larger multi-AOI training & throughput profiling:** Profile single-GPU training (mixed precision / `DataLoader` workers) so multi-city runs across Vegas, Paris, Shanghai, and Khartoum train quickly and cost-effectively, then benchmark stronger backbones (pretrained ResNet-backed U-Net and compact SegFormer) on the exact same frozen splits.
- **Published release bundle & solar PV screening:** Package the selected model as a reviewed GitHub Release `safetensors` bundle, then feed predicted and reference building footprints into area-based solar PV screening to measure how segmentation accuracy translates into kWp and annual kWh estimates.

---

## Data Attribution

All satellite imagery and building footprint figures are derived from **SpaceNet 2 Building Detection v2** (`AOI_3_Paris`), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. arXiv:1807.01232 (`https://arxiv.org/abs/1807.01232`).
