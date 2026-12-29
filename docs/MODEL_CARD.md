# Model Card: Canopy ConvNeXt-Tiny U-Net (SpaceNet 2, 4 AOIs, v1)

This model card documents the reviewed public building-footprint segmentation bundle distributed for Canopy ([issue #13](https://github.com/imharrisonking/canopy/issues/13)).

## Model Summary

| Field | Value |
| --- | --- |
| **Bundle name** | `canopy-convnext-v1` |
| **GitHub Release** | [`v0.7.0`](https://github.com/imharrisonking/canopy/releases/tag/v0.7.0) (`canopy-convnext-v1.tar.gz` + `SHA256SUMS.txt`) |
| **Task** | Binary building-footprint semantic segmentation from high-resolution RGB satellite imagery |
| **Architecture** | `convnext_unet` (`torchvision` `convnext_tiny` encoder + progressive bilinear U-Net skip decoder) |
| **Parameters** | `31,940,225` (all FP32 in `model.safetensors`, `127,791,844` bytes / `121.87 MiB`) |
| **Weights format** | Weights-only `safetensors` (`model.safetensors`) |
| **Weights SHA-256** | `95d2430ae786fd0c6c6ff08f2fdd82f24a9822ae5e411fc1e909ab1835729db2` |
| **Archive checksum** | See `SHA256SUMS.txt` attached to the [`v0.7.0` GitHub Release](https://github.com/imharrisonking/canopy/releases/tag/v0.7.0) |
| **Config schema** | `inference-config.json` (`schema_version = 1`) |
| **Canopy compatibility** | `canopy-geo >= 0.7.0` with `inference` extra (`uv sync --locked --extra inference`) |
| **Weights bundle license** | Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`) |
| **Canopy code license** | MIT License |

## Versioned Inference Settings

All inference settings are recorded in `inference-config.json` and loaded automatically by `canopy infer` and `canopy.inference.predictor.FootprintPredictor` without network access (`load_pretrained=False`):

| Setting | Value | Notes |
| --- | --- | --- |
| `model.architecture` | `convnext_unet` | Progressive U-Net decoder over 4 ConvNeXt-Tiny feature stages |
| `model.backbone` | `convnext_tiny` | Instantiated offline from `torchvision` structure; trained weights loaded from `model.safetensors` |
| `model.in_channels` | `3` | Strictly validated against input GeoTIFF band count |
| `model.input_normalization` | `imagenet` | RGB channel standardization `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` applied inside `forward()` after scaling |
| `preprocessing.band_order` | `[1, 2, 3]` | 1-based raster band indices in RGB order |
| `preprocessing.image_scale` | `2047.0` | Divisor for 11-bit SpaceNet 2 `PS-RGB` imagery; override with `--image-scale` (for example `255.0`) only for verified 8-bit RGB imagery |
| `inference.threshold` | `0.45` | Validation-sweep optimum across all 4 AOIs (`0.50` achieves virtually identical IoU and is overridable via `--threshold`) |
| `inference.tile_size` | `650` | Matches native SpaceNet 2 `650 × 650` px (~0.3 m/px) training resolution |
| `inference.overlap` | `64` | Sliding-window overlap blended with a border-preserving 2D raised-cosine window |
| `inference.min_area_m2` | `0.0` | Default retains all polygonized components; pass `--min-area-m2 10` for roof-scale noise filtering |
| `provenance.input_resolution` | `[650, 650]` | Native training tile height and width in pixels |

## Dataset, Split, and Training Provenance

- **Source dataset:** SpaceNet 2 Building Detection v2 (`PS-RGB` 3-band pansharpened WorldView-3 imagery at ~0.3 m/px and `geojson_buildings` footprints) across all four official training AOIs: `AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, and `AOI_5_Khartoum`.
- **Prepared snapshot:** `spacenet2-all4-1km`, SHA-256 snapshot ID `3dca3c79267c3a810f535305ad0a9adc68e19965cb98d61d74811f9d38dd4d5c`.
- **Leakage-free spatial split:** Independent per-AOI 1 km projected UTM blocks, stratified by per-block building-pixel density (`seed = 42`, ~70% train / 15% validation / 15% test). The `AOI_3_Paris` train/validation/test tile assignments match Canopy's earlier single-city `paris-full-1km` snapshot (`a8145f16dfbe`) with zero differences.

| AOI | UTM Split CRS | Total Tiles | Train / Val / Test Tiles | Train / Val / Test 1 km Blocks | Bldg Pixel % (Train / Val / Test) |
| --- | --- | ---: | ---: | ---: | ---: |
| `AOI_2_Vegas` | `EPSG:32611` | 3,850 | 2,754 / 580 / 516 | 158 / 34 / 34 | 18.66 / 19.60 / 19.49% |
| `AOI_3_Paris` | `EPSG:32631` | 1,148 | 802 / 200 / 146 | 46 / 10 / 10 | 6.25 / 8.22 / 8.88% |
| `AOI_4_Shanghai` | `EPSG:32651` | 4,582 | 3,204 / 660 / 718 | 217 / 47 / 47 | 11.92 / 13.24 / 11.81% |
| `AOI_5_Khartoum` | `EPSG:32636` | 1,012 | 709 / 150 / 153 | 73 / 15 / 15 | 16.36 / 21.30 / 11.22% |
| **Total** | Per-AOI UTM | **10,592** | **7,469 / 1,590 / 1,533** | **494 / 106 / 106** | — |

- **Training run:** `20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice`
  - **Config:** [`configs/experiments/spacenet2-convnext-tiny-unet-all4-bce-dice.toml`](https://github.com/imharrisonking/canopy/blob/main/configs/experiments/spacenet2-convnext-tiny-unet-all4-bce-dice.toml)
  - **Git commit:** `9beb57fe0ccb01e4aefd639cdb99bf29dba00082`
  - **Initialization:** `torchvision` `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`
  - **Optimization:** 30 epochs, AdamW (`lr = 2e-4`, `weight_decay = 1e-2`, cosine decay with 2-epoch warmup), `batch_size = 4`, BF16 AMP, `channels_last`, `seed = 42`, geometric flip/90°-rotation augmentation (train split only)
  - **Loss:** Nodata-masked convex `bce_dice` (`0.5 * BCE + 0.5 * SoftDice`, `positive_weight = 1.0`, `nodata = 255` excluded)
  - **Selected checkpoint:** Epoch 30 (`best_model.pt`, selected strictly on validation foreground IoU). Optimizer-bearing resume checkpoints (`latest_checkpoint.pt`) are never distributed.
  - **Hardware / software:** NVIDIA A10 (Modal), Python `3.15.2`, PyTorch `2.15.0+cu132`, CUDA `13.2`.

## Evaluation Results

### Validation Selection and Threshold Sweep (1,590 tiles)

Checkpoint selection (epoch 30) and probability threshold selection (`0.10`–`0.90` in `0.05` steps) were performed exclusively on the 1,590-tile validation split before evaluating the held-out test split:

- **Validation IoU @ `0.45` (selected):** `0.7936` (`0.79363`, Dice `0.8849`, Precision `0.8753`, Recall `0.8948`)
- **Validation IoU @ `0.50` (default):** `0.7936` (`0.79357`, Δ `0.006 pp`; per-AOI val IoU: Vegas `0.8459`, Paris `0.7134`, Shanghai `0.7616`, Khartoum `0.7467`)

### Held-Out Test Results (1,533 tiles, evaluated once after freezing)

All pixel metrics are micro-aggregated over observed (non-nodata) pixels in snapshot `3dca3c79267c` (comparison run `comparisons/issue42-all4-test-comparison`, commit `6877858`). See [Model comparison](https://github.com/imharrisonking/canopy/blob/main/docs/MODEL_COMPARISON.md) for side-by-side galleries and six-architecture baselines.

| Held-Out Test AOI | Tiles | Test IoU @ `0.45` | Test Dice @ `0.45` | Precision @ `0.45` | Recall @ `0.45` | Test IoU @ `0.50` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AOI_2_Vegas` | 516 | **0.8528** | 0.9206 | 0.915 | 0.927 | 0.8530 |
| `AOI_3_Paris` | 146 | **0.7330** | 0.8459 | 0.850 | 0.842 | 0.7323 |
| `AOI_4_Shanghai` | 718 | **0.7744** | 0.8729 | 0.867 | 0.879 | 0.7743 |
| `AOI_5_Khartoum` | 153 | **0.6933** | 0.8189 | 0.790 | 0.850 | 0.6932 |
| **Overall 4-AOI micro** | **1,533** | **0.8003** | **0.8891** | **0.882** | **0.897** | **0.8003** |

### Observed Inference Latency and Memory

Measured in FP32 (`batch_size = 1`, `650 × 650` SpaceNet 2 tiles):

- **NVIDIA A10 GPU:** `19.1 ms/tile` median forward latency (`~52 tiles/s`), `379.8 MiB` peak allocated / `486.0 MiB` peak reserved VRAM.
- **Local CPU (2-vCPU Linux `x86_64`, `--device cpu`):** `~1.5 s/tile` forward latency; `~5.5–7.5 s` end-to-end `canopy infer` wall time including GeoTIFF writing, UTM area vectorization, RFC 7946 GeoJSON export, and quick-look PNG rendering.

## Known Failure Modes and Limitations

1. **Merged touching or terraced roofs:** Because this model predicts a single binary foreground class (`0` background vs `1` building), adjacent or terraced structures separated by narrow gaps (observed in dense Paris blocks and Khartoum mud-brick compounds) often merge into a single connected polygon. Aggregate roof area remains accurate, but per-building counts should be treated as connected-component counts until boundary/contact targets land ([issue #7](https://github.com/imharrisonking/canopy/issues/7)).
2. **Lower precision in arid/low-contrast settlements (`AOI_5_Khartoum`):** Khartoum represents 9.5% of training tiles and features sand-colored roofs that closely match unpaved alleys and courtyards, yielding `0.6933` test IoU (`0.790` precision, `0.850` recall).
3. **Off-nadir facade displacement and shadows:** On tall or oblique commercial structures (notably in Shanghai), predictions can include thin strips of visible sunlit building facades or miss heavily shaded roof corners.
4. **Unregularized pixel-staircase polygons by default:** The `v0.7.0` bundle defaults to raw pixel-grid polygonization to keep vector outputs raster-exact; pass `--regularize` (available in `canopy infer`, [issue #43](https://github.com/imharrisonking/canopy/issues/43)) for opt-in metric-UTM simplification and orthogonalization (`-92.9%` vertices, `-0.27%` area drift on held-out Paris test tiles).
5. **Domain and radiometric shift:** The model was trained exclusively on ~0.3 m/px 11-bit WorldView-3 `PS-RGB` tiles from four cities. Performance is not guaranteed on different spatial resolutions (e.g., 1 m aerial or 10 m Sentinel-2), 8-bit heavily tone-mapped basemaps without matching `--image-scale`, snow-covered scenes, dense informal settlements, or heavy cloud cover.
6. **Training-label boundary noise:** SpaceNet 2 contains occasional unlabelled buildings along AOI edges and active construction sites; visual audits confirm the model sometimes detects real structures missing from reference masks.
7. **Single random seed:** Training used a single seed (`42`); multi-seed variance has not been measured.

## Intended Use and Out-of-Scope Use

- **Intended use:** Local, offline generation of georeferenced building-footprint masks (`mask.tif`) and RFC 7946 polygons (`footprints.geojson`) from high-resolution (~0.3 m/px) RGB satellite GeoTIFFs for geospatial exploration, methodology benchmarks, and indicative area-based rooftop solar PV screening ([Solar PV screening](https://github.com/imharrisonking/canopy/blob/main/docs/core/SOLAR_PV.md)).
- **Out-of-scope use:** Not validated for legal cadastre or parcel-boundary determination, property taxation, structural engineering, emergency-response life-safety decisions, surveillance, or uncalibrated imagery from substantially coarser sensors.

## Compatibility and Usage

- **Compatible Canopy versions:** `canopy-geo >= 0.7.0` with the optional `inference` extra (`safetensors>=0.5`, `torch>=2.15`, `torchvision>=0.24`, `transformers>=5.0`, plus core `rasterio`, `numpy`, `matplotlib`, and `shapely` for `--regularize`).
- **Offline operation:** No AWS account, Modal credentials, or internet access is required at inference time. Checksum validation against `weights_sha256` runs automatically on every load.
- **Download and run instructions:** See [Local inference](https://github.com/imharrisonking/canopy/blob/main/docs/INFERENCE.md#published-model-bundle) and the [Canopy README](https://github.com/imharrisonking/canopy/blob/main/README.md#local-tiled-geotiff-inference).

## Licensing, Attribution, and Redistribution Terms

This release separates the Canopy software license from the trained weights bundle and third-party components:

1. **Trained model weights bundle (`CC-BY-SA-4.0`):** Because the weights are fine-tuned on SpaceNet 2 imagery and building annotations licensed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/), this distributed model bundle (`model.safetensors` and accompanying bundle metadata) is released under **CC BY-SA 4.0** to preserve attribution and ShareAlike compliance unambiguously. See `LICENSE-WEIGHTS.txt` and `THIRD_PARTY_NOTICES.md` included in the archive.
2. **SpaceNet 2 training dataset attribution (`CC-BY-SA-4.0`):**
   - SpaceNet Dataset by SpaceNet Partners ([SpaceNet 2: Building Detection v2](https://spacenet.ai/spacenet-buildings-dataset-v2/)), licensed under CC BY-SA 4.0.
   - Citation: Van Etten, A., Lindenbaum, D., & Bacastow, T. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. arXiv:1807.01232. https://arxiv.org/abs/1807.01232
3. **Pretrained encoder initialization (`BSD-3-Clause` + ImageNet-1K provenance):**
   - Fine-tuned from `torchvision`'s `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` weights, distributed by the PyTorch / TorchVision contributors under the **BSD-3-Clause** license (ConvNeXt architecture originally published under the MIT License by Meta Platforms, Inc.).
   - Those upstream weights were pretrained on ImageNet-1K; users redistributing or deploying derived weights in commercial settings should note ImageNet-1K's upstream dataset terms alongside TorchVision's BSD-3-Clause redistribution license.
4. **Canopy source code (`MIT`):** Canopy's codebase in this repository remains licensed under the [MIT License](https://github.com/imharrisonking/canopy/blob/main/LICENSE).
5. **Example imagery redistribution:** No satellite imagery is packaged inside the model bundle archive. To verify local inference offline, Canopy's repository includes a small attributed 4-tile Paris smoke fixture (`tests/fixtures/spacenet2/paris-tiny/smoke-data.zip`) under CC BY-SA 4.0 with full source URLs and SHA-256 checksums documented in [`tests/fixtures/spacenet2/paris-tiny/README.md`](https://github.com/imharrisonking/canopy/blob/main/tests/fixtures/spacenet2/paris-tiny/README.md).
