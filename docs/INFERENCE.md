# Local tiled GeoTIFF inference

Canopy runs local building-footprint inference on georeferenced RGB GeoTIFFs
with no cloud credentials or hosted endpoint via `canopy infer` or the Python
API in `src/canopy/inference/`.

## Install inference dependencies

External consumers who only need inference can install the lightweight
`inference` extra (PyTorch, `torchvision`, `transformers`, and `safetensors`,
without Modal or notebook tools):

```sh
uv sync --locked --extra inference
```

## Published model bundle

The reviewed 4-AOI `ConvNeXt-Tiny U-Net (BCE+Dice)` building-footprint model
(`0.8003` held-out 4-AOI test IoU across Vegas, Paris, Shanghai, and Khartoum;
`0.7330` on Paris; `threshold = 0.45`; `canopy-geo >= 0.7.0`; `CC-BY-SA-4.0`
weights bundle) is published as an asset of the
[`v0.7.0` GitHub Release](https://github.com/imharrisonking/canopy/releases/tag/v0.7.0).
Full provenance, per-city metrics, failure modes, and third-party licensing are
documented in the [Model card](MODEL_CARD.md) (also included as `MODEL_CARD.md`
inside the archive).

Download, verify the SHA-256 checksum, extract, and run offline CPU inference
on the committed SpaceNet 2 Paris smoke tile with no AWS account or cloud
credentials:

```sh
# 1. Download the reviewed bundle archive and checksum file from Release v0.7.0
mkdir -p models
curl -fL -o models/canopy-convnext-v1.tar.gz \
  https://github.com/imharrisonking/canopy/releases/download/v0.7.0/canopy-convnext-v1.tar.gz
curl -fL -o models/SHA256SUMS.txt \
  https://github.com/imharrisonking/canopy/releases/download/v0.7.0/SHA256SUMS.txt

# 2. Verify archive integrity (expected: 5abdd40aa59c8a0750c73cd99b8203d1d889b4da7555e7884047920a7d700885)
(cd models && sha256sum -c SHA256SUMS.txt)   # macOS: shasum -a 256 -c SHA256SUMS.txt

# 3. Extract the portable bundle (model.safetensors, inference-config.json, MODEL_CARD.md, notices)
tar -xzf models/canopy-convnext-v1.tar.gz -C models

# 4. Extract the attributed Paris smoke fixture and run local CPU inference
uv run --locked python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip data/raw/paris-tiny
uv run --locked --extra inference canopy infer \
  --image data/raw/paris-tiny/PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif \
  --artifact models/canopy-convnext-v1 \
  --output-dir runs/infer-paris-img1648 \
  --device cpu \
  --min-area-m2 10
```

| Release asset (`v0.7.0`) | Size | SHA-256 |
| --- | ---: | --- |
| `canopy-convnext-v1.tar.gz` | `113.06 MiB` (`118,550,093 B`) | `5abdd40aa59c8a0750c73cd99b8203d1d889b4da7555e7884047920a7d700885` |
| `model.safetensors` (inside archive, verified automatically on load) | `121.87 MiB` (`127,791,844 B`) | `95d2430ae786fd0c6c6ff08f2fdd82f24a9822ae5e411fc1e909ab1835729db2` |

## Model artifact adapters

Inference loads models through the `InferenceArtifactAdapter` protocol in
`src/canopy/inference/adapters.py`, supporting two local layouts out of the box:

1. **Portable weights-only bundle (`BundleArtifactAdapter`):** A directory
   containing `model.safetensors` and a versioned `inference-config.json`
   (`schema_version = 1`, recording architecture—`unet`, `resnet_unet`,
   `efficientnet_unet`, `convnext_unet`, `swin_unet`, or `segformer`—backbone/normalization settings, band order, `image_scale`,
   threshold, default tiling settings, provenance, and `weights_sha256`).
   Checksum verification runs automatically on load, and pretrained backbones
   are instantiated offline (`load_pretrained=False`) with zero network calls.
   This contract bridges local inference directly to GitHub Release packaging in
   [issue #13](https://github.com/imharrisonking/canopy/issues/13).
2. **Canopy training run directory (`TrainingRunArtifactAdapter`):** A local
   run folder (`runs/<run-id>/`) containing `best_model.pt` and
   `resolved-config.json` (plus optional `run.json` and `best_model.json`), or
   a direct path to `best_model.pt` inside that folder. Optimizer-bearing
   resume checkpoints (`latest_checkpoint.pt`) are rejected explicitly.

Convert any completed training run into a portable `safetensors` bundle
(optionally copying a model card and notice files and packaging a deterministic
`.tar.gz` + `SHA256SUMS.txt` release archive):

```sh
uv run --locked --extra inference canopy export-bundle \
  --run-dir runs/<run-id> \
  --output-dir models/canopy-convnext-v1 \
  --threshold 0.45 \
  --model-card docs/MODEL_CARD.md \
  --notice-file docs/notices/LICENSE-WEIGHTS.txt \
  --notice-file docs/notices/THIRD_PARTY_NOTICES.md \
  --archive models/release/canopy-convnext-v1.tar.gz
```

## Input, tiling, nodata, and CRS conventions

| Concern | Convention |
| --- | --- |
| **Band count & order** | Strictly validated against `in_channels` and `band_order` (default 3-band RGB `[1, 2, 3]`). GeoTIFFs without a CRS or with mismatched band counts fail fast. |
| **Normalization** | Pixel values are cast to `float32`, nodata pixels are zeroed prior to scaling, and observed pixels are divided by `image_scale` (`2047.0` for 11-bit SpaceNet 2 `PS-RGB`). Override explicitly with `--image-scale` when needed; no silent auto-scaling is performed. |
| **Input resolution & memory** | The Paris baseline was trained on `650 × 650` SpaceNet 2 `PS-RGB` tiles (~0.3 m/px). Sliding windows bound model activation and GPU memory, but full-raster float32 probability/weight accumulators and masks stay in host RAM (~14 bytes/pixel across accumulators and masks, so a `10,000 × 10,000` mosaic needs ~1.4 GiB and `30,000 × 30,000` needs >12 GiB even on CUDA). Inputs smaller than 16 px are edge-padded and cropped back to exact dimensions. On CPU, rasters over `4,000,000` pixels require `>= 4 GiB` available RAM unless `--allow-heavy-local` is passed. |
| **Tiling & overlap blending** | Sliding windows of `tile_size × tile_size` (default `650`) with `overlap` pixels (default `64`) anchor the final window to the raster edge. Internal overlap seams use a 2D raised-cosine blend window while outer raster borders keep weight `1.0`, eliminating hard seam discontinuities across window boundaries. |
| **Threshold** | Foreground probability threshold defaults to the artifact's saved validation threshold (`0.45` for the published 4-AOI `ConvNeXt-Tiny` bundle; `0.5` for the Paris baseline), overridable via `--threshold`. |
| **Nodata** | Pixels where `rasterio` `dataset_mask() == 0` are preserved as `255` in `mask.tif` (`0` background, `1` building, `255` nodata) and `NaN` in optional `probabilities.tif`. |
| **Output CRS & vectors** | `mask.tif` (uint8, DEFLATE) and optional `probabilities.tif` (float32, DEFLATE) stay on the **exact input CRS, affine transform, and grid**. `footprints.geojson` is written in RFC 7946 **`EPSG:4326`** with per-polygon `area_m2` always measured in the **local UTM zone** (avoiding Web Mercator `EPSG:3857` area distortion), plus `mean_probability` and `pixel_count`. |
| **Polygon regularization** | Opt-in via `--regularize` (or `regularize_polygons: true` in bundle config). Runs in the **local UTM zone** (topology-preserving Douglas–Peucker simplification + 4-fold dominant-angle orthogonalization with graceful fallback for circular/curved roofs), computes `area_m2` from the final metric polygon, enforces valid RFC 7946 rings, and leaves `mask.tif` pixel-exact. |
| **Area noise filtering** | `--min-area-m2` filters small polygons out of `footprints.geojson` while keeping `mask.tif` pixel-exact. |

> **Semantic mask merging caveat:** Because the baseline is a binary foreground
> segmentation model (`0` vs `1`), adjacent or terraced buildings whose predicted
> masks touch are polygonized into a single connected footprint. Keep this in
> mind when counting individual roofs; instance separation via boundary targets
> is tracked in [issue #7](https://github.com/imharrisonking/canopy/issues/7).

## Optional polygon regularization (`--regularize`)

Raw raster-to-vector polygonization (`rasterio.features.shapes`) traces every
pixel edge, producing staircased footprints with >100 redundant vertices even
when the underlying mask is clean. Passing `--regularize` to `canopy infer` (or
baking `--regularize` into a bundle with `canopy export-bundle`) activates an
opt-in metric-UTM post-processing pass in
`src/canopy/inference/regularize.py` while leaving `mask.tif` pixel-exact:

```sh
uv run --locked --extra inference canopy infer \
  --image data/raw/paris-tiny/PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif \
  --artifact models/canopy-convnext-v1 \
  --output-dir runs/infer-paris-img1648-reg \
  --device cpu \
  --min-area-m2 10 \
  --regularize \
  --regularize-tolerance-m 0.5
```

Pass `--no-regularize` on `canopy infer` to override a bundle that enables
regularization by default. Existing `v0.7.0` bundles omit `regularize_polygons`
in `inference-config.json` and remain unregularized unless `--regularize` is
passed.

### How it works and what each parameter means

Each extracted polygon (exterior ring and any interior courtyard holes) is
projected into the tile's local UTM metre CRS and processed with a validated
`PolygonRegularizationConfig`:

1. **Topology-preserving Douglas–Peucker simplification (`simplify_tolerance_m`, default `0.5` m):**
   Collapses pixel-grid staircasing up to the maximum perpendicular deviation
   in metres without creating self-intersections. On ~0.3 m/px WorldView-3
   imagery, `0.5 m` (~1.5 pixels) removes single-pixel staircasing while
   retaining real architectural recesses; it also sets the step-merge threshold
   for consecutive parallel wall segments.
2. **Rectilinearity check (`min_rectilinear_concentration = 0.45`, `min_rectilinear_perimeter_fraction = 0.65`):**
   Computes the edge-length-weighted 4-fold circular resultant `R4 = |Σ L_i exp(i 4 α_i)| / Σ L_i`
   (which equals `1.0` for exact orthogonal shapes and approaches `0.0` for
   circles, domes, triangles, and regular `n`-gons with `n >= 5`) and the
   fraction of perimeter aligned within `angle_snap_tolerance_deg` (default
   `15°`) of the dominant orthogonal axes (`θ`, `θ + 90°`). Curved or circular
   roofs (such as domes) fall back gracefully to the smooth topology-preserving
   simplified polygon instead of being distorted into boxes.
3. **Dominant-angle orthogonalization & diagonal preservation (`angle_snap_tolerance_deg = 15.0°`):**
   Rotates rectilinear rings around their centroid into the dominant frame,
   snaps near-axis edges to exact horizontal/vertical lines, closes tiny
   Douglas–Peucker / raster corner-cut bevels into sharp 90° corners, preserves
   longer diagonal wings/chamfers angled beyond `±15°`, and subtracts
   regularized courtyard holes cleanly.
4. **Validity, fidelity, and RFC 7946 guards (`min_fidelity_iou = 0.70`, `max_area_drift_fraction = 0.25`):**
   Rejects any orthogonalized candidate that breaks validity, drifts in area
   beyond 25%, or drops below `0.70` IoU against the raw metric polygon,
   falling back to the valid simplified polygon. Final `area_m2` is measured on
   the regularized metric polygon, and `EPSG:4326` output rings are repaired
   and RFC 7946 oriented (CCW exterior, CW holes) after coordinate rounding.
   When regularization is active, `quicklook-overlay.png` draws the crisp
   vector polygon outlines over the pixel-exact green raster mask fill.

### Held-out Paris quantitative benchmark (`a8145f16dfbe`)

Evaluated across all **146 held-out `AOI_3_Paris` test tiles** (snapshot
`a8145f16dfbe`, `canopy-convnext-v1` `v0.7.0`, `threshold = 0.45`, local 2-vCPU
Linux `x86_64` host for vectorization timing):

| Setting (`min_area_m2 = 0.0`) | IoU vs Raw Mask | IoU vs SpaceNet Ref (Δ) | Total Area Drift | Mean / Median Vertices (Δ) | GeoJSON Size, 146 Tiles (Δ) | CPU Post-Proc ms/tile (Overhead) | Invalid / Winding Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw pixel-grid (`--no-regularize`) | `1.0000` | `0.7330` (`+0.00 pp`) | `0.00%` | `137.5 / 114` (—) | `24.96 MB` (—) | `34.6 ms` (—) | `1 / 0` |
| Regularized (`0.3 m`) | `0.9747` | `0.7296` (`-0.34 pp`) | `+0.30%` | `15.6 / 13` (`-88.6%`) | `3.34 MB` (`-86.6%`) | `46.8 ms` (`+12.2 ms`) | `0 / 0` |
| **Regularized (`0.5 m`, default)** | **`0.9577`** | **`0.7276` (`-0.54 pp`)** | **`-0.27%`** | **`9.8 / 8` (`-92.9%`)** | **`2.39 MB` (`-90.4%`)** | **`65.3 ms` (`+30.7 ms`)** | **`0 / 0`** |
| Regularized (`0.75 m`) | `0.9344` | `0.7221` (`-1.09 pp`) | `-1.95%` | `7.4 / 6` (`-94.6%`) | `2.00 MB` (`-92.0%`) | `54.2 ms` (`+19.7 ms`) | `0 / 0` |

- With roof-scale noise filtering (`min_area_m2 = 10.0`), `0.5 m` regularization
  tracks the same trade-off: `0.9556` IoU vs raw mask, `0.7272` (`-0.56 pp`) vs
  SpaceNet reference, `-0.26%` area drift, `149.5 / 122` → `10.4 / 9` vertices
  (`-93.1%`), `24.58 MB` → `2.25 MB` GeoJSON (`-90.9%`), `+35.0 ms/tile` mean
  CPU overhead, and `0` invalid geometries or RFC 7946 winding errors across
  all `1,864` retained polygons (fixing the `1` invalid self-touching raw
  component produced by 8-connected raster tracing).
- `0.5 m` is the clear default sweet spot: `0.75 m` gains only `1.7 pp` more
  vertex reduction while multiplying area drift 7× (`-0.27%` → `-1.95%`) and
  doubling reference IoU loss (`-0.54 pp` → `-1.09 pp`).
- On `AOI_3_Paris_img997`, the large circular white dome roof (`1,219 m²`)
  falls back gracefully to smooth simplification (`314` → `19` vertices,
  `+0.10%` area drift) rather than being squared off, while neighboring
  rectilinear blocks orthogonalize cleanly.

![Before and after polygon regularization on held-out Paris test tiles img997, img689, and img600](images/paris-regularization-comparison.jpg)

Side-by-side crops comparing raw pixel-grid polygons (middle, yellow outlines
with red vertex markers) against `0.5 m` regularized footprints (right, green
outlines with red vertices) on held-out SpaceNet 2 Paris test tiles
(`a8145f16dfbe`, `canopy-convnext-v1` `v0.7.0`, `threshold = 0.45`,
`min_area_m2 = 10`). Top: `AOI_3_Paris_img997` preserves the circular white
dome roof smoothly (`314 → 19` vertices) while straightening adjacent
rectilinear wings. Middle & bottom: `AOI_3_Paris_img689` (`-95.6%` vertices)
and `AOI_3_Paris_img600` (`-92.9%` vertices) collapse dense staircasing into
clean rotated rooflines. Derived from SpaceNet 2 `AOI_3_Paris` imagery, CC
BY-SA 4.0 (Van Etten, Lindenbaum & Bacastow, 2018,
`https://arxiv.org/abs/1807.01232`).

## Reproducible CLI example and observed CPU latency

Using the completed Paris 1 km baseline (`20261211T111516.687867Z-spacenet2-unet-baseline`,
epoch 28, snapshot `a8145f16dfbe`, 1.96M-parameter U-Net exported to a 7.6 MB
`safetensors` bundle) on a real `650 × 650` Paris `PS-RGB` tile from the
committed smoke fixture:

```sh
# 1. Extract the committed 4-tile Paris fixture
python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip data/raw/paris-tiny

# 2. Export the synced training run (from `canopy-workflow sync runs/modal-paris-full-1km-baseline`)
uv run --locked --extra inference canopy export-bundle \
  --run-dir runs/modal-paris-full-1km-baseline/20261211T111516.687867Z-spacenet2-unet-baseline \
  --output-dir models/paris-unet-baseline

# 3. Run local CPU inference (no cloud credentials required)
uv run --locked --extra inference canopy infer \
  --image data/raw/paris-tiny/PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif \
  --artifact models/paris-unet-baseline \
  --output-dir runs/infer-paris-img1648 \
  --device cpu \
  --min-area-m2 10 \
  --save-probabilities
```

Observed end-to-end CPU latency (including model inference, GeoTIFF writing,
UTM area calculation, GeoJSON export, and quick-look PNG rendering) on a 2-vCPU
Linux `x86_64` host (`--device cpu`, 1.96M-parameter U-Net, `650 × 650` GeoTIFF):

| Tile | Windowing | Windows | Retained Polygons (`>= 10 m²`) | Total Area | End-to-End CPU Latency |
| --- | --- | ---: | ---: | ---: | ---: |
| `AOI_3_Paris_img300` | `tile_size=650, overlap=64` | 1 | 23 | 6,900.7 m² | **6.84 s** |
| `AOI_3_Paris_img1648` | `tile_size=650, overlap=64` | 1 | 23 | 5,620.3 m² | **7.60 s** |
| `AOI_3_Paris_img1648` | `tile_size=320, overlap=64` | 9 | 23 | 5,532.8 m² | **8.30 s** |

![Paris baseline quick-look inference overlay on AOI_3_Paris_img1648](images/paris-baseline-inference-quicklook.jpg)

Quick-look preview from `canopy infer` on `AOI_3_Paris_img1648` (650 × 650,
`models/paris-unet-baseline` exported from epoch 28 of snapshot `a8145f16dfbe`,
`threshold=0.5`, `min_area_m2=10`). Detached residential roofs separate cleanly
while closely spaced terraced buildings in the lower-right block merge into
connected polygons. Derived from SpaceNet 2 `AOI_3_Paris` imagery, CC BY-SA 4.0
(Van Etten, Lindenbaum & Bacastow, 2018, `https://arxiv.org/abs/1807.01232`).

Each run writes:

- `mask.tif` — georeferenced uint8 mask (`0` background, `1` building, `255` nodata)
- `footprints.geojson` — RFC 7946 `EPSG:4326` polygons with `id`, `area_m2`, `mean_probability`, and `pixel_count`
- `quicklook-overlay.png` — side-by-side RGB and footprint overlay preview
- `inference-metadata.json` — provenance, settings, CRS metadata, counts, and latency
- `probabilities.tif` — optional float32 blended probabilities (when `--save-probabilities` is passed)

## Python API

```python
from pathlib import Path
from canopy.inference.predictor import FootprintPredictor

predictor = FootprintPredictor.from_artifact(
    Path("models/paris-unet-baseline"),
    device="cpu",
)
result = predictor.predict_geotiff(
    Path(
        "data/raw/paris-tiny/PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif"
    ),
    Path("runs/infer-paris-img1648"),
    min_area_m2=10.0,
    regularize_polygons=True,
    regularize_tolerance_m=0.5,
)
print(result.feature_count, result.total_building_area_m2, result.footprints_path)
```

For full control over orthogonalization thresholds (angle snap cone, 4-fold
rectilinearity concentration, IoU/area fidelity guards), construct
`PolygonRegularizationConfig` from `canopy.inference.regularize` and pass it to
`polygonize_mask(...)` directly.

## Inspecting outputs in QGIS

1. Open QGIS and drag in the source RGB GeoTIFF (`SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif`).
2. Add `mask.tif` above it; set **Transparency → Additional no data value** to `255` and style value `1` as semi-transparent green (and `0` as transparent) to verify pixel-grid alignment against roof edges.
3. Add `footprints.geojson` on top (QGIS reprojects `EPSG:4326` on the fly if your project uses UTM); style with a transparent fill and bright yellow outline (`0.4 mm`). Passing `--regularize` produces valid, RFC-7946-oriented polygons with ~93% fewer vertices and crisp roof edges for CAD/GIS inspection.
4. Open the attribute table of `footprints.geojson` to sort or filter polygons by `area_m2` and `mean_probability`, and inspect dense blocks where touching predictions merge adjacent buildings.
