# Model comparison: U-Net, ResNet-34 U-Net, and SegFormer-B0

This report compares three building-footprint segmentation architectures—a plain U-Net trained from scratch, a pretrained ResNet-34 U-Net, and a compact pretrained SegFormer-B0—under controlled conditions on the frozen SpaceNet 2 `AOI_3_Paris` 1 km spatial split ([issue #4](https://github.com/imharrisonking/canopy/issues/4)). All models use the same Canopy training, validation, evaluation, and inference entry points, differing only through versioned experiment configs in [`configs/experiments/`](../configs/experiments/README.md). For a narrative walkthrough of the experiment and figures, see [Tutorial 03: Comparing Transfer Learning and a Vision Transformer on SpaceNet 2](../tutorials/03-comparing-transfer-learning-and-transformers.md).

## Executive summary

- **Pretrained encoders deliver a decisive quality leap (+19.5 pp held-out test IoU):** On the untouched 146-tile Paris test split, **ResNet-34 U-Net (`0.6918` IoU)** and **SegFormer-B0 (`0.6913` IoU)** both outperform the scratch **Plain U-Net (`0.4967` IoU)** by nearly 20 percentage points, cutting false-negative building pixels by more than half and dramatically reducing spurious false positives on roads, courtyards, and bare ground.
- **ResNet-34 U-Net vs SegFormer-B0 quality is a tie (`ΔIoU = 0.0004`, inconclusive):** On this single-seed, single-city 146-tile test split, `0.6918` vs `0.6913` is statistically indistinguishable. ResNet-34 U-Net edges ahead on precision (`0.7869` vs `0.7778`), while SegFormer-B0 edges ahead on recall (`0.8615` vs `0.8512`) and BCE loss (`0.2711` vs `0.3003`).
- **Validation threshold calibration matters under class-weighted BCE:** Because all runs use `positive_weight = 10.0`, default `0.50` probabilities over-predict foreground. Sweeping thresholds on validation alone (`0.10`–`0.90` in `0.05` steps) improved validation IoU for every model—by `+1.2 pp` for Plain U-Net (`0.50 → 0.65`), `+3.5 pp` for ResNet-34 U-Net (`0.50 → 0.75`), and `+7.8 pp` for SegFormer-B0 (`0.50 → 0.85`). Without validation threshold tuning, SegFormer-B0 appeared `4.5 pp` behind ResNet-34 U-Net at `0.50` despite achieving lower validation loss.
- **Efficiency vs licensing trade-off drives the distribution choice for [#13](https://github.com/imharrisonking/canopy/issues/13):** SegFormer-B0 is strictly more compute- and storage-efficient (3.71M params, 14.2 MB `safetensors`, `8.1 ms` A10 GPU / `1.06 s` CPU forward), **but** `nvidia/mit-b0` weights carry NVIDIA's non-commercial license. **Recommendation: distribute ResNet-34 U-Net (`threshold = 0.75`)** as Canopy's public MIT-compatible GitHub Release bundle in #13, because `torchvision`'s `ResNet34_Weights.IMAGENET1K_V1` is permissively licensed (BSD-3-Clause), its `93.4 MB` bundle fits cleanly on GitHub Releases, and its end-to-end single-tile CPU latency (`5.88 s`) matches Plain U-Net (`5.89 s`).

## Controlled experimental protocol

### Fixed dataset, split, and metric definitions

Every run trained and evaluated against the exact same frozen snapshot on Modal Volume `canopy-spacenet`:

| Control variable | Value |
| --- | --- |
| **Dataset & AOI** | SpaceNet 2 `AOI_3_Paris`, `paris-full-1km` |
| **Snapshot ID** | `a8145f16dfbe754a38c25f5c2a88638acb40512d71bff4fc12f467132089c05b` |
| **Imagery product & resolution** | 3-band `PS-RGB`, `650 × 650` px (~0.3 m/px), divided by `image_scale = 2047.0` |
| **Frozen spatial split** | 66 × 1 km density-stratified blocks (`802` train / `200` validation / `146` test tiles) |
| **Training augmentation** | Joint horizontal/vertical flips + random 90° rotations (`augment = true`, train split only) |
| **Training budget & loss** | 30 epochs, AdamW, nodata-masked `weighted_bce_with_logits` (`positive_weight = 10.0`), `seed = 42`, BF16 AMP |
| **Checkpoint selection rule** | Best `best_model.pt` on validation foreground IoU at threshold `0.50` (lower validation loss breaks ties) |
| **Threshold selection rule** | Single-pass sweep over `0.10..0.90` (step `0.05`) on **validation only**; maximize validation micro IoU (ties: Dice, then proximity to `0.50`) |
| **Test evaluation rule** | Frozen `(best_model.pt, validation_threshold)` evaluated **once** on the 146 held-out test tiles via `canopy compare` / `compare_remote` |
| **Primary & secondary metrics** | Micro-aggregated foreground **IoU** (primary), **precision**, **recall**, **Dice** (secondary), and masked weighted BCE **loss** over observed pixels only (`nodata = 255` excluded) |

### Run configurations and provenance

To avoid artificially handicapping pretrained architectures that diverge at scratch-CNN learning rates or suffer noisy BatchNorm statistics at `batch_size = 2`, optimizer hyperparameters were set appropriately per model family and recorded explicitly below. Pretrained models apply ImageNet channel standardization (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`) inside `forward()` after `/ 2047.0`, keeping dataset loading and tiled GeoTIFF inference identical across all models.

| Model | Config | Run ID | Git commit | Pretrained init | Batch size | Peak LR & schedule | Weight decay | Layout / AMP | Train time (30 ep) | Peak train VRAM (alloc / res) |
| --- | --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| **Plain U-Net** (control) | [`spacenet2-unet-opt-eager.toml`](../configs/experiments/spacenet2-unet-opt-eager.toml) | `20261224T110908.035579Z-spacenet2-unet-opt-eager` | `55f9838` | None (scratch) | 2 | `1e-3` constant | `1e-4` | NHWC / BF16 | 9.2 min (`553 s`) | `0.89 / 1.08 GiB` |
| **ResNet-34 U-Net** | [`spacenet2-resnet34-unet.toml`](../configs/experiments/spacenet2-resnet34-unet.toml) | `20261224T224047.782366Z-spacenet2-resnet34-unet` | `8bb67e3` | `torchvision` `IMAGENET1K_V1` | 4 | `3e-4` cosine (2-ep warmup) | `1e-4` | NHWC / BF16 | 10.9 min (`654 s`) | `2.00 / 2.69 GiB` |
| **SegFormer-B0** | [`spacenet2-segformer-b0.toml`](../configs/experiments/spacenet2-segformer-b0.toml) | `20261224T224049.343489Z-spacenet2-segformer-b0` | `8bb67e3` | `nvidia/mit-b0` (ImageNet-1k) | 4 | `2e-4` cosine (2-ep warmup) | `1e-2` | NCHW / BF16 | 8.0 min (`477 s`) | `1.83 / 2.28 GiB` |

*Hardware & software (all Modal A10 runs):* NVIDIA A10 (`sm_86`, 22.08 GiB VRAM), 2 physical CPU cores, 16 GiB RAM, Python `3.15.2`, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132`, `transformers 5.27.1`, CUDA `13.2`, cuDNN `92600`, Rasterio `1.5.2`. Comparison run ID: `comparisons/issue4-paris-test-v3` (commit `3ede2d8`). Total Modal workspace metered spend across December 2026 (issues #3, #5, and #4 combined): `$2.62` metered (`$0.00` billed after credits).

## Validation progression and threshold selection

![Validation IoU across 30 epochs and validation threshold sweep across Plain U-Net, ResNet-34 U-Net, and SegFormer-B0](images/model-comparison-curves.png)

*Figure 1: Left — epoch-by-epoch validation foreground IoU at threshold `0.50` (dots mark selected `best_model.pt` epochs: 30, 26, and 23). Right — single-pass validation threshold sweeps (`0.10`–`0.90`, step `0.05`) used to freeze each model's probability threshold before touching the test split.*

Two training dynamics stand out immediately:

1. **Pretrained convergence speed and stability:** Both ResNet-34 U-Net (`0.49` IoU after epoch 1) and SegFormer-B0 (`0.40` IoU after epoch 1) reach near-baseline quality on their very first epoch and converge smoothly under cosine decay, whereas scratch U-Net oscillates substantially (`0.26`–`0.53`) across epochs.
2. **Threshold calibration under `positive_weight = 10.0`:** Weighting foreground pixels 10× shifts optimal decision boundaries above `0.50`. All three validation curves are cleanly unimodal, peaking strictly inside the grid:

| Model | Best epoch | Val IoU @ 0.50 | Selected threshold | Val IoU @ tuned | Val Dice | Val Precision | Val Recall | Val Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** (`opt-eager`) | 30 | 0.5336 | **0.65** | **0.5458** | 0.7062 | 0.6598 | 0.7596 | 0.4526 |
| **ResNet-34 U-Net** | 26 | 0.6463 | **0.75** | **0.6808** | 0.8101 | 0.7830 | 0.8391 | 0.2891 |
| **SegFormer-B0** | 23 | 0.6016 | **0.85** | **0.6793** | 0.8090 | 0.7740 | 0.8474 | 0.2469 |

## Held-out test results and inference cost

With checkpoints and validation thresholds frozen, all three models were evaluated once on the identical 146 held-out Paris test tiles (`comparisons/issue4-paris-test-v3/comparison.json`, commit `3ede2d8`). For reference, issue #3's original FP32 Plain U-Net baseline at default threshold `0.50` is shown in the first row.

![Held-out test quality metrics and comparable A10 GPU inference latency across models](images/model-comparison-test-metrics.png)

*Figure 2: Held-out test split (146 tiles, snapshot `a8145f16dfbe`) segmentation scores at validation-selected thresholds (left) alongside comparable FP32 single-tile NVIDIA A10 inference latency and parameter counts (right).*

### Quality metrics (held-out test split, 146 tiles)

| Model | Best epoch | Frozen threshold | Test IoU | Test Dice | Test Precision | Test Recall | Test Loss | TP / FP / FN pixels (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain U-Net (#3 FP32 ref, `e97b1e4`) | 28 | 0.50 (default) | 0.4744 | 0.6435 | 0.5475 | 0.7805 | 0.5977 | — |
| **Plain U-Net** (`opt-eager`) | 30 | 0.65 | **0.4967** | 0.6637 | 0.6433 | 0.6855 | 0.6144 | 3.76 / 2.08 / 1.72 |
| **ResNet-34 U-Net** | 26 | 0.75 | **0.6918** | 0.8178 | 0.7869 | 0.8512 | 0.3003 | 4.67 / 1.26 / 0.82 |
| **SegFormer-B0** | 23 | 0.85 | **0.6913** | 0.8175 | 0.7778 | 0.8615 | 0.2711 | 4.72 / 1.35 / 0.76 |

### Model size, inference latency, and peak memory

Comparable GPU inference benchmarks ran on the same Modal NVIDIA A10 container in FP32 with `torch.inference_mode()`, `batch_size = 1`, `650 × 650` test tiles, `10` warm-up tiles, and `3` repeats × `32` preloaded tiles (`compare_remote`). Comparable local CPU benchmarks ran on a 2-vCPU Linux `x86_64` host (`--device cpu`, FP32, `1` warm-up + `3` timed forward passes on `650 × 650`), plus full end-to-end `canopy infer` (tiling, GeoTIFF write, UTM area vectorization, GeoJSON, and quick-look PNG) on real fixture tile `AOI_3_Paris_img1648.tif`:

| Model | Parameters | `safetensors` bundle | A10 GPU latency (median ± std) | A10 GPU throughput | A10 Peak VRAM (alloc / res) | Local CPU forward (2-vCPU) | Local CPU end-to-end (`canopy infer`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** | 1.96M | 7.51 MB | `8.10 ± 0.12 ms/tile` | 123.4 tiles/s | `257.4 / 348.0 MiB` | `1,105 ms/tile` | `5.89 s` |
| **ResNet-34 U-Net** | 24.45M | 93.36 MB | `10.99 ± 0.21 ms/tile` | 91.0 tiles/s | `311.5 / 426.0 MiB` | `1,762 ms/tile` | `5.88 s` |
| **SegFormer-B0** | 3.71M | 14.20 MB | `8.09 ± 0.01 ms/tile` | 123.6 tiles/s | `264.8 / 334.0 MiB` | `1,064 ms/tile` | `6.57 s` |

*Note on latency interpretation:* On both A10 GPU and 2-vCPU CPU, **SegFormer-B0 is as fast as Plain U-Net** (`8.09 ms` vs `8.10 ms` on A10; `1,064 ms` vs `1,105 ms` on CPU) because its hierarchical stride-4 patch embedding operates on smaller spatial feature maps than Plain U-Net's full-resolution `650 × 650` convolutions. ResNet-34 U-Net adds `+2.9 ms/tile` on A10 (`+36%`) and `+0.66 s/tile` in pure CPU forward time (`+60%`), yet **end-to-end single-tile `canopy infer` wall time is virtually identical (`5.88 s` vs `5.89 s`)** because raster I/O, polygonization, UTM reprojection, and Matplotlib quick-look rendering dominate single-tile CLI time. (On large multi-window mosaics with dozens of windows, ResNet-34 U-Net's pure forward overhead will scale linearly with window count.)

### What is conclusive vs inconclusive

- **Conclusive:** Pretrained transfer learning beats training a compact U-Net from scratch by **+19.5 pp** test IoU (`0.4967 → 0.6918 / 0.6913`), cutting missed building pixels by >52% and false-positive pixels by >35%. Validation threshold tuning is essential whenever class-weighted BCE (`positive_weight > 1`) is used.
- **Inconclusive:** ResNet-34 U-Net (`0.6918`) vs SegFormer-B0 (`0.6913`) is a **quality tie (`ΔIoU = 0.0004`)**. Because both runs used one random seed (`42`), one city (`AOI_3_Paris`), and slightly different optimizer schedules/batch settings appropriate to each family, this experiment does **not** prove either pretrained architecture has a genuine accuracy advantage over the other. Multi-AOI generalization (`Vegas`, `Shanghai`, `Khartoum`) and multi-seed variance were not tested here.

## Side-by-side held-out predictions and failure analysis

### Representative held-out test tiles (identical tile IDs)

![Side-by-side held-out test predictions on AOI_3_Paris_img1402, img1451, img1630, and img472](images/model-comparison-test-gallery.jpg)

*Figure 3: Held-out test gallery page 2 (`gallery_seed = 42`, snapshot `a8145f16dfbe`) comparing Plain U-Net (`thr = 0.65`), ResNet-34 U-Net (`thr = 0.75`), and SegFormer-B0 (`thr = 0.85`) on identical tile IDs (`AOI_3_Paris_img1402`, `img1451`, `img1630`, `img472`). Error overlay: green = TP, red = FP, blue = FN.*

- **Dense terraced blocks (`AOI_3_Paris_img1402`, 23.4% bldg):** Plain U-Net (`IoU = 0.557, P = 0.61`) bleeds red false positives into courtyards and across streets. ResNet-34 U-Net (`0.666`) and SegFormer-B0 (`0.657`) tighten roof footprints substantially, though **all three binary semantic models still merge tightly adjacent terraced roofs** where narrow courtyard gaps fall below a few pixels—confirming that instance separation requires boundary-aware targets ([issue #7](https://github.com/imharrisonking/canopy/issues/7)), not just a stronger semantic backbone.
- **Detached residential roofs (`AOI_3_Paris_img1451`, 22.0% bldg):** Both pretrained models (`0.766` and `0.748`) cleanly separate individual houses and eliminate the haloed false-positive borders visible in Plain U-Net (`0.640`).
- **Isolated rural structure (`AOI_3_Paris_img1630`, 1.0% bldg):** Plain U-Net (`0.360, P = 0.43`) mistakes surrounding gravel/driveway texture for building area; ResNet-34 U-Net (`0.707, P = 0.81`) and SegFormer-B0 (`0.612, P = 0.76`) suppress the spurious driveway area cleanly.
- **Large commercial roof and white courtyard (`AOI_3_Paris_img472`, 10.8% bldg):** Plain U-Net (`0.474`) drops half of the large building interior (blue FN) while hallucinating red false positives on bright white paved courts. Both ResNet-34 U-Net (`0.858, P = 0.95`) and SegFormer-B0 (`0.857, P = 0.97`) recover the full structure and reject the courtyard cleanly.

### Surfaced disagreements and failure modes

![Surfaced held-out test disagreements and failure modes on AOI_3_Paris_img510, img951, img554, and img56](images/model-comparison-test-disagreements.jpg)

*Figure 4: Automatically surfaced highest-disagreement and failure tiles on the 146-tile held-out test split (`comparisons/issue4-paris-test-v2/comparison-disagreements.jpg`).*

1. **Missed large dark roof interior (`AOI_3_Paris_img510`, 59.6% bldg, `ΔIoU = 0.71`):** Plain U-Net (`IoU = 0.226, R = 0.25`) only traces the outer perimeter of the large dark industrial roof and misses almost the entire interior (large blue FN block), because its shallow scratch encoder lacks global context to distinguish uniform dark roofing from asphalt. Both ResNet-34 U-Net (`0.933, P = 0.97, R = 0.96`) and SegFormer-B0 (`0.898, P = 0.96, R = 0.93`) segment the warehouse almost completely.
2. **AOI border sliver (`AOI_3_Paris_img951`, 0.1% bldg, `ΔIoU = 0.65`):** Most of the tile is nodata (`black`); a tiny clipped building sits on the far-left valid edge. ResNet-34 U-Net (`0.655`) recovers it cleanly, while Plain U-Net and SegFormer-B0 (`0.000`) miss the sliver—likely aided by ResNet-34 U-Net's full-resolution stride-2 stem skip connection vs SegFormer's stride-4 patch embedding.
3. **Shared extreme edge-sliver failure (`AOI_3_Paris_img554`, <0.05% bldg, mean `IoU = 0.00`):** A tiny ~10-pixel corner of a building touches the top tile border next to a highway interchange. All three models miss it (`0.000`), while correctly predicting zero false positives across the highway and pond.
4. **Spurious FP / unlabelled construction site (`AOI_3_Paris_img56`, 0.0% reference bldg):** The SpaceNet reference mask marks this tile empty, yet the RGB image shows bright white house footprints/foundations along a residential cul-de-sac (either active construction or an unlabelled annotation gap). Plain U-Net fires aggressively (`9,954` FP pixels), whereas ResNet-34 U-Net (`644` px) and SegFormer-B0 (`377` px) stay far more conservative.

*Attribution:* Figures are rendered derivatives of SpaceNet 2 `AOI_3_Paris` imagery and building footprints, CC BY-SA 4.0 (Van Etten, Lindenbaum & Bacastow, 2018; see [fixture provenance](../tests/fixtures/spacenet2/paris-tiny/README.md)).

## Distribution recommendation (handoff to issue #13)

**Recommended public bundle for [issue #13](https://github.com/imharrisonking/canopy/issues/13): `ResNet-34 U-Net` (`spacenet2-resnet34-unet`, epoch 26, `threshold = 0.75`).**

| Criterion | Plain U-Net (`opt-eager`) | **ResNet-34 U-Net (Recommended)** | SegFormer-B0 (`nvidia/mit-b0`) |
| --- | --- | --- | --- |
| Held-out test IoU / Dice | `0.4967` / `0.6637` | **`0.6918` / `0.8178`** | `0.6913` / `0.8175` |
| Bundle size (`safetensors`) | `7.51 MB` | `93.36 MB` | `14.20 MB` |
| A10 GPU / CPU forward latency | `8.1 ms` / `1.10 s` | `11.0 ms` / `1.76 s` | `8.1 ms` / `1.06 s` |
| End-to-end single-tile CPU CLI | `5.89 s` | `5.88 s` | `6.57 s` |
| Pretrained weight license | MIT (trained from scratch) | **BSD-3-Clause (`torchvision`)** | NVIDIA Non-Commercial (`other`) |

**Why ResNet-34 U-Net justifies its cost over Plain U-Net:**
- A **+19.5 pp held-out test IoU gain** (`0.4967 → 0.6918`) directly reduces downstream area error for solar PV screening ([issue #9](https://github.com/imharrisonking/canopy/issues/9)): Plain U-Net misses large dark/commercial roofs (`img510`, `img472`)—the exact buildings with the largest rooftop PV potential!
- Its `93.36 MB` `safetensors` file is well under GitHub Releases asset limits, requires only `311.5 MiB` allocated VRAM on GPU, and has identical single-tile CPU CLI wall time (`5.88 s`) to Plain U-Net (`5.89 s`).

**Why not distribute SegFormer-B0 (`nvidia/mit-b0`) as Canopy's default MIT release:**
- Purely on engineering trade-offs, **SegFormer-B0 is Pareto-superior** to ResNet-34 U-Net: identical test IoU (`0.6913` vs `0.6918`), **6.6× smaller weights** (`14.2 MB`), **26% faster A10 inference** (`8.09 ms`), and **40% faster pure CPU forward pass** (`1.06 s`).
- However, NVIDIA's `nvidia/mit-b0` pretrained checkpoint is distributed under a **non-commercial license**, which creates legal friction for a permissive MIT open-source release bundle on GitHub Releases. If Canopy later evaluates a permissively licensed (Apache-2.0 / MIT) compact vision transformer backbone, it is a strong candidate to replace ResNet-34 U-Net for smaller downloads and faster large-mosaic CPU inference.

## Reproducing this comparison

```sh
# 1. Train pretrained candidates on Modal A10 (same paris-full-1km snapshot a8145f16dfbe)
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-resnet34-unet.toml \
  --run-id issue4-resnet34-unet-30ep

uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-segformer-b0.toml \
  --run-id issue4-segformer-b0-30ep

# 2. Tune foreground probability threshold on validation only
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/<run-id>/<timestamp>-<experiment> \
  --split validation \
  --tune-threshold

# 3. One-shot held-out test comparison, GPU latency benchmark, and side-by-side grids
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action compare \
  --manifest datasets/paris-full-1km/manifest.json \
  --split test \
  --run-id issue4-paris-test-v3 \
  --inference-precision fp32 \
  --gallery-count 16 \
  --gallery-seed 42 \
  --candidates "Plain U-Net=runs/issue5-opt-eager-30ep/20261224T110908.035579Z-spacenet2-unet-opt-eager@0.65;ResNet-34 U-Net=runs/issue4-resnet34-unet-30ep/20261224T224047.782366Z-spacenet2-resnet34-unet@0.75;SegFormer-B0=runs/issue4-segformer-b0-30ep/20261224T224049.343489Z-spacenet2-segformer-b0@0.85"
```

Locally (CPU or CUDA), the same provider-neutral CLI runs `canopy evaluate --tune-threshold` and `canopy compare --manifest <manifest.json> --candidate "Label=runs/<run>@<thr>" ... --split test --device cpu --output-dir runs/compare-test`.
