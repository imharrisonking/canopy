# Model comparison: CNNs, ConvNeXt, and Vision Transformers on SpaceNet 2

This report compares six building-footprint segmentation architectures—spanning a scratch CNN baseline, three permissively licensed pretrained CNN/modern-CNN U-Net encoders, a permissively licensed hierarchical Vision Transformer U-Net, and a compact non-commercial SegFormer research reference—under controlled conditions on the frozen SpaceNet 2 `AOI_3_Paris` 1 km spatial split ([issue #4](https://github.com/imharrisonking/canopy/issues/4)). All models use the same Canopy training, validation, evaluation, and inference entry points, differing only through versioned experiment configs in [`configs/experiments/`](../configs/experiments/README.md). For a narrative walkthrough of the experiment and figures, see [Tutorial 03: Comparing CNNs, ConvNeXt, and Vision Transformers on SpaceNet 2](../tutorials/03-comparing-transfer-learning-and-transformers.md).

## Executive summary

- **Pretrained encoders deliver a decisive quality leap (+18.3 to +22.1 pp held-out test IoU):** On the untouched 146-tile Paris test split, all five pretrained architectures beat the scratch **Plain U-Net (`0.4967` IoU)** by at least `+18.3 pp`, cutting missed building pixels by 44–56% and dramatically reducing false positives on roads, driveways, and courtyards.
- **ConvNeXt-Tiny U-Net wins overall (`0.7180` test IoU, BSD-3-Clause):** Modernizing the CNN encoder from ResNet-34 (`0.6918`) to **ConvNeXt-Tiny (`0.7180` IoU, `0.8359` Dice, `0.8311` Precision, `0.8407` Recall)** delivers `+2.6 pp` over ResNet-34 U-Net and SegFormer-B0 (`0.6913`) and `+1.7 pp` over Swin-V2-Tiny (`0.7013`), while running **faster on local CPU than ResNet-34** (`1,509 ms` vs `1,762 ms` forward; `5.52 s` vs `5.88 s` end-to-end `canopy infer`).
- **Swin-V2-Tiny U-Net (`0.7013` test IoU, BSD-3-Clause) proves Canopy does not need non-commercial transformer weights:** Swin-V2-Tiny beats SegFormer-B0 (`0.6913`, NVIDIA Non-Commercial) by `+1.0 pp` test IoU and achieves the lowest held-out BCE loss of all six models (`0.2706`), at the cost of slower shifted-window attention (`27.7 ms` A10 / `2.64 s` CPU forward, `29.0 min` training).
- **Compact & efficiency frontier:** **EfficientNet-B0 U-Net (`0.6798` test IoU, BSD-3-Clause)** gives a lightweight permissive option (`8.47M` params, `32.5 MB` `safetensors`, lowest A10 inference VRAM of any model at `224.4 MiB`). **SegFormer-B0 (`0.6913` test IoU)** remains the Pareto-smallest/fastest pretrained research reference (`3.71M` params, `14.2 MB`, `8.14 ms` A10 / `1,064 ms` CPU), retained strictly as a non-commercial research benchmark.
- **Validation threshold calibration matters under class-weighted BCE:** Because all runs use `positive_weight = 10.0`, default `0.50` probabilities over-predict foreground. Sweeping thresholds on validation alone (`0.10`–`0.90` in `0.05` steps) improved validation IoU for every model—by `+1.2 pp` for Plain U-Net (`0.50 → 0.65`), `+3.2 pp` for EfficientNet-B0 (`0.75`), `+3.4 pp` for ResNet-34 (`0.75`), `+5.5 pp` for ConvNeXt-Tiny (`0.85`), `+6.0 pp` for Swin-V2-Tiny (`0.85`), and `+7.8 pp` for SegFormer-B0 (`0.85`).
- **Recommendation for [#13](https://github.com/imharrisonking/canopy/issues/13): distribute `ConvNeXt-Tiny U-Net` trained on all 4 SpaceNet 2 AOIs with `bce_dice`** (see [Multi-AOI scaling and cross-geography generalization (#42)](#multi-aoi-scaling-and-cross-geography-generalization-issue-42): **`0.8003` held-out 4-AOI test IoU** across 1,533 tiles at both `thr = 0.45` and default `thr = 0.50`, **`0.7330` on the frozen 146-tile Paris test split** beating Paris-only #41's `0.7263` by `+0.67 pp`, `121.9 MB` `safetensors`, BSD-3-Clause `torchvision` weights, and `5.52 s` single-tile CPU CLI wall time). If a smaller download is desired later, `EfficientNet-B0 U-Net` (`32.5 MB`, `0.6798` Paris test IoU, BSD-3-Clause) is the natural lightweight companion.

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

To avoid artificially handicapping pretrained architectures that diverge at scratch-CNN learning rates or suffer noisy normalization statistics at `batch_size = 2`, optimizer hyperparameters were set appropriately per model family and recorded explicitly below. All five pretrained models apply ImageNet channel standardization (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`) inside `forward()` after `/ 2047.0`, keeping dataset loading and tiled GeoTIFF inference identical across all six models.

| Model | Config | Run ID | Git commit | Pretrained init (license) | Batch size | Peak LR & schedule | Weight decay | Layout / AMP | Train time (30 ep) | Peak train VRAM (alloc / res) |
| --- | --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| **Plain U-Net** (control) | [`spacenet2-unet-opt-eager.toml`](../configs/experiments/spacenet2-unet-opt-eager.toml) | `20261224T110908.035579Z-spacenet2-unet-opt-eager` | `55f9838` | None / scratch (MIT) | 2 | `1e-3` constant | `1e-4` | NHWC / BF16 | 9.2 min (`553 s`) | `0.89 / 1.08 GiB` |
| **EfficientNet-B0 U-Net** | [`spacenet2-efficientnet-b0-unet.toml`](../configs/experiments/spacenet2-efficientnet-b0-unet.toml) | `20261225T094545.404176Z-spacenet2-efficientnet-b0-unet` | `ee9bcf0` | `torchvision` `IMAGENET1K_V1` (BSD-3) | 4 | `5e-4` cosine (2-ep warmup) | `1e-4` | NHWC / BF16 | 11.0 min (`661 s`) | `2.62 / 3.51 GiB` |
| **ResNet-34 U-Net** | [`spacenet2-resnet34-unet.toml`](../configs/experiments/spacenet2-resnet34-unet.toml) | `20261224T224047.782366Z-spacenet2-resnet34-unet` | `8bb67e3` | `torchvision` `IMAGENET1K_V1` (BSD-3) | 4 | `3e-4` cosine (2-ep warmup) | `1e-4` | NHWC / BF16 | 10.9 min (`654 s`) | `2.00 / 2.69 GiB` |
| **ConvNeXt-Tiny U-Net** | [`spacenet2-convnext-tiny-unet.toml`](../configs/experiments/spacenet2-convnext-tiny-unet.toml) | `20261225T094548.986593Z-spacenet2-convnext-tiny-unet` | `ee9bcf0` | `torchvision` `IMAGENET1K_V1` (BSD-3) | 4 | `2e-4` cosine (2-ep warmup) | `1e-2` | NHWC / BF16 | 17.6 min (`1,055 s`) | `3.41 / 4.33 GiB` |
| **Swin-V2-Tiny U-Net** | [`spacenet2-swin-v2-t-unet.toml`](../configs/experiments/spacenet2-swin-v2-t-unet.toml) | `20261225T094549.886241Z-spacenet2-swin-v2-t-unet` | `ee9bcf0` | `torchvision` `IMAGENET1K_V1` (BSD-3) | 4 | `1.5e-4` cosine (2-ep warmup) | `1e-2` | NCHW / BF16 | 29.0 min (`1,740 s`) | `4.85 / 5.68 GiB` |
| **SegFormer-B0** (NC ref) | [`spacenet2-segformer-b0.toml`](../configs/experiments/spacenet2-segformer-b0.toml) | `20261224T224049.343489Z-spacenet2-segformer-b0` | `8bb67e3` | `nvidia/mit-b0` (NVIDIA NC) | 4 | `2e-4` cosine (2-ep warmup) | `1e-2` | NCHW / BF16 | 8.0 min (`477 s`) | `1.83 / 2.28 GiB` |

*Hardware & software (all Modal A10 runs):* NVIDIA A10 (`sm_86`, 22.08 GiB VRAM), 2 physical CPU cores, 16 GiB RAM, Python `3.15.2`, PyTorch `2.15.0+cu132`, `torchvision 0.29.2+cu132`, `transformers 5.27.1`, CUDA `13.2`, cuDNN `92600`, Rasterio `1.5.2`. Comparison run ID: `comparisons/issue4-paris-test-6models` (commit `ee9bcf0`). Total Modal workspace metered spend across December 2026 (issues #3, #5, and the full 6-model #4 study combined): `$4.02` metered (`$0.00` billed after credits).

## Validation progression and threshold selection

![Validation IoU across 30 epochs and validation threshold sweep across all six Canopy architectures](images/model-comparison-curves.png)

*Figure 1: Left — epoch-by-epoch validation foreground IoU at threshold `0.50` (dots mark selected `best_model.pt` epochs). Right — single-pass validation threshold sweeps (`0.10`–`0.90`, step `0.05`) used to freeze each model's probability threshold before touching the test split.*

Two training dynamics stand out immediately:

1. **Pretrained convergence speed and stability:** Every pretrained encoder jumps straight to `0.38–0.50` validation IoU on epoch 1 (nearly matching scratch U-Net's 30-epoch peak in a single epoch) and converges smoothly under cosine decay, whereas scratch U-Net oscillates substantially (`0.26`–`0.53`) across epochs. ConvNeXt-Tiny leads the validation curve at `0.50` from epoch 16 onward and holds that lead cleanly across every threshold.
2. **Threshold calibration under `positive_weight = 10.0`:** Weighting foreground pixels 10× shifts optimal decision boundaries above `0.50`. All six validation curves are cleanly unimodal, peaking strictly inside the grid:

| Model | Best epoch | Val IoU @ 0.50 | Selected threshold | Val IoU @ tuned | Val Dice | Val Precision | Val Recall | Val Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** (`opt-eager`) | 30 | 0.5337 | **0.65** | **0.5458** | 0.7062 | 0.6598 | 0.7596 | 0.4526 |
| **EfficientNet-B0 U-Net** | 26 | 0.6407 | **0.75** | **0.6723** | 0.8041 | 0.7777 | 0.8322 | 0.3109 |
| **ResNet-34 U-Net** | 26 | 0.6464 | **0.75** | **0.6808** | 0.8101 | 0.7830 | 0.8391 | 0.2891 |
| **ConvNeXt-Tiny U-Net** | 26 | 0.6553 | **0.85** | **0.7103** | 0.8306 | 0.8170 | 0.8447 | 0.2734 |
| **Swin-V2-Tiny U-Net** | 20 | 0.6379 | **0.85** | **0.6982** | 0.8223 | 0.8160 | 0.8286 | 0.2478 |
| **SegFormer-B0** (NC ref) | 23 | 0.6016 | **0.85** | **0.6793** | 0.8090 | 0.7740 | 0.8474 | 0.2469 |

## Held-out test results and inference cost

With all six checkpoints and validation thresholds frozen, all models were evaluated together in a single run on the identical 146 held-out Paris test tiles (`comparisons/issue4-paris-test-6models/comparison.json`, commit `ee9bcf0`). For reference, issue #3's original FP32 Plain U-Net baseline at default threshold `0.50` is shown in the first row.

![Held-out test quality metrics and comparable A10 GPU inference latency across all six models](images/model-comparison-test-metrics.png)

*Figure 2: Held-out test split (146 tiles, snapshot `a8145f16dfbe`) segmentation scores at validation-selected thresholds (left) alongside comparable FP32 single-tile NVIDIA A10 inference latency and parameter counts (right).*

### Quality metrics (held-out test split, 146 tiles)

| Model | Best epoch | Frozen threshold | Test IoU | Test Dice | Test Precision | Test Recall | Test Loss | TP / FP / FN pixels (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain U-Net (#3 FP32 ref, `e97b1e4`) | 28 | 0.50 (default) | 0.4744 | 0.6435 | 0.5475 | 0.7805 | 0.5977 | — |
| **Plain U-Net** (`opt-eager`) | 30 | 0.65 | **0.4967** | 0.6637 | 0.6433 | 0.6855 | 0.6144 | 3.76 / 2.08 / 1.72 |
| **EfficientNet-B0 U-Net** | 26 | 0.75 | **0.6798** | 0.8094 | 0.7958 | 0.8234 | 0.3540 | 4.51 / 1.16 / 0.97 |
| **SegFormer-B0** (NC ref) | 23 | 0.85 | **0.6913** | 0.8175 | 0.7778 | 0.8615 | 0.2711 | 4.72 / 1.35 / 0.76 |
| **ResNet-34 U-Net** | 26 | 0.75 | **0.6918** | 0.8178 | 0.7869 | 0.8512 | 0.3003 | 4.67 / 1.26 / 0.82 |
| **Swin-V2-Tiny U-Net** | 20 | 0.85 | **0.7013** | 0.8244 | 0.8162 | 0.8328 | **0.2706** | 4.56 / 1.03 / 0.92 |
| **ConvNeXt-Tiny U-Net** | 26 | 0.85 | **0.7180** | **0.8359** | **0.8311** | 0.8407 | 0.3039 | 4.61 / **0.94** / 0.87 |

### Model size, inference latency, and peak memory

Comparable GPU inference benchmarks ran on the same Modal NVIDIA A10 container in FP32 with `torch.inference_mode()`, `batch_size = 1`, `650 × 650` test tiles, `10` warm-up tiles, and `3` repeats × `32` preloaded tiles (`compare_remote`, with evaluation tensors freed beforehand). Comparable local CPU benchmarks ran on a 2-vCPU Linux `x86_64` host (`--device cpu`, FP32, `1` warm-up + `3` timed forward passes on `650 × 650`), plus full end-to-end `canopy infer` (tiling, GeoTIFF write, UTM area vectorization, GeoJSON, and quick-look PNG) on real fixture tile `AOI_3_Paris_img1648.tif`:

| Model | Parameters | `safetensors` bundle | A10 GPU latency (median ± std) | A10 GPU throughput | A10 Peak VRAM (alloc / res) | Local CPU forward (2-vCPU) | Local CPU end-to-end (`canopy infer`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** | 1.96M | 7.51 MB | `8.11 ± 0.02 ms/tile` | 123.3 tiles/s | `257.4 / 348.0 MiB` | `1,105 ms/tile` | `5.89 s` |
| **EfficientNet-B0 U-Net** | 8.47M | 32.52 MB | `11.40 ± 0.02 ms/tile` | 87.7 tiles/s | **`224.4 / 336.0 MiB`** | `1,586 ms/tile` | `6.51 s` |
| **ResNet-34 U-Net** | 24.45M | 93.36 MB | `10.99 ± 0.06 ms/tile` | 91.0 tiles/s | `311.5 / 426.0 MiB` | `1,762 ms/tile` | `5.88 s` |
| **ConvNeXt-Tiny U-Net** | 31.94M | 121.87 MB | `18.98 ± 0.12 ms/tile` | 52.7 tiles/s | `379.8 / 486.0 MiB` | **`1,509 ms/tile`** | **`5.52 s`** |
| **Swin-V2-Tiny U-Net** | 31.70M | 121.37 MB | `27.72 ± 0.01 ms/tile` | 36.1 tiles/s | `345.3 / 546.0 MiB` | `2,637 ms/tile` | `6.57 s` |
| **SegFormer-B0** (NC ref) | 3.71M | 14.20 MB | **`8.14 ± 0.02 ms/tile`** | 122.9 tiles/s | `264.8 / 334.0 MiB` | `1,064 ms/tile` | `6.57 s` |

*Notes on latency and memory:*
- **Why ConvNeXt-Tiny is faster on CPU than ResNet-34 (`1,509 ms` vs `1,762 ms`) despite more parameters:** ConvNeXt-Tiny uses a `4×4` stride-4 patchify stem and depthwise `7×7` convolutions, keeping early high-resolution feature maps at `1/4` resolution (`162 × 162`) rather than ResNet-34's stride-2 stem (`325 × 325`) and dense `3×3` conv blocks. On a 2-vCPU host, lower FLOPs at high spatial resolution outweigh parameter count.
- **Why EfficientNet-B0 has the lowest GPU VRAM (`224.4 MiB`):** Its narrow inverted-residual channels (`16 → 24 → 40 → 112 → 320`) produce smaller skip activations than even Plain U-Net's full-resolution `650 × 650` stem (`257.4 MiB`).
- **Why Swin-V2-Tiny is the slowest (`27.7 ms` A10 / `2,637 ms` CPU):** Shifted-window self-attention and log-spaced continuous relative position biases execute more small kernels and memory-bound reshape/permute operations than pure convolutions.
- **End-to-end single-tile CLI time (`5.52–6.57 s`):** On a single `650 × 650` tile, raster I/O, polygonization, UTM reprojection, and Matplotlib quick-look rendering dominate total CLI runtime across all six models; pure forward latency differences become noticeable on large multi-window mosaics.

### What is conclusive vs inconclusive

- **Conclusive:**
  1. Pretrained transfer learning beats training a compact U-Net from scratch by **+18.3 to +22.1 pp** test IoU (`0.4967 → 0.6798–0.7180`), cutting false-negative pixels roughly in half and false-positive pixels by 35–55%.
  2. Validation threshold calibration is essential under class-weighted BCE (`positive_weight = 10.0`), shifting every pretrained architecture's optimal cutoff to `0.75–0.85` and boosting validation IoU by `+3.2` to `+7.8 pp`.
  3. **ConvNeXt-Tiny U-Net (`0.7180` test IoU, `0.7103` val IoU)** consistently leads on both validation and held-out test splits—primarily via much sharper precision (`0.8311`, cutting false positives to `0.94M` px vs `1.26M` for ResNet-34 and `1.35M` for SegFormer-B0).
- **Inconclusive / scope limits:**
  1. Single random seed (`42`), single city (`AOI_3_Paris`, 146 test tiles), and family-appropriate optimizer/LR schedules mean narrow gaps—especially **ResNet-34 (`0.6918`) vs SegFormer-B0 (`0.6913`)** (`ΔIoU = 0.0004`)—are statistically indistinguishable.
  2. Cross-city generalization (`Vegas`, `Shanghai`, `Khartoum`) and multi-seed variance were not tested here; multi-AOI training and loss/augmentation upgrades are tracked in [#41](https://github.com/imharrisonking/canopy/issues/41), [#42](https://github.com/imharrisonking/canopy/issues/42), and [#43](https://github.com/imharrisonking/canopy/issues/43).

## Side-by-side held-out predictions and failure analysis

### Representative held-out test tiles (identical tile IDs)

![Side-by-side held-out test predictions across all six models on AOI_3_Paris_img1402, img1451, img1630, and img472](images/model-comparison-test-gallery.jpg)

*Figure 3: Held-out test gallery page 2 (`gallery_seed = 42`, snapshot `a8145f16dfbe`) comparing all six models on identical tile IDs (`AOI_3_Paris_img1402`, `img1451`, `img1630`, `img472`). Error overlay: green = TP, red = FP, blue = FN.*

- **Dense terraced blocks (`AOI_3_Paris_img1402`, 23.4% bldg):** Plain U-Net (`0.557, P = 0.61`) bleeds red false positives into courtyards and streets. All five pretrained models tighten roof footprints dramatically—led by **Swin-V2-Tiny (`0.673, P = 0.83`)**, ResNet-34 (`0.666`), ConvNeXt-Tiny (`0.662, P = 0.82`), SegFormer-B0 (`0.657`), and EfficientNet-B0 (`0.653`)—yet **every binary semantic model still merges tightly adjacent terraced roofs** where courtyard gaps narrow to a few pixels, confirming that instance separation needs boundary-aware targets ([issue #7](https://github.com/imharrisonking/canopy/issues/7)).
- **Detached residential roofs (`AOI_3_Paris_img1451`, 22.0% bldg):** **ConvNeXt-Tiny (`0.785, P = 0.85, R = 0.91`)** and **Swin-V2-Tiny (`0.775, P = 0.86`)** produce the crispest individual footprints, followed by ResNet-34 (`0.766`), EfficientNet-B0 (`0.761`), and SegFormer-B0 (`0.748`), eliminating the thick red false-positive halos of Plain U-Net (`0.640`).
- **Isolated rural structure (`AOI_3_Paris_img1630`, 1.0% bldg):** Plain U-Net (`0.360, P = 0.43`) confuses surrounding gravel/driveway texture for building area. All five pretrained models reject the driveway cleanly, led by **EfficientNet-B0 (`0.733`)**, ResNet-34 (`0.707`), Swin-V2-Tiny (`0.692`), ConvNeXt-Tiny (`0.656`), and SegFormer-B0 (`0.612`).
- **Large commercial roof and white courtyard (`AOI_3_Paris_img472`, 10.8% bldg):** Plain U-Net (`0.474`) drops half of the commercial roof interior (blue FN) while hallucinating red FP on the bright white paved court. **ConvNeXt-Tiny (`0.876, P = 0.96, R = 0.91`)**, ResNet-34 (`0.858`), SegFormer-B0 (`0.857`), and EfficientNet-B0 (`0.842`) recover the roof cleanly and ignore the courtyard; Swin-V2-Tiny (`0.782, P = 0.83`) recovers the roof (`R = 0.93`) but picks up noticeable false positives on the bright courtyard.

### Surfaced disagreements and failure modes

![Surfaced held-out test disagreements and failure modes across all six models on AOI_3_Paris_img510, img951, img554, and img56](images/model-comparison-test-disagreements.jpg)

*Figure 4: Automatically surfaced highest-disagreement and failure tiles on the 146-tile held-out test split (`comparisons/issue4-paris-test-6models/comparison-disagreements.jpg`).*

1. **Missed large dark roof interior (`AOI_3_Paris_img510`, 59.6% bldg, `ΔIoU = 0.71`):** Plain U-Net (`0.226, R = 0.25`) only traces the outer rim of the giant dark industrial roof and misses almost the entire interior (blue FN), because its shallow scratch encoder mistakes uniform dark roofing for asphalt. Every pretrained architecture recovers the warehouse: **ResNet-34 (`0.933`)**, SegFormer-B0 (`0.898`), Swin-V2-Tiny (`0.881`), EfficientNet-B0 (`0.852`), and ConvNeXt-Tiny (`0.833`, missing a small shaded corner).
2. **AOI border sliver (`AOI_3_Paris_img951`, 0.1% bldg, `ΔIoU = 0.65`):** Most of the tile is nodata (`black`); a tiny clipped building sits on the far-left valid edge. All four pretrained U-Net-decoder models recover it—**ResNet-34 (`0.655`)**, ConvNeXt-Tiny (`0.566`), EfficientNet-B0 (`0.514`), and Swin-V2-Tiny (`0.431`)—while Plain U-Net (`0.000`) and SegFormer-B0 (`0.000`) miss it completely, reflecting the benefit of progressive U-Net decoder skip fusion over SegFormer's single 4× bilinear upsample from 1/4-resolution features.
3. **Shared extreme edge-sliver failure (`AOI_3_Paris_img554`, <0.05% bldg, mean `IoU = 0.00`):** A ~10-pixel building corner touches the top tile border next to a highway interchange. All six models miss it (`0.000`) while predicting zero false positives across the highway and pond.
4. **Spurious FP / unlabelled construction site (`AOI_3_Paris_img56`, 0.0% reference bldg):** The SpaceNet reference mask marks this tile empty, yet bright white foundations/houses appear along a residential cul-de-sac (likely active construction or an annotation gap). Plain U-Net fires heavily (`9,954` FP px) and Swin-V2-Tiny fires moderately (`4,241` FP px), whereas ResNet-34 (`644` px), EfficientNet-B0 (`461` px), SegFormer-B0 (`377` px), and especially **ConvNeXt-Tiny (`19` px)** stay conservative.

*Attribution:* Figures are rendered derivatives of SpaceNet 2 `AOI_3_Paris` imagery and building footprints, CC BY-SA 4.0 (Van Etten, Lindenbaum & Bacastow, 2018; see [fixture provenance](../tests/fixtures/spacenet2/paris-tiny/README.md)).

## Loss and augmentation upgrade (issue #41)

Following the six-architecture study above, [issue #41](https://github.com/imharrisonking/canopy/issues/41) tested whether replacing class-weighted BCE (`positive_weight = 10.0`) with a nodata-masked convex **BCE + soft Dice** loss (`(1 - dice_weight) * BCE + dice_weight * SoftDice`, `positive_weight = 1.0`, `dice_weight = 0.5`) and adding train-split-only **photometric** (brightness/contrast/gamma jitter on observed pixels) and **mild scale/crop** (`[0.85, 1.15]`) augmentations improves both calibration and accuracy on the exact same frozen `paris-full-1km` snapshot (`a8145f16dfbe`, `seed = 42`, 30 epochs, `ConvNeXt-Tiny U-Net`).

### Controlled validation ablations (200 validation tiles)

![ConvNeXt-Tiny U-Net BCE+Dice and photometric/scale augmentation validation curves and threshold sweeps](images/bce-dice-ablation-curves.png)

*Figure 5: Left — epoch-by-epoch validation IoU at default threshold `0.50` across 30 epochs. Right — validation threshold sweep (`0.10`–`0.90`, step `0.05`). Convex `bce_dice` eliminates the `positive_weight = 10` probability skew, producing a flat validation plateau around `0.35`–`0.55` where default `0.50` sits within `0.06 pp` of the grid peak.*

| Recipe (`ConvNeXt-Tiny U-Net`, `paris-full-1km`, 30 ep) | Config | Run ID | Best epoch | Val IoU @ `0.50` | Tuned thr | Val IoU @ tuned | Val Dice | Val P / R |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **#4 Baseline (`weighted_bce_with_logits`, `pos_weight=10`)** | [`spacenet2-convnext-tiny-unet.toml`](../configs/experiments/spacenet2-convnext-tiny-unet.toml) | `20261225T094548.986593Z-spacenet2-convnext-tiny-unet` | 26 | 0.6553 | 0.85 | 0.7103 | 0.8306 | 0.8170 / 0.8447 |
| **`bce_dice` (`pos_weight=1.0`, `dice_weight=0.5`)** | [`spacenet2-convnext-tiny-unet-bce-dice.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-bce-dice.toml) | `20261227T213512.160449Z-spacenet2-convnext-tiny-unet-bce-dice` | **29** | **0.7179** (`+6.26 pp`) | **0.35** | **0.7185** (`+0.82 pp`) | **0.8362** | **0.8251 / 0.8476** |
| **`bce_dice` + photometric & scale aug** | [`spacenet2-convnext-tiny-unet-bce-dice-aug.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-bce-dice-aug.toml) | `20261227T213525.151196Z-spacenet2-convnext-tiny-unet-bce-dice-aug` | 30 | 0.7148 (`+5.95 pp`) | 0.35 | 0.7151 (`+0.48 pp`) | 0.8339 | 0.8194 / 0.8489 |

- **Validation winner:** **`bce_dice` (geometric flips/rotations only)** wins on validation (`0.7185` tuned @ `0.35`, `0.7179` @ default `0.50` with `P = 0.8339 / R = 0.8377`), beating #4's tuned baseline by `+0.82 pp` and eliminating the `-5.50 pp` default-threshold calibration gap.
- **Photometric + scale augmentations on single-city Paris (honest reporting):** `bce_dice + aug` also beat #4 (`0.7151` vs `0.7103`, `+0.48 pp`) and reached its best epoch at epoch 30 (still improving), but trailed `bce_dice` alone by `-0.34 pp` on homogeneous single-sensor, single-city Paris tiles within a fixed 30-epoch budget. Those augmentations remain opt-in for multi-city / multi-sensor generalization in [issue #42](https://github.com/imharrisonking/canopy/issues/42), and `bce_dice + aug` was not evaluated on the held-out test split.

### One-shot held-out test comparison (146 test tiles)

With `ConvNeXt-Tiny U-Net (bce_dice, epoch 29)` frozen on validation, it was evaluated once on the identical 146 held-out Paris test tiles (`comparisons/issue41-paris-test-convnext-bce-dice`, commit `eaf728c`) alongside #4's `WBCE` baseline (including default `0.50` as a calibration check):

| Model (`ConvNeXt-Tiny U-Net`, 31.94M params, 19.0 ms A10) | Best epoch | Threshold | Test IoU | Test Dice | Test Precision | Test Recall | TP / FP / FN (M px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **#4 Baseline (`WBCE`, `pos_weight=10`)** | 26 | 0.85 (val-tuned) | 0.7180 | 0.8359 | 0.8311 | 0.8407 | 4.61 / 0.94 / 0.87 |
| **#41 Winner (`BCE+Dice`, default `0.50`)** | 29 | 0.50 (default) | **0.7260** (`+0.79 pp`) | **0.8412** | **0.8417** | 0.8408 | 4.61 / **0.87** / 0.87 |
| **#41 Winner (`BCE+Dice`, val-tuned `0.35`)** | 29 | 0.35 (val-tuned) | **0.7263** (`+0.82 pp`) | **0.8414** | 0.8332 | **0.8498** | **4.66** / 0.93 / **0.82** |

![Held-out test disagreements comparing ConvNeXt-Tiny WBCE (#4) vs BCE+Dice (#41) on AOI_3_Paris_img204, img1449, img1629, and img263](images/bce-dice-test-disagreements.jpg)

*Figure 6: Highest-disagreement held-out test tiles comparing #4's `WBCE @ 0.85` against #41's `BCE+Dice` (`@ 0.50` and `@ 0.35`). Error overlay: green = TP, red = FP, blue = FN.*

- **Validation-to-test transfer:** The `+0.82 pp` validation gain transferred identically to held-out test (`0.7180 → 0.7263` IoU, `0.8359 → 0.8414` Dice) with zero extra parameters, VRAM (`379.8 MiB`), or latency (`19.0 ms/tile`).
- **Calibration solved:** Default `threshold = 0.50` now delivers **`0.7260` test IoU** (`P = 0.8417`, `R = 0.8408`), cutting false positives by `7.5%` (`936k → 866k` px) relative to #4's tuned `0.85` operating point, while validation-tuned `0.35` recovers `+50k` additional building pixels (`FN: 873k → 823k` px).
- **Visual improvements & limits:** On `AOI_3_Paris_img1449`, `BCE+Dice` recovers the entire shaded half of the curved apartment roof (`0.689 → 0.795` IoU); on border sliver `img204`, it improves from `0.052 → 0.555`; on empty tile `img263`, it cuts spurious false positives by 33–37% (`5,515 → 3,461–3,688` px). Scope limits remain single seed (`42`) and single city (`AOI_3_Paris`); multi-AOI training moves to [issue #42](https://github.com/imharrisonking/canopy/issues/42).

#### Building-rich held-out test gallery (pages 1–3, `gallery_seed = 42`)

![Held-out test gallery page 3 comparing ConvNeXt-Tiny WBCE vs BCE+Dice on dense urban tiles img600, img689, img953, and img997](images/bce-dice-test-gallery-dense.jpg)

*Figure 7: Dense urban/suburban held-out test tiles (17–21% building coverage). On `AOI_3_Paris_img997`, `BCE+Dice` recovers the large circular white dome roof almost completely missed by `WBCE` (`0.671 → 0.731` IoU, `+6.0 pp`), while also tightening precision on `img689` (`0.766 → 0.776`) and `img953` (`0.734 → 0.741`).*

![Held-out test gallery page 2 comparing ConvNeXt-Tiny WBCE vs BCE+Dice on identical #4 reference tiles img1402, img1451, img1630, and img472](images/bce-dice-test-gallery-urban.jpg)

*Figure 8: Same four held-out test tile IDs featured in Figure 3 (`img1402`, `img1451`, `img1630`, `img472`). `BCE+Dice @ 0.50` trims courtyard and house-halo false positives on `img1402` (`P: 0.82 → 0.84`) and `img1451` (`0.785 → 0.790`), and lifts rural `img1630` (`0.656 → 0.694`), while `WBCE` holds a slight edge on the shaded top-left strip of commercial `img472` (`0.876` vs `0.861`).*

![Held-out test gallery page 1 comparing ConvNeXt-Tiny WBCE vs BCE+Dice on commercial and border tiles img1218, img1263, img1314, and img1359](images/bce-dice-test-gallery-commercial.jpg)

*Figure 9: Commercial and mixed residential tiles (`img1314`, `img1359`, 19.5–20.0% building coverage) plus AOI border strips (`img1218`, `img1263`). On `img1314`, `BCE+Dice` recovers the entire striped rectangular warehouse roof (`0.753 → 0.821` IoU, `+6.8 pp`, `P = 0.94`), while `WBCE` retains a slight edge on the thin border strips.*

## Multi-AOI scaling and cross-geography generalization (issue #42)

Following the single-city Paris upgrades above, [issue #42](https://github.com/imharrisonking/canopy/issues/42) expanded training to **all four official SpaceNet 2 AOIs** (`AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, `AOI_5_Khartoum`—**10,592 tiles**, 9.3× more training tiles than Paris alone) using the winning #41 recipe (`ConvNeXt-Tiny U-Net`, `bce_dice`, geometric flips/rotations only, 30 epochs, `seed = 42`, [`spacenet2-convnext-tiny-unet-all4-bce-dice.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-all4-bce-dice.toml)). For a narrative walkthrough of both #41 and #42, see [Tutorial 04: Loss Calibration and Multi-City Scaling Across SpaceNet 2](../tutorials/04-loss-calibration-and-multi-city-scaling.md).

### Frozen 4-AOI SpaceNet 2 snapshot (`spacenet2-all4-1km`)

- **Snapshot ID:** `3dca3c79267c3a810f535305ad0a9adc68e19965cb98d61d74811f9d38dd4d5c` (`3dca3c79267c`)
- **Zero-leakage Paris split verification:** Because each AOI's 1 km density-stratified spatial split runs independently in its local UTM zone with `seed = 42`, the `AOI_3_Paris` train (`802`), validation (`200`), and test (`146`) tile IDs inside `spacenet2-all4-1km` match `paris-full-1km` (`a8145f16dfbe`) with **zero differences**, enabling an exact leakage-free comparison on the identical 146 Paris test tiles.
- **Real-world SpaceNet 2 label hygiene:** Preparing Vegas, Shanghai, and Khartoum surfaced official OGR tile-clipping artifacts (`Point`/`LineString`/mixed `GeometryCollection` zero-area geometries and sub-pixel edge slivers); `canopy prepare-spacenet2` now skips zero-area clipping geometries and tolerates in-bounds sub-pixel slivers while still failing fast on out-of-bounds CRS/pairing errors.

| AOI | Split CRS | Total tiles | Train / Val / Test tiles | Train / Val / Test 1 km blocks | Bldg pixel % (tr / va / te) |
| --- | --- | ---: | ---: | ---: | ---: |
| `AOI_2_Vegas` | `EPSG:32611` | 3,850 | 2,754 / 580 / 516 | 158 / 34 / 34 | 18.66 / 19.60 / 19.49% |
| `AOI_3_Paris` | `EPSG:32631` | 1,148 | 802 / 200 / 146 | 46 / 10 / 10 | 6.25 / 8.22 / 8.88% |
| `AOI_4_Shanghai` | `EPSG:32651` | 4,582 | 3,204 / 660 / 718 | 217 / 47 / 47 | 11.92 / 13.24 / 11.81% |
| `AOI_5_Khartoum` | `EPSG:32636` | 1,012 | 709 / 150 / 153 | 73 / 15 / 15 | 16.36 / 21.30 / 11.22% |
| **Total (`spacenet2-all4-1km`)** | Per-AOI UTM | **10,592** | **7,469 / 1,590 / 1,533** | **494 / 106 / 106** | — |

![Frozen 4-AOI SpaceNet 2 1 km density-stratified RGB split maps across Vegas, Paris, Shanghai, and Khartoum](images/multi-aoi-split-maps.jpg)

*Figure 10: Per-AOI 1 km density-stratified RGB spatial splits for frozen snapshot `3dca3c79267c` across all four SpaceNet 2 cities.*

### Validation progression, threshold selection, and held-out test results

Run `issue42-convnext-tiny-all4-bce-dice-30ep/20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice` (Modal A10, commit `9beb57f`, `3.41 GiB` alloc / `4.34 GiB` reserved VRAM, ~4.3 min/epoch) improved smoothly through **epoch 30**, reaching **`0.7936` validation IoU** across all 1,590 validation tiles (`0.8459` Vegas, `0.7134` Paris, `0.7616` Shanghai, `0.7467` Khartoum). The single-pass validation threshold sweep selected **`threshold = 0.45`** (`0.79363` IoU vs `0.79357` at default `0.50`, a `0.006 pp` difference—confirming `bce_dice` stays sharply calibrated across all four cities).

![Per-city cross-geography test IoU comparing Paris-only #41 vs 4-AOI #42 alongside 30-epoch validation progression and threshold sweep](images/multi-aoi-results.png)

*Figure 11: Left — held-out test foreground IoU across all four cities (`1,533` tiles, `comparisons/issue42-all4-test-comparison`, commit `6877858`) comparing Paris-only `ConvNeXt-Tiny (#41 @ 0.35)` against 4-AOI `ConvNeXt-Tiny (#42 @ 0.45)`. Right — 30-epoch 4-AOI validation IoU curve and validation threshold sweep inset.*

#### Per-city cross-geography held-out test breakdown (1,533 tiles, snapshot `3dca3c79267c`)

| Held-out Test AOI | Tiles | Paris-only `#41 @ 0.35` IoU (P / R) | **4-AOI `#42 @ 0.45` IoU (Dice · P / R)** | **4-AOI `#42 @ 0.50` IoU (P / R)** | Gain (`#42 @ 0.45` vs `#41`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`AOI_2_Vegas`** | 516 | `0.5815` (`0.742 / 0.729`) | **`0.8528`** (`0.9206 · 0.915 / 0.927`) | **`0.8530`** (`0.918 / 0.924`) | **`+27.13 pp`** |
| **`AOI_3_Paris`** | 146 | `0.7263` (`0.833 / 0.850`) | **`0.7330`** (`0.8459 · 0.850 / 0.842`) | **`0.7323`** (`0.854 / 0.837`) | **`+0.67 pp`** |
| **`AOI_4_Shanghai`** | 718 | `0.2938` (`0.623 / 0.357`) | **`0.7744`** (`0.8729 · 0.867 / 0.879`) | **`0.7743`** (`0.870 / 0.876`) | **`+48.06 pp`** |
| **`AOI_5_Khartoum`** | 153 | `0.0663` (`0.816 / 0.067`) | **`0.6933`** (`0.8189 · 0.790 / 0.850`) | **`0.6932`** (`0.795 / 0.845`) | **`+62.70 pp`** |
| **Overall 4-AOI micro** | **1,533** | **`0.4423`** (`0.714 / 0.537`) | **`0.8003`** (`0.8891 · 0.882 / 0.897`) | **`0.8003`** (`0.885 / 0.893`) | **`+35.80 pp`** |

#### Direct progression on the identical 146 Paris held-out test tiles (`a8145f16dfbe`)

Evaluated together via `compare_remote --allow-cross-snapshot` (`comparisons/issue42-paris-test-comparison`, commit `6877858`):

| Milestone | Model & Recipe | Threshold | Paris Test IoU | Paris Test Dice | Precision | Recall | Test Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #3 | Plain U-Net (scratch, FP32, WBCE) | 0.50 | 0.4744 | 0.6435 | 0.5475 | 0.7805 | 0.5977 |
| #4 | ResNet-34 U-Net (Paris WBCE) | 0.75 | 0.6918 | 0.8178 | 0.7869 | 0.8512 | 0.3003 |
| #4 | ConvNeXt-Tiny U-Net (Paris WBCE) | 0.85 | 0.7180 | 0.8359 | 0.8311 | 0.8407 | 0.3039 |
| #41 | ConvNeXt-Tiny U-Net (Paris BCE+Dice) | 0.35 | 0.7263 | 0.8414 | 0.8332 | **0.8498** | 0.1381 |
| **#42** | **ConvNeXt-Tiny U-Net (4-AOI BCE+Dice)** | **0.45** | **`0.7330`** (`+0.67 pp`) | **`0.8459`** | `0.8503` | `0.8416` | **`0.1275`** |
| **#42** | **ConvNeXt-Tiny U-Net (4-AOI BCE+Dice)** | **0.50** | **`0.7323`** (`+0.60 pp`) | **`0.8455`** | **`0.8544`** | `0.8368` | **`0.1275`** |

- **Multi-city training helps Paris too (+0.67 pp, +1.50 pp over #4):** Scaling from 802 Paris tiles to 7,469 4-city tiles improves held-out Paris IoU from `0.7263 → 0.7330` (reducing Paris test loss `0.1381 → 0.1275` and boosting precision `0.8332 → 0.8503`, cutting false positives from `930k → 812k` px) with **zero extra parameters (`31.94M`), VRAM (`379.8 MiB`), or A10 latency (`19.1 ms/tile`)**.
- **Paris-only collapses out of domain (`0.4423` 4-AOI IoU):** The single-city Paris checkpoint misses 64% of Shanghai building pixels (`0.2938` IoU) and 93% of Khartoum desert roofs (`0.0663` IoU). Training across all four cities lifts overall micro IoU by **`+35.80 pp` (`0.4423 → 0.8003`)**, led by Vegas (`0.8528`), Shanghai (`0.7744`), Paris (`0.7330`), and Khartoum (`0.6933`).

### Side-by-side cross-city predictions and failure analysis

![Side-by-side held-out test comparison on Las Vegas tiles img1522, img1632, img1817, and img1959](images/multi-aoi-test-vegas.jpg)

*Figure 12: Held-out `AOI_2_Vegas` comparison (`gallery_seed = 42`). Paris-only misses desert residential roofs and bleeds false positives across apartment parking lots (`0.530–0.627` IoU); 4-AOI training lifts every tile sharply (`0.821–0.977` IoU).*

![Side-by-side held-out test comparison on Shanghai industrial and greenhouse tiles img4169, img5657, img6014, and img6789](images/multi-aoi-test-shanghai.jpg)

*Figure 13: Held-out `AOI_4_Shanghai` comparison (`img4169`, `img5657`, `img6014`, `img6789`). On `img5657`, Paris-only (`0.321`, `P = 0.45`) falsely marks rows of agricultural plastic greenhouses as buildings; 4-AOI (`0.690`, `P = 0.95`) rejects the greenhouses cleanly while recovering dark corrugated factory halls (`img6014`: `0.416 → 0.845`; `img6789`: `0.046 → 0.941`).*

![Surfaced 4-AOI disagreement and failure tiles across Shanghai and Paris](images/multi-aoi-test-disagreements.jpg)

*Figure 14: Highest-disagreement held-out test tiles across all 1,533 tiles (`comparisons/issue42-all4-test-comparison/comparison-disagreements.jpg`). Paris-only fails almost completely (`0.000–0.029` IoU) on large oblique/corrugated Shanghai port and factory complexes (`img1357`, `img3405`, `img1355`, `img3603`, `img3503`, `img6586`), whereas 4-AOI recovers `0.922–0.990` IoU (`ΔIoU = +0.92 to +0.97`) and cuts spurious FP on empty Shanghai tile `img1661` by 81% (`91,215 → 16,887` px).*

![Held-out 4-AOI predictions on Shanghai solar-panel commercial roof img1113 and dense Khartoum desert roofs img1437](images/multi-aoi-test-khartoum-shanghai.jpg)

*Figure 15: 4-AOI `ConvNeXt-Tiny (@ 0.45)` held-out test predictions (`prediction-gallery-preview-03.jpg`). Top (`AOI_4_Shanghai_img1113`): recovers a large solar-panel-covered commercial hall cleanly, with a thin red FP strip along the left off-nadir facade edge. Bottom (`AOI_5_Khartoum_img1437`): illustrates why Khartoum scores lowest in precision (`0.7898`, `0.6933` IoU)—sand-colored mud-brick compounds blend into narrow alleys and courtyards, causing adjacent flat roofs to merge (red FP in courtyard gaps) even while recall reaches `0.8502`.*

![Cross-city gallery covering Shanghai img7539, Khartoum img1563, Vegas AOI border img2397, and empty Paris img1394](images/multi-aoi-test-cross-city.jpg)

*Figure 16: Mixed 4-city gallery page (`gallery_seed = 42`). On `AOI_5_Khartoum_img1563`, 4-AOI lifts desert compound recovery from `0.476 → 0.755` (`R = 0.96`). On `AOI_2_Vegas_img2397`, the reference mask marks an AOI-edge strip empty (`0.0%` bldg) despite visible houses in RGB—both models accurately detect those unlabelled houses (an annotation-boundary artifact in SpaceNet 2).*

![Direct comparison on canonical Paris held-out test tiles img1402, img1451, img1630, and img472 across #4, #41, and #42](images/multi-aoi-paris-comparison.jpg)

*Figure 17: Identical four canonical Paris test tiles from Figures 3 and 8 (`a8145f16dfbe`), comparing `#4 WBCE`, `#41 Paris BCE+Dice`, and `#42 4-AOI BCE+Dice`. Multi-AOI training tightens precision on dense terraced Paris blocks (`img1402`, `P: 0.82 → 0.85`) and detached roofs (`img1451`: `0.785 → 0.796`, `P = 0.89`).*

*Attribution:* Figures are rendered derivatives of SpaceNet 2 (`AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, `AOI_5_Khartoum`) imagery and building footprints, CC BY-SA 4.0 (Van Etten, Lindenbaum & Bacastow, 2018).

## Distribution recommendation (handoff to issue #13)

**Recommended public bundle for [issue #13](https://github.com/imharrisonking/canopy/issues/13): 4-AOI `ConvNeXt-Tiny U-Net (BCE+Dice)` (`spacenet2-convnext-tiny-unet-all4-bce-dice`, epoch 30, `0.8003` 4-AOI test IoU / `0.7330` Paris test IoU @ `0.45`, and `0.8003` / `0.7323` @ default `0.50`), superseding the earlier Paris-only checkpoints (`0.7263` #41 / `0.7180` #4).**

| Model | Test IoU / Dice | `safetensors` | A10 GPU / CPU forward | Single-tile CPU CLI | Pretrained weight license | Role in Canopy |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Plain U-Net (scratch) | `0.4967` / `0.6637` | 7.51 MB | `8.1 ms` / `1.11 s` | `5.89 s` | MIT (scratch) | Baseline control |
| **EfficientNet-B0 U-Net** | `0.6798` / `0.8094` | **32.52 MB** | `11.4 ms` / `1.59 s` | `6.51 s` | **BSD-3-Clause** (`torchvision`) | Compact permissive option |
| ResNet-34 U-Net | `0.6918` / `0.8178` | 93.36 MB | `11.0 ms` / `1.76 s` | `5.88 s` | **BSD-3-Clause** (`torchvision`) | Classic CNN benchmark |
| **ConvNeXt-Tiny U-Net (Recommended)** | **`0.7180` / `0.8359`** | `121.87 MB` | `19.0 ms` / **`1.51 s`** | **`5.52 s`** | **BSD-3-Clause** (`torchvision`) | **Primary #13 public release** |
| Swin-V2-Tiny U-Net | `0.7013` / `0.8244` | `121.37 MB` | `27.7 ms` / `2.64 s` | `6.57 s` | **BSD-3-Clause** (`torchvision`) | Permissive ViT alternative |
| SegFormer-B0 | `0.6913` / `0.8175` | `14.20 MB` | **`8.1 ms` / `1.06 s`** | `6.57 s` | NVIDIA Non-Commercial (`other`) | Research reference only (not distributed) |

**Why ConvNeXt-Tiny U-Net is the best overall default:**
- **Highest accuracy by a clear margin:** `+22.1 pp` over Plain U-Net (`0.4967 → 0.7180`), `+2.6 pp` over ResNet-34 (`0.6918`) and SegFormer-B0 (`0.6913`), and `+1.7 pp` over Swin-V2-Tiny (`0.7013`), with the highest precision (`0.8311`) and fewest false-positive pixels (`0.94M`)—directly reducing area error for downstream solar PV screening ([issue #9](https://github.com/imharrisonking/canopy/issues/9)).
- **Clean MIT-compatible licensing:** `torchvision`'s `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` is BSD-3-Clause, avoiding the non-commercial restrictions of `nvidia/mit-b0`.
- **Practical local CPU & release footprint:** Its `121.87 MB` `safetensors` file fits comfortably on GitHub Releases, requires only `379.8 MiB` allocated GPU VRAM, and is actually **faster on a 2-vCPU laptop (`1.51 s` forward, `5.52 s` end-to-end)** than both ResNet-34 (`1.76 s` / `5.88 s`) and EfficientNet-B0 (`1.59 s` / `6.51 s`).

**When to consider alternatives:**
- **Smaller download / tightest VRAM (`EfficientNet-B0 U-Net`):** At `32.5 MB` and `224.4 MiB` peak VRAM, EfficientNet-B0 saves ~90 MB of download size while retaining `0.6798` test IoU (within `3.8 pp` of ConvNeXt-Tiny) under BSD-3-Clause.
- **Permissive hierarchical Vision Transformer (`Swin-V2-Tiny U-Net`):** Achieves `0.7013` test IoU and the lowest test BCE loss (`0.2706`) under BSD-3-Clause, making it a strong candidate for future ensemble or multi-AOI comparisons despite slower per-tile latency (`27.7 ms` A10 / `2.64 s` CPU).
- **Why SegFormer-B0 is excluded from public release:** Purely on speed and size (`14.2 MB`, `8.14 ms` A10, `1.06 s` CPU, `0.6913` test IoU), SegFormer-B0 is remarkably compact, but NVIDIA's `nvidia/mit-b0` weights carry a non-commercial license incompatible with Canopy's permissive MIT release bundle.

## Reproducing this comparison

```sh
# 1. Train pretrained candidates on Modal A10 (same paris-full-1km snapshot a8145f16dfbe)
for cfg_run in \
  "spacenet2-efficientnet-b0-unet.toml:issue4-efficientnet-b0-30ep" \
  "spacenet2-resnet34-unet.toml:issue4-resnet34-unet-30ep" \
  "spacenet2-convnext-tiny-unet.toml:issue4-convnext-tiny-30ep" \
  "spacenet2-swin-v2-t-unet.toml:issue4-swin-v2-t-30ep" \
  "spacenet2-segformer-b0.toml:issue4-segformer-b0-30ep"; do
  cfg="${cfg_run%%:*}"
  run_id="${cfg_run##*:}"
  uv run --locked --extra workflows modal run -m workflows.backends.modal \
    --action train \
    --manifest datasets/paris-full-1km/manifest.json \
    --config "$cfg" \
    --run-id "$run_id"
done

# 2. Tune foreground probability threshold on validation only
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/<run-id>/<timestamp>-<experiment> \
  --split validation \
  --tune-threshold

# 3. One-shot 6-model held-out test comparison, GPU latency benchmark, and side-by-side grids
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action compare \
  --manifest datasets/paris-full-1km/manifest.json \
  --split test \
  --run-id issue4-paris-test-6models \
  --inference-precision fp32 \
  --gallery-count 16 \
  --gallery-seed 42 \
  --candidates "Plain U-Net=runs/issue5-opt-eager-30ep/20261224T110908.035579Z-spacenet2-unet-opt-eager@0.65;EfficientNet-B0=runs/issue4-efficientnet-b0-30ep/20261225T094545.404176Z-spacenet2-efficientnet-b0-unet@0.75;ResNet-34=runs/issue4-resnet34-unet-30ep/20261224T224047.782366Z-spacenet2-resnet34-unet@0.75;ConvNeXt-Tiny=runs/issue4-convnext-tiny-30ep/20261225T094548.986593Z-spacenet2-convnext-tiny-unet@0.85;Swin-V2-Tiny=runs/issue4-swin-v2-t-30ep/20261225T094549.886241Z-spacenet2-swin-v2-t-unet@0.85;SegFormer-B0=runs/issue4-segformer-b0-30ep/20261224T224049.343489Z-spacenet2-segformer-b0@0.85"
# 4. Reproduce multi-AOI (#42) 4-city preparation, training, threshold tuning, and cross-snapshot comparisons
uv run --locked --extra workflows canopy-workflow download spacenet2-convnext-tiny-unet-all4-bce-dice
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action prepare \
  --dataset-name spacenet2-all4-1km \
  --aois AOI_2_Vegas,AOI_3_Paris,AOI_4_Shanghai,AOI_5_Khartoum
uv run --locked --extra workflows modal run --detach -m workflows.backends.modal \
  --action train \
  --manifest datasets/spacenet2-all4-1km/manifest.json \
  --config spacenet2-convnext-tiny-unet-all4-bce-dice.toml \
  --run-id issue42-convnext-tiny-all4-bce-dice-30ep
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate \
  --manifest datasets/spacenet2-all4-1km/manifest.json \
  --run-path runs/issue42-convnext-tiny-all4-bce-dice-30ep/20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice \
  --split validation \
  --tune-threshold
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action compare \
  --manifest datasets/spacenet2-all4-1km/manifest.json \
  --split test \
  --run-id issue42-all4-test-comparison \
  --allow-cross-snapshot \
  --candidates "Paris-only (#41 @ 0.35)=runs/issue41-convnext-tiny-bce-dice-30ep/20261227T213512.160449Z-spacenet2-convnext-tiny-unet-bce-dice@0.35;4-AOI (#42 @ 0.45)=runs/issue42-convnext-tiny-all4-bce-dice-30ep/20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice@0.45;4-AOI (#42 @ 0.50)=runs/issue42-convnext-tiny-all4-bce-dice-30ep/20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice@0.50"
```

Locally (CPU or CUDA), the same provider-neutral CLI runs `canopy evaluate --tune-threshold` and `canopy compare --manifest <manifest.json> --candidate "Label=runs/<run>@<thr>" ... --split test --device cpu --output-dir runs/compare-test` (adding `--allow-cross-snapshot` when comparing checkpoints trained on different snapshots).
