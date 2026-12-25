# Comparing CNNs, ConvNeXt, and Vision Transformers on SpaceNet 2

In [Tutorial 01](01-end-to-end-rooftop-segmentation.md) we built an end-to-end building-footprint pipeline around a scratch four-level U-Net, and in [Tutorial 02](02-profiling-and-optimizing-single-gpu-training.md) we profiled and sped up 30-epoch Modal A10 training from 24 minutes down to **9.2 minutes** (`spacenet2-unet-opt-eager.toml`).

Faster training opens the door to the real applied-ML question: **across modern pretrained CNNs, ConvNeXt, and hierarchical Vision Transformers, how much better do pretrained encoders perform on the exact same 802 Paris satellite tiles—and which architecture earns its latency, memory, and open-source licensing trade-offs?**

This tutorial walks through a controlled six-way comparison on the frozen `paris-full-1km` spatial split (`snapshot a8145f16dfbe`):

1. **Plain U-Net (`unet`)** — our 1.96M-parameter scratch baseline (MIT).
2. **EfficientNet-B0 U-Net (`efficientnet_unet`)** — an 8.47M-parameter compact inverted-residual CNN encoder (`torchvision`, BSD-3-Clause).
3. **ResNet-34 U-Net (`resnet_unet`)** — a 24.45M-parameter classic residual CNN encoder (`torchvision`, BSD-3-Clause).
4. **ConvNeXt-Tiny U-Net (`convnext_unet`)** — a 31.94M-parameter modernized `7×7` depthwise CNN encoder (`torchvision`, BSD-3-Clause).
5. **Swin-V2-Tiny U-Net (`swin_unet`)** — a 31.70M-parameter permissive hierarchical shifted-window Vision Transformer (`torchvision`, BSD-3-Clause).
6. **SegFormer-B0 (`segformer`)** — a 3.71M-parameter ultra-compact hierarchical Vision Transformer (`nvidia/mit-b0` via `transformers`, NVIDIA Non-Commercial — retained strictly as a research reference).

We keep the dataset snapshot, spatial split, input resolution (`650 × 650`), augmentation policy, loss function, and 30-epoch budget fixed, tune probability thresholds **strictly on validation**, and evaluate all six frozen choices **once** on the 146 held-out test tiles. The result is a **+22.1 percentage-point leap in held-out test IoU** (`0.4967 → 0.7180` for **ConvNeXt-Tiny U-Net**), a permissive transformer (`Swin-V2-Tiny`, `0.7013`) that beats non-commercial SegFormer-B0 (`0.6913`), and a clear, BSD-3-Clause-backed recommendation for public model release.

---

## Designing a Controlled Multi-Model Experiment

When comparing six model families, subtle leaks—different splits, silent preprocessing mismatches, or cherry-picking probability thresholds on the test set—invalidate the conclusions. Canopy enforces discipline across the pipeline by routing every architecture through one shared registry, one training loop, and a strict validation-before-test boundary:

```mermaid
flowchart LR
    cfg["Versioned Experiment TOML (6 architectures)"] --> reg["Model Registry (canopy.models.registry)"]
    snap["Frozen Snapshot a8145f16dfbe (802 train / 200 val / 146 test)"] --> train["canopy train (30 ep · Modal A10 · BF16)"]
    reg --> train
    train --> ckpt["best_model.pt (selected on val IoU)"]
    ckpt --> sweep["Validation Threshold Sweep (0.10..0.90 · val only)"]
    sweep --> freeze["Freeze Checkpoint + Threshold"]
    freeze --> compare["One-Shot Held-Out Test Comparison (canopy compare)"]
    compare --> out["Metrics, A10 VRAM/Latency & Side-by-Side Failure Grids"]
```

### Three Engineering Choices That Keep the Pipeline Clean

1. **Model-side ImageNet normalization (`persistent=False` buffers):** SpaceNet 2 `PS-RGB` imagery is 11-bit digital numbers divided by `image_scale = 2047.0`. Plain U-Net consumes those `[0, 1]` values directly, whereas ImageNet-pretrained backbones expect per-channel ImageNet standardization (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`). Placing that standardization inside each pretrained model's `forward()` keeps `SpaceNetDataset`, `canopy evaluate`, and `canopy infer` 100% identical across all six architectures—with no extra preprocessing flags for end users to misconfigure.
2. **Offline architecture instantiation (`load_pretrained=False`):** Pretrained weights are fetched *only* when initializing a new training run. Evaluation, `canopy export-bundle`, `canopy infer`, and offline CI smoke tests construct the exact model graph locally with zero network calls before loading our fine-tuned `best_model.pt` or `model.safetensors`.
3. **Architecture-appropriate optimizer schedules:** Pretrained backbones—and transformers or LayerNorm CNNs like ConvNeXt especially—diverge at scratch-CNN learning rates (`1e-3`) and suffer noisy BatchNorm updates at `batch_size = 2`. We keep the dataset, flips/rotations, weighted BCE loss (`positive_weight = 10.0`), `seed = 42`, and 30-epoch budget identical while using `batch_size = 4` and a 2-epoch linear warmup + cosine learning-rate decay (`lr = 5e-4` for EfficientNet-B0, `3e-4` for ResNet-34, `2e-4` with `weight_decay = 0.01` for ConvNeXt-Tiny and SegFormer-B0, and `1.5e-4` with `weight_decay = 0.01` for Swin-V2-Tiny), recorded explicitly in versioned TOMLs.

---

## Step 1: Training All Six Models on Modal A10

Every run trained on the exact same Modal container class (NVIDIA A10 `22.08 GiB`, 2 physical CPU cores, 16 GiB RAM, Python `3.15.2`, PyTorch `2.15.0+cu132`) against `datasets/paris-full-1km/manifest.json` (`a8145f16dfbe`):

```sh
# Example: launch a pretrained candidate on Modal A10
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-convnext-tiny-unet.toml \
  --run-id issue4-convnext-tiny-30ep
```

We reused [Tutorial 02](02-profiling-and-optimizing-single-gpu-training.md)'s completed `issue5-opt-eager-30ep` run as the Plain U-Net control (same snapshot, 30 epochs, BF16 + NHWC + 2 workers, test split previously untouched), and ran the five pretrained configs (`spacenet2-efficientnet-b0-unet.toml`, `spacenet2-resnet34-unet.toml`, `spacenet2-convnext-tiny-unet.toml`, `spacenet2-swin-v2-t-unet.toml`, and `spacenet2-segformer-b0.toml`):

| Model | Config | Params | License | Train time (30 ep) | Peak train VRAM (alloc / res) | Best epoch |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Plain U-Net** | `spacenet2-unet-opt-eager.toml` | 1.96M | MIT (scratch) | 9.2 min (`553 s`) | `0.89 / 1.08 GiB` | 30 |
| **EfficientNet-B0 U-Net** | `spacenet2-efficientnet-b0-unet.toml` | 8.47M | BSD-3-Clause | 11.0 min (`661 s`) | `2.62 / 3.51 GiB` | 26 |
| **ResNet-34 U-Net** | `spacenet2-resnet34-unet.toml` | 24.45M | BSD-3-Clause | 10.9 min (`654 s`) | `2.00 / 2.69 GiB` | 26 |
| **ConvNeXt-Tiny U-Net** | `spacenet2-convnext-tiny-unet.toml` | 31.94M | BSD-3-Clause | 17.6 min (`1,055 s`) | `3.41 / 4.33 GiB` | 26 |
| **Swin-V2-Tiny U-Net** | `spacenet2-swin-v2-t-unet.toml` | 31.70M | BSD-3-Clause | 29.0 min (`1,740 s`) | `4.85 / 5.68 GiB` | 20 |
| **SegFormer-B0** (NC ref) | `spacenet2-segformer-b0.toml` | 3.71M | NVIDIA NC | 8.0 min (`477 s`) | `1.83 / 2.28 GiB` | 23 |

All five new pretrained training runs plus validation sweeps and the 6-model held-out test comparison completed well under 90 minutes of total A10 GPU time (~$1.75 in metered credits, `$0.00` billed).

---

## Step 2: Validation Curves & Why Threshold Calibration Matters

Because buildings occupy only ~6–9% of pixels in SpaceNet 2 Paris, our training loss weights building pixels **10×** heavier than background (`positive_weight = 10.0`). That boosts recall early in training, but it also pushes predicted probabilities upward—meaning the default `0.50` cutoff is overly aggressive ("trigger-happy").

Before touching the test split, we swept probability thresholds from `0.10` to `0.90` (step `0.05`) in a single pass on the **200-tile validation split** for each model's selected `best_model.pt`:

```sh
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/<run-id>/<timestamp>-<experiment> \
  --split validation \
  --tune-threshold
```

![Validation IoU across 30 epochs and validation threshold sweep across all six architectures](images/model-comparison-curves.png)

Look closely at both panels above:

- **Left (epoch curves at default threshold `0.50`):** Scratch Plain U-Net oscillates wildly from epoch to epoch (`0.26`–`0.53`). All five pretrained models jump straight to **`0.38–0.50` IoU on epoch 1**—nearly matching Plain U-Net's 30-epoch peak after a single pass—and climb smoothly under cosine decay. **ConvNeXt-Tiny** pulls ahead after epoch 15 and stays on top.
- **Right (validation threshold sweep):** Every curve peaks smoothly well above `0.50` (`0.65` for Plain U-Net, `0.75` for EfficientNet-B0 and ResNet-34, and `0.85` for ConvNeXt-Tiny, Swin-V2-Tiny, and SegFormer-B0). At `0.50`, SegFormer-B0 looked `4.5 pp` behind ResNet-34 (`0.6016` vs `0.6464`) and Swin-V2-Tiny looked behind ResNet-34 (`0.6379` vs `0.6464`), even though both transformers had much lower validation loss (`0.247–0.248`). Raising each model to its validation-optimal cutoff revealed the true ranking:

| Model | Val IoU @ 0.50 | Selected threshold | Val IoU @ tuned | Val Dice | Val Precision | Val Recall | Val Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** | 0.5337 | **0.65** | **0.5458** | 0.7062 | 0.6598 | 0.7596 | 0.4526 |
| **EfficientNet-B0 U-Net** | 0.6407 | **0.75** | **0.6723** | 0.8041 | 0.7777 | 0.8322 | 0.3109 |
| **SegFormer-B0** (NC ref) | 0.6016 | **0.85** | **0.6793** | 0.8090 | 0.7740 | 0.8474 | 0.2469 |
| **ResNet-34 U-Net** | 0.6464 | **0.75** | **0.6808** | 0.8101 | 0.7830 | 0.8391 | 0.2891 |
| **Swin-V2-Tiny U-Net** | 0.6379 | **0.85** | **0.6982** | 0.8223 | 0.8160 | 0.8286 | 0.2478 |
| **ConvNeXt-Tiny U-Net** | 0.6553 | **0.85** | **0.7103** | 0.8306 | 0.8170 | 0.8447 | 0.2734 |

---

## Step 3: One-Shot Held-Out Test Comparison & Inference Cost

With all six `(best_model.pt, threshold)` pairs frozen from validation, we ran a single held-out comparison (`comparisons/issue4-paris-test-6models`, commit `ee9bcf0`) across the 146 untouched test tiles. The same command computes micro-aggregated test metrics, benchmarks isolated single-tile FP32 GPU latency and peak CUDA VRAM (`10` warm-up tiles + `3` repeats × `32` preloaded `650 × 650` tiles, with evaluation tensors cleared beforehand), and renders 8-column side-by-side grids on identical tile IDs:

```sh
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action compare \
  --manifest datasets/paris-full-1km/manifest.json \
  --split test \
  --run-id issue4-paris-test-6models \
  --inference-precision fp32 \
  --gallery-count 16 \
  --gallery-seed 42 \
  --candidates "Plain U-Net=runs/issue5-opt-eager-30ep/20261224T110908.035579Z-spacenet2-unet-opt-eager@0.65;EfficientNet-B0=runs/issue4-efficientnet-b0-30ep/20261225T094545.404176Z-spacenet2-efficientnet-b0-unet@0.75;ResNet-34=runs/issue4-resnet34-unet-30ep/20261224T224047.782366Z-spacenet2-resnet34-unet@0.75;ConvNeXt-Tiny=runs/issue4-convnext-tiny-30ep/20261225T094548.986593Z-spacenet2-convnext-tiny-unet@0.85;Swin-V2-Tiny=runs/issue4-swin-v2-t-30ep/20261225T094549.886241Z-spacenet2-swin-v2-t-unet@0.85;SegFormer-B0=runs/issue4-segformer-b0-30ep/20261224T224049.343489Z-spacenet2-segformer-b0@0.85"
```

![Held-out test quality metrics and comparable A10 GPU inference latency across all six models](images/model-comparison-test-metrics.png)

We also exported each run to a portable `safetensors` bundle (`canopy export-bundle`) and measured comparable local CPU inference on a 2-vCPU Linux host (`--device cpu`) against the real committed Paris tile `AOI_3_Paris_img1648.tif`:

| Model | Test IoU | Test Dice | Test P / R | `safetensors` | A10 GPU (FP32) | A10 Peak VRAM (alloc / res) | Local CPU forward | Local CPU `canopy infer` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** (`thr 0.65`) | **0.4967** | 0.6637 | 0.6433 / 0.6855 | 7.51 MB | `8.11 ms/tile` | `257.4 / 348.0 MiB` | `1,105 ms` | `5.89 s` |
| **EfficientNet-B0** (`thr 0.75`) | **0.6798** | 0.8094 | 0.7958 / 0.8234 | 32.52 MB | `11.40 ms/tile` | **`224.4 / 336.0 MiB`** | `1,586 ms` | `6.51 s` |
| **SegFormer-B0** (`thr 0.85`, NC) | **0.6913** | 0.8175 | 0.7778 / 0.8615 | 14.20 MB | **`8.14 ms/tile`** | `264.8 / 334.0 MiB` | **`1,064 ms`** | `6.57 s` |
| **ResNet-34** (`thr 0.75`) | **0.6918** | 0.8178 | 0.7869 / 0.8512 | 93.36 MB | `10.99 ms/tile` | `311.5 / 426.0 MiB` | `1,762 ms` | `5.88 s` |
| **Swin-V2-Tiny** (`thr 0.85`) | **0.7013** | 0.8244 | 0.8162 / 0.8328 | 121.37 MB | `27.72 ms/tile` | `345.3 / 546.0 MiB` | `2,637 ms` | `6.57 s` |
| **ConvNeXt-Tiny** (`thr 0.85`) | **0.7180** | **0.8359** | **0.8311** / 0.8407 | 121.87 MB | `18.98 ms/tile` | `379.8 / 486.0 MiB` | `1,509 ms` | **`5.52 s`** |

Three takeaways jump straight off the chart:

1. **ConvNeXt-Tiny U-Net is the clear accuracy leader (`0.7180` test IoU, +22.1 pp over scratch U-Net):** Its `7×7` depthwise convolutions and larger receptive field push precision up to **`0.8311`** (cutting false positives to `0.94M` px—less than half of Plain U-Net's `2.08M` and 26% fewer than ResNet-34's `1.26M`). Surprisingly, its stride-4 stem also makes it **faster on local CPU than ResNet-34** (`1,509 ms` vs `1,762 ms`).
2. **Swin-V2-Tiny U-Net (`0.7013` test IoU) proves permissive transformers beat SegFormer-B0:** With BSD-3-Clause `torchvision` weights, Swin-V2-Tiny surpasses both ResNet-34 (`0.6918`) and non-commercial SegFormer-B0 (`0.6913`) while achieving the lowest held-out BCE loss (`0.2706`). The price is latency: shifted-window attention takes `27.7 ms/tile` on A10 and `2.64 s/tile` on CPU.
3. **EfficientNet-B0 (`0.6798`) and SegFormer-B0 (`0.6913`) define the lightweight frontier:** EfficientNet-B0 gives +18.3 pp over scratch U-Net in a `32.5 MB` BSD-3-Clause bundle with the **lowest GPU VRAM (`224.4 MiB`)** of any model—even lower than Plain U-Net. SegFormer-B0 remains astonishingly fast and tiny (`14.2 MB`, `8.14 ms` A10, `1,064 ms` CPU), though its `nvidia/mit-b0` weights are non-commercial.

---

## Step 4: Reading the Side-by-Side Held-Out Predictions & Failures

Aggregate IoU hides *how* models fail. `canopy compare` renders both standard seeded gallery tiles and the highest-disagreement / failure tiles across identical tile IDs (`green = TP`, `red = FP`, `blue = FN`).

### Representative Held-Out Test Tiles

![Side-by-side held-out test predictions across all six models on AOI_3_Paris_img1402, img1451, img1630, and img472](images/model-comparison-test-gallery.jpg)

- **Dense Paris blocks (`img1402`, 23.4% bldg):** Plain U-Net (`0.557`) smears red false positives into streets and courtyards. All five pretrained models (`0.653–0.673`, led by **Swin-V2-Tiny `0.673`**) tighten edges considerably—yet **every binary semantic model still glues tightly packed terraced houses together**, confirming that instance separation needs boundary-aware targets rather than just a stronger semantic encoder.
- **Detached suburban houses (`img1451`, 22.0% bldg):** **ConvNeXt-Tiny (`0.785`)** and **Swin-V2-Tiny (`0.775`)** trace the crispest individual roofs, eliminating the thick red halos left by Plain U-Net (`0.640`).
- **Lone rural house (`img1630`, 1.0% bldg):** All five pretrained encoders ignore the bright gravel driveway that fools Plain U-Net (`0.360, P = 0.43`), with **EfficientNet-B0 (`0.733`)** and ResNet-34 (`0.707`) sharpest on this small isolated footprint.
- **Large commercial roof & bright courtyard (`img472`, 10.8% bldg):** Plain U-Net drops half the big roof (blue FN, `0.474`) while hallucinating red false positives on the white court. **ConvNeXt-Tiny (`0.876`, precision `0.96`)**, ResNet-34 (`0.858`), SegFormer-B0 (`0.857`), and EfficientNet-B0 (`0.842`) nail the roof and reject the courtyard cleanly; Swin-V2-Tiny (`0.782`) catches the roof (`R = 0.93`) but picks up some false positives on the white court.

### Surfaced Disagreements and Failure Modes

![Surfaced held-out test disagreements and failure modes across all six models on AOI_3_Paris_img510, img951, img554, and img56](images/model-comparison-test-disagreements.jpg)

- **Giant dark warehouse (`img510`, 59.6% bldg, `ΔIoU = 0.71`):** The single biggest win for transfer learning. Plain U-Net (`0.226, R = 0.25`) only traces the outer rim and misses almost the entire flat dark interior because up close it looks like asphalt. Every pretrained model (`0.833–0.933`, led by **ResNet-34 `0.933`** and SegFormer-B0 `0.898`) uses wider visual context to recover the full roof—critical for downstream solar PV screening, where large flat commercial roofs hold the highest capacity.
- **Clipped border slivers (`img951` and `img554`):** On `img951`, **all four U-Net-decoder pretrained models** (`ResNet-34 0.655`, `ConvNeXt-Tiny 0.566`, `EfficientNet-B0 0.514`, `Swin-V2-Tiny 0.431`) catch the tiny partial building right on the valid/nodata edge, whereas both Plain U-Net (`0.000`) and SegFormer-B0 (`0.000`, which bilinearly upsamples 4× from a 1/4-resolution All-MLP head) miss it. On `img554`, all six models miss a ~10-pixel corner sliver next to a highway interchange (`0.000`).
- **Unlabelled construction / annotation gap (`img56`, 0.0% reference bldg):** The SpaceNet mask marks this tile empty even though white house foundations appear along the cul-de-sac. Plain U-Net fires heavily (`9,954` FP px) and Swin-V2-Tiny moderately (`4,241` FP px), while ResNet-34 (`644` px), EfficientNet-B0 (`461` px), SegFormer-B0 (`377` px), and especially **ConvNeXt-Tiny (`19` px)** stay conservative.

---

## Step 5: Which Model Should We Distribute?

Adding ConvNeXt-Tiny, Swin-V2-Tiny, and EfficientNet-B0 turned an uncomfortable efficiency-vs-licensing dilemma into a clean engineering decision:

- **Best overall accuracy + permissive license + fast local CPU (`ConvNeXt-Tiny U-Net`, BSD-3-Clause):** Highest held-out test IoU (`0.7180`) and Dice (`0.8359`), sharpest precision (`0.8311`), fastest end-to-end single-tile CPU CLI wall time (`5.52 s`), `379.8 MiB` GPU VRAM, and a `121.9 MB` `safetensors` bundle that fits comfortably on GitHub Releases.
- **Best compact permissive alternative (`EfficientNet-B0 U-Net`, BSD-3-Clause):** `32.5 MB` download, lowest GPU VRAM (`224.4 MiB`), and `0.6798` test IoU—great if we later want a lightweight companion release.
- **Best permissive transformer (`Swin-V2-Tiny U-Net`, BSD-3-Clause):** `0.7013` test IoU and lowest test loss (`0.2706`), proving hierarchical Vision Transformers work well under permissive weights even though shifted-window latency (`27.7 ms` A10 / `2.64 s` CPU) makes ConvNeXt-Tiny more practical as the single default.
- **Why SegFormer-B0 stays a research reference:** Its `14.2 MB` size and `8.14 ms` A10 latency are impressive, but `nvidia/mit-b0` carries a non-commercial license incompatible with Canopy's MIT release bundle—and ConvNeXt-Tiny beats it by `+2.7 pp` IoU anyway.

**Decision for [issue #13](https://github.com/imharrisonking/canopy/issues/13):** Distribute **ConvNeXt-Tiny U-Net (`epoch 26`, `threshold = 0.85`)** as Canopy's first public model release.

---

## Limitations & What's Next

- **Single city, single seed:** These scores measure held-out Paris neighborhoods under one random seed (`42`), not cross-city generalization to Vegas, Shanghai, or Khartoum.
- **Incremental middle-tier accuracy roadmap:** Starting from our frozen **ConvNeXt-Tiny U-Net (`0.7180` test IoU)** baseline, we will measure each modeling improvement one step at a time against the same evaluation discipline:
  1. **BCE + Dice loss & richer augmentations ([issue #41](https://github.com/imharrisonking/canopy/issues/41)):** Replace pure weighted BCE (`positive_weight = 10.0`) with composite BCE + Dice (removing the probability shift that forced `0.85` cutoffs) and add scale/photometric augmentations.
  2. **Multi-AOI SpaceNet 2 training ([issue #42](https://github.com/imharrisonking/canopy/issues/42)):** Train across all four cities (`Paris`, `Vegas`, `Shanghai`, `Khartoum`) and report both per-AOI and combined test IoU.
  3. **Separating touching rowhouses ([issue #7](https://github.com/imharrisonking/canopy/issues/7)):** Add polygon-derived boundary/contact targets + watershed post-processing so adjacent terraced roofs split into individual building footprints.
  4. **Crisp vectorized polygons & TTA ([issue #43](https://github.com/imharrisonking/canopy/issues/43)):** Add 8× dihedral test-time augmentation and orthogonal polygon regularization for clean CAD/GIS-grade footprints.
- **Downstream solar PV screening ([issue #9](https://github.com/imharrisonking/canopy/issues/9)):** The `+22.1 pp` jump—and cutting false-positive pixels by 55% while recovering large commercial roofs—gives Canopy a far more trustworthy footprint layer for area-based PV estimates.

---

## Data Attribution

All comparison figures are rendered derivatives of SpaceNet 2 `AOI_3_Paris` satellite imagery and building annotations licensed under **CC BY-SA 4.0** ([SpaceNet Buildings Dataset v2](https://spacenet.ai/spacenet-buildings-dataset-v2/)).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. https://arxiv.org/abs/1807.01232
