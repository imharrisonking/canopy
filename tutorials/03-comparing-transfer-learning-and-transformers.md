# Comparing Transfer Learning and a Vision Transformer on SpaceNet 2

In [Tutorial 01](01-end-to-end-rooftop-segmentation.md) we built an end-to-end building-footprint pipeline around a scratch four-level U-Net, and in [Tutorial 02](02-profiling-and-optimizing-single-gpu-training.md) we profiled and sped up 30-epoch Modal A10 training from 24 minutes down to **9.2 minutes** (`spacenet2-unet-opt-eager.toml`).

Faster training opens the door to the real applied-ML question: **how much better do modern pretrained encoders perform on the exact same 802 Paris satellite tiles, and does the extra model size earn its latency, memory, and licensing cost?**

This tutorial walks through a controlled three-way comparison on the frozen `paris-full-1km` spatial split (`snapshot a8145f16dfbe`):

1. **Plain U-Net (`unet`)** — our 1.96M-parameter baseline trained from scratch.
2. **Pretrained ResNet-34 U-Net (`resnet_unet`)** — a 24.45M-parameter CNN initialized with ImageNet-1k weights (`torchvision`) and paired with a bilinear U-Net skip decoder.
3. **Compact SegFormer-B0 (`segformer`)** — a 3.71M-parameter hierarchical vision transformer (`nvidia/mit-b0` via `transformers`) with an All-MLP decode head.

We keep the dataset snapshot, spatial split, input resolution (`650 × 650`), augmentation policy, loss function, and 30-epoch budget fixed, tune probability thresholds **strictly on validation**, and evaluate all three frozen choices **once** on the 146 held-out test tiles. The result is a **+19.5 percentage-point jump in held-out test IoU** (`0.4967 → 0.6918 / 0.6913`), a surprising dead-heat quality tie between ResNet-34 U-Net and SegFormer-B0, and a real-world engineering trade-off between **compute efficiency** and **open-source weight licensing**.

---

## Designing a Controlled Multi-Model Experiment

When comparing model families, subtle leaks—different splits, silent preprocessing mismatches, or cherry-picking probability thresholds on the test set—invalidate the conclusions. Canopy enforces discipline across the pipeline by routing every architecture through one shared registry, one training loop, and a strict validation-before-test boundary:

```mermaid
flowchart LR
    cfg["Versioned Experiment TOML (unet / resnet_unet / segformer)"] --> reg["Model Registry (canopy.models.registry)"]
    snap["Frozen Snapshot a8145f16dfbe (802 train / 200 val / 146 test)"] --> train["canopy train (30 ep · Modal A10 · BF16)"]
    reg --> train
    train --> ckpt["best_model.pt (selected on val IoU)"]
    ckpt --> sweep["Validation Threshold Sweep (0.10..0.90 · val only)"]
    sweep --> freeze["Freeze Checkpoint + Threshold"]
    freeze --> compare["One-Shot Held-Out Test Comparison (canopy compare)"]
    compare --> out["Metrics, A10 VRAM/Latency & Side-by-Side Failure Grids"]
```

### Three Engineering Choices That Keep the Pipeline Clean

1. **Model-side ImageNet normalization (`persistent=False` buffers):** SpaceNet 2 `PS-RGB` imagery is 11-bit digital numbers divided by `image_scale = 2047.0`. Plain U-Net consumes those `[0, 1]` values directly, whereas ImageNet-pretrained backbones expect per-channel ImageNet standardization (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`). Placing that standardization inside `ResNetUNet.forward` and `SegFormerSegmentation.forward` keeps `SpaceNetDataset`, `canopy evaluate`, and `canopy infer` 100% identical across architectures—with no extra preprocessing flags for end users to misconfigure.
2. **Offline architecture instantiation (`load_pretrained=False`):** Pretrained weights are fetched *only* when initializing a new training run. Evaluation, `canopy export-bundle`, `canopy infer`, and offline CI smoke tests construct the exact `ResNetUNet` or `SegformerConfig` graph locally with zero network calls before loading our fine-tuned `best_model.pt` or `model.safetensors`.
3. **Architecture-appropriate optimizer schedules:** Pretrained backbones—and transformers especially—diverge at scratch-CNN learning rates (`1e-3`) and suffer noisy BatchNorm updates at `batch_size = 2`. We keep the dataset, flips/rotations, weighted BCE loss (`positive_weight = 10.0`), `seed = 42`, and 30-epoch budget identical while using `batch_size = 4` and a 2-epoch linear warmup + cosine learning-rate decay (`lr = 3e-4` for ResNet-34 U-Net, `lr = 2e-4` with `weight_decay = 0.01` for SegFormer-B0), recorded explicitly in versioned TOMLs.

---

## Step 1: Training All Three Models on Modal A10

Every run trained on the exact same Modal container class (NVIDIA A10 `22.08 GiB`, 2 physical CPU cores, 16 GiB RAM, Python `3.15.2`, PyTorch `2.15.0+cu132`) against `datasets/paris-full-1km/manifest.json` (`a8145f16dfbe`):

```sh
# Train pretrained ResNet-34 U-Net (30 epochs on Modal A10)
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-resnet34-unet.toml \
  --run-id issue4-resnet34-unet-30ep

# Train pretrained SegFormer-B0 (30 epochs on Modal A10)
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-segformer-b0.toml \
  --run-id issue4-segformer-b0-30ep
```

We reused [Tutorial 02](02-profiling-and-optimizing-single-gpu-training.md)'s completed `issue5-opt-eager-30ep` run as the Plain U-Net control (same snapshot, 30 epochs, BF16 + NHWC + 2 workers, test split previously untouched).

| Model | Config | Params | Train time (30 ep) | Peak train VRAM (alloc / res) | Best epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| **Plain U-Net** | `spacenet2-unet-opt-eager.toml` | 1.96M | 9.2 min (`553 s`) | `0.89 / 1.08 GiB` | 30 |
| **ResNet-34 U-Net** | `spacenet2-resnet34-unet.toml` | 24.45M | 10.9 min (`654 s`) | `2.00 / 2.69 GiB` | 26 |
| **SegFormer-B0** | `spacenet2-segformer-b0.toml` | 3.71M | 8.0 min (`477 s`) | `1.83 / 2.28 GiB` | 23 |

Despite having 12× more parameters than Plain U-Net, ResNet-34 U-Net finished 30 epochs in under 11 minutes (~$0.22 on Modal A10), and SegFormer-B0 actually trained *faster* than Plain U-Net (`8.0 min` vs `9.2 min`) because its stride-4 patch embedding operates on smaller spatial feature maps.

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

![Validation IoU across 30 epochs and validation threshold sweep across Plain U-Net, ResNet-34 U-Net, and SegFormer-B0](images/model-comparison-curves.png)

Look closely at both panels above:

- **Left (epoch curves at default threshold `0.50`):** Scratch Plain U-Net bounces wildly from epoch to epoch (`0.26`–`0.53`). Both pretrained models jump straight to **`0.40–0.50` IoU on epoch 1**—nearly matching Plain U-Net's final 30-epoch score after a single pass—and climb smoothly under cosine decay.
- **Right (validation threshold sweep):** Every curve peaks smoothly well above `0.50` (`0.65` for Plain U-Net, `0.75` for ResNet-34 U-Net, `0.85` for SegFormer-B0). At `0.50`, SegFormer-B0 looked `4.5 pp` *behind* ResNet-34 U-Net (`0.6016` vs `0.6463`), even though SegFormer's validation loss was actually lower (`0.2469` vs `0.2891`). Raising each model to its validation-optimal cutoff closed the gap completely:

| Model | Val IoU @ 0.50 | Selected threshold | Val IoU @ tuned | Val Dice | Val Precision | Val Recall | Val Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** | 0.5336 | **0.65** | **0.5458** | 0.7062 | 0.6598 | 0.7596 | 0.4526 |
| **ResNet-34 U-Net** | 0.6463 | **0.75** | **0.6808** | 0.8101 | 0.7830 | 0.8391 | 0.2891 |
| **SegFormer-B0** | 0.6016 | **0.85** | **0.6793** | 0.8090 | 0.7740 | 0.8474 | 0.2469 |

---

## Step 3: One-Shot Held-Out Test Comparison & Inference Cost

With all three `(best_model.pt, threshold)` pairs frozen from validation, we ran a single held-out comparison (`comparisons/issue4-paris-test-v3`, commit `3ede2d8`) across the 146 untouched test tiles. The same command computes micro-aggregated test metrics, benchmarks isolated single-tile FP32 GPU latency and peak CUDA VRAM (`10` warm-up tiles + `3` repeats × `32` preloaded `650 × 650` tiles, with evaluation tensors cleared first), and renders side-by-side grids on identical tile IDs:

```sh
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

![Held-out test quality metrics and comparable A10 GPU inference latency across models](images/model-comparison-test-metrics.png)

We also exported each run to a portable `safetensors` bundle (`canopy export-bundle`) and measured comparable local CPU inference on a 2-vCPU Linux host (`--device cpu`) against the real committed Paris tile `AOI_3_Paris_img1648.tif`:

| Model | Test IoU | Test Dice | Test P / R | `safetensors` | A10 GPU (FP32) | A10 Peak VRAM (alloc / res) | Local CPU forward | Local CPU `canopy infer` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain U-Net** (`thr 0.65`) | **0.4967** | 0.6637 | 0.6433 / 0.6855 | 7.51 MB | `8.10 ms/tile` | `257.4 / 348.0 MiB` | `1,105 ms` | `5.89 s` |
| **ResNet-34 U-Net** (`thr 0.75`) | **0.6918** | 0.8178 | 0.7869 / 0.8512 | 93.36 MB | `10.99 ms/tile` | `311.5 / 426.0 MiB` | `1,762 ms` | `5.88 s` |
| **SegFormer-B0** (`thr 0.85`) | **0.6913** | 0.8175 | 0.7778 / 0.8615 | 14.20 MB | `8.09 ms/tile` | `264.8 / 334.0 MiB` | `1,064 ms` | `6.57 s` |

Two takeaways stand out:

1. **Transfer learning is decisive (+19.5 pp test IoU):** Both pretrained architectures jump from `0.4967` to `~0.691` IoU, cutting missed building pixels by more than half (`1.72M → 0.82M / 0.76M` FN pixels) and cutting false positives by over 35%.
2. **ResNet-34 U-Net vs SegFormer-B0 is a quality tie (`ΔIoU = 0.0004`):** On a single seed and 146 Paris tiles, `0.6918` vs `0.6913` is statistically indistinguishable. ResNet-34 U-Net is marginally sharper on precision (`0.7869` vs `0.7778`), while SegFormer-B0 is marginally higher on recall (`0.8615` vs `0.8512`) and lower on loss (`0.2711` vs `0.3003`).

---

## Step 4: Reading the Side-by-Side Held-Out Predictions & Failures

Aggregate IoU hides *how* models fail. `canopy compare` renders both standard seeded gallery tiles and the highest-disagreement / failure tiles across identical tile IDs (`green = TP`, `red = FP`, `blue = FN`).

### Representative Held-Out Test Tiles

![Side-by-side held-out test predictions on AOI_3_Paris_img1402, img1451, img1630, and img472](images/model-comparison-test-gallery.jpg)

- **Dense Paris blocks (`img1402`, 23.4% bldg):** Plain U-Net (`0.557`) smears red false positives into streets and courtyards. Both pretrained models (`0.666` / `0.657`) tighten edges considerably—yet **all three binary models still glue tightly packed terraced houses together**, confirming that instance separation needs boundary-aware targets rather than just a stronger semantic encoder.
- **Detached suburban houses (`img1451`, 22.0% bldg) & lone rural house (`img1630`, 1.0% bldg):** Pretrained encoders trace clean footprints (`0.766` / `0.748` on `img1451`) and ignore bright gravel driveways that fool Plain U-Net (`0.360, P = 0.43` on `img1630`).
- **Large commercial roof & bright courtyard (`img472`, 10.8% bldg):** Plain U-Net drops half the big roof (blue FN, `0.474`) while hallucinating red false positives on the white court. Both pretrained models nail the roof (`0.858` / `0.857`, precision `0.95`–`0.97`) and reject the courtyard.

### Surfaced Disagreements and Failure Modes

![Surfaced held-out test disagreements and failure modes on AOI_3_Paris_img510, img951, img554, and img56](images/model-comparison-test-disagreements.jpg)

- **Giant dark warehouse (`img510`, 59.6% bldg, `ΔIoU = 0.71`):** The single biggest win for transfer learning. Plain U-Net (`0.226, R = 0.25`) only traces the outer rim and misses almost the entire flat dark interior because up close it looks like asphalt. ResNet-34 U-Net (`0.933`) and SegFormer-B0 (`0.898`) use wider visual context to recover the full roof—critical for downstream solar PV screening, where large flat commercial roofs hold the highest capacity.
- **Clipped border slivers (`img951` and `img554`):** On `img951`, only ResNet-34 U-Net (`0.655`) catches a tiny partial building right on the valid/nodata edge, likely aided by its higher-resolution stride-2 skip connection compared to SegFormer's stride-4 patch embedding. On `img554`, all three models miss a ~10-pixel corner sliver next to a highway interchange (`0.000`).
- **Unlabelled construction / annotation gap (`img56`, 0.0% reference bldg):** The SpaceNet mask marks this tile empty even though white house foundations/structures appear along the cul-de-sac. Plain U-Net fires heavily (`9,954` FP px), while ResNet-34 (`644` px) and SegFormer-B0 (`377` px) stay conservative.

---

## Step 5: Which Model Should We Distribute?

This is where real-world ML engineering diverges from a pure leaderboard table:

- **On pure compute and storage, SegFormer-B0 wins:** Identical `0.691` test IoU, **6.6× smaller `safetensors` file** (`14.2 MB` vs `93.4 MB`), **26% faster GPU latency** (`8.09 ms` vs `10.99 ms`), and **40% faster pure CPU forward pass** (`1.06 s` vs `1.76 s`).
- **On open-source licensing for public distribution, ResNet-34 U-Net wins:** NVIDIA's pretrained `nvidia/mit-b0` weights carry a **non-commercial license**, creating legal friction for a permissive MIT GitHub Release bundle. By contrast, `torchvision`'s `ResNet34_Weights.IMAGENET1K_V1` is **BSD-3-Clause** (MIT-compatible), its `93.4 MB` `safetensors` bundle fits easily on GitHub Releases, single-tile A10 VRAM is only `311.5 MiB`, and single-tile local CPU CLI time (`5.88 s`) matches Plain U-Net (`5.89 s`) because GeoTIFF I/O, vectorization, and plotting dominate end-to-end runtime.

**Decision for [issue #13](https://github.com/imharrisonking/canopy/issues/13):** Distribute **ResNet-34 U-Net (`epoch 26`, `threshold = 0.75`)** as Canopy's first public model release, and revisit compact vision transformers once we evaluate a permissively licensed (Apache-2.0 / MIT) backbone.

---

## Limitations & What's Next

- **Single city, single seed:** These scores measure held-out Paris neighborhoods under one random seed (`42`), not cross-city generalization to Vegas, Shanghai, or Khartoum. The `0.0004` IoU gap between ResNet-34 U-Net and SegFormer-B0 is inconclusive.
- **Separating touching rowhouses ([issue #7](https://github.com/imharrisonking/canopy/issues/7)):** Semantic binary masks still merge adjacent terraced roofs. Adding polygon-derived boundary/contact targets + watershed post-processing is the next targeted research step before considering heavier instance models.
- **Path to higher accuracy (`0.75+` multi-city IoU):** Expanding to all four SpaceNet 2 AOIs, upgrading the loss from weighted BCE to **BCE + Dice**, adding photometric/scale augmentations, and benchmarking a permissive `ConvNeXt-Tiny` encoder (`torchvision`, BSD-3-Clause) are the highest-leverage next experiments.
- **Downstream solar PV screening ([issue #9](https://github.com/imharrisonking/canopy/issues/9)):** The +19.5 pp jump—and especially recovering large commercial roofs like `img510` and `img472`—gives Canopy a far more trustworthy footprint layer for area-based PV estimates.

---

## Data Attribution

All comparison figures are rendered derivatives of SpaceNet 2 `AOI_3_Paris` satellite imagery and building annotations licensed under **CC BY-SA 4.0** ([SpaceNet Buildings Dataset v2](https://spacenet.ai/spacenet-buildings-dataset-v2/)).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. https://arxiv.org/abs/1807.01232
