# Profiling and Optimizing Single-GPU Satellite Training (2.84× Faster on Modal A10)

In [Tutorial 01](01-end-to-end-rooftop-segmentation.md), we trained our first full-AOI SpaceNet 2 Paris U-Net baseline on a Modal NVIDIA A10 GPU. It finished 30 epochs in about **24 minutes**, reached **0.5099** validation IoU (**0.4744** held-out test IoU), and used only **1.38 GiB** of the A10's 22 GiB VRAM.

Before comparing heavier backbones or scaling across multiple GPUs, an obvious engineering question comes next: **why did a small 1.96M-parameter U-Net take 24 minutes on an Ampere GPU, and which targeted changes actually speed it up without hurting segmentation quality?**

This tutorial walks through how we built a reusable single-device profiling harness (`canopy benchmark`), profiled the unmodified baseline first, let the profiler dictate three focused runtime optimisations, caught a real **`torch.compile` regression** with kernel-level evidence, and cut full 30-epoch training time from **~24 minutes down to 9.2 minutes** (**2.84× steady-state speedup**) on the exact same Modal A10 container.

---

## Why Profile Before Guessing?

Looking at the baseline training loop before measuring, it is tempting to guess at bottlenecks:

- Each batch runs 5 `.item()` GPU-to-CPU synchronizations to update loss and confusion counts.
- `num_workers = 0` reads two 650 × 650 GeoTIFFs via Rasterio on the main thread every step.
- Training runs in eager FP32 with NCHW tensors and no `torch.compile`.

Which of those actually dominates? Guessing wrong means complicating the codebase for a 0.5% gain—or enabling a "best practice" like `torch.compile` that quietly slows your specific model down.

### Separating Measurement Passes

A subtle trap in GPU benchmarking is measuring throughput while instrumentation is turned on: `torch.profiler` adds host and kernel overhead, and inserting `torch.cuda.synchronize()` between phases destroys CPU-GPU overlap.

To avoid distorting steady-state numbers, Canopy's `canopy benchmark` harness runs **four cleanly separated stages** in a single invocation:

```mermaid
flowchart LR
    setup["1. Startup & Warm-up (dataset init, model init, compile, 10 steps)"] --> steady["2. Steady-State Repeats (3 x 200 tiles, zero extra syncs)"]
    steady --> phases["3. Synchronized Phase Pass (20 steps: data, H2D, fwd, bwd, sync)"]
    phases --> prof["4. PyTorch Profiler Pass (wait=2, warmup=2, active=8)"]
    prof --> out["Saved Artifacts (benchmark.json, summary.md, profiler-trace.json)"]
```

- **Stage 1** isolates one-time costs (`dataset_init`, `model_init`, `torch.compile()` call, `first_step`, and `warmup_steps`) from steady-state speed.
- **Stage 2** times **3 repeated steady-state runs** over a matched tile budget (`--measure-tiles 200`, synchronizing CUDA only at the start and end of each repeat) and resets `torch.cuda.reset_peak_memory_stats()` per repeat.
- **Stage 3** runs a separate 20-step barrier-synchronized pass to attribute milliseconds per step across data loading, host-to-device (H2D) transfer, forward + loss, backward + AdamW, and metric sync.
- **Stage 4** captures a `torch.profiler` operator summary and Chrome/Perfetto trace so kernel-level bottlenecks are visible.

The exact same provider-neutral command runs locally on CPU for smoke checks and on Modal A10 (or future AWS EC2 containers) for GPU benchmarks:

```sh
# Modal A10 benchmark via canopy-workflow (stages/reuses snapshot and downloads outputs)
uv run --locked --extra workflows canopy-workflow benchmark \
  spacenet2-unet-baseline \
  --measure-tiles 200 \
  --warmup-steps 10 \
  --repeats 3 \
  --phase-steps 20 \
  --run-id issue5-baseline-fp32
```

---

## Step 1: Profiling the Unmodified Baseline

All benchmarks ran under strictly matched hardware and dataset conditions:

- **Hardware:** Modal NVIDIA A10 (`sm_86`, 22.08 GiB VRAM), 2 physical CPU cores, 16 GiB RAM (kept fixed across every run so speedups come strictly from software changes).
- **Software:** Python `3.15.2`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600`, Rasterio `1.5.2`.
- **Dataset:** Full `AOI_3_Paris` 1 km density-stratified snapshot `a8145f16dfbe` (`802` train / `200` validation / `146` test, `650 × 650` PS-RGB, `batch_size = 2`, `augment = true`).

The unmodified baseline (`spacenet2-unet-baseline.toml`, `num_workers = 0`, eager FP32) ran at **24.74 tiles/s** median (`80.83 ms/step`, ~32.4 s estimated train epoch) with **1,408 MiB allocated / 1,802 MiB reserved** (6.4% of A10 VRAM).

### What the Phase Breakdown Revealed

| Phase (20 synchronized steps) | Mean ms/step | Share | Takeaway |
| --- | ---: | ---: | --- |
| Backward + AdamW step | 33.93 | 42.6% | FP32 conv/BN backward + layout transposes |
| Data loading (Rasterio + augment) | 28.76 | 36.1% | GPU stalls waiting on main-thread GeoTIFF reads (`37.4%` wait in steady state) |
| Forward + masked BCE loss | 15.89 | 19.9% | FP32 conv/BN forward + layout transposes |
| Host-to-device transfer | 0.75 | 0.9% | Already fast with `pin_memory = true` |
| Metric & loss host sync (`.item()`) | 0.39 | 0.5% | **Ruled out** — not worth complicating `BinaryCounts` |
| **Total (serialized)** | **79.73** | **100.0%** | **98.6% sits in data loading + FP32 GPU compute** |

Two surprises jumped straight out of the data:

1. **The 5 `.item()` host syncs we suspected before profiling cost only 0.39 ms/step (0.5%)** — and H2D transfers cost only 0.75 ms/step (0.9%). Measuring first saved us from premature micro-optimization.
2. **Inside `torch.profiler` (`397.89 ms` total self CUDA across 8 steps), one hidden kernel stood out:** `cudnn::engines_precompiled::nchwToNhwcKernel` ran **592 times in 8 steps (74 layout transposes per step)**, burning **42.31 ms (10.6% of all GPU time)** just converting FP32 tensors between `NCHW` and Ampere's preferred `NHWC` layout alongside FP32 `convolution_backward` (`153.97 ms`, 38.7%) and `cudnn_batch_norm_backward` (`58.54 ms`, 14.7%).

---

## Step 2: The Three-Part Optimisation Recipe

Guided directly by the baseline profile, we added opt-in, backward-compatible configuration knobs (`configs/experiments/spacenet2-unet-opt-*.toml`) while keeping `batch_size = 2`, `seed = 42`, the U-Net architecture, and AdamW hyperparameters untouched:

1. **Asynchronous DataLoader prefetching (`num_workers = 2`, `persistent_workers = true`, `prefetch_factor = 2`):** Moves Rasterio GeoTIFF reads and flip/rotation augmentations onto 2 persistent worker processes overlapped with GPU compute. Because GPU compute takes ~50 ms/step and data loading takes ~29 ms/step, 2 workers on the container's 2 CPU cores should hide I/O wait almost completely.
2. **BF16 mixed precision (`precision = "bf16"`):** Wraps forward + loss in `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` to engage the A10's native Ampere BF16 Tensor Cores without needing a `GradScaler`, while computing the masked weighted BCE loss in FP32 for numerical stability.
3. **`channels_last` (NHWC) memory format (`channels_last = true`):** Converts U-Net weights and incoming 4D image batches to NHWC layout so Ampere cuDNN convolutions and BatchNorm execute directly with zero `nchwToNhwcKernel` transposes.
4. **Optional `torch.compile` (`compile = true`):** Tested both in isolation and combined, unwrapping `_orig_mod` on checkpoint save so `best_model.pt` remains portable for `canopy evaluate` and `canopy infer`.

---

## Step 3: Benchmark Results — Amdahl's Law in Action

Running all seven configurations under matched conditions (3 steady-state repeats × 200 tiles on Modal A10) produced a clear progression:

![Single-GPU throughput and per-step bottleneck breakdown on Modal NVIDIA A10](images/single-gpu-benchmark-comparison.png)

| Config (`spacenet2-unet-*.toml`) | Median tiles/s | Mean ± std | Speedup | Latency | Peak VRAM (alloc / res) | Data wait | Compile + 1st step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (FP32, `num_workers = 0`) | 24.74 | 24.85 ± 0.19 | 1.00× | 80.83 ms/step | 1,408 / 1,802 MiB | 37.4% | 0.87 s |
| `opt-compile` (`compile`, 0 workers) | 26.39 | 26.33 ± 0.23 | 1.07× | 75.79 ms/step | 1,225 / 1,586 MiB | 44.1% | 22.24 s |
| `opt-bf16` (`bf16`, 0 workers) | 27.42 | 27.39 ± 0.07 | 1.11× | 72.95 ms/step | 938 / 1,022 MiB | 39.5% | 1.27 s |
| `opt-channels-last` (NHWC, 0 workers) | 27.66 | 27.36 ± 0.98 | 1.12× | 72.31 ms/step | 1,406 / 1,746 MiB | 41.4% | 0.74 s |
| `opt-dataloader` (2 workers, prefetch) | 38.18 | 38.20 ± 0.05 | 1.54× | 52.38 ms/step | 1,408 / 1,802 MiB | 0.5% | 4.84 s |
| `opt-combined` (DataLoader + BF16 + NHWC + `compile`) | 62.94 | 62.94 ± 0.05 | 2.54× | 31.78 ms/step | **590 / 690 MiB** | 0.9% | 30.58 s |
| **`opt-eager` (DataLoader + BF16 + NHWC — winner)** | **70.17** | **70.11 ± 0.16** | **2.84×** | **28.50 ms/step** | **912 / 952 MiB** | **0.9%** | **4.62 s** |

```mermaid
flowchart LR
    base["Baseline: 80.8 ms/step (24.7 tiles/s · 1.00x)"] --> dl["+ DataLoader (2 workers): 52.4 ms/step (38.2 tiles/s · 1.54x)"]
    dl --> eager["+ BF16 + channels_last (Winner): 28.5 ms/step (70.2 tiles/s · 2.84x)"]
    eager -. "+ torch.compile (-10.3% regression)" .-> comp["+ compile: 31.8 ms/step (62.9 tiles/s · 2.54x, +25s startup)"]
```

Notice how **Amdahl's law** shaped the isolated runs:
- While `num_workers = 0` left ~29 ms/step stuck in synchronous Rasterio reads, BF16 alone (`1.11×`), `channels_last` alone (`1.12×`), and `torch.compile` alone (`1.07×`) barely moved end-to-end throughput.
- Once DataLoader workers collapsed `data_load` from `28.76 ms` down to `0.23 ms/step` (`0.5%–0.9%` wait), adding BF16 + `channels_last` unlocked another **1.84×** GPU speedup—bringing total steady-state throughput to **70.17 tiles/s (2.84×)** and cutting self CUDA time in `torch.profiler` from `397.89 ms` to `216.92 ms` (−45.5%):
  - `aten::convolution_backward`: `153.97 → 64.57 ms` (**2.38×** faster via BF16 Tensor Core kernels)
  - `aten::cudnn_convolution`: `57.98 → 19.90 ms` (**2.91×** faster)
  - `aten::native_batch_norm_backward`: `58.54 → 18.29 ms` (**3.20×** faster via NHWC BF16 kernels)
  - `nchwToNhwcKernel`: `42.31 ms` → **completely eliminated**

---

## Step 4: Catching a Real Regression (`torch.compile`)

If we had only benchmarked `baseline` against `opt-combined`, we might have celebrated **2.54×** and shipped `torch.compile` by default. Adding one final ablation (`opt-eager`: DataLoader + BF16 + `channels_last` **without** `torch.compile`) caught a genuine regression:

- **Steady-state throughput dropped 10.3%** when enabling `torch.compile(mode="default")` on top of BF16 + NHWC (`70.17 → 62.94 tiles/s`, `28.50 → 31.78 ms/step`).
- **Startup cost jumped by ~25 seconds** (`first_step` rose from `4.62 s` to `29.56 s`).
- **Why?** The phase breakdown showed `forward+loss` got `1.53 ms/step` faster (`10.04 → 8.51 ms`), while **`backward+opt` got `4.99 ms/step` slower (`17.31 → 22.30 ms`)**. Opening `profiler-summary.txt` for `opt-combined` pinned the root cause immediately: TorchInductor lowered our U-Net's `bilinear` upsample backward (`upsample_bilinear2d_backward`) into slower Triton pointwise scatter kernels (`triton_poi_fused__to_copy__unsafe_index_put_add_mul_*`), spending **56.7 ms across 8 steps (~24% of all CUDA time)** where eager NHWC BF16 called PyTorch's faster native CUDA kernel.

The only benefit of `torch.compile` on this U-Net was lower peak memory (`912 → 590 MiB`), which does not matter when the A10 has 22 GiB of VRAM. We kept `training.compile` available as an opt-in config flag for larger future architectures, and promoted **`spacenet2-unet-opt-eager.toml`** as the winning single-GPU configuration.

---

## Step 5: Verifying 30-Epoch Validation Quality

Speedups only count if model quality holds up. We ran full 30-epoch training and validation evaluation on the identical `paris-full-1km` snapshot (`a8145f16dfbe`, 802 train / 200 validation tiles, `seed = 42`, keeping the held-out test split untouched):

```sh
uv run --locked --extra workflows canopy-workflow run \
  spacenet2-unet-opt-eager \
  --run-id issue5-opt-eager-30ep
```

| Run (Modal A10, 30 epochs, snapshot `a8145f16dfbe`) | Config | Total wall-clock | Peak CUDA (alloc / res) | Best epoch | Val IoU | Val Dice | Val P / R | Val Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #3 Reference (`e97b1e4`) | `spacenet2-unet-baseline.toml` | ~24 min | 1.38 / 1.76 GiB | 28 | 0.5099 | 0.6754 | 0.5740 / 0.8201 | 0.5020 |
| `issue5-opt-combined-30ep` (`55f9838`) | `spacenet2-unet-opt-combined.toml` | 11.5 min (689 s) | 0.63 / 1.16 GiB | 22 | 0.4982 | 0.6650 | 0.5863 / 0.7683 | 0.5680 |
| **`issue5-opt-eager-30ep` (`55f9838`)** | **`spacenet2-unet-opt-eager.toml`** | **9.2 min (553 s)** | **0.89 / 1.08 GiB** | **30** | **0.5336** | **0.6959** | **0.6057 / 0.8176** | **0.4526** |

![30-epoch training loss and validation foreground metrics for spacenet2-unet-opt-eager on Modal A10](images/paris-opt-eager-training-curves.png)

- **Wall-clock speedup holds end-to-end:** Full 30-epoch training—including per-epoch validation, checkpoint serialization, and Modal Volume commits—dropped from **~24 minutes to 9.2 minutes (~2.6× faster)**, cutting A10 compute cost per run by more than half.
- **Validation quality parity confirmed:** `opt-eager` reached **0.5336** validation IoU (**0.6959** Dice, **0.4526** loss) and `opt-combined` reached **0.4982** IoU, bracketing the FP32 baseline (`0.5099`). Because `batch_size = 2` validation curves fluctuate noticeably from epoch to epoch (visible above) and `num_workers = 2` changes per-worker augmentation RNG ordering relative to `num_workers = 0`, we interpret `0.5336` honestly as **quality parity with no BF16 degradation**, not a claimed accuracy improvement.

---

## Limitations & What's Next

- **Startup vs steady state:** Spawning 2 persistent workers adds ~3.8 s to the very first step (`0.87 → 4.62 s`), which pays back within half an epoch. Separately, a cold Modal Volume mount took `45.5 s` for sequential GeoTIFF header validation during `SpaceNetDataset.__init__` (dropping to `3.0–3.5 s` once warm).
- **Fixed batch size by design:** `opt-eager` uses under `1 GiB` of the A10's `22 GiB` VRAM because we kept `batch_size = 2` strictly fixed to match the #3 training recipe. Larger batch sizes or pretrained backbones ([issue #4](https://github.com/imharrisonking/canopy/issues/4)) now have substantial VRAM headroom.
- **Reusable conventions for multi-node scaling:** The `canopy benchmark` protocol (`--measure-tiles`, 3 steady-state repeats, separate startup/compile reporting, synchronized phase attribution, and peak memory resets) is documented in [docs/BENCHMARKING.md](../docs/BENCHMARKING.md) so the two-node AWS data-parallel experiment ([issue #12](https://github.com/imharrisonking/canopy/issues/12)) can measure scaling efficiency on identical terms.

---

## Data Attribution

All training, profiling, and validation figures use SpaceNet 2 `AOI_3_Paris` satellite imagery and building annotations licensed under **CC BY-SA 4.0** ([SpaceNet Buildings Dataset v2](https://spacenet.ai/spacenet-buildings-dataset-v2/)).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. https://arxiv.org/abs/1807.01232
