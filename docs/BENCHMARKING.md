# Single-GPU profiling and benchmarking

Canopy provides a provider-neutral training profiler and steady-state benchmark harness (`canopy benchmark` in [`src/canopy/training/benchmark.py`](../src/canopy/training/benchmark.py), invoked locally or on Modal via `canopy-workflow benchmark`). It establishes where single-GPU time and memory go before optimizing, and defines the measurement conventions reused by the two-node scaling experiment ([issue #12](https://github.com/imharrisonking/canopy/issues/12)). For a narrative walkthrough of the profiling story and results, see [Tutorial 02: Profiling and Optimizing Single-GPU Satellite Training](../tutorials/02-profiling-and-optimizing-single-gpu-training.md).

## Benchmark commands

### Local CPU smoke check (no GPU or full dataset required)

```sh
uv run --locked --extra training canopy benchmark \
  --manifest data/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-smoke.toml \
  --device cpu \
  --warmup-steps 1 \
  --measure-steps 2 \
  --repeats 2 \
  --phase-steps 2
```

### Modal NVIDIA A10 benchmark (full `AOI_3_Paris` 1 km snapshot)

```sh
# Via canopy-workflow (stages/reuses snapshot, runs on Modal A10, downloads report locally)
uv run --locked --extra workflows canopy-workflow benchmark \
  spacenet2-unet-baseline \
  --measure-tiles 200 \
  --warmup-steps 10 \
  --repeats 3 \
  --phase-steps 20 \
  --run-id issue5-baseline-fp32

# Or directly via the Modal adapter
uv run --locked --extra workflows modal run \
  src/workflows/backends/modal.py \
  --action benchmark \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-unet-opt-eager.toml \
  --measure-tiles 200 \
  --warmup-steps 10 \
  --repeats 3 \
  --phase-steps 20 \
  --run-id issue5-opt-eager
```

### Portable single-GPU container command (reusable for #12 on AWS EC2)

```sh
uv run --locked --extra training canopy benchmark \
  --manifest /path/to/paris-full-1km/manifest.json \
  --config configs/experiments/spacenet2-unet-opt-eager.toml \
  --device cuda \
  --measure-tiles 200 \
  --warmup-steps 10 \
  --repeats 3 \
  --phase-steps 20
```

Each invocation writes a uniquely identified folder containing `benchmark.json` (schema v1), `benchmark-summary.md`, `resolved-config.json`, `source-config.toml`, `profiler-summary.txt`, and `profiler-trace.json` (Chrome/Perfetto trace).

## Measurement conventions (reusable for issue #12)

Use these rules for all single-GPU and multi-node throughput comparisons so results remain comparable across providers and code revisions:

1. **Fixed dataset snapshot and resolution:** Record the full `snapshot_id` (`a8145f16dfbe754a38c25f5c2a88638acb40512d71bff4fc12f467132089c05b`), imagery product (`PS-RGB`), split counts (`802 / 200 / 146`), and input resolution (`650 × 650`). Never compare throughput across different snapshots or tile sizes.
2. **Matched tile budget across batch sizes:** Pass `--measure-tiles N` (here `200` tiles per repeat) so different batch sizes process matched tile counts (`ceil(N / batch_size)` steps per repeat). Report **tiles/second** (and estimated full-epoch time `train_tiles / median_tiles_per_second`) as the primary metric alongside `ms/step`.
3. **Separate startup/compile from steady state:** Record `dataset_init_seconds`, `model_init_seconds`, `compile_call_seconds`, `first_step_seconds` (which captures lazy CUDA/cuDNN initialization, worker spawn, or TorchInductor compilation), and total `warmup_seconds` (`10` steps) separately from timed steady-state repeats.
4. **Uninstrumented repeated steady-state runs:** Run **3 consecutive steady-state repeats** after warm-up with no per-phase `torch.cuda.synchronize()` barriers or `torch.profiler` hooks inside the timed loop. Synchronize only before starting each repeat timer and after the final step of each repeat. Report median, mean ± std, and min–max across repeats.
5. **Separate synchronized phase attribution and profiler pass:** After steady-state repeats complete, run a separate synchronized pass (`--phase-steps 20`) inserting device barriers between `data_load`, `h2d_transfer`, `forward_loss`, `backward_step`, and `metric_sync`, followed by an optional `torch.profiler` pass (`wait=2, warmup=2, active=8`) for operator-level CUDA/CPU attribution. Treat serialized phase times as diagnostic attribution rather than overlapped throughput.
6. **Peak GPU memory reporting:** Call `torch.cuda.reset_peak_memory_stats()` before warm-up and before each steady-state repeat. Report both `max_memory_allocated` and `max_memory_reserved` (MiB/GiB) for steady-state repeats and overall.
7. **Container vs host metadata:** Record both container compute quotas (`CANOPY_CLOUD_COMPUTE`, e.g., `gpu=A10; cpu=2 physical cores; memory=16384 MiB`) and OS-reported values; sandboxed runtimes such as Modal gVisor expose the underlying physical node's `os.cpu_count()` and `/proc/meminfo` rather than container limits.
8. **Validation quality parity on the frozen split:** After throughput benchmarking, run full-budget training (30 epochs) on the same snapshot and evaluate `best_model.pt` on the **validation** split only (200 tiles). Keep the held-out test split untouched unless freezing a new release candidate.

## Reference environment and baseline profile

All benchmarks below ran on matched Modal single-GPU containers:

- **Hardware:** NVIDIA A10 (`sm_86`, 22.08 GiB VRAM), 2 physical CPU cores, 16 GiB RAM (Modal default region, `canopy-spacenet` Volume v2).
- **Software:** Python `3.15.2`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600`, NumPy `2.5.5`, Rasterio `1.5.2`.
- **Dataset:** `paris-full-1km`, snapshot `a8145f16dfbe` (`802` train / `200` validation / `146` test, `650 × 650` PS-RGB, `batch_size = 2`, `augment = true`, `base_channels = 16`, ~1.96M parameters).
- **Baseline benchmark ID:** `20261224T103239.522995Z-spacenet2-unet-baseline` (commit `94bf9db`).

### Baseline bottleneck evidence

The unmodified FP32 baseline (`spacenet2-unet-baseline.toml`, `num_workers = 0`) ran at **24.74 tiles/s** median (`80.83 ms/step`, ~32.4 s estimated train epoch) using **1,408.4 MiB allocated / 1,802.0 MiB reserved** (6.4% of A10 VRAM, matching [issue #3's](CLOUD_TRAINING.md#3a-completed-modal-runs-pilots-and-full-aoi-baseline) recorded 1.38 GiB / 1.76 GiB).

| Phase (20 synchronized steps) | Mean ms/step | Share | Diagnosis |
| --- | ---: | ---: | --- |
| Backward + AdamW step | 33.93 | 42.6% | FP32 conv/BN backward + layout transposes |
| Data loading (Rasterio + augment + collate) | 28.76 | 36.1% | Synchronous single-process GeoTIFF reads (`num_workers = 0`; 37.4% wait in steady state) |
| Forward + masked BCE loss | 15.89 | 19.9% | FP32 conv/BN forward + layout transposes |
| Host-to-device transfer | 0.75 | 0.9% | Negligible with `pin_memory = true` |
| Metric & loss host sync (`.item()`) | 0.39 | 0.5% | Measured and ruled out as a primary bottleneck |
| **Total (serialized)** | **79.73** | **100.0%** | **98.6% in data loading + FP32 GPU compute** |

`torch.profiler` (8 active steps, `Self CUDA time total: 397.89 ms`) confirmed the GPU-side hotspots:

| Top baseline CUDA operator / kernel | Calls | Self CUDA (ms) | Share of CUDA |
| --- | ---: | ---: | ---: |
| `aten::convolution_backward` | 152 | 153.97 | 38.7% |
| `aten::cudnn_batch_norm_backward` | 144 | 58.54 | 14.7% |
| `aten::cudnn_convolution` | 152 | 57.98 | 14.6% |
| `cudnn::engines_precompiled::nchwToNhwcKernel` | 592 | 42.31 | **10.6%** |
| `aten::cudnn_batch_norm` | 144 | 29.32 | 7.4% |
| `aten::threshold_backward` (ReLU backward) | 144 | 20.29 | 5.1% |

Two immediate conclusions drove the optimisation order:
1. **Fix I/O overlap first:** `num_workers = 0` stalled the GPU for ~29 ms every step (37.4% idle wait). Because GPU compute was ~50 ms/step, 2 worker processes on the same 2-CPU container could hide GeoTIFF decoding completely.
2. **Fix GPU precision and layout next:** 10.6% of all CUDA time was spent transposing FP32 `NCHW ↔ NHWC` tensors (74 transposes/step) for Ampere kernels, and FP32 convolutions/BatchNorm did not exploit A10 native BF16 Tensor Cores. By contrast, H2D transfers (0.9%) and per-batch `.item()` metric syncs (0.5%) were ruled out as primary bottlenecks.

## Targeted optimisations: before and after

![Single-GPU throughput and per-step bottleneck breakdown on Modal NVIDIA A10](images/single-gpu-benchmark-comparison.png)

*Figure: Matched steady-state throughput (3 repeats × 200 tiles, median and min–max error bars) and synchronized 20-step phase breakdown across all seven configurations on Modal NVIDIA A10 (`paris-full-1km`, snapshot `a8145f16dfbe`, `batch_size = 2`, 650 × 650 RGB).*

| Config (`configs/experiments/spacenet2-unet-*.toml`) | Median tiles/s | Mean ± std | Speedup | Latency (ms/step) | Est. train epoch | Peak VRAM (alloc / res) | Data wait | Compile + 1st step | Warm-up (10 steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (FP32, `num_workers = 0`) | 24.74 | 24.85 ± 0.19 | 1.00× | 80.83 | 32.4 s | 1,408 / 1,802 MiB | 37.4% | 0.87 s | 1.61 s |
| `opt-compile` (`compile = true`, `num_workers = 0`) | 26.39 | 26.33 ± 0.23 | 1.07× | 75.79 | 30.4 s | 1,225 / 1,586 MiB | 44.1% | 22.24 s | 21.93 s |
| `opt-bf16` (`precision = "bf16"`, `num_workers = 0`) | 27.42 | 27.39 ± 0.07 | 1.11× | 72.95 | 29.2 s | 938 / 1,022 MiB | 39.5% | 1.27 s | 1.95 s |
| `opt-channels-last` (`channels_last = true`, `num_workers = 0`) | 27.66 | 27.36 ± 0.98 | 1.12× | 72.31 | 29.0 s | 1,406 / 1,746 MiB | 41.4% | 0.74 s | 1.39 s |
| `opt-dataloader` (`num_workers = 2`, persistent, prefetch 2) | 38.18 | 38.20 ± 0.05 | 1.54× | 52.38 | 21.0 s | 1,408 / 1,802 MiB | 0.5% | 4.84 s | 5.31 s |
| `opt-combined` (DataLoader + BF16 + NHWC + `compile`) | 62.94 | 62.94 ± 0.05 | 2.54× | 31.78 | 12.7 s | **590 / 690 MiB** | 0.9% | 30.58 s | 29.85 s |
| **`opt-eager` (DataLoader + BF16 + NHWC, no compile)** | **70.17** | **70.11 ± 0.16** | **2.84×** | **28.50** | **11.4 s** | **912 / 952 MiB** | **0.9%** | **4.62 s** | **4.87 s** |

### Why isolated GPU changes look small until DataLoader is fixed

With `num_workers = 0`, BF16 alone (`1.11×`), `channels_last` alone (`1.12×`), and `torch.compile` alone (`1.07×`) are all capped by Amdahl's law because ~28–34 ms/step remains stuck in synchronous GeoTIFF loading. Once `num_workers = 2` with `persistent_workers = true` and `prefetch_factor = 2` drops `data_load` from `28.76 ms` to `0.23 ms/step` (`0.5%–0.9%` wait), the GPU optimizations compound cleanly:

- **Baseline → `opt-dataloader`:** `80.83 → 52.38 ms/step` (**1.54×**) by hiding I/O behind GPU compute.
- **`opt-dataloader` → `opt-eager` (+ BF16 + `channels_last`):** `52.38 → 28.50 ms/step` (**1.84×** additional GPU speedup; **2.84×** total over baseline). In `torch.profiler`, total self CUDA time drops from `397.89 ms` to `216.92 ms` (−45.5%): `aten::convolution_backward` falls `153.97 → 64.57 ms` (`2.38×`), `aten::cudnn_convolution` falls `57.98 → 19.90 ms` (`2.91×`), `aten::native_batch_norm_backward` falls `58.54 → 18.29 ms` (`3.20×`), and `nchwToNhwcKernel` disappears completely.

## Regressions and caveats

1. **`torch.compile` regressed steady-state speed on top of BF16 + `channels_last` (−10.3%):**
   - Comparing `opt-eager` (`70.17 tiles/s`) against `opt-combined` (`62.94 tiles/s`), adding `torch.compile(mode="default")` shaved `1.53 ms/step` off forward+loss (`10.04 → 8.51 ms`) and lowered peak allocated VRAM by `322 MiB` (`912 → 590 MiB`), but **regressed `backward+opt` by `+4.99 ms/step` (`17.31 → 22.30 ms`)** and added **~25 s of compile startup** (`first_step` `4.62 s → 29.56 s`).
   - `torch.profiler` traced the backward regression directly to TorchInductor lowering `UNet`'s `bilinear` upsample backward (`upsample_bilinear2d_backward`) into slower Triton pointwise scatter kernels (`triton_poi_fused__to_copy__unsafe_index_put_add_mul_*`, consuming `56.7 ms` over 8 steps / ~24% of CUDA time), whereas eager NHWC BF16 used PyTorch's faster native CUDA kernel.
   - **Decision:** Keep `training.compile` available as an opt-in config knob for future architectures (such as larger backbones in [issue #4](https://github.com/imharrisonking/canopy/issues/4)), but **do not retain it** for the U-Net baseline. Promote **`spacenet2-unet-opt-eager.toml`** (DataLoader + BF16 + `channels_last`).
2. **DataLoader worker startup cost:** Spawning 2 persistent workers increases `first_step` from `0.87 s` to `4.62 s`. This is amortized within half an epoch (~21 s saved per epoch), so it is a net loss only on sub-10-step micro-runs.
3. **Cold vs warm Modal Volume dataset initialization:** `SpaceNetDataset.__init__` sequentially opens every GeoTIFF header to validate shape, CRS, and transform alignment. On a cold Modal Volume mount this took `45.46 s` (`baseline`), falling to `3.0–3.5 s` once Volume metadata warmed. This one-time startup cost is excluded from steady-state measurements.
4. **In-training vs standalone evaluation rounding:** During training, `evaluate_model` runs against the live `channels_last` FP32 weights, while `save_best_model` writes contiguous NCHW CPU tensors evaluated by `canopy evaluate`. This produces a negligible `0.0001–0.0002` validation IoU rounding difference (for example `0.5337` vs `0.5336` for `opt-eager`).

## Validation quality check (30 epochs, matched snapshot)

Both full-budget runs trained for 30 epochs on the identical `paris-full-1km` snapshot (`a8145f16dfbe`, 802 train / 200 validation tiles, `seed = 42`, `batch_size = 2`, same optimizer and loss) and were evaluated with `canopy evaluate --split validation`. **The held-out test split was intentionally left untouched.**

| Run (Modal A10, 30 epochs) | Config | Total wall-clock | Peak CUDA (alloc / res) | Best epoch | Val IoU | Val Dice | Val Precision | Val Recall | Val Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #3 Reference (`e97b1e4`) | `spacenet2-unet-baseline.toml` | ~24 min | 1.38 / 1.76 GiB | 28 | 0.5099 | 0.6754 | 0.5740 | 0.8201 | 0.5020 |
| `issue5-opt-combined-30ep` (`55f9838`) | `spacenet2-unet-opt-combined.toml` | 11.5 min (689 s) | 0.63 / 1.16 GiB | 22 | 0.4982 | 0.6650 | 0.5863 | 0.7683 | 0.5680 |
| **`issue5-opt-eager-30ep` (`55f9838`)** | **`spacenet2-unet-opt-eager.toml`** | **9.2 min (553 s)** | **0.89 / 1.08 GiB** | **30** | **0.5336** | **0.6959** | **0.6057** | **0.8176** | **0.4526** |

Key takeaways:
- **`spacenet2-unet-opt-eager.toml` cuts full 30-epoch wall-clock time from ~24 min to 9.2 min (~2.6× end-to-end including per-epoch validation and Modal Volume checkpoint commits)** while reducing peak allocated GPU memory by 35.5% (`1.38 → 0.89 GiB`).
- **No BF16 quality degradation:** Validation IoU on `opt-eager` (`0.5336`) and `opt-combined` (`0.4982`) brackets the FP32 baseline (`0.5099`) within expected single-seed variation (as shown in [Training and evaluation](TRAINING.md#training-curves), `batch_size = 2` validation curves fluctuate noticeably across epochs, and `num_workers = 2` changes per-worker augmentation RNG stream order relative to `num_workers = 0`). Treat `0.5336` as evidence of quality parity under BF16, not a claimed accuracy improvement over FP32.
- **Handoff to [issue #12](https://github.com/imharrisonking/canopy/issues/12):** Use `spacenet2-unet-opt-eager.toml` (or `spacenet2-unet-baseline.toml` if comparing strictly against FP32) and the `canopy benchmark` measurement protocol above when benchmarking two-node AWS data-parallel scaling, keeping effective batch size, warmup policy, and 3-repeat steady-state reporting identical.
