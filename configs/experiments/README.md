# Experiment configurations

Versioned TOML files in this directory define every reproducible Canopy training and evaluation run. Keep one file per named experiment and commit it before launching a cloud run so `run.json` and `resolved-config.json` trace back to a clean Git revision.

## Existing configs

| File | Purpose | Block size | Epochs |
| --- | --- | ---: | ---: |
| [`spacenet2-unet-baseline.toml`](spacenet2-unet-baseline.toml) | Full-AOI single-GPU U-Net baseline (`base_channels = 16`, eager FP32, `num_workers = 0`) | 1000 m | 30 |
| [`spacenet2-unet-opt-eager.toml`](spacenet2-unet-opt-eager.toml) | Recommended optimised single-GPU U-Net config (`num_workers = 2`, persistent/prefetch, BF16, `channels_last`, 2.84× throughput) | 1000 m | 30 |
| [`spacenet2-resnet34-unet.toml`](spacenet2-resnet34-unet.toml) | Pretrained `torchvision` ResNet-34 U-Net (`batch_size = 4`, `lr = 3e-4`, cosine schedule with 2-ep warmup, BF16 + NHWC, BSD-3-Clause) | 1000 m | 30 |
| [`spacenet2-efficientnet-b0-unet.toml`](spacenet2-efficientnet-b0-unet.toml) | Pretrained `torchvision` EfficientNet-B0 U-Net (`batch_size = 4`, `lr = 5e-4`, cosine schedule with 2-ep warmup, BF16 + NHWC, BSD-3-Clause) | 1000 m | 30 |
| [`spacenet2-convnext-tiny-unet.toml`](spacenet2-convnext-tiny-unet.toml) | Pretrained `torchvision` ConvNeXt-Tiny U-Net (`batch_size = 4`, `lr = 2e-4`, `weight_decay = 1e-2`, cosine schedule with 2-ep warmup, BF16 + NHWC, BSD-3-Clause) | 1000 m | 30 |
| [`spacenet2-convnext-tiny-unet-bce-dice.toml`](spacenet2-convnext-tiny-unet-bce-dice.toml) | ConvNeXt-Tiny U-Net with nodata-aware convex `bce_dice` loss (`dice_weight = 0.5`, `positive_weight = 1.0`, #41 winning recipe: `0.7263` Paris test IoU) | 1000 m | 30 |
| [`spacenet2-convnext-tiny-unet-boundary.toml`](spacenet2-convnext-tiny-unet-boundary.toml) | Two-channel `foreground_boundary` ConvNeXt-Tiny U-Net (`out_channels = 2`, `bce_dice`, `2 px` polygon outline + contact zone; #7: `0.7588` Paris test instance F1@0.50, `0.7321` semantic IoU) | 1000 m | 30 |
| [`spacenet2-convnext-tiny-unet-bce-dice-aug.toml`](spacenet2-convnext-tiny-unet-bce-dice-aug.toml) | ConvNeXt-Tiny U-Net with `bce_dice` loss plus train-only photometric (brightness/contrast/gamma) and mild scale/crop augmentations (`[0.85, 1.15]`) | 1000 m | 30 |
| [`spacenet2-convnext-tiny-unet-all4-bce-dice.toml`](spacenet2-convnext-tiny-unet-all4-bce-dice.toml) | 4-AOI ConvNeXt-Tiny U-Net (`spacenet2-all4-1km`: Vegas, Paris, Shanghai, Khartoum) with `bce_dice` and geometric augmentations (#42: `0.8003` 4-AOI test IoU / `0.7330` Paris test IoU) | 1000 m | 30 |
| [`spacenet2-swin-v2-t-unet.toml`](spacenet2-swin-v2-t-unet.toml) | Pretrained `torchvision` Swin-V2-Tiny U-Net (`batch_size = 4`, `lr = 1.5e-4`, `weight_decay = 1e-2`, cosine schedule with 2-ep warmup, BF16, BSD-3-Clause) | 1000 m | 30 |
| [`spacenet2-segformer-b0.toml`](spacenet2-segformer-b0.toml) | Pretrained `nvidia/mit-b0` SegFormer (`batch_size = 4`, `lr = 2e-4`, cosine schedule with 2-ep warmup, BF16, NVIDIA Non-Commercial research ref) | 1000 m | 30 |
| [`spacenet2-unet-opt-dataloader.toml`](spacenet2-unet-opt-dataloader.toml) | Isolated DataLoader tuning ablation (`num_workers = 2`, `persistent_workers`, `prefetch_factor = 2`) | 1000 m | 30 |
| [`spacenet2-unet-opt-bf16.toml`](spacenet2-unet-opt-bf16.toml) | Isolated BF16 mixed-precision ablation (`precision = "bf16"`) | 1000 m | 30 |
| [`spacenet2-unet-opt-channels-last.toml`](spacenet2-unet-opt-channels-last.toml) | Isolated NHWC layout ablation (`channels_last = true`) | 1000 m | 30 |
| [`spacenet2-unet-opt-compile.toml`](spacenet2-unet-opt-compile.toml) | Isolated `torch.compile` ablation (`compile = true`) | 1000 m | 30 |
| [`spacenet2-unet-opt-combined.toml`](spacenet2-unet-opt-combined.toml) | Full combined ablation including `torch.compile` (slower than `opt-eager` due to upsample backward regression) | 1000 m | 30 |
| [`spacenet2-unet-pilot-256.toml`](spacenet2-unet-pilot-256.toml) | 256-tile diagnostic pilot (same model/batch settings as baseline) | 1000 m | 10 |
| [`spacenet2-unet-pilot-128.toml`](spacenet2-unet-pilot-128.toml) | 128-tile diagnostic pilot (same model/batch settings as baseline) | 1000 m | 5 |
| [`spacenet2-unet-smoke.toml`](spacenet2-unet-smoke.toml) | Four-tile offline CPU/CI U-Net smoke check (`base_channels = 4`) | 5000 m | 1 |
| [`spacenet2-unet-boundary-smoke.toml`](spacenet2-unet-boundary-smoke.toml) | Four-tile offline CPU/CI 2-channel `foreground_boundary` U-Net smoke check (`base_channels = 4`, `out_channels = 2`) | 5000 m | 1 |
| [`spacenet2-resnet18-unet-smoke.toml`](spacenet2-resnet18-unet-smoke.toml) | Four-tile offline CPU/CI ResNet-18 U-Net smoke check (`pretrained = false`) | 5000 m | 1 |
| [`spacenet2-segformer-smoke.toml`](spacenet2-segformer-smoke.toml) | Four-tile offline CPU/CI SegFormer smoke check (`backbone = "tiny"`, `pretrained = false`) | 5000 m | 1 |
| [`unet-smoke.toml`](unet-smoke.toml) | Four-tile Modal GPU pipeline smoke check (`base_channels = 4`) | 5000 m | 1 |

## Creating a new experiment TOML

1. Copy an existing config (usually `spacenet2-unet-baseline.toml`) to a new descriptive filename such as `spacenet2-unet-<change>.toml`.
2. Update `experiment.name` to match the file stem (used in run folder names `<UTC-timestamp>-<experiment>`).
3. Change only the parameter(s) you are testing so comparisons against the baseline stay interpretable.
4. Validate your config locally before running:

```sh
uv run --locked --extra training python -c \
  "from pathlib import Path; from canopy.training.config import load_experiment_config; print(load_experiment_config(Path('configs/experiments/<your-config>.toml')))"
```

## Schema reference (`schema_version = 1`)

All fields are validated by `src/canopy/training/config.py`:

```toml
schema_version = 1

[experiment]
name = "spacenet2-unet-baseline"   # non-empty string; included in run folder name
seed = 42                          # integer >= 0

[model]
architecture = "unet"              # "unet", "resnet_unet", "efficientnet_unet", "convnext_unet", "swin_unet", or "segformer"
# out_channels = 1                 # optional positive int (default 1); set 2 explicitly for target_mode = "foreground_boundary"
base_channels = 16                 # required positive int for "unet"
# backbone = "resnet34"            # "resnet18"/"resnet34", "efficientnet_b0", "convnext_tiny"/"convnext_small", "swin_v2_t"/"swin_t", or "nvidia/mit-b0"/"nvidia/mit-b1"/"tiny"
# pretrained = true                # optional bool for pretrained architectures (always false during eval/inference)
# input_normalization = "none"     # "none" (default for unet) or "imagenet" (default for pretrained backbones)

[dataset]
name = "paris-full-1km"            # optional logical snapshot name shared across experiments
aois = ["AOI_3_Paris"]             # one or more valid SpaceNetAOI values (AOI_2_Vegas, AOI_3_Paris, AOI_4_Shanghai, AOI_5_Khartoum)
# raw_source = "spacenet-s3"       # optional: "spacenet-s3" (default) or "smoke-fixture" (uses committed paris-tiny zip)
# max_tiles = 128                  # optional int >= 3 (or >= 3 * len(aois)); stratified subset cap
image_scale = 2047.0               # float > 0; divides raw RGB digital numbers
block_size_m = 1000.0              # optional float > 0; must match manifest spatial_split.block_size_m
batch_size = 2                     # integer >= 1
num_workers = 0                    # integer >= 0
# persistent_workers = false       # optional bool; requires num_workers > 0
# prefetch_factor = 2              # optional int >= 1; requires num_workers > 0
augment = true                     # optional bool; joint flips + 90-degree rotations on train split
# photometric_augment = false      # optional bool; brightness/contrast/gamma jitter on observed train pixels
# photometric_prob = 0.8           # optional float in [0, 1]
# brightness_jitter = 0.15         # optional float in [0, 1); multiplicative gain range 1 ± jitter
# contrast_jitter = 0.15           # optional float in [0, 1); contrast scaling around observed mean
# gamma_jitter = 0.15              # optional float in [0, 1); gamma exponent range 1 ± jitter
# scale_augment = false            # optional bool; mild random zoom-in crop or zero-padded zoom-out (train only)
# scale_prob = 0.5                 # optional float in [0, 1]
# scale_min = 0.85                 # optional float > 0
# scale_max = 1.15                 # optional float >= scale_min

[training]
epochs = 30                        # integer >= 1
optimizer = "adamw"                # currently only "adamw"
loss = "weighted_bce_with_logits"  # "weighted_bce_with_logits" or "bce_dice"
learning_rate = 0.001              # float > 0
weight_decay = 0.0001              # optional float >= 0
# lr_scheduler = "none"            # optional: "none" (default) or "cosine"
# warmup_epochs = 0                # optional int >= 0 and < epochs; linear warmup before cosine decay
positive_weight = 10.0             # float > 0; required for weighted_bce_with_logits, defaults to 1.0 for bce_dice
# dice_weight = 0.5                # optional float in (0, 1]; bce_dice only: (1 - dice_weight)*BCE + dice_weight*SoftDice
threshold = 0.5                    # float in [0, 1]; probability threshold for foreground mask
checkpoint_interval = 1            # integer >= 1; epochs between latest_checkpoint.pt writes
# precision = "fp32"               # optional: "fp32" (default), "bf16", or "fp16" (CUDA-only with GradScaler)
# channels_last = false            # optional bool; NHWC tensor/model layout for CUDA conv kernels
# compile = false                  # optional bool; wraps training model with torch.compile()
# compile_mode = "default"         # optional: "default", "reduce-overhead", or "max-autotune"
# target_mode = "binary"           # optional: "binary" (default) or "foreground_boundary" (2-channel polygon outline/contact)
# boundary_weight = 1.0            # optional float > 0; foreground_boundary only, relative boundary loss weight
# boundary_positive_weight = 1.0   # optional float > 0; foreground_boundary only, positive BCE weight on boundary channel
# boundary_width_px = 2            # optional int >= 1; foreground_boundary only, polygon perimeter stroke width in pixels
# contact_gap_px = 2               # optional int >= 0; foreground_boundary only, inter-polygon contact gap width in pixels

[compute]                          # optional; read by canopy-workflow (ignored by canopy CLI)
backend = "modal"                  # "local" or "modal"
# device = "cpu"                   # optional local PyTorch device when backend = "local"
```

### Important rules

- **Snapshot compatibility:** If `dataset.block_size_m` is set, both `canopy train` and `canopy evaluate` verify it matches `manifest.json` so a config cannot accidentally run against a snapshot prepared with a different spatial grid.
- **No credentials or machine paths:** Keep configs portable across local CPU and Modal GPUs—never put local paths, Volume names, or secrets inside a TOML file.
- **Evaluation uses the saved config:** `canopy evaluate` reads `resolved-config.json` from the checkpoint's run folder rather than re-reading the TOML file.
