# Canopy Tutorials

Narrative, step-by-step walkthroughs explaining how Canopy is built, the
engineering trade-offs behind each stage, and real outputs from SpaceNet 2
runs. Each tutorial is self-contained (with relative image links and Mermaid
diagrams) so it can also be published directly on an external website.

| Tutorial | Covers |
| --- | --- |
| [01 · End-to-End Rooftop Segmentation: Data Prep, Modal GPU Training, and Local Inference](01-end-to-end-rooftop-segmentation.md) | Rasterizing building footprints, 1 km density-stratified spatial splits, the Modal A10 U-Net baseline (Val IoU 0.5099 / Test IoU 0.4744), the `canopy-workflow` CLI + detached Modal pipelines, and offline tiled GeoTIFF inference (`safetensors` bundles → georeferenced masks & GeoJSON footprints). |
| [02 · Profiling and Optimizing Single-GPU Satellite Training](02-profiling-and-optimizing-single-gpu-training.md) | Profiling the Modal A10 U-Net baseline with `canopy benchmark` and `torch.profiler`, eliminating the 37% GeoTIFF I/O stall and 10.6% NCHW↔NHWC transpose overhead (**2.84×** speedup, 24 min → 9.2 min), diagnosing a `torch.compile` backward upsampling regression, and verifying 30-epoch validation quality parity. |
| [03 · Comparing CNNs, ConvNeXt, and Vision Transformers on SpaceNet 2](03-comparing-transfer-learning-and-transformers.md) | Controlled six-architecture Paris comparison on snapshot `a8145f16dfbe`: Plain U-Net (`0.4967` test IoU), EfficientNet-B0 (`0.6798`), SegFormer-B0 (`0.6913`, NC ref), ResNet-34 (`0.6918`), Swin-V2-Tiny (`0.7013`), and **ConvNeXt-Tiny (`0.7180`)**, with validation threshold calibration, isolated A10 GPU & local CPU benchmarks, side-by-side failure grids, and the BSD-3-Clause release recommendation (#13). |
| [04 · Loss Calibration and Multi-City Scaling Across SpaceNet 2](04-loss-calibration-and-multi-city-scaling.md) | Replacing weighted BCE with nodata-aware `bce_dice` (`0.7180 → 0.7263` Paris test IoU, `0.7260` @ default `0.50`) and scaling `ConvNeXt-Tiny U-Net` 9.3× across all four SpaceNet 2 cities (`spacenet2-all4-1km`, snapshot `3dca3c79267c`, 10,592 tiles): **`0.8003` 4-AOI test IoU** (`0.8528` Vegas, `0.7330` Paris, `0.7744` Shanghai, `0.6933` Khartoum, **`+35.80 pp`** over Paris-only), SpaceNet OGR label hygiene, FUSE I/O parallelization, and cross-city failure grids. |
| [05 · Separating Touching Buildings with Polygon-Derived Boundary Targets](05-separating-touching-buildings-with-boundary-targets.md) | Controlled Paris experiment (`#7`, snapshot `a8145f16dfbe`) comparing binary connected components against a 2-channel `foreground_boundary` `ConvNeXt-Tiny U-Net` (`+33` params) with seed-and-grow separation: **`+3.52 pp`** all-tile F1@0.50 (`0.7236 → 0.7588`), **`+4.55 pp`** adjoining-tile F1@0.50, **`-40.2%`** merged GT buildings, **`+0.59 pp`** semantic IoU (`0.7321`), merge–split trade-offs, and paired qualitative galleries. |

For concise CLI/API reference manuals, see [the project manual](../docs/CONTENTS.md).
