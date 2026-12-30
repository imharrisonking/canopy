# Canopy architecture

Canopy is an installable Python project focused on satellite building-footprint segmentation and indicative solar PV screening. SpaceNet 2 preparation is implemented as `canopy prepare-spacenet2`, a multi-architecture PyTorch training/evaluation/comparison suite (`unet`, `efficientnet_unet`, `resnet_unet`, `convnext_unet`, `swin_unet`, and `segformer`) is verified on both local CPU and Modal A10 GPUs (controlled `AOI_3_Paris` 1 km split: Plain U-Net `0.4967` vs EfficientNet-B0 `0.6798`, SegFormer-B0 `0.6913`, ResNet-34 `0.6918`, Swin-V2-Tiny `0.7013`, and **ConvNeXt-Tiny `0.7180` → `0.7263` BCE+Dice → `0.7330` Paris / `0.8003` 4-AOI** held-out test IoU), a lightweight `canopy-workflow` CLI (`src/workflows/`) connects preparation, staging, training, and validation (including detached end-to-end Modal pipelines) while isolating raw downloads and held-out test evaluation as manual-only commands, local tiled GeoTIFF inference (`canopy infer` / `canopy export-bundle`) predicts georeferenced masks and RFC 7946 footprint GeoJSONs offline on CPU or GPU for all six architectures, and the reviewed 4-AOI `ConvNeXt-Tiny U-Net` weights-only bundle is published on GitHub Releases (`v0.7.0`, #13). Solar PV screening (#9) remains a planned downstream stage.

## How the stages fit

```mermaid
flowchart TD
    source["SpaceNet 2 imagery and reference polygons"] --> prepare["Prepare data · Canopy CLI · Mac or cloud"]
    prepare --> dataset["Versioned snapshot: tiles, masks, manifest and spatial splits"]
    prepare --> inspect["Split map and mask overlays · saved figures and one notebook"]

    config["Versioned experiment config"] --> train["Train · Canopy core · local smoke run or Modal GPU wrapper"]
    dataset --> train
    train --> run["Run folder: resolved config, logs, best model and resume checkpoint"]
    run --> evaluate["Evaluate saved model · Canopy CLI"]
    dataset --> evaluate
    evaluate --> report["Markdown report: metrics, prediction galleries and model comparison"]

    run -->|persistent outputs| storage["Modal Volume"]
    dataset -. staged snapshot .-> storage
    distributed["Later: same entry point · Docker · two AWS nodes"] -.-> train

    evaluate --> bundle["Reviewed weights, inference settings and model card"]
    bundle --> release["GitHub Release asset"]
    release --> infer["Local Canopy inference CLI"]
    run -->|Local model and inference settings| infer
    imagery["Input GeoTIFF"] --> infer
    infer --> footprints["Georeferenced mask and footprint polygons"]
    footprints --> solar["Area-based solar PV screening"]
```

## The portable run

The baseline uses a native `uv` environment on Mac and a Modal GPU container. The same preparation, training, and evaluation logic runs against the small offline CPU fixture and full-AOI GPU snapshots. The thin Modal adapter provides the remote container and persistent Volume. Commands take a manifest, versioned experiment config, and explicit device; unavailable devices fail rather than silently falling back. Full-AOI training and separate validation/test evaluation have completed successfully. See [cloud training](CLOUD_TRAINING.md) for operation and [training and evaluation](TRAINING.md) for metrics and captioned results.

For the first full run, prepare the SpaceNet snapshot locally, upload it to a dedicated Modal Volume, and train from the mounted filesystem. The Modal adapter commits checkpoints through the training callback. The Canopy training loop has no Modal or storage-service imports; run metadata, history, and checkpoint serialization are kept in `canopy.training.run_artifacts`. EC2 with private S3 remains a possible later provider for the two-node experiment; its storage behavior belongs in that provider adapter, not the core training API.

| Stage | What it saves or hands to the next stage |
| --- | --- |
| [Data preparation](https://github.com/imharrisonking/canopy/issues/2) | **Implemented:** `canopy prepare-spacenet2` pairs imagery/GeoJSON, writes a portable, hashed snapshot, and saves coordinate and RGB-backed split maps plus a label gallery. The full Paris AOI uses 1 km density-stratified spatial blocks. |
| [Training baseline](https://github.com/imharrisonking/canopy/issues/3) | **Implemented and verified on Modal A10:** `canopy train` reads a snapshot and versioned TOML config, requires an explicit device, records run provenance and history, selects best weights on validation, and saves a separate optimizer-bearing resume checkpoint. `src/workflows/backends/modal.py` ran the 30-epoch full `AOI_3_Paris` baseline (1 km density-stratified split, snapshot `a8145f16dfbe`), reaching validation IoU 0.5099 and held-out test IoU 0.4744. |
| [Single-GPU profiling & optimisation](https://github.com/imharrisonking/canopy/issues/5) | **Implemented and verified on Modal A10:** `canopy benchmark` and `canopy-workflow benchmark` capture steady-state throughput, peak CUDA memory, synchronized phase breakdowns, and `torch.profiler` summaries. Profiling identified synchronous GeoTIFF loading (36.1%) and FP32 NCHW GPU compute/transposes (62.5%) as bottlenecks; combining DataLoader workers, BF16 AMP, and `channels_last` (`spacenet2-unet-opt-eager.toml`) achieved **2.84× steady-state throughput** (24.7 → 70.2 tiles/s), **35% lower peak VRAM**, and **9.2 min** 30-epoch wall-clock time (down from ~24 min) with validation quality parity (IoU 0.5336). See [Single-GPU benchmarking](BENCHMARKING.md). |
| [Lightweight workflow CLI](https://github.com/imharrisonking/canopy/issues/36) (supersedes [#22](https://github.com/imharrisonking/canopy/issues/22)) | **Implemented:** `canopy-workflow` (`src/workflows/`) runs `prepare → stage → train → validation evaluation` via a composed `ExecutionBackend` Protocol (`LocalBackend` and `ModalBackend`, including `--detach` end-to-end Modal pipelines and `sync`), with raw downloads (`download`) and held-out test evaluation (`evaluate-test --run`) isolated as manual-only commands. See [Workflows](WORKFLOWS.md). |
| [Evaluation and comparison](https://github.com/imharrisonking/canopy/issues/4) | **Implemented and verified on Modal A10:** `canopy.models` supports six architectures (`unet`, `efficientnet_unet`, `resnet_unet`, `convnext_unet`, `swin_unet`, and `segformer`) through versioned experiment configs, with cosine LR warmup/decay, single-pass validation threshold tuning (`canopy evaluate --tune-threshold`), isolated GPU/CPU latency/memory benchmarking, and multi-model side-by-side comparison grids (`canopy compare`). On the frozen `paris-full-1km` test split (`a8145f16dfbe`), **ConvNeXt-Tiny U-Net (`0.7180` IoU, `thr=0.85`, BSD-3-Clause)** leads Swin-V2-Tiny (`0.7013`), ResNet-34 (`0.6918`), SegFormer-B0 (`0.6913`, NC ref), EfficientNet-B0 (`0.6798`), and scratch Plain U-Net (`0.4967`), and is recommended for permissive public distribution in #13. See [Model comparison](MODEL_COMPARISON.md). |
| [Local inference](https://github.com/imharrisonking/canopy/issues/6) and [model distribution](https://github.com/imharrisonking/canopy/issues/13) | **Implemented and published (`#6`, `#13`):** `canopy infer` and `canopy.inference` load either a training run directory or a portable `safetensors` bundle (exported and packaged via `canopy export-bundle`), run raised-cosine blended tiled inference on CPU/GPU, and write `mask.tif`, RFC 7946 `footprints.geojson` (with metric `area_m2` and `mean_probability`), `quicklook-overlay.png`, and metadata. The reviewed 4-AOI `ConvNeXt-Tiny U-Net` bundle (`canopy-convnext-v1.tar.gz`, `SHA256SUMS.txt`, `MODEL_CARD.md`, and `CC-BY-SA-4.0` notices) is attached deliberately to GitHub Release `v0.7.0`. See [Local inference](INFERENCE.md) and [Model card](MODEL_CARD.md). |
| [Boundary targets experiment](https://github.com/imharrisonking/canopy/issues/7) | **Implemented and verified on Modal A10 (`#7`):** Optional 2-channel `foreground_boundary` target (`spacenet2-convnext-tiny-unet-boundary.toml`, `+33` params) with seed-and-grow instance separation and `canopy evaluate-instances`. On the frozen `paris-full-1km` test split, raises all-tile instance F1@0.50 from `0.7236` to `0.7588` (`+3.52 pp`), adjoining-tile F1@0.50 from `0.7133` to `0.7588` (`+4.55 pp`), cuts merged GT buildings by `40.2%` (`403 → 241`), and improves semantic IoU (`0.7262 → 0.7321`); dedicated instance models are deferred. See [Boundary targets](BOUNDARY_TARGETS.md). |
| [Solar PV screening](https://github.com/imharrisonking/canopy/issues/9) | Per-footprint and area-wide estimates with the assumptions used to calculate them. |

## Repository layout

Core geospatial, model, training, evaluation, inference, and plotting logic stays provider-neutral inside `src/canopy/` (zero `workflows` or `modal` imports). Orchestration and cloud adapters live under `src/workflows/`. Modules and subpackages are added only when real functionality lands:

```text
canopy/
├── pyproject.toml, uv.lock            package metadata, optional extras (inference/training/workflows/notebooks), locked deps
├── src/canopy/                        provider-neutral core package (import canopy)
│   ├── cli.py                         `canopy` CLI dispatcher (prepare-spacenet2, train, benchmark, evaluate, evaluate-instances, compare, infer, export-bundle)
│   ├── resources.py                   preflight host RAM/CPU/disk guards for heavy local runs (--allow-heavy-local override)
│   ├── data/                          SpaceNet 2 acquisition, rasterization, spatial splits, and manifests
│   │   ├── spacenet2.py               end-to-end snapshot preparation orchestration (single- and multi-AOI)
│   │   ├── spacenet_download.py       concurrent asyncio HTTPS SpaceNet 2 S3 downloader and smoke-fixture extractor
│   │   ├── spacenet_tiles.py          AOI enums, source layout resolution, and image/GeoJSON tile pairing
│   │   ├── spacenet_masks.py          CRS reprojection, exact-grid footprint rasterization, and nodata=255 masking
│   │   ├── spacenet_splits.py         projected UTM spatial-block grouping and density-stratified train/val/test assignment
│   │   ├── spacenet_manifest.py       portable SHA-256 manifest schema, validation, and snapshot hashing
│   │   └── instances.py               polygon-derived boundary/contact target rasterization and per-tile GT instance/adjoining extraction
│   ├── models/                        segmentation architectures and config-driven model registry
│   │   ├── spec.py                    pure-Python OOP model spec hierarchy (UNetSpec, ResNetUNetSpec, ..., ModelSpec union)
│   │   ├── base.py                    shared PyTorch SegmentationModel / PretrainedSegmentationModel base classes and constants
│   │   ├── registry.py                exhaustive `match`-based PyTorch model factory (`build_model`) and parameter counting
│   │   ├── unet.py                    four-level scratch U-Net plus shared `DoubleConv` / `UpBlock` decoder blocks
│   │   ├── resnet_unet.py             torchvision ResNet-18/34 encoder + bilinear U-Net skip decoder (BSD-3-Clause)
│   │   ├── efficientnet_unet.py       torchvision EfficientNet-B0 encoder + compact U-Net skip decoder (BSD-3-Clause)
│   │   ├── convnext_unet.py           torchvision ConvNeXt-Tiny/Small encoder + progressive U-Net decoder (BSD-3-Clause)
│   │   ├── swin_unet.py               torchvision Swin-V2-Tiny / Swin-Tiny hierarchical ViT + U-Net decoder (BSD-3-Clause)
│   │   └── segformer.py               Hugging Face SegFormer (MiT-B0/B1/tiny) with offline config support
│   ├── training/                      training engine, losses, profiling benchmarks, and portable run state
│   │   ├── config.py                  versioned TOML experiment schema validation (models, precision, schedulers, splits)
│   │   ├── data.py                    manifest-backed `SpaceNetDataset`, nodata validity masks, and joint geometric augmentation
│   │   ├── losses.py                  nodata-masked weighted BCE loss over observed pixels
│   │   ├── engine.py                  single-device training loop, BF16/FP16 AMP, channels_last, cosine LR schedule, and resume
│   │   ├── run_artifacts.py           atomic provenance (`run.json`), `history.jsonl`, `best_model.pt`, and `latest_checkpoint.pt`
│   │   ├── benchmark.py               4-stage steady-state throughput, phase-breakdown, and `torch.profiler` harness
│   │   └── benchmark_policy.py        shared default warm-up, repeat, and profiler step constants
│   ├── evaluation/                    nodata-aware metrics, validation threshold tuning, multi-model comparisons, and instance separation
│   │   ├── metrics.py                 micro-aggregated `BinaryCounts` (foreground IoU, Dice, precision, recall)
│   │   ├── policy.py                  deterministic foreground/empty gallery reservoir-sampling constants
│   │   ├── runner.py                  checkpoint evaluator and single-pass validation threshold sweeper
│   │   ├── instances.py               connected-components vs boundary seed-grow extraction, 1-to-1 IoU matching, merge/split metrics
│   │   └── compare.py                 controlled multi-model comparison, isolated GPU/CPU latency/VRAM benchmark, disagreement ranking
│   ├── inference/                     offline tiled GeoTIFF prediction and vector footprint export
│   │   ├── config.py                  versioned `inference-config.json` schema, validation, and SHA-256 checks
│   │   ├── adapters.py                `InferenceArtifactAdapter` protocol (`BundleArtifactAdapter`, `TrainingRunArtifactAdapter`, export)
│   │   ├── tiling.py                  sliding-window scheduling and 2D raised-cosine seam blending
│   │   ├── regularize.py              opt-in local-UTM Douglas–Peucker simplification, dominant-angle orthogonalization, and validity guards
│   │   ├── vectorize.py               mask polygonization, optional regularization, local-UTM area calculation, and RFC 7946 EPSG:4326 GeoJSON
│   │   └── predictor.py               `FootprintPredictor` public API and `predict_geotiff` orchestrator
│   ├── visualisation/                 deterministic QA maps, training curves, prediction galleries, and comparison figures
│   │   ├── data.py                    RGB percentile stretch, coordinate/satellite split maps, and label QA galleries
│   │   ├── training.py                training loss/metric curves and 4-column JPEG prediction gallery pages
│   │   ├── comparison.py              multi-model side-by-side error-overlay grids and quality/latency summary charts
│   │   ├── instances.py               5-column paired qualitative instance-separation comparison grids
│   │   └── inference.py               side-by-side RGB + predicted footprint quick-look overlays
│   └── solar/                         planned (#9): area-based rooftop solar PV screening
├── src/workflows/                     lightweight `canopy-workflow` CLI and ExecutionBackend adapters
│   ├── cli.py                         `canopy-workflow` subcommands (list, download, run, sync, evaluate-test, benchmark)
│   ├── config.py                      experiment discovery and `[compute]` backend/device parsing
│   ├── runner.py                      provider-neutral workflow orchestration enforcing the manual held-out test boundary
│   └── backends/                      pluggable compute backends implementing `ExecutionBackend`
│       ├── protocol.py                `ExecutionBackend` Protocol, enums, and typed result records
│       ├── local.py                   `LocalBackend` delegating directly to `src/canopy/` on CPU/MPS/CUDA
│       └── modal.py                   `ModalBackend` and Modal CPU/A10 GPU remote functions backed by persistent Volume v2
├── configs/experiments/               versioned TOML experiment configs shared by local CLI, workflows, and Modal
├── tests/                             fast offline unit, workflow, inference, and real-data smoke tests
│   └── fixtures/spacenet2/            attributed CC BY-SA 4.0 4-tile Paris smoke fixture (`smoke-data.zip` + checksums)
├── docs/                              project manual, model card & notices, recorded benchmarks, model comparisons, and review figures
├── tutorials/                         self-contained, website-ready narrative tutorials with web-sized figures
├── notebooks/                         optional interactive inspection notebooks (reusable logic stays in `src/canopy/`)
├── .github/workflows/                 CI checks (Ruff + pytest) and Release Please automation
├── data/raw/, data/prepared/          ignored: downloaded raw SpaceNet 2 AOIs and prepared snapshots
├── runs/                              ignored: local/synced training runs, benchmarks, comparisons, and inference outputs
└── .worktrees/                        ignored: linked Git worktrees created from the primary checkout
```

Keep the example configs in Git and the resolved configs with their run outputs. The [data ticket](https://github.com/imharrisonking/canopy/issues/2) defines the snapshot and manifest, and the [baseline ticket](https://github.com/imharrisonking/canopy/issues/3) defines the run recipe and outputs. Use the [contributor guide](../AGENTS.md) for worktree and branch conventions.

## Scaling the training job

[Single-GPU profiling](https://github.com/imharrisonking/canopy/issues/5) establishes what limits the baseline and records reusable measurement conventions in [Single-GPU benchmarking](BENCHMARKING.md) (`spacenet2-unet-opt-eager.toml` achieves 2.84× single-GPU speedup on Modal A10 while ruling out `torch.compile` for U-Net due to a backward upsampling regression). The [two-node experiment](https://github.com/imharrisonking/canopy/issues/12) then reuses the training entry point, benchmark conventions, and dataset snapshot. Run the same Linux/CUDA container on two temporary AWS instances with one GPU each. Workers partition the samples and synchronise updates; one designated worker writes the shared run record and checkpoint. Restart both workers from a saved checkpoint and compare quality and throughput with the one-GPU run at the same effective batch size and training budget.

The first workflows use a checked-in run recipe, versioned experiment TOMLs, and the lightweight `canopy-workflow` CLI over `ExecutionBackend`. Canopy initially tried Dagster (#22) and retired it in #36 because asset materialization fights append-only ML runs, experiment-level partitions mismatched shared dataset snapshots, and ephemeral local UI sessions blocked on remote GPU calls without using schedules, sensors, or backfills. Distributed worker coordination remains separate from workflow invocation; revisit an asset orchestrator only if Canopy later adds a recurring production data/inference pipeline (for example scheduled satellite scene ingestion partitioned by `(AOI, date)` into frozen inference and solar PV tables).

## Why these boundaries matter

- **Geography stays attached to outputs.** A visually plausible mask is useful only if it aligns with the source image; a polygon needs known coordinates before it can support an area calculation.
- **Screening accepts reference or predicted footprints.** Running the same calculation on both exposes the effect of segmentation error separately from PV assumptions.
- **Notebooks are a view into the workflow.** Reusable code belongs in [`src/canopy/`](../src/canopy/). The [data-inspection notebook](../notebooks/README.md) uses the same manifests and plotting functions as the CLI; other stages use saved figures and Markdown by default.

See [Building footprints](core/FOOTPRINTS.md) and [Solar PV screening](core/SOLAR_PV.md) for the domain rules behind these handoffs.
