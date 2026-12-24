# Canopy architecture

Canopy is an installable Python project focused on satellite building-footprint segmentation and indicative solar PV screening. SpaceNet 2 preparation is implemented as `canopy prepare-spacenet2`, a multi-architecture PyTorch training/evaluation/comparison suite (`unet`, pretrained `resnet_unet`, and `segformer`) is verified on both local CPU and Modal A10 GPUs (controlled `AOI_3_Paris` 1 km split: Plain U-Net `0.4967` vs ResNet-34 U-Net `0.6918` and SegFormer-B0 `0.6913` held-out test IoU), a lightweight `canopy-workflow` CLI (`src/workflows/`) connects preparation, staging, training, and validation (including detached end-to-end Modal pipelines) while isolating raw downloads and held-out test evaluation as manual-only commands, and local tiled GeoTIFF inference (`canopy infer` / `canopy export-bundle`) predicts georeferenced masks and RFC 7946 footprint GeoJSONs offline on CPU or GPU for all three architectures. Public model distribution (#13) and solar PV (#9) remain future stages.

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
| [Evaluation and comparison](https://github.com/imharrisonking/canopy/issues/4) | **Implemented and verified on Modal A10:** `canopy.models` supports `unet`, pretrained `resnet_unet` (`torchvision` ResNet-34/18), and `segformer` (`transformers` MiT-B0/B1) through versioned experiment configs, with cosine LR warmup/decay, single-pass validation threshold tuning (`canopy evaluate --tune-threshold`), comparable inference latency/memory benchmarking, and multi-model side-by-side comparison grids (`canopy compare`). On the frozen `paris-full-1km` test split (`a8145f16dfbe`), ResNet-34 U-Net (`0.6918` IoU, `thr=0.75`) and SegFormer-B0 (`0.6913` IoU, `thr=0.85`) both beat Plain U-Net (`0.4967` IoU, `thr=0.65`) by +19.5 pp; ResNet-34 U-Net is recommended for permissive public distribution in #13. See [Model comparison](MODEL_COMPARISON.md). |
| [Local inference](https://github.com/imharrisonking/canopy/issues/6) and [model distribution](https://github.com/imharrisonking/canopy/issues/13) | **Implemented local inference (`#6`):** `canopy infer` and `canopy.inference` load either a training run directory or a portable `safetensors` bundle (exported via `canopy export-bundle`), run raised-cosine blended tiled inference on CPU/GPU, and write `mask.tif`, RFC 7946 `footprints.geojson` (with metric `area_m2` and `mean_probability`), `quicklook-overlay.png`, and metadata. See [Local inference](INFERENCE.md). **Planned (`#13`):** publish one reviewed weights-only bundle and model card as a GitHub Release asset after model selection. |
| [Solar PV screening](https://github.com/imharrisonking/canopy/issues/9) | Per-footprint and area-wide estimates with the assumptions used to calculate them. |

## Proposed repository layout

The package, tests, and docs already exist. This tree shows where planned workflow pieces should land; add modules and directories only when there is work for them to hold. A domain can start as a single module before it needs a subpackage.

```text
canopy/
├── pyproject.toml, uv.lock
├── src/canopy/
│   ├── cli.py                 command entry point; delegates to package code
│   ├── data/                  SpaceNet preparation, manifests and spatial splits
│   ├── models/                reusable segmentation architectures
│   ├── training/              training loop, profiling benchmarks, and resume orchestration
│   │   ├── benchmark.py       single-device profiler and steady-state benchmark harness
│   │   └── run_artifacts.py   portable provenance, history and checkpoint files
│   ├── evaluation/            metrics and model comparisons
│   ├── inference/             tiled GeoTIFF prediction and polygon output
│   ├── visualisation/         split maps, overlays and prediction galleries
│   └── solar/                 area-based PV screening
├── src/workflows/      lightweight canopy-workflow CLI, runner, and Local/Modal backends
├── configs/experiments/       versioned experiment configs
├── tests/                     package checks and attributed real-data smoke fixture
│   └── fixtures/spacenet2/    small CC BY-SA 4.0 sample with provenance/checksums
├── notebooks/                 future SpaceNet and solar result inspection notebooks
├── docs/                      project manual and, later, selected results write-ups
├── .github/workflows/          release automation
├── data/raw/                  ignored: downloaded/extracted raw SpaceNet 2 AOIs
├── data/prepared/             ignored: prepared versioned snapshots (or manifest + previews)
├── runs/                      ignored: configs as run, checkpoints, metrics and figures
└── .worktrees/                ignored: linked checkouts in the primary repository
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
