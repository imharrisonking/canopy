# Cloud training run plan

**Status: Full-AOI Modal baseline completed (validation + held-out test evaluated).** The 1 km density-stratified full `AOI_3_Paris` baseline (1,148 tiles, 30 epochs) completed on a Modal A10 GPU with best validation IoU **0.5099** (epoch 28) and held-out test IoU **0.4744**. Guard-band exclusions were removed in favour of centroid assignment across 1 km density-stratified blocks.

## Platform recommendation

The first single-GPU baseline used **Modal**. The checked-in `src/workflows/backends/modal.py` adapter mounts a persistent Modal Volume and calls the existing Canopy training/evaluation functions. The U-Net, data loading, loss, optimizer, checkpoint selection, and metrics remain in `src/canopy/`; Modal is not a second training implementation. The wrapper syncs the locked `training` extra, packages the `canopy` source, and commits the Modal Volume after every resume checkpoint. See [Workflows](WORKFLOWS.md) to drive Modal through `canopy-workflow` (including detached end-to-end pipelines and `sync`).

Issue #3's Modal baseline is complete. Issue #12 remains a separate two-node AWS experiment; if it proceeds, its provider-specific storage and execution code belongs in that adapter, not Canopy core. Modal may preempt or retry runs; the stable run ID and per-checkpoint Volume commits let a retried wrapper resume. Modal's docs recommend persistent Volumes for checkpoints and state.

## Data storage choice

Use a Modal Volume as the working copy for the prepared snapshot and run outputs. A Volume is Modal-managed persistent storage mounted as a filesystem and is suited to re-reading the same tiles over multiple epochs and writing resumable checkpoints. It is not backed by a user-owned S3 bucket.

Modal's [`CloudBucketMount`](https://modal.com/docs/guide/cloud-bucket-mounts) can mount S3, including read-only access, but it is a separate mount mechanism built on S3 Mountpoint rather than a Modal Volume backed by S3. Modal documents limitations on file operations such as rename and append; Canopy writes checkpoints atomically using temporary files and rename. Repeated GeoTIFF reads during training would also go back through the remote bucket. Therefore, do not place the active run directory on an S3 mount. If S3 is the canonical archive, copy a prepared snapshot into the Modal Volume once for the training run, and keep an S3 copy only if it is useful for AWS reuse or archival. A one-time S3-to-Volume staging step is possible but is not yet part of the adapter.

The current model has about 1.96 million parameters, trains on 650 × 650 RGB tiles with batch size 2, and uses AdamW. Its FP32 Adam moment tensors are roughly 16 MB; activation/workspace memory is the larger unknown. Plan for at least 16 GB of GPU memory. The completed A10 baseline peaked at 1.38 GiB allocated / 1.76 GiB reserved. Re-measure for larger models, batches, or input sizes rather than sizing from parameter count alone.

At the rates recorded for this run, Modal's A10 GPU component was about $0.99/GPU-hour before CPU, memory, or region adjustments. For illustration, adding 2 physical CPU cores and 16 GiB RAM comes to roughly $1.21/hour before a region multiplier. The full Paris 30-epoch baseline took about 24 minutes including setup and dataset loading; future run times vary with snapshot, config, and system load. Modal Volumes have separate storage pricing; check the current [pricing page](https://modal.com/pricing) before uploading a new snapshot.

For an EC2 alternative, the Linux shared-tenancy `g5.xlarge` in US East (N. Virginia) is listed at about $1.006 per instance-hour in public price-list data last fetched 2026-12-08 ([price-list-derived reference](https://gpu.gl/provider/aws/)). EC2 bundles its CPU and RAM into the instance-hour price; use the [AWS Pricing Calculator](https://calculator.aws/#/createCalculator/ec2-enhancement) for an authoritative estimate in the selected region. EBS, S3, egress, taxes, and reruns are additional for either platform.

SageMaker remains an option if managed, repeated training jobs become valuable; its jobs require configuration such as an execution role, compute selection, S3 inputs, and output configuration ([SageMaker training-job guide](https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-training-jobs.html)). Hugging Face is better treated as a later model-distribution/demo destination: keep training independent, then publish reviewed weights to a [model repository](https://huggingface.co/docs/hub/models-the-hub) and build an app separately with [Spaces](https://huggingface.co/docs/hub/spaces) if needed.

## One-time staging and preflight

If the authoritative dataset is already in S3, a separately configured read-only [`CloudBucketMount`](https://modal.com/docs/guide/cloud-bucket-mounts) may be used for a one-time copy into the Modal Volume, after checking credentials and transfer costs. This staging adapter is not implemented. Do not use the mount as the active training store: Canopy repeatedly reads GeoTIFFs and atomically replaces checkpoints, while S3 Mountpoint has different filesystem semantics. For the current workflow, prepare the snapshot locally and upload it to the Modal Volume with `modal volume put`. The Volume is the active run store; it is Modal-managed, **not S3-backed**. Keep an S3 archive only if useful for later AWS work or long-term backup.

Before a Modal run, confirm the Modal workspace, billing/payment setup, execution region preference, and budget cap. If choosing the EC2 alternative, also confirm AWS account, region, GPU quota, and driver compatibility with the locked CUDA wheel; see AWS's [GPU instance guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/gpu-instances-started.html) and [driver compatibility guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html).

## Modern techniques without overdesigning

The current U-Net is a reproducible **baseline**, not a claim of state-of-the-art segmentation. The first full-AOI reference run stayed in eager FP32; single-GPU profiling and targeted optimisations are now completed and recorded in [Single-GPU benchmarking](BENCHMARKING.md) ([issue #5](https://github.com/imharrisonking/canopy/issues/5)). Model-family comparisons belong in [issue #4](https://github.com/imharrisonking/canopy/issues/4).

Use this order when profiling a new model or hardware target:

1. **Profile first.** Record steady-state tiles/second, peak GPU memory, phase breakdowns, and `torch.profiler` operators with `canopy benchmark` / `canopy-workflow benchmark`. On the Paris A10 baseline, 36.1% of step time was synchronous GeoTIFF loading (`num_workers = 0`) and 62.5% was FP32 NCHW GPU compute (including 10.6% `nchwToNhwcKernel` layout transposes).
2. **Tune input throughput and mixed precision/layout together.** Combining `num_workers = 2` (`persistent_workers = true`, `prefetch_factor = 2`), BF16 autocast, and `channels_last` (`spacenet2-unet-opt-eager.toml`) raised A10 steady-state throughput **2.84×** (24.7 → 70.2 tiles/s), cut 30-epoch wall-clock time from ~24 min to 9.2 min, and lowered peak allocated VRAM by 35% with validation quality parity.
3. **Evaluate `torch.compile` empirically before retaining it.** Compare compile/startup overhead separately from steady-state performance. On this U-Net, `torch.compile` added ~30 s compile startup and regressed steady-state throughput by 10.3% relative to eager BF16 + NHWC due to slower Triton backward kernels for bilinear upsampling, so it is kept opt-in (`training.compile = false` by default).
4. **Use distributed training only for a measured need.** [Issue #12](https://github.com/imharrisonking/canopy/issues/12) can reuse the [benchmarking conventions](BENCHMARKING.md#measurement-conventions-reusable-for-issue-12) to test ordinary data-parallel training across two GPUs and report whether communication costs are justified.

DeepSpeed **ZeRO is not a sensible default for this baseline**. ZeRO partitions optimizer state (stage 1), gradients (stage 2), and parameters as well (stage 3) across data-parallel ranks; it targets memory pressure from replicated training state. The current base-width-16 U-Net has about 1.96 million parameters, so its FP32 Adam moment tensors are only about 16 MB before overhead. Full-resolution activations are more likely to dominate memory. Distributed sharding offers no cross-rank savings on a single GPU; CPU/NVMe offload variants exist, but would add needless complexity here. Reconsider ZeRO/FSDP only if profiling a larger model shows model/optimizer state—not activations or input loading—is the memory limit. See the [DeepSpeed ZeRO overview](https://github.com/deepspeedai/deepspeed/blob/master/docs/_tutorials/zero.md).

## Before launch: confirm the target and limits

- [ ] Confirm the Modal workspace and who can create/use the persistent Volume.
- [ ] Confirm the maximum spend and maximum wall-clock runtime for the experiment.
- [ ] Choose the Modal GPU and region, considering availability, pricing, and CUDA compatibility.
- [ ] Confirm the Modal Volume is the working store for this run. Canopy core and the Modal adapter do not sync run artifacts to S3; any future AWS storage policy belongs in an AWS provider adapter, not `canopy train`.
- [ ] Confirm the storage plan and estimate Volume charges before uploading the full snapshot.

**Do not launch or change cloud resources until workspace, region, storage target, and spend limit are explicitly confirmed.** Do not put credentials in the repository, experiment config, or run logs.

## Run sequence

### 1. Prepare the Modal environment

- Install the `workflows` extra (which includes `training`) with `uv sync --extra workflows` and authenticate the Modal CLI to the confirmed workspace. Modal is an optional `workflows` dependency so core `canopy-geo` stays provider-neutral.
- Create the version-2 persistent Volume named `canopy-spacenet` with the documented commands below. The backend version is selected separately with `--version=2`, so it is not repeated in the resource name. The wrapper references the named Volume but does not create or delete cloud storage implicitly.
- Run from a clean Git checkout. The Modal adapter packages the exact `canopy` source, installs the `libexpat1` system library required by Rasterio, and uses `Image.uv_sync` with the locked training extra on Python 3.15.
- Canopy emits timestamped INFO logs for dataset readiness, run/resume setup, epoch starts and results, checkpoint saves, and evaluation metrics. The CLI and Modal adapter enable these logs; there are no per-batch messages.
- Confirm a Modal A10 GPU is available and that the image can initialize CUDA. A requested `--device cuda` must fail rather than fall back if CUDA is unavailable.

### 2. Stage data and run a cloud smoke check

- Create a new version-2 volume and upload a prepared snapshot to it. Review the Volume name and destination before creating or replacing cloud data:

  ```sh
  uv run --extra workflows modal volume create canopy-spacenet --version=2
  uv run --extra workflows modal volume put \
    canopy-spacenet \
    data/spacenet/prepared/paris-tiny-smoke \
    /datasets/paris-tiny-smoke
  ```

  `modal volume put` copies the local snapshot; training reads it from the mounted filesystem.
- Use the committed four-tile fixture and `spacenet2-unet-smoke.toml` to exercise CUDA initialization, local raster loading, one training epoch, checkpoint persistence, and evaluation.
- Confirm the Volume contains `run.json`, resolved/source configs, `history.jsonl`, `best_model.pt`, `best_model.json`, `latest_checkpoint.pt`, and `training-curves.png`.
- Treat this result as an environment/pipeline check only. The fixture has one training tile and two validation tiles.

### 3. Prepare and upload the full snapshot

- For low-RAM/low-disk development machines, populate raw SpaceNet 2 AOIs and prepare the snapshot directly on the Modal Volume using the CPU-only Modal workers (either via `canopy-workflow download <experiment>` + `canopy-workflow run <experiment>` / `--detach`, or standalone `modal run -m workflows.backends.modal --action download-raw --aois AOI_3_Paris` followed by `--action prepare --dataset-name paris-full-1km --aois AOI_3_Paris`). Only `manifest.json` and `previews/` need to be downloaded locally to inspect split counts and QA maps.
- Alternatively, on a workstation with sufficient local RAM and disk, prepare locally with `canopy prepare-spacenet2 --config configs/experiments/spacenet2-unet-baseline.toml` (reading from `data/raw/<AOI>/` and writing to `data/prepared/<dataset.name>/`) and upload to the Modal Volume. Do not use the four-tile fixture or a tiny `--max-tiles` subset for a benchmark run.
- Inspect the manifest, split counts, `previews/split-map.png`, `previews/split-map-satellite.png` (or per-AOI split maps for multi-AOI snapshots), and `previews/label-gallery.png`. Record the snapshot ID and resolve any split or alignment concerns before training.
- The Modal training function reads the prepared manifest and raster files from the mounted Volume; it does not fetch data during the training loop.

### 3a. Completed Modal runs (pilots and full-AOI baseline)

| Run | Snapshot ID (prefix) | Split | Epochs (best) | Val IoU | Val Dice | Val P / R | Test IoU |
| --- | --- | --- | --- | ---: | ---: | --- | ---: |
| 128-tile pilot (historical 5 km / 200 m guard) | — | 74 / 47 / 7 | 5 (5) | 0.1765 | 0.3001 | 0.1786 / 0.9389 | — |
| 256-tile pilot (historical 5 km / 0 m guard) | `2cf7966334c7` | 143 / 93 / 20 | 10 (5) | 0.3467 | 0.5149 | 0.4628 / 0.5802 | — |
| Full AOI (historical 5 km / 0 m guard) | `ecc2e3ef4454` | 614 / 398 / 84 | 30 (24) | 0.4518 | 0.6224 | 0.4900 / 0.8531 | — |
| **Full AOI baseline (1 km stratified)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (28)** | **0.5099** | **0.6754** | **0.5740 / 0.8201** | **0.4744** |
| Full AOI `opt-eager` (2 workers + BF16 + NHWC, 9.2 min) | `a8145f16dfbe` | 802 / 200 / 146 | 30 (30) | 0.5336 (0.5458 @ 0.65) | 0.6959 | 0.6057 / 0.8176 | 0.4967 (@ 0.65) |
| Full AOI `opt-combined` (+ `torch.compile`, 11.5 min) | `a8145f16dfbe` | 802 / 200 / 146 | 30 (22) | 0.4982 | 0.6650 | 0.5863 / 0.7683 | — |
| **Full AOI `efficientnet-b0-unet` (pretrained, 11.0 min)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (26)** | **0.6723 (@ 0.75)** | **0.8041** | **0.7777 / 0.8322** | **0.6798 (@ 0.75)** |
| **Full AOI `resnet34-unet` (pretrained, 10.9 min)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (26)** | **0.6808 (@ 0.75)** | **0.8101** | **0.7830 / 0.8391** | **0.6918 (@ 0.75)** |
| **Full AOI `convnext-tiny-unet` (pretrained, 17.6 min)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (26)** | **0.7103 (@ 0.85)** | **0.8306** | **0.8170 / 0.8447** | **0.7180 (@ 0.85)** |
| **Full AOI `convnext-tiny-unet-bce-dice` (#41, `bce_dice`)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (29)** | **0.7185 (@ 0.35) / 0.7179 (@ 0.50)** | **0.8362** | **0.8251 / 0.8476** | **0.7263 (@ 0.35) / 0.7260 (@ 0.50)** |
| Full AOI `convnext-tiny-unet-bce-dice-aug` (#41, + photo/scale aug) | `a8145f16dfbe` | 802 / 200 / 146 | 30 (30) | 0.7151 (@ 0.35) / 0.7148 (@ 0.50) | 0.8339 | 0.8194 / 0.8489 | — (not selected on val) |
| **4-AOI `convnext-tiny-unet-all4-bce-dice` (#42, Vegas+Paris+Shanghai+Khartoum)** | **`3dca3c79267c`** | **7,469 / 1,590 / 1,533** | **30 (30)** | **0.7936 (@ 0.45) / 0.7936 (@ 0.50)** | **0.8849** | **0.8753 / 0.8948** | **0.8003 4-AOI (`0.7330` Paris) @ 0.45** |
| **Full AOI `swin-v2-t-unet` (pretrained, 29.0 min)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (20)** | **0.6982 (@ 0.85)** | **0.8223** | **0.8160 / 0.8286** | **0.7013 (@ 0.85)** |
| **Full AOI `segformer-b0` (pretrained NC ref, 8.0 min)** | **`a8145f16dfbe`** | **802 / 200 / 146** | **30 (23)** | **0.6793 (@ 0.85)** | **0.8090** | **0.7740 / 0.8474** | **0.6913 (@ 0.85)** |

Key details for the frozen full-AOI 1 km baseline (`modal-paris-full-1km-baseline/20261211T111516.687867Z-spacenet2-unet-baseline`, commit `e97b1e4`):

- **Dataset:** 1,148 Paris tiles across 66 × 1 km blocks (46 train / 10 validation / 10 test), stratified by per-block building density (6.25% train / 8.22% val / 8.88% test building pixels).
- **Hardware & memory:** NVIDIA A10 (2 CPU cores, 16 GiB RAM), ~24 minutes wall-clock including setup/data loading for 30 epochs; peak CUDA memory ~1.38 GiB allocated / 1.76 GiB reserved.
- **Held-out test evaluation (run once after freezing epoch 28, 146 tiles):** IoU **0.4744**, Dice **0.6435**, precision **0.5475**, recall **0.7805**, loss **0.5977**.
- **Workspace spend:** Modal's December 2026 workspace summary after the pilot and baseline runs showed **$1.18 metered / $0 billed after credits** (well under the $5 cap). This is the workspace total, not a per-run cost attribution.

### 4. Train and preserve resumable state

Use `canopy-workflow run <experiment> --detach` to run `prepare → train → validation evaluation` end-to-end on Modal without holding a local terminal open, then pull finished artifacts with `canopy-workflow sync runs/<run-id>`:

```sh
uv run --locked --extra workflows canopy-workflow run \
  spacenet2-unet-baseline \
  --detach \
  --run-id modal-paris-full-1km-baseline

# After completion (monitor with `modal app logs canopy-spacenet-training`):
uv run --locked --extra workflows canopy-workflow sync \
  runs/modal-paris-full-1km-baseline
```

You can also invoke the thin adapter directly for step-by-step debugging, calling the same `train_model` implementation as the local CLI:

```sh
uv run --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-train-v1/manifest.json \
  --config spacenet2-unet-baseline.toml
```

The wrapper chooses a UTC timestamp as its default Modal run ID (or uses the supplied `--run-id`), commits the Volume after each checkpoint, and resumes from that run's latest checkpoint after a preemption/retry. To manually resume, pass the printed `--run-id` again. The terminal stream and Modal invocation logs show progress; the command prints the Canopy run path as `runs/<modal-run-id>/<canopy-run-directory>`. A new Canopy run folder is named `<UTC-timestamp>-<experiment>`; the full snapshot ID is recorded in `run.json`, not repeated in the folder name. Durable outputs such as weights, history, config, metadata, and training curves live in the `canopy-spacenet` Volume (logs themselves are not copied into the run directory).

For example, find the run folder and download the smoke artifacts locally:

```sh
uv run --extra workflows modal volume ls canopy-spacenet runs/modal-smoke-1
uv run --extra workflows modal volume get canopy-spacenet \
  runs/modal-smoke-1 \
  ./modal-smoke-1-results
```

Add a `cloud-run-notes.md` file to the run directory with the provider, Modal GPU/region, start/end time, and total cost. Do not copy credentials into it. Record the run ID, snapshot ID, commit, and command. Check `run.json`, these notes, and the saved history before evaluating.

### 5. Evaluate, review, and collect outputs

- Review validation metrics and the prediction gallery first. The default gallery is a deterministic seeded sample of up to 12 tiles with annotated foreground and 4 empty-tile controls; `--gallery-seed` changes the examples without changing full-split metrics. Model selection and any threshold choice belong on validation.
- Use the wrapper with `--action evaluate --split validation` first. Once the checkpoint and settings are frozen, run it with `--split test` exactly once for the benchmark result.
- After evaluation, download the run directory from the Volume and verify the config, metadata, history, checkpoint, metrics, and galleries are readable. The evaluator's returned path points to `evaluation/<split>/metrics.json`; the prediction gallery is beside it.
- In the PR, attach the split map, training curves, and selected validation/test examples with captions that state the snapshot, split, run/config/checkpoint, and what to inspect. Clearly label smoke outputs versus full-AOI results.

### 6. Clean up

- Confirm all required outputs are persisted in the Modal Volume and any needed local copies are collected.
- Stop compute when the run completes. Modal functions scale to zero after the invocation; retain or remove the persistent Volume only after reviewing its contents and storage cost.

## Completion evidence for issue #3

- [x] A full-AOI snapshot (`a8145f16dfbe`, 1,148 tiles, 1 km density-stratified blocks) and reviewed/frozen split are recorded.
- [x] The Modal wrapper completes on one CUDA GPU (`NVIDIA A10`) and records run provenance, hardware, software, settings, and history.
- [x] Remote interruption/resume verified. Both #41 ConvNeXt-Tiny runs were interrupted mid-training (epochs 14 and 12) by a workspace spend limit and resumed seamlessly from `latest_checkpoint.pt` on Modal A10 through epoch 30 after moving restored RNG state tensors to CPU (`eaf728c`).
- [x] Best validation weights (`best_model.pt`) are distinct from the resume checkpoint (`latest_checkpoint.pt`).
- [x] Validation (IoU 0.5099) and post-selection test (IoU 0.4744) metrics and balanced galleries are saved and traceable.
- [x] Modal Volume outputs persist, are readable back, and match the recorded run.
- [x] [PR #23 review figures](https://github.com/imharrisonking/canopy/pull/23#issuecomment-7628932310) show the full-AOI split, training curves and validation examples with checkpoint and snapshot context.
