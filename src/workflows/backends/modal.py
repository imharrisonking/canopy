"""Modal GPU backend and remote worker definitions for Canopy workflows.

This module is a provider adapter: model architecture, datasets, optimization,
checkpoints, metrics, and figures remain implemented in ``src/canopy``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import modal

from canopy.data.spacenet2 import (
    DEFAULT_BLOCK_SIZE_M,
    DEFAULT_SEED,
    DEFAULT_SOURCE_SPLIT,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
)
from canopy.data.spacenet_download import DEFAULT_DOWNLOAD_CONCURRENCY
from canopy.data.spacenet_tiles import (
    SMOKE_FIXTURE_DIR_NAME,
    RawDataSource,
    SpaceNetAOI,
    parse_spacenet_aoi,
)
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.training.benchmark_policy import (
    DEFAULT_BENCHMARK_MEASURE_STEPS,
    DEFAULT_BENCHMARK_PHASE_STEPS,
    DEFAULT_BENCHMARK_REPEATS,
    DEFAULT_BENCHMARK_WARMUP_STEPS,
)
from workflows.backends.protocol import (
    BackendType,
    BenchmarkResult,
    DetachedPipelineResult,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    ModalAction,
    PreparedSnapshot,
    RawDataResult,
    StagedDataset,
    TrainingResult,
    read_benchmark_result,
    read_evaluation_result,
    read_prepared_snapshot,
    read_training_result,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SMOKE_FIXTURE_ARCHIVE = (
    PROJECT_ROOT / "tests" / "fixtures" / "spacenet2" / "paris-tiny" / "smoke-data.zip"
)
MODAL_APP_NAME = "canopy-spacenet-training"
MODAL_PYTHON_VERSION = "3.15"
MODAL_UV_VERSION = "0.13.13"
MODAL_GPU = "A10"
MODAL_CPU_CORES = 2
MODAL_MEMORY_MIB = 16384
MODAL_DATA_CPU_CORES = 4
MODAL_DATA_MEMORY_MIB = 16384
REMOTE_PROJECT_ROOT = Path("/root/canopy")
REMOTE_CONFIG_ROOT = REMOTE_PROJECT_ROOT / "configs" / "experiments"
DEFAULT_RUNS_DIR = Path("runs")
VOLUME_NAME = "canopy-spacenet"
VOLUME_ROOT = Path("/mnt/canopy")
VOLUME = modal.Volume.from_name(VOLUME_NAME, version=2)
DATA_DOWNLOAD_TIMEOUT_SECONDS = 60 * 60
DATA_PREPARE_TIMEOUT_SECONDS = 60 * 60
PILOT_TRAIN_TIMEOUT_SECONDS = 4 * 60 * 60
PILOT_EVALUATION_TIMEOUT_SECONDS = 20 * 60
BENCHMARK_TIMEOUT_SECONDS = 45 * 60
PIPELINE_TIMEOUT_SECONDS = (
    DATA_PREPARE_TIMEOUT_SECONDS
    + PILOT_TRAIN_TIMEOUT_SECONDS
    + PILOT_EVALUATION_TIMEOUT_SECONDS
    + 10 * 60
)
DEFAULT_MODAL_ACTION = ModalAction.TRAIN
DEFAULT_MODAL_MANIFEST = "datasets/paris-full-1km/manifest.json"
DEFAULT_MODAL_CONFIG = "spacenet2-unet-baseline.toml"
DEFAULT_MODAL_SPLIT = EvaluationSplit.VALIDATION
DEFAULT_MODAL_DATASET = "paris-full-1km"
DEFAULT_MODAL_AOIS = SpaceNetAOI.PARIS.value
MODAL_SUMMARY_SUBDIR = "modal"

CPU_IMAGE = (
    modal.Image.debian_slim(python_version=MODAL_PYTHON_VERSION)
    .apt_install("libexpat1")
    .uv_sync(
        uv_project_dir=str(PROJECT_ROOT),
        uv_version=MODAL_UV_VERSION,
    )
    .add_local_python_source("canopy", copy=True)
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path=str(REMOTE_PROJECT_ROOT / "configs"),
        copy=True,
    )
)

IMAGE = (
    modal.Image.debian_slim(python_version=MODAL_PYTHON_VERSION)
    .apt_install("libexpat1")
    .uv_sync(
        uv_project_dir=str(PROJECT_ROOT),
        extras=["training"],
        uv_version=MODAL_UV_VERSION,
    )
    .add_local_python_source("canopy", copy=True)
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path=str(REMOTE_PROJECT_ROOT / "configs"),
        copy=True,
    )
)

app = modal.App(MODAL_APP_NAME)
logger = logging.getLogger(__name__)


def _volume_relative_path(path: Path, volume_root: Path) -> str:
    """Return a path relative to the resolved Modal Volume mount.

    Modal may expose the mount through a symlink, while Canopy resolves run
    directories before returning them. Resolve both sides before comparing.

    Args:
        path: Existing path inside the mounted Volume.
        volume_root: The path where the Volume is mounted in the container.

    Returns:
        POSIX path relative to the Volume root.
    """
    resolved_root = volume_root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    return resolved_path.relative_to(resolved_root).as_posix()


def _relative_volume_path(value: str) -> Path:
    """Resolve a user-supplied path beneath the mounted data volume.

    Args:
        value: POSIX path relative to the volume mount.

    Returns:
        Resolved path inside the mounted volume.

    Raises:
        ValueError: If the value is absolute or escapes the volume root.
        OSError: If the requested path does not exist.
    """
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            "Modal volume paths must be relative and stay inside the volume"
        )
    root = VOLUME_ROOT.resolve(strict=True)
    path = (root / Path(*relative.parts)).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Modal volume paths must stay inside the volume")
    return path


def _config_path(name: str) -> Path:
    """Resolve a versioned experiment TOML file baked into the image.

    Args:
        name: Basename of an experiment TOML file in ``configs/experiments``.

    Returns:
        Resolved configuration file path in the Modal image.

    Raises:
        ValueError: If the name is not a TOML basename.
        OSError: If the named experiment config is not present in the image.
    """
    if Path(name).name != name or Path(name).suffix != ".toml":
        raise ValueError("config must be a TOML filename in configs/experiments")
    return (REMOTE_CONFIG_ROOT / name).resolve(strict=True)


def _validate_run_id(run_id: str) -> str:
    """Reject run IDs that could escape their per-run volume directory.

    Args:
        run_id: User-provided or locally generated run identifier.

    Returns:
        The unchanged safe identifier.

    Raises:
        ValueError: If the run ID contains characters outside the safe set.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", run_id):
        raise ValueError("run_id may contain only letters, numbers, '.', '_' and '-'")
    return run_id


def _latest_checkpoint(run_root: Path) -> Path | None:
    """Find the newest resume checkpoint created for one Modal invocation.

    Args:
        run_root: Volume directory dedicated to the invocation's run ID.

    Returns:
        Newest checkpoint path, or ``None`` if training has not checkpointed yet.
    """
    checkpoints = list(run_root.glob("*/latest_checkpoint.pt"))
    return (
        max(checkpoints, key=lambda path: path.stat().st_mtime) if checkpoints else None
    )


def _git_revision() -> str:
    """Return a clean local Git revision to store in remote run metadata.

    Returns:
        The full commit hash of the source sent to Modal.

    Raises:
        RuntimeError: If the repository has uncommitted changes or Git metadata
            is unavailable, since those sources cannot be identified reliably.
    """
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if revision.returncode or dirty.returncode:
        raise RuntimeError("Run the Modal wrapper from a Git checkout")
    if dirty.stdout.strip():
        raise RuntimeError(
            "Commit or stash local changes before starting a reproducible Modal run"
        )
    return revision.stdout.strip()


@app.function(
    image=CPU_IMAGE,
    cpu=MODAL_DATA_CPU_CORES,
    memory=MODAL_DATA_MEMORY_MIB,
    timeout=DATA_DOWNLOAD_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def download_raw_remote(
    aois: list[str],
    *,
    source_split: str = DEFAULT_SOURCE_SPLIT,
    max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
) -> dict[str, object]:
    """Download SpaceNet 2 AOIs from public S3 HTTPS directly onto the Modal Volume."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from canopy.data.spacenet_download import download_spacenet2_aois

    raw_root = VOLUME_ROOT / "raw"
    summary = download_spacenet2_aois(
        aois,
        raw_root,
        source_split=source_split,
        max_concurrency=max_concurrency,
        allow_heavy_local=True,
    )
    VOLUME.commit()
    return {
        "aois": [aoi.value for aoi in summary.aois],
        "raw_dir": "raw",
        "downloaded_files": summary.downloaded_files,
        "skipped_files": summary.skipped_files,
        "downloaded_bytes": summary.downloaded_bytes,
    }


@app.function(
    image=CPU_IMAGE,
    cpu=MODAL_DATA_CPU_CORES,
    memory=MODAL_DATA_MEMORY_MIB,
    timeout=DATA_PREPARE_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def prepare_remote(
    dataset_name: str,
    aois: list[str],
    *,
    raw_source: str = RawDataSource.SPACENET_S3.value,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    max_tiles: int | None = None,
    reuse_existing: bool = True,
) -> dict[str, object]:
    """Prepare (or reuse) a SpaceNet 2 snapshot directly on the Modal Volume."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from canopy.data.spacenet2 import prepare_spacenet2_from_raw

    _validate_run_id(dataset_name)
    output_dir = VOLUME_ROOT / "datasets" / dataset_name
    manifest_path = output_dir / "manifest.json"
    reused = False
    if reuse_existing and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_block = float(manifest["preparation"]["spatial_split"]["block_size_m"])
        if actual_block != float(block_size_m):
            raise ValueError(
                f"Remote snapshot {dataset_name} has block_size_m={actual_block:g}, "
                f"expected {float(block_size_m):g}"
            )
        reused = True
        logger.info(
            "Reusing remote Modal snapshot %s (%s)",
            dataset_name,
            str(manifest["snapshot_id"])[:12],
        )
    else:
        manifest = prepare_spacenet2_from_raw(
            raw_dir=VOLUME_ROOT / "raw",
            output_dir=output_dir,
            aois=aois,
            raw_source=RawDataSource(raw_source),
            block_size_m=block_size_m,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            max_tiles=max_tiles,
            allow_heavy_local=True,
        )
        VOLUME.commit()
    return {
        "dataset_name": dataset_name,
        "snapshot_id": str(manifest["snapshot_id"]),
        "execution_manifest": f"datasets/{dataset_name}/manifest.json",
        "reused": reused,
    }


@app.function(
    image=IMAGE,
    gpu=MODAL_GPU,
    cpu=MODAL_CPU_CORES,
    memory=MODAL_MEMORY_MIB,
    timeout=PILOT_TRAIN_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def train_remote(
    manifest_relative_path: str,
    config_name: str,
    run_id: str,
    source_revision: str,
) -> str:
    """Call Canopy's training engine against a persistent Modal Volume.

    Modal retries reuse the same invocation ID. If an earlier attempt left a
    committed checkpoint, resume that run; return it directly if already done.

    Args:
        manifest_relative_path: Prepared snapshot manifest path on the volume.
        config_name: Experiment TOML basename baked into the Modal image.
        run_id: Stable local invocation ID, reused when manually resuming.
        source_revision: Clean local Git commit included in the run metadata.

    Returns:
        Run directory relative to the mounted Modal Volume.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Modal training request received: run_id=%s manifest=%s config=%s "
        "source_revision=%s",
        run_id,
        manifest_relative_path,
        config_name,
        source_revision[:12],
    )
    import torch

    from canopy.training.config import load_experiment_config
    from canopy.training.engine import train_model
    from canopy.visualisation.training import render_training_curves

    run_id = _validate_run_id(run_id)
    manifest_path = _relative_volume_path(manifest_relative_path)
    config_path = _config_path(config_name)
    run_root = VOLUME_ROOT / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    requested_config = load_experiment_config(config_path)
    snapshot_id = json.loads(manifest_path.read_text(encoding="utf-8"))["snapshot_id"]
    resume_checkpoint = _latest_checkpoint(run_root)
    if resume_checkpoint is not None:
        logger.info("Found resume checkpoint: %s", resume_checkpoint)
        checkpoint = torch.load(
            resume_checkpoint, map_location="cpu", weights_only=True
        )
        saved_config = json.loads(
            (resume_checkpoint.parent / "resolved-config.json").read_text(
                encoding="utf-8"
            )
        )
        run_metadata = json.loads(
            (resume_checkpoint.parent / "run.json").read_text(encoding="utf-8")
        )
        if saved_config != requested_config:
            raise ValueError("Modal resume config differs from the original run config")
        if run_metadata.get("dataset_snapshot_id") != snapshot_id:
            raise ValueError("Modal resume manifest differs from the original snapshot")
        if int(checkpoint["epoch"]) >= int(requested_config["training"]["epochs"]):
            logger.info(
                "Run already reached configured epochs; returning completed run: %s",
                resume_checkpoint.parent,
            )
            history_path = resume_checkpoint.parent / "history.jsonl"
            curves_path = resume_checkpoint.parent / "training-curves.png"
            if not curves_path.is_file():
                render_training_curves(history_path, curves_path)
            VOLUME.commit()
            return _volume_relative_path(resume_checkpoint.parent, VOLUME_ROOT)

    os.environ["CANOPY_GIT_REVISION"] = source_revision
    os.environ["CANOPY_CLOUD_PROVIDER"] = "modal"
    os.environ["CANOPY_CLOUD_COMPUTE"] = (
        f"gpu={MODAL_GPU}; cpu={MODAL_CPU_CORES} physical cores; "
        f"memory={MODAL_MEMORY_MIB} MiB; region=Modal default"
    )

    def persist_checkpoint(checkpoint_path: Path) -> None:
        """Commit each newly written resume checkpoint to the Modal Volume."""
        VOLUME.commit()
        logger.info("Committed checkpoint to Modal Volume: %s", checkpoint_path)

    run_dir = train_model(
        manifest_path,
        config_path,
        device_name=DeviceType.CUDA,
        runs_dir=run_root,
        resume_checkpoint=resume_checkpoint,
        checkpoint_callback=persist_checkpoint,
    )
    VOLUME.commit()
    return _volume_relative_path(run_dir, VOLUME_ROOT)


@app.function(
    image=IMAGE,
    gpu=MODAL_GPU,
    cpu=MODAL_CPU_CORES,
    memory=MODAL_MEMORY_MIB,
    timeout=PILOT_EVALUATION_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def evaluate_remote(
    manifest_relative_path: str,
    run_path_relative: str,
    split: str,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    *,
    threshold: float | None = None,
    tune_threshold: bool = False,
    allow_cross_snapshot: bool = False,
) -> str:
    """Run Canopy's evaluator and persist its report/gallery to the volume.

    Args:
        manifest_relative_path: Prepared snapshot manifest path on the volume.
        run_path_relative: Run directory returned by ``train_remote``.
        split: ``validation`` or ``test``; test should follow model selection.
        gallery_count: Maximum validation/test examples to save in the gallery.
        gallery_seed: Seed used to sample foreground and empty examples.
        threshold: Optional validation-selected threshold override in ``[0, 1]``.
        tune_threshold: Validation-only flag that sweeps thresholds before
            evaluating and persists ``threshold-sweep.json``.

    Returns:
        Metrics report path relative to the mounted Modal Volume.

    Raises:
        ValueError: If the split is unsupported or either path escapes the volume.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Modal evaluation request received: manifest=%s run_path=%s split=%s "
        "threshold=%s tune_threshold=%s gallery_count=%d gallery_seed=%d",
        manifest_relative_path,
        run_path_relative,
        split,
        threshold,
        tune_threshold,
        gallery_count,
        gallery_seed,
    )
    from canopy.evaluation.runner import evaluate_checkpoint, tune_validation_threshold
    from canopy.training.engine import resolve_device
    from canopy.visualisation.training import render_prediction_gallery

    if split not in {EvaluationSplit.VALIDATION, EvaluationSplit.TEST}:
        raise ValueError("split must be 'validation' or 'test'")
    manifest_path = _relative_volume_path(manifest_relative_path)
    run_dir = _relative_volume_path(run_path_relative)
    manifest_snapshot_id = str(
        json.loads(manifest_path.read_text(encoding="utf-8"))["snapshot_id"]
    )
    is_cross_snapshot = False
    run_metadata_path = run_dir / "run.json"
    if run_metadata_path.is_file():
        run_snapshot_id = str(
            json.loads(run_metadata_path.read_text(encoding="utf-8"))[
                "dataset_snapshot_id"
            ]
        )
        if manifest_snapshot_id != run_snapshot_id:
            if not allow_cross_snapshot:
                raise ValueError(
                    f"Modal evaluation snapshot mismatch: manifest {manifest_relative_path!r} "
                    f"has snapshot_id={manifest_snapshot_id!r}, but run {run_path_relative!r} "
                    f"was trained on dataset_snapshot_id={run_snapshot_id!r} "
                    "(pass --allow-cross-snapshot to explicitly permit cross-snapshot evaluation)"
                )
            is_cross_snapshot = True
            logger.warning(
                "Cross-snapshot Modal evaluation enabled: run %s (trained on %s) "
                "evaluated on manifest %s (%s)",
                run_path_relative,
                run_snapshot_id[:12],
                manifest_relative_path,
                manifest_snapshot_id[:12],
            )
    output_dir = (
        run_dir / "evaluation" / f"cross-snapshot-{manifest_snapshot_id[:12]}" / split
        if is_cross_snapshot
        else run_dir / "evaluation" / split
    )
    device = resolve_device(DeviceType.CUDA)
    checkpoint_path = run_dir / "best_model.pt"
    resolved_threshold = threshold
    if tune_threshold:
        if split != EvaluationSplit.VALIDATION:
            raise ValueError("tune_threshold is only permitted on the validation split")
        sweep = tune_validation_threshold(
            manifest_path,
            checkpoint_path,
            device=device,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "threshold-sweep.json").write_text(
            json.dumps(sweep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        resolved_threshold = float(sweep["best_threshold"])

    report, examples = evaluate_checkpoint(
        manifest_path,
        checkpoint_path,
        device=device,
        split=split,  # type: ignore[arg-type]
        threshold=resolved_threshold,
        gallery_count=gallery_count,
        gallery_seed=gallery_seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "metrics.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    render_prediction_gallery(examples, output_dir, split=split)
    VOLUME.commit()
    return _volume_relative_path(report_path, VOLUME_ROOT)


@app.function(
    image=IMAGE,
    gpu=MODAL_GPU,
    cpu=MODAL_CPU_CORES,
    memory=MODAL_MEMORY_MIB,
    timeout=BENCHMARK_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def compare_remote(
    manifest_relative_path: str,
    candidates_spec: list[dict[str, object]],
    split: str,
    comparison_id: str,
    source_revision: str,
    *,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    disagreement_count: int = 4,
    inference_precision: str = "fp32",
    inference_warmup_tiles: int = 10,
    inference_measure_tiles: int = 32,
    inference_repeats: int = 3,
    allow_cross_snapshot: bool = False,
) -> str:
    """Compare multiple trained checkpoints on Modal GPU and persist grids/reports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from canopy.evaluation.compare import ComparisonCandidate, compare_checkpoints
    from canopy.training.config import PrecisionMode
    from canopy.training.engine import resolve_device

    if split not in {EvaluationSplit.VALIDATION, EvaluationSplit.TEST}:
        raise ValueError("split must be 'validation' or 'test'")
    comparison_id = _validate_run_id(comparison_id)
    manifest_path = _relative_volume_path(manifest_relative_path)
    output_dir = VOLUME_ROOT / "comparisons" / comparison_id

    candidates: list[ComparisonCandidate] = []
    for item in candidates_spec:
        label = str(item["label"])
        rel_path = str(item["run_path"])
        raw_threshold = item.get("threshold")
        threshold_val = (
            float(raw_threshold)
            if isinstance(raw_threshold, (int, float))
            and not isinstance(raw_threshold, bool)
            else None
        )
        candidates.append(
            ComparisonCandidate(
                label=label,
                checkpoint_path=_relative_volume_path(rel_path),
                threshold=threshold_val,
            )
        )

    os.environ["CANOPY_GIT_REVISION"] = source_revision
    os.environ["CANOPY_CLOUD_PROVIDER"] = "modal"
    os.environ["CANOPY_CLOUD_COMPUTE"] = (
        f"gpu={MODAL_GPU}; cpu={MODAL_CPU_CORES} physical cores; "
        f"memory={MODAL_MEMORY_MIB} MiB; region=Modal default"
    )

    report_path = compare_checkpoints(
        manifest_path,
        candidates,
        device=resolve_device(DeviceType.CUDA),
        split=split,  # type: ignore[arg-type]
        output_dir=output_dir,
        gallery_count=gallery_count,
        gallery_seed=gallery_seed,
        disagreement_count=disagreement_count,
        inference_precision=PrecisionMode(inference_precision),
        inference_warmup_tiles=inference_warmup_tiles,
        inference_measure_tiles=inference_measure_tiles,
        inference_repeats=inference_repeats,
        allow_cross_snapshot=allow_cross_snapshot,
    )
    VOLUME.commit()
    return _volume_relative_path(report_path.parent, VOLUME_ROOT)


@app.function(
    image=IMAGE,
    gpu=MODAL_GPU,
    cpu=MODAL_CPU_CORES,
    memory=MODAL_MEMORY_MIB,
    timeout=PILOT_EVALUATION_TIMEOUT_SECONDS * 2,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def evaluate_instances_remote(
    manifest_relative_path: str,
    *,
    split: str = EvaluationSplit.VALIDATION.value,
    run_id: str = "",
    baseline_run_path: str = "",
    boundary_run_path: str = "",
    checkpoint_run_path: str = "",
    tune_thresholds: bool = False,
    baseline_fg_threshold: float | None = None,
    boundary_fg_threshold: float | None = None,
    boundary_threshold: float | None = None,
    preview_count: int = 8,
    allow_cross_snapshot: bool = False,
) -> str:
    """Run instance threshold tuning or paired baseline-vs-boundary eval on Modal GPU."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from canopy.evaluation.instances import (
        compare_instance_checkpoints,
        evaluate_instance_checkpoint,
        tune_instance_thresholds,
    )
    from canopy.training.engine import resolve_device

    manifest_path = _relative_volume_path(manifest_relative_path)
    device = resolve_device(DeviceType.CUDA)
    out_id = _validate_run_id(run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ"))
    output_dir = VOLUME_ROOT / "comparisons" / out_id
    output_dir.mkdir(parents=True, exist_ok=True)

    if baseline_run_path and boundary_run_path:
        base_ckpt = _relative_volume_path(baseline_run_path) / "best_model.pt"
        bnd_ckpt = _relative_volume_path(boundary_run_path) / "best_model.pt"
        report_path = compare_instance_checkpoints(
            manifest_path,
            base_ckpt,
            bnd_ckpt,
            device=device,
            split=split,  # type: ignore[arg-type]
            output_dir=output_dir,
            baseline_fg_threshold=baseline_fg_threshold,
            boundary_fg_threshold=boundary_fg_threshold,
            boundary_threshold=boundary_threshold,
            preview_count=preview_count,
            allow_cross_snapshot=allow_cross_snapshot,
        )
        VOLUME.commit()
        return _volume_relative_path(report_path.parent, VOLUME_ROOT)

    if not checkpoint_run_path:
        raise ValueError(
            "Provide checkpoint_run_path or both baseline_run_path and boundary_run_path"
        )
    ckpt = _relative_volume_path(checkpoint_run_path) / "best_model.pt"
    if tune_thresholds:
        sweep = tune_instance_thresholds(
            manifest_path,
            ckpt,
            device=device,
            allow_cross_snapshot=allow_cross_snapshot,
        )
        out_file = output_dir / "instance-threshold-sweep.json"
        out_file.write_text(
            json.dumps(sweep, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        report = evaluate_instance_checkpoint(
            manifest_path,
            ckpt,
            device=device,
            split=split,  # type: ignore[arg-type]
            fg_threshold=baseline_fg_threshold or boundary_fg_threshold,
            boundary_threshold=boundary_threshold,
            allow_cross_snapshot=allow_cross_snapshot,
        )
        out_file = output_dir / "instance-metrics.json"
        out_file.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    VOLUME.commit()
    return _volume_relative_path(output_dir, VOLUME_ROOT)


@app.function(
    image=IMAGE,
    gpu=MODAL_GPU,
    cpu=MODAL_CPU_CORES,
    memory=MODAL_MEMORY_MIB,
    timeout=BENCHMARK_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def benchmark_remote(
    manifest_relative_path: str,
    config_name: str,
    run_id: str,
    source_revision: str,
    *,
    warmup_steps: int = DEFAULT_BENCHMARK_WARMUP_STEPS,
    measure_steps: int = DEFAULT_BENCHMARK_MEASURE_STEPS,
    measure_tiles: int | None = None,
    repeats: int = DEFAULT_BENCHMARK_REPEATS,
    phase_steps: int = DEFAULT_BENCHMARK_PHASE_STEPS,
    enable_profiler: bool = True,
) -> str:
    """Profile and benchmark Canopy training on the Modal GPU worker.

    Args:
        manifest_relative_path: Prepared snapshot manifest path on the volume.
        config_name: Experiment TOML basename baked into the Modal image.
        run_id: Stable local invocation ID under ``benchmarks/<run_id>/``.
        source_revision: Clean local Git commit included in benchmark metadata.
        warmup_steps: Number of unmeasured warm-up steps before timing.
        measure_steps: Steps per steady-state repeat when ``measure_tiles`` is
            not specified.
        measure_tiles: Optional target tile count per repeat.
        repeats: Number of steady-state timing repeats.
        phase_steps: Number of synchronized phase-breakdown steps.
        enable_profiler: Whether to capture ``torch.profiler`` summary/trace.

    Returns:
        Benchmark directory path relative to the mounted Modal Volume.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Modal benchmark request received: run_id=%s manifest=%s config=%s "
        "source_revision=%s repeats=%d",
        run_id,
        manifest_relative_path,
        config_name,
        source_revision[:12],
        repeats,
    )
    from canopy.training.benchmark import benchmark_training

    run_id = _validate_run_id(run_id)
    manifest_path = _relative_volume_path(manifest_relative_path)
    config_path = _config_path(config_name)
    benchmark_root = VOLUME_ROOT / "benchmarks" / run_id
    benchmark_root.mkdir(parents=True, exist_ok=True)

    os.environ["CANOPY_GIT_REVISION"] = source_revision
    os.environ["CANOPY_CLOUD_PROVIDER"] = "modal"
    os.environ["CANOPY_CLOUD_COMPUTE"] = (
        f"gpu={MODAL_GPU}; cpu={MODAL_CPU_CORES} physical cores; "
        f"memory={MODAL_MEMORY_MIB} MiB; region=Modal default"
    )

    benchmark_dir = benchmark_training(
        manifest_path,
        config_path,
        device_name=DeviceType.CUDA,
        output_dir=benchmark_root,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        measure_tiles=measure_tiles,
        repeats=repeats,
        phase_steps=phase_steps,
        enable_profiler=enable_profiler,
    )
    VOLUME.commit()
    return _volume_relative_path(benchmark_dir, VOLUME_ROOT)


@app.function(
    image=CPU_IMAGE,
    cpu=1,
    memory=2048,
    timeout=PIPELINE_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def run_pipeline_remote(
    *,
    dataset_name: str,
    aois: list[str],
    config_name: str,
    run_id: str,
    source_revision: str,
    raw_source: str = RawDataSource.SPACENET_S3.value,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    max_tiles: int | None = None,
    reuse_existing: bool = True,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
) -> dict[str, object]:
    """Run prepare -> train -> validation evaluation sequentially inside Modal.

    This lightweight CPU coordinator enables ``canopy-workflow run --detach``
    to execute an entire cloud experiment without keeping a local terminal open.
    Held-out test evaluation is intentionally never invoked here.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Starting Modal pipeline: dataset=%s config=%s run_id=%s source_revision=%s",
        dataset_name,
        config_name,
        run_id,
        source_revision[:12],
    )
    prepared = prepare_remote.remote(
        dataset_name,
        aois,
        raw_source=raw_source,
        block_size_m=block_size_m,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
        max_tiles=max_tiles,
        reuse_existing=reuse_existing,
    )
    manifest_relative_path = str(prepared["execution_manifest"])
    remote_run_path = str(
        train_remote.remote(
            manifest_relative_path,
            config_name,
            run_id,
            source_revision,
        )
    )
    remote_report_path = str(
        evaluate_remote.remote(
            manifest_relative_path,
            remote_run_path,
            EvaluationSplit.VALIDATION.value,
            gallery_count,
            gallery_seed,
        )
    )
    logger.info(
        "Completed Modal pipeline: run_path=%s validation_report=%s",
        remote_run_path,
        remote_report_path,
    )
    return {
        "dataset_name": dataset_name,
        "snapshot_id": str(prepared["snapshot_id"]),
        "execution_manifest": manifest_relative_path,
        "run_id": run_id,
        "execution_run_path": remote_run_path,
        "execution_report_path": remote_report_path,
    }


@app.local_entrypoint()
def main(
    action: str = DEFAULT_MODAL_ACTION,
    manifest: str = DEFAULT_MODAL_MANIFEST,
    config: str = DEFAULT_MODAL_CONFIG,
    run_id: str = "",
    run_path: str = "",
    split: str = DEFAULT_MODAL_SPLIT,
    threshold: float = -1.0,
    boundary_threshold: float = -1.0,
    baseline_run_path: str = "",
    boundary_run_path: str = "",
    baseline_fg_threshold: float = -1.0,
    boundary_fg_threshold: float = -1.0,
    tune_threshold: bool = False,
    allow_cross_snapshot: bool = False,
    candidates: str = "",
    inference_precision: str = "fp32",
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
    disagreement_count: int = 4,
    dataset_name: str = DEFAULT_MODAL_DATASET,
    aois: str = DEFAULT_MODAL_AOIS,
    raw_source: str = RawDataSource.SPACENET_S3.value,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    max_tiles: int = 0,
    reuse_existing: bool = True,
    max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    warmup_steps: int = DEFAULT_BENCHMARK_WARMUP_STEPS,
    measure_steps: int = DEFAULT_BENCHMARK_MEASURE_STEPS,
    measure_tiles: int = 0,
    repeats: int = DEFAULT_BENCHMARK_REPEATS,
    phase_steps: int = DEFAULT_BENCHMARK_PHASE_STEPS,
    enable_profiler: bool = True,
) -> None:
    """Dispatch a local Modal command to Canopy's remote data/train/evaluate logic.

    Args:
        action: ``download-raw``, ``prepare``, ``train``, ``evaluate``, or ``pipeline``.
        manifest: Prepared snapshot manifest path relative to the Modal Volume.
        config: Experiment config filename for training or pipeline runs.
        run_id: Optional stable ID for starting or resuming a Modal training call.
        run_path: Volume-relative run directory returned by the training action.
        split: Validation or test split for the evaluation action.
        gallery_count: Maximum validation/test examples to include in the gallery.
        gallery_seed: Seed used to sample foreground and empty examples.
        dataset_name: Logical dataset directory name for ``prepare`` or ``pipeline``.
        aois: Comma-separated SpaceNet 2 AOI names for ``download-raw``, ``prepare``, or ``pipeline``.
        raw_source: Raw layout (``spacenet-s3`` or ``smoke-fixture``) for ``prepare`` or ``pipeline``.
        block_size_m: Spatial split block size in metres for ``prepare`` or ``pipeline``.
        validation_fraction: Validation split fraction for ``prepare`` or ``pipeline``.
        test_fraction: Test split fraction for ``prepare`` or ``pipeline``.
        seed: Spatial split seed for ``prepare`` or ``pipeline``.
        max_tiles: Optional tile cap for ``prepare`` or ``pipeline`` (``0`` means all tiles).
        reuse_existing: Reuse an existing snapshot on the Modal Volume when present.
        max_concurrency: Concurrent HTTPS download limit for ``download-raw``.

    Raises:
        ValueError: If the action is invalid or evaluation lacks a run path.
        RuntimeError: If source code is dirty or lacks Git metadata.
    """
    if action == ModalAction.DOWNLOAD_RAW:
        aoi_list = [
            parse_spacenet_aoi(item.strip()).value
            for item in aois.split(",")
            if item.strip()
        ]
        summary = download_raw_remote.remote(aoi_list, max_concurrency=max_concurrency)
        print(f"Downloaded raw AOIs to Modal Volume: {summary}")
    elif action == ModalAction.PREPARE:
        aoi_list = [
            parse_spacenet_aoi(item.strip()).value
            for item in aois.split(",")
            if item.strip()
        ]
        result = prepare_remote.remote(
            dataset_name,
            aoi_list,
            raw_source=raw_source,
            block_size_m=block_size_m,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            max_tiles=max_tiles or None,
            reuse_existing=reuse_existing,
        )
        print(f"Prepared dataset in Modal Volume: {result}")
    elif action == ModalAction.TRAIN:
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        revision = _git_revision()
        print(f"Modal run ID: {invocation_id}")
        remote_run_path = train_remote.remote(manifest, config, invocation_id, revision)
        print(f"Run directory in Modal Volume: {remote_run_path}")
    elif action == ModalAction.EVALUATE:
        if not run_path:
            raise ValueError("--run-path is required for evaluation")
        threshold_override = None if threshold < 0.0 else threshold
        report_path = evaluate_remote.remote(
            manifest,
            run_path,
            split,
            gallery_count,
            gallery_seed,
            threshold=threshold_override,
            tune_threshold=tune_threshold,
            allow_cross_snapshot=allow_cross_snapshot,
        )
        print(f"Evaluation report in Modal Volume: {report_path}")
    elif action == ModalAction.EVALUATE_INSTANCES:
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        base_fg = None if baseline_fg_threshold < 0.0 else baseline_fg_threshold
        bnd_fg = None if boundary_fg_threshold < 0.0 else boundary_fg_threshold
        bnd_thr = None if boundary_threshold < 0.0 else boundary_threshold
        result_dir = evaluate_instances_remote.remote(
            manifest,
            split=split,
            run_id=invocation_id,
            baseline_run_path=baseline_run_path,
            boundary_run_path=boundary_run_path,
            checkpoint_run_path=run_path,
            tune_thresholds=tune_threshold,
            baseline_fg_threshold=base_fg,
            boundary_fg_threshold=bnd_fg,
            boundary_threshold=bnd_thr,
            preview_count=gallery_count,
            allow_cross_snapshot=allow_cross_snapshot,
        )
        print(f"Instance evaluation directory in Modal Volume: {result_dir}")
    elif action == ModalAction.COMPARE:
        if not candidates.strip():
            raise ValueError(
                "--candidates is required for compare "
                "(semicolon-separated 'Label=runs/...[@threshold]')"
            )
        parsed_candidates: list[dict[str, object]] = []
        for entry in candidates.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            label, remainder = entry.split("=", 1)
            candidate_threshold: float | None = None
            rel_path = remainder
            if "@" in remainder:
                rel_path, raw_thr = remainder.rsplit("@", 1)
                candidate_threshold = float(raw_thr)
            parsed_candidates.append(
                {
                    "label": label.strip(),
                    "run_path": rel_path.strip(),
                    "threshold": candidate_threshold,
                }
            )
        comparison_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        revision = _git_revision()
        remote_compare_dir = compare_remote.remote(
            manifest,
            parsed_candidates,
            split,
            comparison_id,
            revision,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
            disagreement_count=disagreement_count,
            inference_precision=inference_precision,
            allow_cross_snapshot=allow_cross_snapshot,
        )
        print(f"Comparison directory in Modal Volume: {remote_compare_dir}")
    elif action == ModalAction.BENCHMARK:
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        revision = _git_revision()
        print(f"Modal benchmark ID: {invocation_id}")
        remote_benchmark_path = benchmark_remote.remote(
            manifest,
            config,
            invocation_id,
            revision,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            measure_tiles=measure_tiles or None,
            repeats=repeats,
            phase_steps=phase_steps,
            enable_profiler=enable_profiler,
        )
        print(f"Benchmark directory in Modal Volume: {remote_benchmark_path}")
    elif action == ModalAction.PIPELINE:
        aoi_list = [
            parse_spacenet_aoi(item.strip()).value
            for item in aois.split(",")
            if item.strip()
        ]
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        revision = _git_revision()
        print(f"Modal run ID: {invocation_id}")
        pipeline_summary = run_pipeline_remote.remote(
            dataset_name=dataset_name,
            aois=aoi_list,
            config_name=config,
            run_id=invocation_id,
            source_revision=revision,
            raw_source=raw_source,
            block_size_m=block_size_m,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            max_tiles=max_tiles or None,
            reuse_existing=reuse_existing,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
        )
        print(f"Completed Modal pipeline: {pipeline_summary}")
    else:
        raise ValueError(
            "action must be 'download-raw', 'prepare', 'train', 'evaluate', "
            "'benchmark', 'compare', or 'pipeline'"
        )


class ModalBackend:
    """Stage snapshots to a Modal Volume, run GPU training/eval, and sync outputs."""

    def __init__(
        self,
        *,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        volume_name: str = VOLUME_NAME,
    ) -> None:
        """Configure local artifact download root and target Modal Volume.

        Args:
            runs_dir: Local parent directory for synced Modal run outputs.
            volume_name: Name of the persistent Modal Volume (v2) hosting raw
                AOIs, prepared datasets, and remote run folders.
        """
        self.runs_dir = runs_dir
        self.volume_name = volume_name

    def _modal_cli(self) -> str:
        """Locate the Modal CLI in the active environment."""
        executable = shutil.which("modal")
        if executable is None:
            raise RuntimeError(
                "Modal CLI is not installed; run `uv sync --extra workflows`"
            )
        return executable

    def _read_remote_snapshot_id(self, remote_manifest_path: str) -> str | None:
        """Read ``snapshot_id`` from an existing manifest on the Modal Volume.

        Args:
            remote_manifest_path: Volume-relative POSIX path to ``manifest.json``.

        Returns:
            The remote ``snapshot_id``, or ``None`` if the manifest is absent.
        """
        modal_cli = self._modal_cli()
        with tempfile.TemporaryDirectory(prefix="canopy-modal-manifest-") as tmp_dir:
            local_copy = Path(tmp_dir) / "manifest.json"
            result = subprocess.run(
                [
                    modal_cli,
                    "volume",
                    "get",
                    "--force",
                    self.volume_name,
                    remote_manifest_path,
                    str(local_copy),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0 or not local_copy.is_file():
                return None
            payload = json.loads(local_copy.read_text(encoding="utf-8"))
            snapshot_id = payload.get("snapshot_id")
            return str(snapshot_id) if snapshot_id is not None else None

    def _upload_snapshot(self, local_snapshot_dir: Path, remote_dir: str) -> None:
        """Upload a local prepared snapshot directory into the Modal Volume."""
        modal_cli = self._modal_cli()
        subprocess.run(
            [
                modal_cli,
                "volume",
                "put",
                "--force",
                self.volume_name,
                str(local_snapshot_dir),
                f"/{remote_dir.lstrip('/')}",
            ],
            check=True,
        )

    def _download_from_volume(self, remote_path: str, local_dest: Path) -> None:
        """Download a remote directory from the Modal Volume to ``local_dest``.

        Modal CLI's ``volume get`` writes ``<remote_path.name>/...`` inside an
        existing destination directory, so we pass ``local_dest.parent`` and
        ensure it exists as a directory first.
        """
        modal_cli = self._modal_cli()
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                modal_cli,
                "volume",
                "get",
                "--force",
                self.volume_name,
                remote_path.lstrip("/"),
                str(local_dest.parent),
            ],
            check=True,
        )

    def _download_file_from_volume(self, remote_path: str, local_file: Path) -> None:
        """Download a single file from the Modal Volume to ``local_file``."""
        modal_cli = self._modal_cli()
        local_file.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                modal_cli,
                "volume",
                "get",
                "--force",
                self.volume_name,
                remote_path.lstrip("/"),
                str(local_file),
            ],
            check=True,
        )

    def _download_snapshot_summary(
        self, dataset_name: str, local_snapshot_dir: Path
    ) -> Path:
        """Pull only ``manifest.json`` and ``previews/`` from a remote snapshot."""
        remote_dir = f"datasets/{dataset_name}"
        local_manifest = local_snapshot_dir / "manifest.json"
        self._download_file_from_volume(f"{remote_dir}/manifest.json", local_manifest)
        self._download_from_volume(
            f"{remote_dir}/previews", local_snapshot_dir / "previews"
        )
        return local_manifest

    def _invoke_download_raw_remote(
        self,
        aois: list[str],
        *,
        max_concurrency: int,
    ) -> dict[str, object]:
        """Invoke the remote CPU Modal raw-data download function."""
        with modal.enable_output(), app.run():
            return dict(
                download_raw_remote.remote(aois, max_concurrency=max_concurrency)
            )

    def _invoke_prepare_remote(
        self,
        dataset_name: str,
        aois: list[str],
        *,
        raw_source: RawDataSource,
        block_size_m: float,
        validation_fraction: float,
        test_fraction: float,
        seed: int,
        max_tiles: int | None,
        reuse_existing: bool,
    ) -> dict[str, object]:
        """Invoke the remote CPU Modal dataset preparation function."""
        with modal.enable_output(), app.run():
            return dict(
                prepare_remote.remote(
                    dataset_name,
                    aois,
                    raw_source=raw_source.value,
                    block_size_m=block_size_m,
                    validation_fraction=validation_fraction,
                    test_fraction=test_fraction,
                    seed=seed,
                    max_tiles=max_tiles,
                    reuse_existing=reuse_existing,
                )
            )

    def _invoke_train_remote(
        self,
        manifest_relative_path: str,
        config_name: str,
        run_id: str,
        source_revision: str,
    ) -> str:
        """Invoke the remote Modal training function inside an app session."""
        with modal.enable_output(), app.run():
            return str(
                train_remote.remote(
                    manifest_relative_path,
                    config_name,
                    run_id,
                    source_revision,
                )
            )

    def _invoke_evaluate_remote(
        self,
        manifest_relative_path: str,
        run_path_relative: str,
        split: EvaluationSplit,
        gallery_count: int,
        gallery_seed: int,
        *,
        threshold: float | None = None,
        tune_threshold: bool = False,
    ) -> str:
        """Invoke the remote Modal evaluation function inside an app session."""
        with modal.enable_output(), app.run():
            return str(
                evaluate_remote.remote(
                    manifest_relative_path,
                    run_path_relative,
                    split,
                    gallery_count,
                    gallery_seed,
                    threshold=threshold,
                    tune_threshold=tune_threshold,
                )
            )

    def _invoke_benchmark_remote(
        self,
        manifest_relative_path: str,
        config_name: str,
        run_id: str,
        source_revision: str,
        *,
        warmup_steps: int,
        measure_steps: int,
        measure_tiles: int | None,
        repeats: int,
        phase_steps: int,
        enable_profiler: bool,
    ) -> str:
        """Invoke the remote Modal benchmark function inside an app session."""
        with modal.enable_output(), app.run():
            return str(
                benchmark_remote.remote(
                    manifest_relative_path,
                    config_name,
                    run_id,
                    source_revision,
                    warmup_steps=warmup_steps,
                    measure_steps=measure_steps,
                    measure_tiles=measure_tiles,
                    repeats=repeats,
                    phase_steps=phase_steps,
                    enable_profiler=enable_profiler,
                )
            )

    def _invoke_detached_pipeline_remote(
        self,
        *,
        dataset_name: str,
        aois: list[str],
        config_name: str,
        run_id: str,
        source_revision: str,
        raw_source: RawDataSource,
        block_size_m: float,
        validation_fraction: float,
        test_fraction: float,
        seed: int,
        max_tiles: int | None,
        reuse_existing: bool,
        gallery_count: int,
        gallery_seed: int,
    ) -> None:
        """Spawn the end-to-end Modal pipeline detached from the local terminal."""
        with modal.enable_output(), app.run(detach=True):
            run_pipeline_remote.spawn(
                dataset_name=dataset_name,
                aois=aois,
                config_name=config_name,
                run_id=run_id,
                source_revision=source_revision,
                raw_source=raw_source.value,
                block_size_m=block_size_m,
                validation_fraction=validation_fraction,
                test_fraction=test_fraction,
                seed=seed,
                max_tiles=max_tiles,
                reuse_existing=reuse_existing,
                gallery_count=gallery_count,
                gallery_seed=gallery_seed,
            )

    def _git_revision(self) -> str:
        """Return the clean local Git commit hash required for Modal runs."""
        return _git_revision()

    def _require_mounted_volume(self) -> None:
        """Reject mismatched Volume names before invoking fixed-mount Modal workers."""
        if self.volume_name != VOLUME_NAME:
            raise ValueError(
                f"Remote Modal workers are bound to volume {VOLUME_NAME!r}; "
                f"cannot invoke remote functions with volume_name={self.volume_name!r}"
            )

    def download_raw_data(
        self,
        *,
        aois: tuple[SpaceNetAOI, ...],
        raw_source: RawDataSource,
        raw_dir: Path,
        max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    ) -> RawDataResult:
        """Populate ``raw/<AOI>/`` (or ``raw/paris-tiny/``) on the Modal Volume."""
        del raw_dir
        if raw_source is RawDataSource.SMOKE_FIXTURE:
            from canopy.data.spacenet_download import extract_smoke_fixture

            with tempfile.TemporaryDirectory(prefix="canopy-modal-smoke-") as tmp_dir:
                summary = extract_smoke_fixture(
                    Path(tmp_dir), archive_path=SMOKE_FIXTURE_ARCHIVE
                )
                self._upload_snapshot(
                    Path(tmp_dir) / SMOKE_FIXTURE_DIR_NAME,
                    f"raw/{SMOKE_FIXTURE_DIR_NAME}",
                )
            return RawDataResult(
                aois=summary.aois,
                raw_source=raw_source,
                raw_dir=f"raw/{SMOKE_FIXTURE_DIR_NAME}",
                downloaded_files=summary.downloaded_files,
                skipped_files=summary.skipped_files,
                downloaded_bytes=summary.downloaded_bytes,
                backend=BackendType.MODAL,
            )

        self._require_mounted_volume()
        payload = self._invoke_download_raw_remote(
            [aoi.value for aoi in aois],
            max_concurrency=max_concurrency,
        )
        return RawDataResult(
            aois=aois,
            raw_source=raw_source,
            raw_dir=str(payload.get("raw_dir", "raw")),
            downloaded_files=int(payload["downloaded_files"]),
            skipped_files=int(payload["skipped_files"]),
            downloaded_bytes=int(payload["downloaded_bytes"]),
            backend=BackendType.MODAL,
        )

    def prepare_dataset(
        self,
        *,
        dataset_name: str,
        aois: tuple[SpaceNetAOI, ...],
        raw_source: RawDataSource,
        raw_dir: Path,
        prepared_dir: Path,
        block_size_m: float,
        validation_fraction: float,
        test_fraction: float,
        seed: int,
        max_tiles: int | None,
        reuse_existing: bool,
        images_dir: Path | None = None,
        labels_dir: Path | None = None,
    ) -> PreparedSnapshot:
        """Prepare (or reuse) a snapshot on the Modal Volume and sync manifest + previews."""
        del raw_dir, images_dir, labels_dir
        remote_manifest = f"datasets/{dataset_name}/manifest.json"
        local_snapshot_dir = (
            prepared_dir / MODAL_SUMMARY_SUBDIR / dataset_name
        ).resolve()

        if (
            reuse_existing
            and self._read_remote_snapshot_id(remote_manifest) is not None
        ):
            local_manifest = self._download_snapshot_summary(
                dataset_name, local_snapshot_dir
            )
            manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
            actual_block = float(
                manifest["preparation"]["spatial_split"]["block_size_m"]
            )
            if actual_block != float(block_size_m):
                raise ValueError(
                    f"Remote Modal snapshot {dataset_name} has block_size_m="
                    f"{actual_block:g}, expected {float(block_size_m):g}"
                )
            return read_prepared_snapshot(
                local_manifest,
                dataset_name=dataset_name,
                execution_manifest=remote_manifest,
                backend=BackendType.MODAL,
                reused=True,
            )

        self._require_mounted_volume()
        remote_result = self._invoke_prepare_remote(
            dataset_name,
            [aoi.value for aoi in aois],
            raw_source=raw_source,
            block_size_m=block_size_m,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            max_tiles=max_tiles,
            reuse_existing=reuse_existing,
        )
        local_manifest = self._download_snapshot_summary(
            dataset_name, local_snapshot_dir
        )
        return read_prepared_snapshot(
            local_manifest,
            dataset_name=dataset_name,
            execution_manifest=str(remote_result["execution_manifest"]),
            backend=BackendType.MODAL,
            reused=bool(remote_result.get("reused", False)),
        )

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Ensure the prepared snapshot is on the Modal Volume without redundant uploads.

        If ``datasets/<dataset_name>/manifest.json`` already exists on the Volume
        with the same ``snapshot_id``, upload is skipped.

        Args:
            local_manifest_path: Local path to ``manifest.json``.
            dataset_name: Logical dataset directory name under ``datasets/``.

        Returns:
            Staged dataset handle referencing the Volume manifest.
        """
        resolved_manifest = local_manifest_path.resolve(strict=True)
        local_snapshot_id = str(
            json.loads(resolved_manifest.read_text(encoding="utf-8"))["snapshot_id"]
        )
        remote_dir = f"datasets/{dataset_name}"
        remote_manifest = f"{remote_dir}/manifest.json"
        remote_snapshot_id = self._read_remote_snapshot_id(remote_manifest)
        if remote_snapshot_id == local_snapshot_id:
            logger.info(
                "Skipping Modal upload for %s; remote snapshot_id=%s already matches",
                dataset_name,
                local_snapshot_id[:12],
            )
            uploaded = False
        else:
            logger.info(
                "Uploading dataset %s (snapshot_id=%s) to Modal Volume %s",
                dataset_name,
                local_snapshot_id[:12],
                self.volume_name,
            )
            self._upload_snapshot(resolved_manifest.parent, remote_dir)
            uploaded = True

        return StagedDataset(
            snapshot_id=local_snapshot_id,
            dataset_name=dataset_name,
            local_manifest=resolved_manifest,
            execution_manifest=remote_manifest,
            backend=BackendType.MODAL,
            uploaded=uploaded,
        )

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Run GPU training on Modal and download the resulting run folder into ``runs/``.

        Args:
            staged_dataset: Volume-staged dataset handle.
            config_path: Versioned experiment TOML path (its basename must exist
                in ``configs/experiments``).
            run_id: Optional stable Modal invocation ID for resuming.

        Returns:
            Summary of the completed run with local downloaded artifacts.
        """
        self._require_mounted_volume()
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        source_revision = self._git_revision()
        remote_run_path = self._invoke_train_remote(
            staged_dataset.execution_manifest,
            config_path.name,
            invocation_id,
            source_revision,
        )
        run_folder_name = PurePosixPath(remote_run_path).name
        local_run_dir = (self.runs_dir / run_folder_name).resolve()
        self._download_from_volume(remote_run_path, local_run_dir)
        return read_training_result(
            local_run_dir,
            execution_run_path=remote_run_path,
            backend=BackendType.MODAL,
        )

    def evaluate(
        self,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        threshold: float | None = None,
        tune_threshold: bool = False,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
    ) -> EvaluationResult:
        """Evaluate on Modal and download the split report and gallery into ``runs/``.

        Args:
            staged_dataset: Volume-staged dataset handle.
            training_result: Completed Modal training run.
            split: ``validation`` or ``test``.
            threshold: Optional validation-selected threshold override.
            tune_threshold: Validation-only threshold sweep before evaluating.
            gallery_count: Maximum tiles to include in the prediction gallery.
            gallery_seed: Seed for deterministic foreground/empty gallery sampling.

        Returns:
            Evaluation metrics and local downloaded artifact paths.
        """
        self._require_mounted_volume()
        remote_report_path = self._invoke_evaluate_remote(
            staged_dataset.execution_manifest,
            training_result.execution_run_path,
            split,
            gallery_count,
            gallery_seed,
            threshold=threshold,
            tune_threshold=tune_threshold,
        )
        remote_eval_dir = str(PurePosixPath(remote_report_path).parent)
        local_eval_dir = training_result.local_run_dir / "evaluation" / split
        self._download_from_volume(remote_eval_dir, local_eval_dir)
        return read_evaluation_result(
            local_eval_dir / "metrics.json",
            execution_report_path=remote_report_path,
            split=split,
            backend=BackendType.MODAL,
        )

    def benchmark(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
        warmup_steps: int = DEFAULT_BENCHMARK_WARMUP_STEPS,
        measure_steps: int = DEFAULT_BENCHMARK_MEASURE_STEPS,
        measure_tiles: int | None = None,
        repeats: int = DEFAULT_BENCHMARK_REPEATS,
        phase_steps: int = DEFAULT_BENCHMARK_PHASE_STEPS,
        enable_profiler: bool = True,
    ) -> BenchmarkResult:
        """Profile and benchmark training on Modal GPU and download the outputs."""
        self._require_mounted_volume()
        invocation_id = _validate_run_id(
            run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        )
        source_revision = self._git_revision()
        remote_benchmark_path = self._invoke_benchmark_remote(
            staged_dataset.execution_manifest,
            config_path.name,
            invocation_id,
            source_revision,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            measure_tiles=measure_tiles,
            repeats=repeats,
            phase_steps=phase_steps,
            enable_profiler=enable_profiler,
        )
        benchmark_folder_name = PurePosixPath(remote_benchmark_path).name
        local_benchmark_dir = (
            self.runs_dir / "benchmarks" / benchmark_folder_name
        ).resolve()
        self._download_from_volume(remote_benchmark_path, local_benchmark_dir)
        return read_benchmark_result(
            local_benchmark_dir,
            execution_benchmark_path=remote_benchmark_path,
            backend=BackendType.MODAL,
        )

    def run_detached_pipeline(
        self,
        *,
        dataset_name: str,
        aois: tuple[SpaceNetAOI, ...],
        config_path: Path,
        raw_source: RawDataSource,
        block_size_m: float,
        validation_fraction: float,
        test_fraction: float,
        seed: int,
        max_tiles: int | None,
        reuse_existing: bool,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
        run_id: str | None = None,
    ) -> DetachedPipelineResult:
        """Submit a detached prepare -> train -> validation pipeline on Modal."""
        self._require_mounted_volume()
        invocation_id = _validate_run_id(
            run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        )
        source_revision = self._git_revision()
        self._invoke_detached_pipeline_remote(
            dataset_name=dataset_name,
            aois=[aoi.value for aoi in aois],
            config_name=config_path.name,
            run_id=invocation_id,
            source_revision=source_revision,
            raw_source=raw_source,
            block_size_m=block_size_m,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            max_tiles=max_tiles,
            reuse_existing=reuse_existing,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
        )
        return DetachedPipelineResult(
            run_id=invocation_id,
            dataset_name=dataset_name,
            experiment_name=config_path.name,
            source_revision=source_revision,
            volume_name=self.volume_name,
            app_name=MODAL_APP_NAME,
            backend=BackendType.MODAL,
        )

    def sync_run(self, remote_run_path: str) -> TrainingResult:
        """Download a completed Modal run directory into local ``runs/``.

        Accepts either a specific run folder
        (``runs/<invocation_id>/<timestamp>-<experiment>``) or a parent
        invocation folder (``runs/<invocation_id>``).
        """
        normalized = remote_run_path.strip().strip("/")
        relative = PurePosixPath(normalized)
        if not normalized or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(
                "remote_run_path must be a relative Modal Volume path (for example "
                "'runs/<run_id>/<timestamp>-<experiment>')"
            )
        local_dest = (self.runs_dir / relative.name).resolve()
        self._download_from_volume(normalized, local_dest)

        if (local_dest / "run.json").is_file():
            return read_training_result(
                local_dest,
                execution_run_path=normalized,
                backend=BackendType.MODAL,
            )

        nested_runs = sorted(local_dest.glob("*/run.json"))
        if nested_runs:
            run_dir = nested_runs[-1].parent
            return read_training_result(
                run_dir,
                execution_run_path=f"{normalized}/{run_dir.name}",
                backend=BackendType.MODAL,
            )

        raise FileNotFoundError(
            f"Downloaded {normalized!r} to {local_dest}, but no run.json was found"
        )
