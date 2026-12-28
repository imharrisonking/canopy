"""Offline tests for multi-architecture models, threshold tuning, and comparison."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from canopy.cli import build_parser
from canopy.evaluation.compare import (
    ComparisonCandidate,
    benchmark_checkpoint_inference,
    compare_checkpoints,
)
from canopy.evaluation.runner import evaluate_checkpoint, tune_validation_threshold
from canopy.inference.adapters import export_inference_bundle, load_inference_artifact
from canopy.inference.predictor import predict_geotiff
from canopy.models.registry import build_model, count_parameters
from canopy.models.spec import (
    ConvNeXtBackbone,
    ConvNeXtUNetSpec,
    EfficientNetBackbone,
    EfficientNetUNetSpec,
    InputNormalization,
    ModelArchitecture,
    ModelSpec,
    ResNetBackbone,
    ResNetUNetSpec,
    SegFormerBackbone,
    SegFormerSpec,
    SwinBackbone,
    SwinUNetSpec,
    UNetSpec,
    model_spec_from_config,
)
from canopy.training.config import (
    PrecisionMode,
    load_experiment_config,
    validate_experiment_config,
)
from canopy.training.engine import train_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_snapshot(root: Path, *, tile_size: int = 65) -> Path:
    """Create a tiny aligned multi-split SpaceNet-style snapshot on disk."""
    images_dir = root / "images"
    masks_dir = root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    samples: list[dict[str, object]] = []
    specs = [
        ("tile_train_1", "train", True),
        ("tile_train_2", "train", True),
        ("tile_val_1", "validation", True),
        ("tile_val_2", "validation", False),
        ("tile_test_1", "test", True),
        ("tile_test_2", "test", True),
        ("tile_test_3", "test", False),
    ]
    transform = from_origin(450000.0, 5410000.0, 0.3, 0.3)
    for idx, (tile_id, split, has_fg) in enumerate(specs):
        image = rng.integers(100, 1800, size=(3, tile_size, tile_size), dtype=np.uint16)
        mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
        if has_fg:
            offset = (idx % 3) * 4
            mask[12 + offset : 32 + offset, 14 + offset : 36 + offset] = 1
            image[:, 12 + offset : 32 + offset, 14 + offset : 36 + offset] = 1950

        img_rel = f"images/{tile_id}.tif"
        mask_rel = f"masks/{tile_id}.tif"
        with rasterio.open(
            root / img_rel,
            "w",
            driver="GTiff",
            height=tile_size,
            width=tile_size,
            count=3,
            dtype="uint16",
            crs="EPSG:32631",
            transform=transform,
        ) as dst:
            dst.write(image)
        with rasterio.open(
            root / mask_rel,
            "w",
            driver="GTiff",
            height=tile_size,
            width=tile_size,
            count=1,
            dtype="uint8",
            crs="EPSG:32631",
            transform=transform,
            nodata=255,
        ) as dst:
            dst.write(mask, 1)
        samples.append(
            {
                "tile_id": tile_id,
                "split": split,
                "image": img_rel,
                "mask": mask_rel,
            }
        )

    manifest = {
        "schema_version": 1,
        "snapshot_id": "synthetic-snapshot-0001",
        "aoi": "AOI_3_Paris",
        "preparation": {
            "image_product": "PS-RGB",
            "spatial_split": {"block_size_m": 1000.0},
        },
        "samples": samples,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _write_config_toml(
    path: Path,
    *,
    name: str,
    model_toml: str,
    epochs: int = 2,
    lr_scheduler: str = "cosine",
    warmup_epochs: int = 1,
) -> Path:
    path.write_text(
        f"""schema_version = 1

[experiment]
name = "{name}"
seed = 42

[model]
{model_toml}

[dataset]
image_scale = 2047.0
block_size_m = 1000.0
batch_size = 1
num_workers = 0
augment = false

[training]
epochs = {epochs}
optimizer = "adamw"
loss = "weighted_bce_with_logits"
learning_rate = 0.0005
weight_decay = 0.0001
lr_scheduler = "{lr_scheduler}"
warmup_epochs = {warmup_epochs}
positive_weight = 5.0
threshold = 0.5
checkpoint_interval = 1
""",
        encoding="utf-8",
    )
    return path


def test_all_checked_in_experiment_configs_validate() -> None:
    """Every versioned TOML in configs/experiments/ must parse and validate cleanly."""
    config_paths = sorted((PROJECT_ROOT / "configs" / "experiments").glob("*.toml"))
    assert config_paths
    for config_path in config_paths:
        loaded = load_experiment_config(config_path)
        validate_experiment_config(loaded)


@pytest.mark.parametrize(
    ("spec", "min_params"),
    [
        (
            UNetSpec(base_channels=4),
            10_000,
        ),
        (
            ResNetUNetSpec(
                backbone=ResNetBackbone.RESNET18,
                pretrained=False,
                input_normalization=InputNormalization.IMAGENET,
            ),
            10_000_000,
        ),
        (
            EfficientNetUNetSpec(
                backbone=EfficientNetBackbone.EFFICIENTNET_B0,
                pretrained=False,
                input_normalization=InputNormalization.IMAGENET,
            ),
            5_000_000,
        ),
        (
            ConvNeXtUNetSpec(
                backbone=ConvNeXtBackbone.CONVNEXT_TINY,
                pretrained=False,
                input_normalization=InputNormalization.IMAGENET,
            ),
            28_000_000,
        ),
        (
            SwinUNetSpec(
                backbone=SwinBackbone.SWIN_V2_T,
                pretrained=False,
                input_normalization=InputNormalization.IMAGENET,
            ),
            28_000_000,
        ),
        (
            SegFormerSpec(
                backbone=SegFormerBackbone.TINY,
                pretrained=False,
                input_normalization=InputNormalization.IMAGENET,
            ),
            100_000,
        ),
        (
            SegFormerSpec(
                backbone=SegFormerBackbone.MIT_B0,
                pretrained=False,
                input_normalization=InputNormalization.IMAGENET,
            ),
            3_000_000,
        ),
    ],
)
def test_architectures_preserve_odd_spatial_dimensions(
    spec: ModelSpec, min_params: int
) -> None:
    """All six model families preserve arbitrary odd dimensions (like 650x650)."""
    model = build_model(spec, load_pretrained=False)
    model.eval()
    counts = count_parameters(model)
    assert counts.total >= min_params
    assert counts.trainable == counts.total
    assert "_image_mean" not in model.state_dict()
    assert "_image_std" not in model.state_dict()

    inputs = torch.rand(1, 3, 65, 65)
    with torch.inference_mode():
        logits = model(inputs)
    assert logits.shape == (1, 1, 65, 65)
    assert torch.isfinite(logits).all()
    del model, inputs, logits
    gc.collect()


def test_model_spec_validation_rejects_invalid_combinations() -> None:
    """Invalid architecture/backbone/pretrained combinations fail fast."""
    with pytest.raises(ValueError, match="model.architecture"):
        model_spec_from_config({"architecture": "unknown"})
    with pytest.raises(ValueError, match="model.pretrained"):
        model_spec_from_config(
            {"architecture": "unet", "base_channels": 8, "pretrained": True}
        )
    with pytest.raises(ValueError, match="model.backbone"):
        model_spec_from_config({"architecture": "resnet_unet", "backbone": "resnet999"})
    with pytest.raises(ValueError, match="model.backbone"):
        model_spec_from_config(
            {"architecture": "efficientnet_unet", "backbone": "efficientnet_b9"}
        )
    with pytest.raises(ValueError, match="model.backbone"):
        model_spec_from_config(
            {"architecture": "convnext_unet", "backbone": "convnext_xl"}
        )
    with pytest.raises(ValueError, match="model.backbone"):
        model_spec_from_config({"architecture": "swin_unet", "backbone": "swin_xl"})
    with pytest.raises(ValueError, match="tiny"):
        model_spec_from_config(
            {"architecture": "segformer", "backbone": "tiny", "pretrained": True}
        )
    with pytest.raises(ValueError, match="base_channels"):
        UNetSpec(base_channels=0)
    with pytest.raises(ValueError, match="tiny"):
        SegFormerSpec(
            backbone=SegFormerBackbone.TINY,
            pretrained=True,
            input_normalization=InputNormalization.IMAGENET,
        )


def test_train_resume_bundle_infer_and_compare_offline(tmp_path: Path) -> None:
    """Exercise training, cosine scheduler resume, threshold tuning, bundles, and compare."""
    manifest_path = _write_synthetic_snapshot(tmp_path / "snapshot", tile_size=65)
    runs_dir = tmp_path / "runs"

    unet_cfg = _write_config_toml(
        tmp_path / "unet.toml",
        name="smoke-unet",
        model_toml='architecture = "unet"\nbase_channels = 4',
        epochs=1,
        lr_scheduler="none",
        warmup_epochs=0,
    )
    segformer_cfg = _write_config_toml(
        tmp_path / "segformer.toml",
        name="smoke-segformer",
        model_toml=(
            'architecture = "segformer"\n'
            'backbone = "tiny"\n'
            "pretrained = false\n"
            'input_normalization = "imagenet"'
        ),
        epochs=2,
        lr_scheduler="cosine",
        warmup_epochs=1,
    )
    resnet_cfg = _write_config_toml(
        tmp_path / "resnet.toml",
        name="smoke-resnet",
        model_toml=(
            'architecture = "resnet_unet"\n'
            'backbone = "resnet18"\n'
            "pretrained = false\n"
            'input_normalization = "imagenet"'
        ),
        epochs=1,
        lr_scheduler="cosine",
        warmup_epochs=0,
    )

    unet_run = train_model(
        manifest_path, unet_cfg, device_name="cpu", runs_dir=runs_dir
    )
    segformer_run = train_model(
        manifest_path, segformer_cfg, device_name="cpu", runs_dir=runs_dir
    )
    resnet_run = train_model(
        manifest_path, resnet_cfg, device_name="cpu", runs_dir=runs_dir
    )

    # Verify parameter counts and learning rates recorded in provenance/history.
    seg_meta = json.loads((segformer_run / "run.json").read_text(encoding="utf-8"))
    assert seg_meta["parameter_count"]["total"] > 100_000
    history_lines = [
        json.loads(line)
        for line in (segformer_run / "history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(history_lines) == 2
    assert history_lines[0]["learning_rate"] < history_lines[1]["learning_rate"]

    # Verify resume checkpoint preserves scheduler state cleanly.
    resume_ckpt = torch.load(
        segformer_run / "latest_checkpoint.pt", map_location="cpu", weights_only=True
    )
    assert "scheduler_state_dict" in resume_ckpt

    # Verify validation threshold tuning and threshold override evaluation.
    sweep = tune_validation_threshold(
        manifest_path,
        segformer_run / "best_model.pt",
        device=torch.device("cpu"),
        thresholds=(0.2, 0.5, 0.8),
    )
    assert sweep["split"] == "validation"
    assert len(sweep["candidates"]) == 3
    best_thr = float(sweep["best_threshold"])

    eval_report, _ = evaluate_checkpoint(
        manifest_path,
        segformer_run / "best_model.pt",
        device=torch.device("cpu"),
        split="test",
        threshold=best_thr,
        gallery_count=2,
    )
    assert eval_report["threshold"] == best_thr
    assert eval_report["threshold_source"] == "override"
    assert (
        eval_report["parameter_count"]["total"] == seg_meta["parameter_count"]["total"]
    )

    # Verify safetensors bundle export + offline tiled inference for both new models.
    sample_image = tmp_path / "snapshot" / "images" / "tile_test_1.tif"
    for run_dir, expected_arch in (
        (segformer_run, ModelArchitecture.SEGFORMER),
        (resnet_run, ModelArchitecture.RESNET_UNET),
    ):
        bundle_dir = tmp_path / f"bundle-{expected_arch.value}"
        exported = export_inference_bundle(run_dir, bundle_dir, threshold=best_thr)
        assert exported.weights_path.is_file()
        loaded = load_inference_artifact(bundle_dir, device=torch.device("cpu"))
        assert loaded.settings.architecture is expected_arch
        assert loaded.settings.input_normalization is InputNormalization.IMAGENET
        infer_res = predict_geotiff(
            sample_image,
            bundle_dir,
            tmp_path / f"infer-{expected_arch.value}",
            device="cpu",
            tile_size=64,
            overlap=16,
        )
        assert infer_res.mask_path.is_file()
        assert infer_res.footprints_path.is_file()

    # Verify single-tile inference latency benchmark.
    latency = benchmark_checkpoint_inference(
        manifest_path,
        segformer_run,
        device=torch.device("cpu"),
        split="test",
        precision=PrecisionMode.FP32,
        warmup_tiles=1,
        measure_tiles=2,
        repeats=2,
    )
    assert latency["median_ms_per_tile"] > 0.0
    assert latency["median_tiles_per_second"] > 0.0

    # Verify multi-model side-by-side comparison and disagreement grid generation.
    compare_dir = tmp_path / "comparison"
    report_path = compare_checkpoints(
        manifest_path,
        [
            ComparisonCandidate("U-Net", unet_run, threshold=0.5),
            ComparisonCandidate("ResNet-18 U-Net", resnet_run, threshold=0.5),
            ComparisonCandidate("SegFormer-Tiny", segformer_run, threshold=best_thr),
        ],
        device=torch.device("cpu"),
        split="test",
        output_dir=compare_dir,
        gallery_count=3,
        disagreement_count=2,
        inference_warmup_tiles=1,
        inference_measure_tiles=2,
        inference_repeats=2,
    )
    assert report_path.is_file()
    comparison = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(comparison["candidates"]) == 3
    assert (compare_dir / "comparison-summary.md").is_file()
    assert (compare_dir / "comparison-metrics.png").is_file()
    assert (compare_dir / "comparison-gallery-01.jpg").is_file()
    assert (compare_dir / "comparison-disagreements.jpg").is_file()
    gc.collect()


def test_cli_evaluate_rejects_tune_threshold_on_test(tmp_path: Path) -> None:
    """CLI must refuse --tune-threshold on the held-out test split."""
    manifest_path = _write_synthetic_snapshot(tmp_path / "snapshot", tile_size=65)
    unet_cfg = _write_config_toml(
        tmp_path / "unet.toml",
        name="smoke-unet",
        model_toml='architecture = "unet"\nbase_channels = 4',
        epochs=1,
        lr_scheduler="none",
        warmup_epochs=0,
    )
    run_dir = train_model(
        manifest_path, unet_cfg, device_name="cpu", runs_dir=tmp_path / "runs"
    )
    parser = build_parser()
    args = parser.parse_args(
        [
            "evaluate",
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(run_dir / "best_model.pt"),
            "--device",
            "cpu",
            "--split",
            "test",
            "--tune-threshold",
        ]
    )
    assert args.handler(args) == 2


def test_cosine_scheduler_resume_matches_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted-and-resumed cosine-scheduled run matches uninterrupted LRs and weights."""
    from canopy.training import engine

    manifest_path = _write_synthetic_snapshot(tmp_path / "snapshot", tile_size=65)
    config_path = _write_config_toml(
        tmp_path / "cosine-unet.toml",
        name="smoke-cosine-resume",
        model_toml='architecture = "unet"\nbase_channels = 4',
        epochs=3,
        lr_scheduler="cosine",
        warmup_epochs=1,
    )

    uninterrupted_dir = engine.train_model(
        manifest_path,
        config_path,
        device_name="cpu",
        runs_dir=tmp_path / "runs-full",
        allow_heavy_local=True,
    )

    original_train_epoch = engine._train_epoch
    calls = 0

    def interrupt_before_second_epoch(
        *args: object, **kwargs: object
    ) -> dict[str, float | int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(engine, "_train_epoch", interrupt_before_second_epoch)
    resumed_runs = tmp_path / "runs-resumed"
    checkpoints: list[Path] = []
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.train_model(
            manifest_path,
            config_path,
            device_name="cpu",
            runs_dir=resumed_runs,
            checkpoint_callback=checkpoints.append,
            allow_heavy_local=True,
        )
    assert len(checkpoints) == 1

    monkeypatch.setattr(engine, "_train_epoch", original_train_epoch)
    resumed_dir = engine.train_model(
        manifest_path,
        config_path,
        device_name="cpu",
        runs_dir=resumed_runs,
        resume_checkpoint=checkpoints[0],
        allow_heavy_local=True,
    )

    full_history = [
        json.loads(line)
        for line in (uninterrupted_dir / "history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    resumed_history = [
        json.loads(line)
        for line in (resumed_dir / "history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    full_lrs = [float(item["learning_rate"]) for item in full_history]
    resumed_lrs = [float(item["learning_rate"]) for item in resumed_history]
    assert len(full_lrs) == 3
    assert full_lrs[0] < full_lrs[1] and full_lrs[2] < full_lrs[1]
    assert resumed_lrs == pytest.approx(full_lrs)

    full_ckpt = torch.load(
        uninterrupted_dir / "latest_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    resumed_ckpt = torch.load(
        resumed_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=True
    )
    for key, full_tensor in full_ckpt["model_state_dict"].items():
        torch.testing.assert_close(resumed_ckpt["model_state_dict"][key], full_tensor)


def _write_multi_aoi_synthetic_snapshot(
    root: Path,
    *,
    snapshot_id: str = "synthetic-multi-aoi-0001",
    tile_size: int = 65,
) -> Path:
    """Create a tiny aligned two-AOI snapshot on disk for per-AOI metric tests."""
    images_dir = root / "images"
    masks_dir = root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(19)
    samples: list[dict[str, object]] = []
    specs = [
        ("AOI_2_Vegas_img1", "AOI_2_Vegas", "train", True),
        ("AOI_3_Paris_img1", "AOI_3_Paris", "train", True),
        ("AOI_2_Vegas_img2", "AOI_2_Vegas", "validation", True),
        ("AOI_3_Paris_img2", "AOI_3_Paris", "validation", True),
        ("AOI_2_Vegas_img3", "AOI_2_Vegas", "test", True),
        ("AOI_2_Vegas_img4", "AOI_2_Vegas", "test", False),
        ("AOI_3_Paris_img3", "AOI_3_Paris", "test", True),
        ("AOI_4_Shanghai_img1", "AOI_4_Shanghai", "test", True),
    ]
    transform = from_origin(450000.0, 5410000.0, 0.3, 0.3)
    for idx, (tile_id, aoi, split, has_fg) in enumerate(specs):
        image = rng.integers(100, 1800, size=(3, tile_size, tile_size), dtype=np.uint16)
        mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
        if has_fg:
            offset = (idx % 3) * 4
            mask[10 + offset : 28 + offset, 12 + offset : 32 + offset] = 1
            image[:, 10 + offset : 28 + offset, 12 + offset : 32 + offset] = 1950

        img_rel = f"images/{tile_id}.tif"
        mask_rel = f"masks/{tile_id}.tif"
        with rasterio.open(
            root / img_rel,
            "w",
            driver="GTiff",
            height=tile_size,
            width=tile_size,
            count=3,
            dtype="uint16",
            crs="EPSG:32631",
            transform=transform,
        ) as dst:
            dst.write(image)
        with rasterio.open(
            root / mask_rel,
            "w",
            driver="GTiff",
            height=tile_size,
            width=tile_size,
            count=1,
            dtype="uint8",
            crs="EPSG:32631",
            transform=transform,
            nodata=255,
        ) as dst:
            dst.write(mask, 1)
        samples.append(
            {
                "tile_id": tile_id,
                "aoi": aoi,
                "split": split,
                "image": img_rel,
                "mask": mask_rel,
            }
        )

    manifest = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "aoi": "AOI_2_Vegas,AOI_3_Paris,AOI_4_Shanghai",
        "aois": ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai"],
        "preparation": {
            "image_product": "PS-RGB",
            "spatial_split": {"block_size_m": 1000.0},
        },
        "samples": samples,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def test_multi_aoi_metrics_breakdown_and_cross_snapshot_compare(tmp_path: Path) -> None:
    """Emit exact per-AOI micro metrics and enforce opt-in cross-snapshot compare."""
    multi_manifest = _write_multi_aoi_synthetic_snapshot(
        tmp_path / "multi-snapshot", snapshot_id="multi-aoi-snap-0001"
    )
    paris_manifest = _write_synthetic_snapshot(tmp_path / "paris-snapshot")
    unet_cfg = _write_config_toml(
        tmp_path / "unet.toml",
        name="smoke-multi-unet",
        model_toml='architecture = "unet"\nbase_channels = 4',
        epochs=1,
        lr_scheduler="none",
        warmup_epochs=0,
    )
    multi_run = train_model(
        multi_manifest, unet_cfg, device_name="cpu", runs_dir=tmp_path / "runs-multi"
    )
    paris_run = train_model(
        paris_manifest, unet_cfg, device_name="cpu", runs_dir=tmp_path / "runs-paris"
    )

    # 1. evaluate_checkpoint emits per-AOI micro metrics summing exactly to overall counts.
    eval_report, _ = evaluate_checkpoint(
        multi_manifest,
        multi_run / "best_model.pt",
        device=torch.device("cpu"),
        split="test",
        threshold=0.5,
        gallery_count=3,
    )
    assert eval_report["training_snapshot_id"] == "multi-aoi-snap-0001"
    by_aoi = eval_report["metrics_by_aoi"]
    assert sorted(by_aoi.keys()) == [
        "AOI_2_Vegas",
        "AOI_3_Paris",
        "AOI_4_Shanghai",
    ]
    assert by_aoi["AOI_2_Vegas"]["sample_count"] == 2
    assert by_aoi["AOI_3_Paris"]["sample_count"] == 1
    assert by_aoi["AOI_4_Shanghai"]["sample_count"] == 1
    assert sum(int(item["sample_count"]) for item in by_aoi.values()) == int(
        eval_report["metrics"]["sample_count"]
    )
    for count_key in ("true_positive", "false_positive", "false_negative"):
        assert sum(int(item[count_key]) for item in by_aoi.values()) == int(
            eval_report["metrics"][count_key]
        )
    for aoi_metrics in by_aoi.values():
        assert {"iou", "dice", "precision", "recall", "loss"} <= aoi_metrics.keys()

    # 2. compare_checkpoints rejects cross-snapshot by default.
    with pytest.raises(ValueError, match="allow-cross-snapshot"):
        compare_checkpoints(
            paris_manifest,
            [
                ComparisonCandidate("Paris-only", paris_run, threshold=0.5),
                ComparisonCandidate("Multi-AOI", multi_run, threshold=0.5),
            ],
            device=torch.device("cpu"),
            split="test",
            output_dir=tmp_path / "compare-rejected",
            gallery_count=2,
            disagreement_count=1,
            inference_warmup_tiles=1,
            inference_measure_tiles=2,
            inference_repeats=1,
        )

    # 3. Opt-in cross-snapshot compare succeeds on both multi-AOI and Paris manifests.
    compare_multi_dir = tmp_path / "compare-multi"
    multi_report_path = compare_checkpoints(
        multi_manifest,
        [
            ComparisonCandidate("Multi-AOI", multi_run, threshold=0.5),
            ComparisonCandidate("Paris-only", paris_run, threshold=0.5),
        ],
        device=torch.device("cpu"),
        split="test",
        output_dir=compare_multi_dir,
        gallery_count=3,
        disagreement_count=2,
        inference_warmup_tiles=1,
        inference_measure_tiles=2,
        inference_repeats=1,
        allow_cross_snapshot=True,
    )
    multi_report = json.loads(multi_report_path.read_text(encoding="utf-8"))
    assert multi_report["allow_cross_snapshot"] is True
    assert multi_report["dataset"]["aois"] == [
        "AOI_2_Vegas",
        "AOI_3_Paris",
        "AOI_4_Shanghai",
    ]
    for candidate in multi_report["candidates"]:
        cand_by_aoi = candidate["metrics_by_aoi"]
        assert sorted(cand_by_aoi.keys()) == [
            "AOI_2_Vegas",
            "AOI_3_Paris",
            "AOI_4_Shanghai",
        ]
        assert sum(int(v["true_positive"]) for v in cand_by_aoi.values()) == int(
            candidate["metrics"]["true_positive"]
        )
    assert (
        multi_report["candidates"][0]["training_snapshot_id"] == "multi-aoi-snap-0001"
    )
    assert (
        multi_report["candidates"][1]["training_snapshot_id"]
        == "synthetic-snapshot-0001"
    )
    summary_md = (compare_multi_dir / "comparison-summary.md").read_text(
        encoding="utf-8"
    )
    assert "## Per-AOI Breakdown" in summary_md
    assert "AOI_2_Vegas" in summary_md
    assert "AOI_4_Shanghai" in summary_md
    assert "--allow-cross-snapshot" in summary_md

    # 4. CLI compare parser accepts --allow-cross-snapshot.
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "compare",
            "--manifest",
            str(paris_manifest),
            "--candidate",
            f"Paris-only={paris_run}@0.5",
            "--candidate",
            f"Multi-AOI={multi_run}@0.5",
            "--device",
            "cpu",
            "--split",
            "test",
            "--output-dir",
            str(tmp_path / "cli-compare"),
            "--allow-cross-snapshot",
        ]
    )
    assert parsed.allow_cross_snapshot is True
    gc.collect()
