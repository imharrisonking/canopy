"""CPU smoke and resume coverage for the SpaceNet 2 training workflow."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from canopy.cli import build_parser
from canopy.evaluation.metrics import BinaryCounts
from canopy.evaluation.runner import evaluate_checkpoint
from canopy.models.unet import UNet
from canopy.training import engine
from canopy.training.config import (
    AugmentationConfig,
    BCEDiceLossSpec,
    WeightedBCELossSpec,
    augmentation_config_from_dataset,
    load_experiment_config,
    loss_spec_from_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import (
    SpaceNetDataset,
    apply_photometric_augmentation,
    apply_scale_augmentation,
)
from canopy.training.losses import (
    LossAccumulator,
    compute_segmentation_loss,
    masked_binary_cross_entropy_sum,
    masked_soft_dice_loss,
)


def _prepare_smoke_snapshot(tmp_path: Path) -> Path:
    """Prepare the committed real SpaceNet subset for a training test.

    Args:
        tmp_path: Pytest-owned directory for extracted and prepared data.

    Returns:
        Path to the prepared snapshot manifest.
    """
    fixture_root = Path(__file__).parent / "fixtures" / "spacenet2" / "paris-tiny"
    source_root = tmp_path / "source"
    source_root.mkdir()
    with ZipFile(fixture_root / "smoke-data.zip") as archive:
        root = source_root.resolve()
        for member in archive.infolist():
            assert (source_root / member.filename).resolve().is_relative_to(root)
        archive.extractall(source_root)

    output_dir = tmp_path / "prepared"
    executable = shutil.which("canopy")
    assert executable is not None, (
        "Install Canopy before running the training smoke test"
    )
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    subprocess.run(
        [
            executable,
            "prepare-spacenet2",
            "--config",
            str(config_path),
            "--images-dir",
            str(source_root / "PS-RGB"),
            "--labels-dir",
            str(source_root / "geojson_buildings"),
            "--output-dir",
            str(output_dir),
            "--aoi",
            "AOI_3_Paris",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return output_dir / "manifest.json"


@pytest.mark.integration
def test_cpu_training_and_separate_validation_cli(tmp_path: Path) -> None:
    """Train one smoke epoch, reload best weights, and save validation evidence."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    executable = shutil.which("canopy")
    assert executable is not None
    train_result = subprocess.run(
        [
            executable,
            "train",
            "--manifest",
            str(manifest_path),
            "--config",
            str(config_path),
            "--device",
            "cpu",
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Starting training setup" in train_result.stderr
    assert "Dataset ready" in train_result.stderr
    assert "Epoch 1/1 started" in train_result.stderr
    assert "Epoch 1/1 complete" in train_result.stderr
    assert "Saved resume checkpoint" in train_result.stderr
    run_dir = Path(
        next(
            line.removeprefix("Training run: ")
            for line in train_result.stdout.splitlines()
            if line.startswith("Training run: ")
        )
    )
    assert re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-spacenet2-unet-smoke", run_dir.name)
    assert (run_dir / "best_model.pt").is_file()
    assert (run_dir / "best_model.json").is_file()
    assert (run_dir / "latest_checkpoint.pt").is_file()
    assert (run_dir / "training-curves.png").is_file()
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert metadata["dataset_snapshot_id"]
    assert "s3_uri" not in metadata
    assert metadata["input_resolution"] == [650, 650]
    assert metadata["device"] == "cpu"
    assert metadata["seed"] == 42
    assert metadata["optimizer"] == "adamw"
    assert metadata["loss"] == "weighted_bce_with_logits"
    assert metadata["environment"]["pytorch"] == torch.__version__

    evaluation_dir = tmp_path / "validation"
    evaluation_result = subprocess.run(
        [
            executable,
            "evaluate",
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(run_dir / "best_model.pt"),
            "--device",
            "cpu",
            "--split",
            "validation",
            "--output-dir",
            str(evaluation_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Starting checkpoint evaluation" in evaluation_result.stderr
    assert "Evaluation complete" in evaluation_result.stderr
    report = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report["split"] == "validation"
    assert report["best_epoch"] == 1
    assert (
        report["aggregation"] == "micro over all observed pixels in the selected split"
    )
    assert {"iou", "precision", "recall", "dice"} <= report["metrics"].keys()
    gallery = report["gallery"]
    assert gallery["seed"] == 42
    assert gallery["strategy"] == "seeded_foreground_empty_reservoir"
    assert gallery["foreground_tile_count"] + gallery["empty_tile_count"] == len(
        gallery["selected_tile_ids"]
    )
    assert not (evaluation_dir / "prediction-gallery.png").exists()
    assert (evaluation_dir / "prediction-gallery-preview-01.jpg").is_file()

    test_dir = tmp_path / "test"
    subprocess.run(
        [
            executable,
            "evaluate",
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(run_dir / "best_model.pt"),
            "--device",
            "cpu",
            "--split",
            "test",
            "--output-dir",
            str(test_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    test_report = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
    assert test_report["split"] == "test"
    assert test_report["dataset_snapshot_id"] == report["dataset_snapshot_id"]
    assert (test_dir / "prediction-gallery-preview-01.jpg").is_file()


@pytest.mark.integration
def test_training_resumes_from_latest_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume a real-data run after a simulated interruption between epochs."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    source_config = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    config_path = tmp_path / "two-epoch-smoke.toml"
    config_path.write_text(
        source_config.read_text(encoding="utf-8").replace("epochs = 1", "epochs = 2"),
        encoding="utf-8",
    )
    original_train_epoch = engine._train_epoch
    calls = 0

    def interrupt_before_second_epoch(
        *args: object, **kwargs: object
    ) -> dict[str, float | int]:
        """Simulate a stop after the first epoch has been checkpointed."""
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(engine, "_train_epoch", interrupt_before_second_epoch)
    runs_dir = tmp_path / "runs"
    checkpoint_paths: list[Path] = []
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.train_model(
            manifest_path,
            config_path,
            device_name="cpu",
            runs_dir=runs_dir,
            checkpoint_callback=checkpoint_paths.append,
        )

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    checkpoint_path = run_dirs[0] / "latest_checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint_paths == [checkpoint_path]

    monkeypatch.setattr(engine, "_train_epoch", original_train_epoch)
    resumed_dir = engine.train_model(
        manifest_path,
        config_path,
        device_name="cpu",
        runs_dir=runs_dir,
        resume_checkpoint=checkpoint_path,
        checkpoint_callback=checkpoint_paths.append,
    )
    history = [
        json.loads(line)
        for line in (resumed_dir / "history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["epoch"] for record in history] == [1, 2]
    assert checkpoint_paths == [checkpoint_path, checkpoint_path]
    assert (resumed_dir / "best_model.pt").is_file()


def test_unet_preserves_odd_input_resolution() -> None:
    """Verify feature upsampling returns logits on the original pixel grid."""
    model = UNet(base_channels=2)
    with torch.inference_mode():
        logits = model(torch.zeros((1, 3, 33, 35)))
    assert logits.shape == (1, 1, 33, 35)


def test_unavailable_cuda_request_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report an unavailable requested accelerator instead of using CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(engine.TrainingError, match="CUDA is unavailable"):
        engine.resolve_device("cuda")


def test_cuda_peak_memory_is_logged_in_gib(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Report allocator peak memory without requiring a physical CUDA device."""
    device = SimpleNamespace(type="cuda")
    calls: list[str] = []
    monkeypatch.setattr(engine.torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(
        engine.torch.cuda,
        "reset_peak_memory_stats",
        lambda _: calls.append("reset"),
    )
    monkeypatch.setattr(
        engine.torch.cuda,
        "max_memory_allocated",
        lambda _: 2 * 1024**3,
    )
    monkeypatch.setattr(
        engine.torch.cuda,
        "max_memory_reserved",
        lambda _: 3 * 1024**3,
    )

    with caplog.at_level(logging.INFO, logger=engine.__name__):
        engine._reset_peak_cuda_memory(device)
        engine._log_peak_cuda_memory(device)

    assert calls == ["reset"]
    assert "allocated=2.00 GiB reserved=3.00 GiB" in caplog.text


@pytest.mark.parametrize(
    ("config_name", "epochs"),
    (("spacenet2-unet-pilot-128.toml", 5), ("spacenet2-unet-pilot-256.toml", 10)),
)
def test_pilot_config_only_shortens_the_baseline_run(
    config_name: str, epochs: int
) -> None:
    """Keep pilot model/data settings aligned with baseline while shortening it."""
    config_dir = Path(__file__).parents[1] / "configs" / "experiments"
    baseline = load_experiment_config(config_dir / "spacenet2-unet-baseline.toml")
    pilot = load_experiment_config(config_dir / config_name)

    assert pilot["model"] == baseline["model"]
    pilot_dataset = {
        key: value
        for key, value in pilot["dataset"].items()
        if key not in {"name", "max_tiles"}
    }
    baseline_dataset = {
        key: value
        for key, value in baseline["dataset"].items()
        if key not in {"name", "max_tiles"}
    }
    assert pilot_dataset == baseline_dataset
    assert pilot["experiment"]["seed"] == baseline["experiment"]["seed"]
    assert (
        pilot["training"] | {"epochs": baseline["training"]["epochs"]}
        == baseline["training"]
    )
    assert pilot["training"]["epochs"] == epochs


def test_config_loader_normalizes_numbers_and_rejects_numeric_strings(
    tmp_path: Path,
) -> None:
    """Expose one numeric type to callers and reject stringly typed settings."""
    source = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-baseline.toml"
    ).read_text(encoding="utf-8")
    integer_numbers = source.replace("image_scale = 2047.0", "image_scale = 2047")
    integer_numbers = integer_numbers.replace(
        "positive_weight = 10.0", "positive_weight = 10"
    )
    integer_path = tmp_path / "integer-numbers.toml"
    integer_path.write_text(integer_numbers, encoding="utf-8")

    config = load_experiment_config(integer_path)
    assert type(config["dataset"]["image_scale"]) is float
    assert type(config["training"]["positive_weight"]) is float
    assert type(config["dataset"]["batch_size"]) is int

    string_path = tmp_path / "string-number.toml"
    string_path.write_text(
        integer_numbers.replace("image_scale = 2047", 'image_scale = "2047"'),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="dataset.image_scale must be a number"):
        load_experiment_config(string_path)


def test_block_size_config_must_match_prepared_snapshot(tmp_path: Path) -> None:
    """Prevent training/evaluation configs from silently mislabeling splits."""
    config_dir = Path(__file__).parents[1] / "configs" / "experiments"
    config = load_experiment_config(config_dir / "spacenet2-unet-pilot-128.toml")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"preparation": {"spatial_split": {"block_size_m": 5000.0}}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="differs from snapshot manifest"):
        validate_spatial_split_matches_manifest(config, manifest_path)


def test_empty_foreground_metrics_are_defined() -> None:
    """Treat a correctly predicted all-background split as a perfect score."""
    counts = BinaryCounts()
    logits = torch.full((1, 1, 4, 4), -10.0)
    target = torch.zeros_like(logits)
    valid = torch.ones_like(logits)
    counts.update(logits, target, valid, threshold=0.5)
    metrics = counts.as_metrics()
    assert metrics["iou"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["dice"] == 1.0


def test_masked_loss_ignores_nodata_pixels() -> None:
    """Changing predictions at invalid pixels must not change the loss."""
    valid = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    first_logits = torch.tensor([[[[0.5, -12.0], [-0.5, 15.0]]]])
    second_logits = torch.tensor([[[[0.5, 40.0], [-0.5, -35.0]]]])
    first_loss, first_count = masked_binary_cross_entropy_sum(
        first_logits, target, valid, positive_weight=10.0
    )
    second_loss, second_count = masked_binary_cross_entropy_sum(
        second_logits, target, valid, positive_weight=10.0
    )
    assert first_count == second_count == 2
    assert torch.equal(first_loss, second_loss)


def test_training_cli_rejects_provider_specific_storage_options() -> None:
    """Keep storage-provider arguments out of the general training CLI."""
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            [
                "train",
                "--manifest",
                "snapshot/manifest.json",
                "--config",
                "experiment.toml",
                "--device",
                "cpu",
                "--s3-uri",
                "s3://bucket/runs",
            ]
        )
    assert error.value.code == 2


def test_bce_dice_loss_ignores_nodata_and_matches_convex_formula() -> None:
    """Verify nodata invariance, gradients, and exact convex BCE+Dice math."""
    valid = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    first_logits = torch.tensor([[[[0.6, -15.0], [-0.4, 20.0]]]], requires_grad=True)
    second_logits = torch.tensor([[[[0.6, 35.0], [-0.4, -25.0]]]], requires_grad=True)
    spec = BCEDiceLossSpec(positive_weight=1.0, dice_weight=0.5, smooth=1.0)

    first_loss, first_count = compute_segmentation_loss(
        first_logits, target, valid, loss_spec=spec
    )
    second_loss, second_count = compute_segmentation_loss(
        second_logits, target, valid, loss_spec=spec
    )
    assert first_count == second_count == 2
    assert torch.allclose(first_loss, second_loss)

    bce_sum, _ = masked_binary_cross_entropy_sum(
        first_logits, target, valid, positive_weight=1.0
    )
    dice_loss, _ = masked_soft_dice_loss(first_logits, target, valid, smooth=1.0)
    expected = 0.5 * (bce_sum / 2.0) + 0.5 * dice_loss
    assert torch.allclose(first_loss, expected)

    first_loss.backward()
    assert first_logits.grad is not None
    assert first_logits.grad[0, 0, 0, 1].item() == 0.0
    assert first_logits.grad[0, 0, 1, 1].item() == 0.0
    assert first_logits.grad[0, 0, 0, 0].item() != 0.0


def test_bce_dice_loss_handles_empty_valid_and_empty_foreground_batches() -> None:
    """Return zero on all-nodata batches and finite penalty on empty targets."""
    logits = torch.tensor([[[[1.5, -1.5], [0.2, -0.2]]]], requires_grad=True)
    target = torch.zeros_like(logits)
    all_invalid = torch.zeros_like(logits)
    all_valid = torch.ones_like(logits)
    spec = BCEDiceLossSpec(positive_weight=1.0, dice_weight=0.5)

    empty_loss, empty_count = compute_segmentation_loss(
        logits, target, all_invalid, loss_spec=spec
    )
    assert empty_count == 0
    assert empty_loss.item() == 0.0
    assert empty_loss.requires_grad

    bg_loss, bg_count = compute_segmentation_loss(
        logits, target, all_valid, loss_spec=spec
    )
    assert bg_count == 4
    assert torch.isfinite(bg_loss)
    assert bg_loss.item() > 0.0


def test_loss_accumulator_is_batch_size_invariant() -> None:
    """Micro-accumulated split loss matches regardless of batch partitioning."""
    torch.manual_seed(7)
    logits = torch.randn((4, 1, 6, 6))
    target = (torch.rand((4, 1, 6, 6)) > 0.7).float()
    valid = (torch.rand((4, 1, 6, 6)) > 0.15).float()

    for spec in (
        WeightedBCELossSpec(positive_weight=4.0),
        BCEDiceLossSpec(positive_weight=1.0, dice_weight=0.5),
    ):
        single_batch = LossAccumulator(spec)
        single_batch.update(logits, target, valid)

        split_batches = LossAccumulator(spec)
        for index in range(4):
            split_batches.update(
                logits[index : index + 1],
                target[index : index + 1],
                valid[index : index + 1],
            )
        assert single_batch.valid_count == split_batches.valid_count
        assert single_batch.mean_loss() == pytest.approx(
            split_batches.mean_loss(), rel=1e-6, abs=1e-6
        )


def test_bce_dice_and_augmentation_config_validation(tmp_path: Path) -> None:
    """Validate bce_dice defaults, augmentation ranges, and controlled TOMLs."""
    config_dir = Path(__file__).parents[1] / "configs" / "experiments"
    base_cfg = load_experiment_config(config_dir / "spacenet2-convnext-tiny-unet.toml")
    bce_dice_cfg = load_experiment_config(
        config_dir / "spacenet2-convnext-tiny-unet-bce-dice.toml"
    )
    aug_cfg = load_experiment_config(
        config_dir / "spacenet2-convnext-tiny-unet-bce-dice-aug.toml"
    )

    assert bce_dice_cfg["model"] == base_cfg["model"]
    assert aug_cfg["model"] == base_cfg["model"]
    assert bce_dice_cfg["experiment"]["seed"] == base_cfg["experiment"]["seed"]
    assert aug_cfg["experiment"]["seed"] == base_cfg["experiment"]["seed"]
    assert loss_spec_from_config(bce_dice_cfg["training"]) == BCEDiceLossSpec(
        positive_weight=1.0, dice_weight=0.5
    )
    assert augmentation_config_from_dataset(bce_dice_cfg["dataset"]) == (
        AugmentationConfig(geometric=True)
    )
    resolved_aug = augmentation_config_from_dataset(aug_cfg["dataset"])
    assert resolved_aug.geometric is True
    assert resolved_aug.photometric is True
    assert resolved_aug.scale is True

    # Default positive_weight=1.0 and dice_weight=0.5 when omitted for bce_dice
    minimal_source = (
        (config_dir / "spacenet2-convnext-tiny-unet-bce-dice.toml")
        .read_text(encoding="utf-8")
        .replace("positive_weight = 1.0\n", "")
        .replace("dice_weight = 0.5\n", "")
    )
    minimal_path = tmp_path / "minimal-bce-dice.toml"
    minimal_path.write_text(minimal_source, encoding="utf-8")
    minimal_cfg = load_experiment_config(minimal_path)
    assert loss_spec_from_config(minimal_cfg["training"]) == BCEDiceLossSpec(
        positive_weight=1.0, dice_weight=0.5
    )

    # Reject dice_weight on weighted_bce_with_logits
    bad_loss_path = tmp_path / "bad-loss.toml"
    bad_loss_path.write_text(
        (config_dir / "spacenet2-convnext-tiny-unet.toml").read_text(encoding="utf-8")
        + "\n",
        encoding="utf-8",
    )
    bad_loss_path.write_text(
        bad_loss_path.read_text(encoding="utf-8").replace(
            "positive_weight = 10.0", "positive_weight = 10.0\ndice_weight = 0.5"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dice_weight is only valid"):
        load_experiment_config(bad_loss_path)

    # Reject invalid scale bounds
    bad_scale_path = tmp_path / "bad-scale.toml"
    bad_scale_path.write_text(
        (config_dir / "spacenet2-convnext-tiny-unet-bce-dice-aug.toml")
        .read_text(encoding="utf-8")
        .replace("scale_max = 1.15", "scale_max = 0.5"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="scale_max must be at least"):
        load_experiment_config(bad_scale_path)


def test_photometric_augmentation_preserves_nodata_and_is_seeded() -> None:
    """Jitter only observed pixels and reproduce exact outputs under one seed."""
    image = torch.linspace(0.1, 0.9, steps=3 * 8 * 8).reshape(3, 8, 8)
    valid = torch.ones((1, 8, 8), dtype=torch.float32)
    valid[:, :, :2] = 0.0
    image[:, :, :2] = 0.0

    torch.manual_seed(123)
    first = apply_photometric_augmentation(
        image,
        valid,
        brightness_jitter=0.15,
        contrast_jitter=0.15,
        gamma_jitter=0.15,
        photometric_prob=1.0,
    )
    torch.manual_seed(123)
    second = apply_photometric_augmentation(
        image,
        valid,
        brightness_jitter=0.15,
        contrast_jitter=0.15,
        gamma_jitter=0.15,
        photometric_prob=1.0,
    )

    assert torch.equal(first, second)
    assert torch.equal(first[:, :, :2], torch.zeros((3, 8, 2)))
    assert not torch.equal(first[:, :, 2:], image[:, :, 2:])
    assert float(first.min().item()) >= 0.0
    assert float(first.max().item()) <= 1.0


def test_scale_augmentation_preserves_alignment_and_masks_padding() -> None:
    """Verify zoom-out padding becomes nodata and zoom-in preserves alignment."""
    # Image channel 0 encodes the exact binary square region in target.
    image = torch.zeros((3, 20, 20), dtype=torch.float32)
    target = torch.zeros((1, 20, 20), dtype=torch.float32)
    valid = torch.ones((1, 20, 20), dtype=torch.float32)
    image[:, 6:14, 6:14] = 1.0
    target[:, 6:14, 6:14] = 1.0

    # Zoom-out (scale = 0.8): padded border must have valid=0, target=0, image=0.
    torch.manual_seed(42)
    out_img, out_tgt, out_val = apply_scale_augmentation(
        image,
        target,
        valid,
        scale_min=0.8,
        scale_max=0.8,
        scale_prob=1.0,
    )
    assert out_img.shape == image.shape
    assert out_tgt.shape == target.shape
    assert out_val.shape == valid.shape
    assert float(out_val.sum().item()) == 16 * 16
    invalid = out_val[0] < 0.5
    assert torch.equal(out_img[:, invalid], torch.zeros_like(out_img[:, invalid]))
    assert torch.equal(out_tgt[:, invalid], torch.zeros_like(out_tgt[:, invalid]))
    assert set(out_tgt.unique().tolist()).issubset({0.0, 1.0})

    # Zoom-in (scale = 1.2): determinism under fixed seed & alignment of foreground.
    torch.manual_seed(99)
    zoom_img_a, zoom_tgt_a, zoom_val_a = apply_scale_augmentation(
        image,
        target,
        valid,
        scale_min=1.2,
        scale_max=1.2,
        scale_prob=1.0,
    )
    torch.manual_seed(99)
    zoom_img_b, zoom_tgt_b, zoom_val_b = apply_scale_augmentation(
        image,
        target,
        valid,
        scale_min=1.2,
        scale_max=1.2,
        scale_prob=1.0,
    )
    assert torch.equal(zoom_img_a, zoom_img_b)
    assert torch.equal(zoom_tgt_a, zoom_tgt_b)
    assert torch.equal(zoom_val_a, zoom_val_b)
    assert float(zoom_val_a.sum().item()) == 20 * 20
    # Foreground pixels in target must align with bright pixels in image.
    fg_pixels = zoom_tgt_a[0] >= 0.5
    if bool(fg_pixels.any().item()):
        assert float(zoom_img_a[0, fg_pixels].mean().item()) > 0.7

    # Antialiased zoom-out (20 -> 17) must not leak darkened nodata into valid pixels
    # and must keep nearest-exact target edges centered with bilinear imagery.
    uniform_image = torch.ones((3, 20, 20), dtype=torch.float32)
    edge_target = torch.zeros((1, 20, 20), dtype=torch.float32)
    edge_target[:, :, 4:] = 1.0
    partial_valid = torch.ones((1, 20, 20), dtype=torch.float32)
    partial_valid[:, :, :2] = 0.0
    uniform_image[:, :, :2] = 0.0
    torch.manual_seed(0)
    aa_img, _, aa_val = apply_scale_augmentation(
        uniform_image,
        edge_target,
        partial_valid,
        scale_min=0.85,
        scale_max=0.85,
        scale_prob=1.0,
    )
    valid_pixels = aa_val[0] >= 0.5
    assert bool(valid_pixels.any().item())
    # Every surviving valid pixel must remain undarkened (1.0, zero nodata bleed).
    assert torch.allclose(
        aa_img[:, valid_pixels], torch.ones_like(aa_img[:, valid_pixels]), atol=1e-4
    )
    # Check thin-edge alignment (20 -> 17) matches bilinear pixel centers:
    # column 3 of the 17-px scaled image maps to center 3.62 -> source col 4 (target=1).
    edge_img = torch.zeros((3, 20, 20), dtype=torch.float32)
    edge_img[:, :, 4:] = 1.0
    torch.manual_seed(0)
    e_img, e_tgt, e_val = apply_scale_augmentation(
        edge_img,
        edge_target,
        torch.ones((1, 20, 20), dtype=torch.float32),
        scale_min=0.85,
        scale_max=0.85,
        scale_prob=1.0,
    )
    active_cols = torch.nonzero(e_val[0, 10] >= 0.5, as_tuple=False).flatten()
    assert len(active_cols) == 17
    col3 = int(active_cols[3].item())
    assert e_img[0, 10, col3].item() > 0.5
    assert e_tgt[0, 10, col3].item() == 1.0


@pytest.mark.integration
def test_augmentations_are_train_only_and_bce_dice_smoke_run_succeeds(
    tmp_path: Path,
) -> None:
    """Confirm val/test ignore augmentations and bce_dice+aug trains cleanly."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    aug = AugmentationConfig(
        geometric=True,
        photometric=True,
        photometric_prob=1.0,
        scale=True,
        scale_prob=1.0,
    )
    val_ds = SpaceNetDataset(
        manifest_path, "validation", image_scale=2047.0, augmentation=aug
    )
    test_ds = SpaceNetDataset(
        manifest_path, "test", image_scale=2047.0, augmentation=aug
    )
    assert val_ds.augment is False
    assert test_ds.augment is False
    torch.manual_seed(1)
    first_val = val_ds[0]
    torch.manual_seed(2)
    second_val = val_ds[0]
    assert torch.equal(first_val[0], second_val[0])
    assert torch.equal(first_val[1], second_val[1])
    assert torch.equal(first_val[2], second_val[2])

    smoke_source = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    ).read_text(encoding="utf-8")
    bce_dice_smoke = (
        smoke_source.replace(
            'name = "spacenet2-unet-smoke"',
            'name = "spacenet2-unet-bce-dice-aug-smoke"',
        )
        .replace(
            "augment = true",
            "augment = true\nphotometric_augment = true\nscale_augment = true",
        )
        .replace(
            'loss = "weighted_bce_with_logits"',
            'loss = "bce_dice"\ndice_weight = 0.5',
        )
        .replace("positive_weight = 10.0", "positive_weight = 1.0")
    )
    config_path = tmp_path / "bce-dice-aug-smoke.toml"
    config_path.write_text(bce_dice_smoke, encoding="utf-8")

    run_dir = engine.train_model(
        manifest_path,
        config_path,
        device_name="cpu",
        runs_dir=tmp_path / "runs",
    )
    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["loss"] == "bce_dice"
    report, _ = evaluate_checkpoint(
        manifest_path,
        run_dir / "best_model.pt",
        device=torch.device("cpu"),
        split="validation",
    )
    assert report["metrics"]["loss"] >= 0.0


def test_resume_moves_rng_states_to_cpu_before_restoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure resuming calls .cpu() on DataLoader and CUDA RNG ByteTensors."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    source_config = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    config_path = tmp_path / "two-epoch-rng-smoke.toml"
    config_path.write_text(
        source_config.read_text(encoding="utf-8").replace("epochs = 1", "epochs = 2"),
        encoding="utf-8",
    )
    original_train_epoch = engine._train_epoch
    calls = 0

    def interrupt_second(*args: object, **kwargs: object) -> dict[str, float | int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("stop after epoch 1")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(engine, "_train_epoch", interrupt_second)
    runs_dir = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="stop after epoch 1"):
        engine.train_model(
            manifest_path, config_path, device_name="cpu", runs_dir=runs_dir
        )

    checkpoint_path = next(runs_dir.iterdir()) / "latest_checkpoint.pt"
    real_torch_load = engine.torch.load
    cpu_calls: list[str] = []

    class _TrackedState:
        def __init__(self, key: str, tensor: torch.Tensor) -> None:
            self._key = key
            self._tensor = tensor

        def cpu(self) -> torch.Tensor:
            cpu_calls.append(self._key)
            return self._tensor.cpu()

    def wrapped_load(*args: object, **kwargs: object) -> object:
        loaded = real_torch_load(*args, **kwargs)
        assert isinstance(loaded, dict)
        loaded["data_loader_rng_state"] = _TrackedState(
            "data_loader_rng_state", loaded["data_loader_rng_state"]
        )
        loaded["torch_rng_state"] = _TrackedState(
            "torch_rng_state", loaded["torch_rng_state"]
        )
        return loaded

    monkeypatch.setattr(engine, "_train_epoch", original_train_epoch)
    monkeypatch.setattr(engine.torch, "load", wrapped_load)
    engine.train_model(
        manifest_path,
        config_path,
        device_name="cpu",
        runs_dir=runs_dir,
        resume_checkpoint=checkpoint_path,
    )
    assert cpu_calls == ["data_loader_rng_state", "torch_rng_state"]
