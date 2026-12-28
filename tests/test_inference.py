"""Offline unit and real-data CPU tests for Canopy tiled GeoTIFF inference."""

from __future__ import annotations

import builtins
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.crs import CRS
from rasterio.transform import from_origin
from torch import Tensor, nn

from canopy.cli import build_parser
from canopy.inference.adapters import (
    BundleArtifactAdapter,
    LoadedInferenceArtifact,
    TrainingRunArtifactAdapter,
    export_inference_bundle,
    load_inference_artifact,
    package_bundle_archive,
)
from canopy.inference.config import (
    BUNDLE_CHECKSUMS_FILENAME,
    BUNDLE_CONFIG_FILENAME,
    BUNDLE_MODEL_CARD_FILENAME,
    BUNDLE_WEIGHTS_FILENAME,
    MASK_BUILDING_VALUE,
    MASK_NODATA_VALUE,
    ArtifactFormat,
    ArtifactProvenance,
    InferenceError,
    InferenceSettings,
    sha256_file,
    validate_inference_settings,
)
from canopy.inference.predictor import FootprintPredictor, predict_geotiff
from canopy.inference.tiling import build_blend_weights, compute_window_starts
from canopy.models.spec import UNetSpec
from canopy.models.unet import UNet
from canopy.training.run_artifacts import save_best_model

SMOKE_ARCHIVE = (
    Path(__file__).parent / "fixtures" / "spacenet2" / "paris-tiny" / "smoke-data.zip"
)


def _create_fake_training_run(
    run_dir: Path, *, base_channels: int = 4, bias: float = 0.0
) -> Path:
    """Create a minimal Canopy training run directory with deterministic UNet weights."""
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)
    model = UNet(in_channels=3, base_channels=base_channels)
    with torch.no_grad():
        if model.output.bias is not None:
            model.output.bias.fill_(bias)
    save_best_model(model, run_dir / "best_model.pt")
    resolved_config = {
        "schema_version": 1,
        "experiment": {"name": "spacenet2-unet-smoke", "seed": 42},
        "model": {"architecture": "unet", "base_channels": base_channels},
        "dataset": {
            "image_scale": 2047.0,
            "block_size_m": 5000.0,
            "batch_size": 1,
            "num_workers": 0,
            "augment": False,
        },
        "training": {
            "epochs": 1,
            "optimizer": "adamw",
            "loss": "weighted_bce_with_logits",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "positive_weight": 10.0,
            "threshold": 0.5,
            "checkpoint_interval": 1,
        },
    }
    (run_dir / "resolved-config.json").write_text(
        json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "experiment": "spacenet2-unet-smoke",
                "dataset_snapshot_id": "snap-smoke-test",
                "imagery_product": "PS-RGB",
                "git_revision": "deadbeef1234",
                "input_resolution": [650, 650],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "best_model.json").write_text(
        json.dumps({"epoch": 1, "validation": {"iou": 0.5}}, indent=2) + "\n",
        encoding="utf-8",
    )
    return run_dir


class _BrightPixelModel(nn.Module):
    """Deterministic pixel-wise model that flags bright RGB pixels as buildings."""

    def forward(self, inputs: Tensor) -> Tensor:
        mean_intensity = inputs.mean(dim=1, keepdim=True)
        return (mean_intensity - 0.5) * 12.0


class _SyntheticBrightAdapter:
    """Custom adapter verifying extensibility of InferenceArtifactAdapter."""

    def __init__(self, settings: InferenceSettings) -> None:
        self._settings = settings

    @property
    def format_name(self) -> ArtifactFormat:
        return ArtifactFormat.BUNDLE

    def can_load(self, artifact_path: Path) -> bool:
        return artifact_path.name == "synthetic-bright-model"

    def load(
        self, artifact_path: Path, *, device: torch.device
    ) -> LoadedInferenceArtifact:
        model = _BrightPixelModel().to(device)
        model.eval()
        return LoadedInferenceArtifact(
            model=model,
            settings=self._settings,
            provenance=ArtifactProvenance(
                artifact_format=ArtifactFormat.BUNDLE,
                artifact_path=artifact_path,
                weights_path=artifact_path,
                weights_sha256="0" * 64,
                experiment_name="synthetic-bright",
            ),
            device=device,
        )


def test_window_starts_and_blend_weights_cover_seam_cleanly() -> None:
    """Verify sliding-window geometry and border-preserving raised-cosine weights."""
    assert compute_window_starts(50, 64, 16) == (0,)
    assert compute_window_starts(160, 64, 16) == (0, 48, 96)

    border_weights = build_blend_weights(
        64,
        64,
        16,
        touches_top=True,
        touches_bottom=False,
        touches_left=True,
        touches_right=False,
    )
    assert border_weights[0, 0] == pytest.approx(1.0)
    assert border_weights[0, -1] < 0.05
    assert border_weights[-1, 0] < 0.05
    assert border_weights[32, 32] == pytest.approx(1.0)


def test_artifact_adapters_and_bundle_round_trip(tmp_path: Path) -> None:
    """Load both training runs and safetensors bundles with parity and integrity checks."""
    run_dir = _create_fake_training_run(tmp_path / "runs" / "20261224T000000Z-smoke")
    cpu = torch.device("cpu")

    assert TrainingRunArtifactAdapter().can_load(run_dir)
    assert TrainingRunArtifactAdapter().can_load(run_dir / "best_model.pt")
    assert not BundleArtifactAdapter().can_load(run_dir)

    from_run = load_inference_artifact(run_dir, device=cpu)
    assert from_run.provenance.artifact_format is ArtifactFormat.TRAINING_RUN
    assert from_run.provenance.dataset_snapshot_id == "snap-smoke-test"
    assert from_run.provenance.best_epoch == 1
    assert from_run.provenance.input_resolution == (650, 650)

    bundle_dir = tmp_path / "bundle"
    exported = export_inference_bundle(
        run_dir, bundle_dir, threshold=0.55, tile_size=512, overlap=32, min_area_m2=5.0
    )
    assert (bundle_dir / BUNDLE_CONFIG_FILENAME).is_file()
    assert (bundle_dir / BUNDLE_WEIGHTS_FILENAME).is_file()
    assert BundleArtifactAdapter().can_load(bundle_dir)
    assert BundleArtifactAdapter().can_load(exported.weights_path)

    from_bundle = load_inference_artifact(bundle_dir, device=cpu)
    assert from_bundle.provenance.artifact_format is ArtifactFormat.BUNDLE
    assert from_bundle.settings.threshold == pytest.approx(0.55)
    assert from_bundle.settings.tile_size == 512
    assert from_bundle.settings.overlap == 32
    assert from_bundle.settings.min_area_m2 == pytest.approx(5.0)
    assert from_bundle.provenance.dataset_snapshot_id == "snap-smoke-test"

    sample = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        run_logits = from_run.model(sample)
        bundle_logits = from_bundle.model(sample)
    assert torch.allclose(run_logits, bundle_logits, atol=1e-6)

    # Corrupting weights must trip the SHA-256 integrity check.
    exported.weights_path.write_bytes(exported.weights_path.read_bytes() + b"corrupt")
    with pytest.raises(InferenceError, match="checksum mismatch"):
        load_inference_artifact(bundle_dir, device=cpu)

    # Optimizer-bearing resume checkpoints must be rejected cleanly.
    torch.save(
        {"model_state_dict": {}, "optimizer_state_dict": {}},
        run_dir / "latest_checkpoint.pt",
    )
    with pytest.raises(InferenceError, match="resume checkpoint"):
        load_inference_artifact(run_dir / "latest_checkpoint.pt", device=cpu)

    empty_dir = tmp_path / "not-an-artifact"
    empty_dir.mkdir()
    with pytest.raises(InferenceError, match="Unrecognized inference artifact"):
        load_inference_artifact(empty_dir, device=cpu)


def test_tiled_inference_preserves_alignment_nodata_and_merges_seam_crossing_feature(
    tmp_path: Path,
) -> None:
    """Check CRS/transform alignment, nodata=255, seam merging, area_m2, and filtering."""
    height, width = 160, 160
    crs = CRS.from_epsg(32631)  # Paris UTM zone 31N, 1.0 m/px
    transform = from_origin(450000.0, 5410000.0, 1.0, 1.0)
    nodata_value = 65535

    data = np.full((3, height, width), 200, dtype=np.uint16)
    # 20 m x 40 m building crossing the x=64 window seam (cols 44..84, rows 60..80).
    data[:, 60:80, 44:84] = 1800
    # Tiny 2 m x 2 m speck (4 m^2) to verify min_area_m2 filtering.
    data[:, 12:14, 12:14] = 1800
    # Nodata block in bottom-right corner with sentinel value 65535.
    data[:, 130:160, 130:160] = nodata_value

    image_path = tmp_path / "synthetic-seam.tif"
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype="uint16",
        crs=crs,
        transform=transform,
        nodata=nodata_value,
    ) as dst:
        dst.write(data)

    marker_path = tmp_path / "synthetic-bright-model"
    marker_path.mkdir()
    settings = InferenceSettings(
        model=UNetSpec(base_channels=4),
        band_order=(1, 2, 3),
        image_scale=2047.0,
        threshold=0.5,
        tile_size=64,
        overlap=16,
        min_area_m2=10.0,
    )
    adapter = _SyntheticBrightAdapter(settings)

    result = predict_geotiff(
        image_path,
        marker_path,
        tmp_path / "out",
        device="cpu",
        save_probabilities=True,
        adapters=(adapter,),
    )
    assert result.window_count == 9
    assert result.feature_count == 1
    assert result.total_building_area_m2 == pytest.approx(800.0, abs=1.0)
    assert result.source_crs == "EPSG:32631"
    assert result.metric_crs == "EPSG:32631"
    assert result.probabilities_path is not None and result.probabilities_path.is_file()
    assert result.overlay_path.is_file()

    with rasterio.open(result.mask_path) as mask_src:
        assert mask_src.crs == crs
        assert mask_src.transform == transform
        assert mask_src.shape == (height, width)
        assert mask_src.nodata == MASK_NODATA_VALUE
        mask_arr = mask_src.read(1)
        assert np.all(mask_arr[60:80, 44:84] == MASK_BUILDING_VALUE)
        assert np.all(mask_arr[130:160, 130:160] == MASK_NODATA_VALUE)
        assert np.all(mask_arr[0:10, 0:10] == 0)

    with rasterio.open(result.probabilities_path) as prob_src:
        probs = prob_src.read(1)
        assert np.all(np.isnan(probs[130:160, 130:160]))
        assert float(np.nanmean(probs[60:80, 44:84])) > 0.9

    geojson = json.loads(result.footprints_path.read_text(encoding="utf-8"))
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"]["area_m2"] == pytest.approx(800.0, abs=1.0)
    assert feature["properties"]["pixel_count"] == 800
    assert feature["properties"]["mean_probability"] > 0.9
    # RFC 7946 coordinates must be lon/lat around Paris (~2.3 E, ~48.8 N).
    lon, lat = feature["geometry"]["coordinates"][0][0]
    assert 1.5 < lon < 3.5
    assert 48.0 < lat < 49.5


def test_cli_export_bundle_and_infer_real_spacenet_tile_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise canopy export-bundle and canopy infer on a real SpaceNet 2 Paris tile."""
    extract_dir = tmp_path / "fixture"
    with zipfile.ZipFile(SMOKE_ARCHIVE) as archive:
        archive.extractall(extract_dir)
    paris_tile = min((extract_dir / "PS-RGB").glob("*.tif"))

    run_dir = _create_fake_training_run(
        tmp_path / "runs" / "20261224T000001Z-paris-smoke",
        base_channels=4,
        bias=0.3,
    )
    bundle_dir = tmp_path / "exported-bundle"

    parser = build_parser()
    export_args = parser.parse_args(
        [
            "export-bundle",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(bundle_dir),
            "--tile-size",
            "320",
            "--overlap",
            "32",
        ]
    )
    assert export_args.handler(export_args) == 0
    assert "Exported inference bundle" in capsys.readouterr().out

    out_bundle = tmp_path / "infer-from-bundle"
    infer_bundle_args = parser.parse_args(
        [
            "infer",
            "--image",
            str(paris_tile),
            "--artifact",
            str(bundle_dir),
            "--output-dir",
            str(out_bundle),
            "--device",
            "cpu",
            "--save-probabilities",
        ]
    )
    assert infer_bundle_args.handler(infer_bundle_args) == 0
    stdout = capsys.readouterr().out
    assert "Artifact (bundle)" in stdout
    assert (out_bundle / "mask.tif").is_file()
    assert (out_bundle / "probabilities.tif").is_file()
    assert (out_bundle / "footprints.geojson").is_file()
    assert (out_bundle / "quicklook-overlay.png").is_file()
    assert (out_bundle / "inference-metadata.json").is_file()

    # Running directly from the training run with matching tile settings yields identical masks.
    out_run = tmp_path / "infer-from-run"
    predictor = FootprintPredictor.from_artifact(run_dir, device="cpu")
    run_result = predictor.predict_geotiff(
        paris_tile,
        out_run,
        tile_size=320,
        overlap=32,
    )

    with (
        rasterio.open(paris_tile) as src,
        rasterio.open(out_bundle / "mask.tif") as bundle_mask,
        rasterio.open(run_result.mask_path) as run_mask,
    ):
        assert bundle_mask.crs == src.crs
        assert bundle_mask.transform == src.transform
        assert bundle_mask.shape == src.shape
        arr_bundle = bundle_mask.read(1)
        arr_run = run_mask.read(1)
        assert np.array_equal(arr_bundle, arr_run)
        nodata_pixels = src.dataset_mask() == 0
        if np.any(nodata_pixels):
            assert np.all(arr_bundle[nodata_pixels] == MASK_NODATA_VALUE)

    metadata = json.loads((out_bundle / "inference-metadata.json").read_text("utf-8"))
    assert metadata["source_crs"] == "EPSG:4326"
    assert metadata["metric_crs"] == "EPSG:32631"
    assert metadata["output_geojson_crs"] == "EPSG:4326"
    assert metadata["summary"]["window_count"] == 9


def test_strict_input_validation_and_missing_inference_extra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fail fast on missing CRS, wrong band count, and missing inference extra."""
    run_dir = _create_fake_training_run(tmp_path / "runs" / "20261224T000002Z-smoke")
    predictor = FootprintPredictor.from_artifact(run_dir, device="cpu")

    no_crs_tif = tmp_path / "no-crs.tif"
    with rasterio.open(
        no_crs_tif,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=3,
        dtype="uint8",
        transform=from_origin(0.0, 32.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.zeros((3, 32, 32), dtype=np.uint8))

    with pytest.raises(InferenceError, match="no coordinate reference system"):
        predictor.predict_geotiff(no_crs_tif, tmp_path / "out-nocrs")

    four_band_tif = tmp_path / "four-band.tif"
    with rasterio.open(
        four_band_tif,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=4,
        dtype="uint8",
        crs=CRS.from_epsg(32631),
        transform=from_origin(450000.0, 5410000.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.zeros((4, 32, 32), dtype=np.uint8))

    with pytest.raises(InferenceError, match="strictly requires 3 bands"):
        predictor.predict_geotiff(four_band_tif, tmp_path / "out-4band")

    # Missing inference extra should return exit code 2 with an actionable uv command.
    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "canopy.inference.predictor":
            raise ModuleNotFoundError(
                "No module named 'safetensors'", name="safetensors"
            )
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    parser = build_parser()
    args = parser.parse_args(
        [
            "infer",
            "--image",
            str(four_band_tif),
            "--artifact",
            str(run_dir),
            "--output-dir",
            str(tmp_path / "out-missing"),
        ]
    )
    assert args.handler(args) == 2
    assert "uv sync --locked --extra inference" in capsys.readouterr().err


def test_inference_validation_rejects_non_finite_and_non_rgb_settings() -> None:
    """Reject NaN/inf numeric settings and non-3-band channel contracts."""
    base = InferenceSettings(
        model=UNetSpec(base_channels=4),
        band_order=(1, 2, 3),
        image_scale=2047.0,
        threshold=0.5,
    )
    validate_inference_settings(base)

    for bad_scale in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(InferenceError, match="image_scale"):
            validate_inference_settings(
                InferenceSettings(
                    model=base.model,
                    band_order=(1, 2, 3),
                    image_scale=bad_scale,
                    threshold=0.5,
                )
            )

    for bad_threshold in (float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(InferenceError, match="threshold"):
            validate_inference_settings(
                InferenceSettings(
                    model=base.model,
                    band_order=(1, 2, 3),
                    image_scale=2047.0,
                    threshold=bad_threshold,
                )
            )

    for bad_area in (float("nan"), float("inf"), -5.0):
        with pytest.raises(InferenceError, match="min_area_m2"):
            validate_inference_settings(
                InferenceSettings(
                    model=base.model,
                    band_order=(1, 2, 3),
                    image_scale=2047.0,
                    threshold=0.5,
                    min_area_m2=bad_area,
                )
            )

    with pytest.raises(InferenceError, match="3-band RGB"):
        validate_inference_settings(
            InferenceSettings(
                model=UNetSpec(base_channels=4, in_channels=4),
                band_order=(1, 2, 3, 4),
                image_scale=2047.0,
                threshold=0.5,
            )
        )


def test_web_mercator_area_uses_local_utm_and_rerun_clears_stale_probabilities(
    tmp_path: Path,
) -> None:
    """Measure EPSG:3857 roofs in local UTM and remove stale probabilities on rerun."""
    from rasterio.warp import transform as warp_coords

    # Place a 20x20 pixel patch in EPSG:3857 near Paris (48.8566 N, 2.3522 E).
    # At 48.8566 N, 1 Web Mercator metre is cos(48.8566 deg) ~= 0.65795 ground metres,
    # so 20x20 map metres corresponds to ~173 m^2 on the ground, NOT 400 m^2.
    xs, ys = warp_coords("EPSG:4326", "EPSG:3857", [2.3522], [48.8566])
    origin_x, origin_y = float(xs[0]), float(ys[0])
    crs_3857 = CRS.from_epsg(3857)
    transform = from_origin(origin_x, origin_y, 1.0, 1.0)

    data = np.full((3, 64, 64), 200, dtype=np.uint16)
    data[:, 20:40, 20:40] = 1800
    image_path = tmp_path / "paris-3857.tif"
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=3,
        dtype="uint16",
        crs=crs_3857,
        transform=transform,
    ) as dst:
        dst.write(data)

    marker = tmp_path / "synthetic-bright-model"
    marker.mkdir()
    settings = InferenceSettings(
        model=UNetSpec(base_channels=4),
        band_order=(1, 2, 3),
        image_scale=2047.0,
        threshold=0.5,
        tile_size=64,
        overlap=0,
        min_area_m2=0.0,
    )
    adapter = _SyntheticBrightAdapter(settings)
    out_dir = tmp_path / "shared-out"

    first = predict_geotiff(
        image_path,
        marker,
        out_dir,
        device="cpu",
        save_probabilities=True,
        adapters=(adapter,),
    )
    assert first.source_crs == "EPSG:3857"
    assert first.metric_crs == "EPSG:32631"
    assert first.feature_count == 1
    assert 160.0 < first.total_building_area_m2 < 185.0
    assert (out_dir / "probabilities.tif").is_file()

    # Re-running into the same output_dir without save_probabilities removes the stale file.
    second = predict_geotiff(
        image_path,
        marker,
        out_dir,
        device="cpu",
        save_probabilities=False,
        adapters=(adapter,),
    )
    assert second.probabilities_path is None
    assert not (out_dir / "probabilities.tif").exists()

    # Refusing to overwrite/delete an input image sharing an output filename protects source data.
    colliding_input = tmp_path / "collide" / "probabilities.tif"
    colliding_input.parent.mkdir()
    colliding_input.write_bytes(image_path.read_bytes())
    with pytest.raises(InferenceError, match="separate --output-dir"):
        predict_geotiff(
            colliding_input,
            marker,
            colliding_input.parent,
            device="cpu",
            save_probabilities=False,
            adapters=(adapter,),
        )
    assert colliding_input.is_file()


def test_export_bundle_with_model_card_notices_and_deterministic_archive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify release bundle packaging, determinism, checksums, and error guards."""
    run_dir = _create_fake_training_run(
        tmp_path / "runs" / "20261228T000000Z-release-smoke",
        base_channels=4,
    )
    model_card = tmp_path / "source-card.md"
    model_card.write_text("# Model Card\nTest card.\n", encoding="utf-8")
    license_file = tmp_path / "LICENSE-WEIGHTS.txt"
    license_file.write_text("CC BY-SA 4.0\n", encoding="utf-8")
    notices_file = tmp_path / "THIRD_PARTY_NOTICES.md"
    notices_file.write_text("SpaceNet 2 & torchvision notices.\n", encoding="utf-8")

    bundle_dir = tmp_path / "canopy-test-bundle-v1"
    archive_path = tmp_path / "release" / "canopy-test-bundle-v1.tar.gz"
    parser = build_parser()
    args = parser.parse_args(
        [
            "export-bundle",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(bundle_dir),
            "--threshold",
            "0.45",
            "--model-card",
            str(model_card),
            "--notice-file",
            str(license_file),
            "--notice-file",
            str(notices_file),
            "--archive",
            str(archive_path),
        ]
    )
    assert args.handler(args) == 0
    stdout = capsys.readouterr().out
    assert "Model card:" in stdout
    assert "Archive:" in stdout
    assert "Checksums:" in stdout

    assert (bundle_dir / BUNDLE_MODEL_CARD_FILENAME).read_text(
        encoding="utf-8"
    ) == "# Model Card\nTest card.\n"
    assert (bundle_dir / "LICENSE-WEIGHTS.txt").is_file()
    assert (bundle_dir / "THIRD_PARTY_NOTICES.md").is_file()
    assert archive_path.is_file()

    checksum_path = archive_path.parent / BUNDLE_CHECKSUMS_FILENAME
    assert checksum_path.is_file()
    expected_digest = sha256_file(archive_path)
    assert (
        checksum_path.read_text(encoding="utf-8")
        == f"{expected_digest}  {archive_path.name}\n"
    )

    # Re-packaging identical contents produces a byte-identical archive.
    second_archive = tmp_path / "release-repeat" / "canopy-test-bundle-v1.tar.gz"
    second_packaged = package_bundle_archive(bundle_dir, second_archive)
    assert second_packaged.archive_sha256 == expected_digest
    assert second_packaged.members == (
        "canopy-test-bundle-v1/LICENSE-WEIGHTS.txt",
        "canopy-test-bundle-v1/MODEL_CARD.md",
        "canopy-test-bundle-v1/THIRD_PARTY_NOTICES.md",
        "canopy-test-bundle-v1/inference-config.json",
        "canopy-test-bundle-v1/model.safetensors",
    )

    # Extracting the archive into a clean directory loads cleanly with exact parity.
    extracted_root = tmp_path / "clean-extract"
    with tarfile.open(archive_path, mode="r:gz") as tar:
        tar.extractall(extracted_root, filter="data")
    extracted_bundle = extracted_root / "canopy-test-bundle-v1"
    from_run = load_inference_artifact(run_dir, device=torch.device("cpu"))
    from_extracted = load_inference_artifact(
        extracted_bundle, device=torch.device("cpu")
    )
    assert from_extracted.settings.threshold == pytest.approx(0.45)
    sample = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(
            from_run.model(sample), from_extracted.model(sample), atol=1e-6
        )

    # Validation guards: --checksum-file requires --archive, bad extension, nested output, collisions, corrupt weights.
    bad_cli = parser.parse_args(
        [
            "export-bundle",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(tmp_path / "bundle-no-archive"),
            "--checksum-file",
            str(tmp_path / "SHA256SUMS.txt"),
        ]
    )
    assert bad_cli.handler(bad_cli) == 2
    assert "--checksum-file requires --archive" in capsys.readouterr().err

    with pytest.raises(InferenceError, match=r"\.tar\.gz"):
        package_bundle_archive(bundle_dir, tmp_path / "bundle.zip")

    with pytest.raises(InferenceError, match="must not lie inside bundle directory"):
        package_bundle_archive(bundle_dir, bundle_dir / "nested.tar.gz")

    # Equal --archive and --checksum-file must fail before overwriting the archive.
    same_output = tmp_path / "same.tar.gz"
    with pytest.raises(InferenceError, match="must differ from archive path"):
        package_bundle_archive(bundle_dir, same_output, checksum_path=same_output)
    assert not same_output.exists()

    # Exporting into the training run directory must be rejected.
    with pytest.raises(InferenceError, match="training run directory"):
        export_inference_bundle(run_dir, run_dir)

    # Hidden notice files must be rejected upfront rather than silently dropped.
    hidden_notice = tmp_path / ".LICENSE"
    hidden_notice.write_text("hidden\n", encoding="utf-8")
    with pytest.raises(InferenceError, match="must not be hidden"):
        export_inference_bundle(
            run_dir,
            tmp_path / "bundle-hidden-notice",
            notice_paths=(hidden_notice,),
        )

    # Re-exporting into a reused directory with --archive must only archive explicit exports.
    reused_dir = tmp_path / "reused-bundle"
    reused_dir.mkdir()
    (reused_dir / "stale-old-file.txt").write_text("stale\n", encoding="utf-8")
    reused_archive = tmp_path / "reused-out" / "reused.tar.gz"
    reuse_args = parser.parse_args(
        [
            "export-bundle",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(reused_dir),
            "--archive",
            str(reused_archive),
        ]
    )
    assert reuse_args.handler(reuse_args) == 0
    with tarfile.open(reused_archive, mode="r:gz") as tar:
        assert sorted(tar.getnames()) == [
            "reused-bundle/inference-config.json",
            "reused-bundle/model.safetensors",
        ]

    # Standalone package_bundle_archive rejects symlinks and checkpoint files in bundle_dir.
    secret_file = tmp_path / "outside-secret.txt"
    secret_file.write_text("private\n", encoding="utf-8")
    symlink_notice = bundle_dir / "NOTICE.txt"
    symlink_notice.symlink_to(secret_file)
    with pytest.raises(InferenceError, match="symbolic link"):
        package_bundle_archive(bundle_dir, tmp_path / "symlink.tar.gz")
    symlink_notice.unlink()

    stray_ckpt = bundle_dir / "latest_checkpoint.pt"
    stray_ckpt.write_bytes(b"ckpt")
    with pytest.raises(InferenceError, match="unsupported/checkpoint file"):
        package_bundle_archive(bundle_dir, tmp_path / "ckpt.tar.gz")
    stray_ckpt.unlink()

    reserved_collision = tmp_path / BUNDLE_MODEL_CARD_FILENAME
    reserved_collision.write_text("collision\n", encoding="utf-8")
    with pytest.raises(InferenceError, match="conflicts with a reserved bundle file"):
        export_inference_bundle(
            run_dir,
            tmp_path / "bundle-collision",
            notice_paths=(reserved_collision,),
        )

    with pytest.raises(InferenceError, match="Duplicate notice filename"):
        export_inference_bundle(
            run_dir,
            tmp_path / "bundle-dup",
            notice_paths=(license_file, license_file),
        )

    (bundle_dir / BUNDLE_WEIGHTS_FILENAME).write_bytes(b"corrupted")
    with pytest.raises(InferenceError, match="checksum mismatch"):
        package_bundle_archive(bundle_dir, tmp_path / "corrupt.tar.gz")
