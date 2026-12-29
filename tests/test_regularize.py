"""Offline unit tests for metric-UTM polygon regularization and CLI wiring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from shapely.affinity import rotate
from shapely.geometry import LinearRing, MultiPolygon, Polygon, mapping, shape
from torch import Tensor, nn

from canopy.cli import build_parser
from canopy.inference.adapters import (
    LoadedInferenceArtifact,
    export_inference_bundle,
    load_inference_artifact,
)
from canopy.inference.config import (
    ArtifactFormat,
    ArtifactProvenance,
    InferenceError,
    InferenceSettings,
    parse_bundle_config,
    resolve_regularization_override,
)
from canopy.inference.predictor import predict_geotiff
from canopy.inference.regularize import (
    DEFAULT_SIMPLIFY_TOLERANCE_M,
    PolygonRegularizationConfig,
    RegularizationOutcome,
    regularize_metric_geometry,
)
from canopy.inference.vectorize import polygonize_mask
from canopy.models.spec import UNetSpec
from canopy.models.unet import UNet
from canopy.training.run_artifacts import save_best_model


def _rasterize_and_extract_utm_polygon(
    polygon: Polygon,
    *,
    pixel_size_m: float = 0.3,
    padding_m: float = 6.0,
) -> tuple[dict[str, object], np.ndarray, rasterio.Affine]:
    """Rasterize a metric UTM polygon onto a 0.3 m/px grid and extract raw shape."""
    minx, miny, maxx, maxy = polygon.bounds
    origin_x = math.floor(minx - padding_m)
    origin_y = math.ceil(maxy + padding_m)
    width = math.ceil((maxx + padding_m - origin_x) / pixel_size_m)
    height = math.ceil((origin_y - (miny - padding_m)) / pixel_size_m)
    transform = from_origin(origin_x, origin_y, pixel_size_m, pixel_size_m)
    mask = rasterize(
        [(mapping(polygon), 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    extracted = [
        geom
        for geom, value in shapes(
            mask, mask=mask == 1, connectivity=8, transform=transform
        )
        if int(value) == 1
    ]
    assert len(extracted) == 1
    return extracted[0], mask, transform


def _ring_vertex_count(geom_dict: dict[str, object]) -> int:
    """Return total unique vertices across exterior and interior rings."""
    poly = shape(geom_dict)
    assert isinstance(poly, Polygon)
    total = len(poly.exterior.coords) - 1
    for hole in poly.interiors:
        total += len(hole.coords) - 1
    return total


def _polygon_iou(first: Polygon, second: Polygon) -> float:
    inter = first.intersection(second).area
    union = first.union(second).area
    return inter / union if union > 0.0 else 0.0


def test_regularize_rotated_rectilinear_roof_removes_staircasing() -> None:
    """A 37-degree rotated building rasterized at 0.3 m/px snaps to a crisp 4-corner roof."""
    true_rect = rotate(
        Polygon(
            [
                (450010.0, 5410010.0),
                (450034.0, 5410010.0),
                (450034.0, 5410024.0),
                (450010.0, 5410024.0),
            ]
        ),
        37.0,
        origin="centroid",
    )
    raw_geom, _, _ = _rasterize_and_extract_utm_polygon(true_rect, pixel_size_m=0.3)
    raw_vertices = _ring_vertex_count(raw_geom)
    assert raw_vertices > 80

    config = PolygonRegularizationConfig(simplify_tolerance_m=0.5)
    result = regularize_metric_geometry(raw_geom, config)
    reg_poly = shape(result.geometry)

    assert result.outcome is RegularizationOutcome.ORTHOGONALIZED
    assert result.dominant_angle_deg == pytest.approx(37.0, abs=1.5)
    assert isinstance(reg_poly, Polygon)
    assert reg_poly.is_valid
    assert reg_poly.exterior.is_ccw
    assert _ring_vertex_count(result.geometry) == 4
    assert _polygon_iou(reg_poly, true_rect) > 0.96
    assert abs(reg_poly.area - true_rect.area) / true_rect.area < 0.03


def test_regularize_axis_aligned_l_shape_with_courtyard_hole() -> None:
    """Preserve interior courtyard rings, RFC 7946 winding, and accurate net roof area."""
    exterior = [
        (450000.0, 5410000.0),
        (450030.0, 5410000.0),
        (450030.0, 5410028.0),
        (450000.0, 5410028.0),
    ]
    courtyard = [
        (450009.0, 5410008.0),
        (450021.0, 5410008.0),
        (450021.0, 5410020.0),
        (450009.0, 5410020.0),
    ]
    rotated_block = rotate(Polygon(exterior, [courtyard]), 24.0, origin="centroid")
    raw_geom, _, _ = _rasterize_and_extract_utm_polygon(rotated_block, pixel_size_m=0.3)

    result = regularize_metric_geometry(raw_geom, PolygonRegularizationConfig())
    reg_poly = shape(result.geometry)

    assert result.outcome is RegularizationOutcome.ORTHOGONALIZED
    assert isinstance(reg_poly, Polygon)
    assert reg_poly.is_valid
    assert len(reg_poly.interiors) == 1
    assert reg_poly.exterior.is_ccw
    assert not LinearRing(reg_poly.interiors[0]).is_ccw
    assert _ring_vertex_count(result.geometry) == 8
    assert _polygon_iou(reg_poly, rotated_block) > 0.95
    assert abs(reg_poly.area - rotated_block.area) / rotated_block.area < 0.03


def test_regularize_preserves_diagonal_wing_on_rectilinear_building() -> None:
    """Edges angled beyond angle_snap_tolerance_deg remain diagonal instead of staircasing."""
    chamfered = Polygon(
        [
            (450000.0, 5410000.0),
            (450024.0, 5410000.0),
            (450024.0, 5410012.0),
            (450016.0, 5410020.0),  # 45-degree chamfered corner (~11.3 m)
            (450000.0, 5410020.0),
        ]
    )
    raw_geom, _, _ = _rasterize_and_extract_utm_polygon(chamfered, pixel_size_m=0.3)

    result = regularize_metric_geometry(raw_geom, PolygonRegularizationConfig())
    reg_poly = shape(result.geometry)

    assert result.outcome is RegularizationOutcome.ORTHOGONALIZED
    assert isinstance(reg_poly, Polygon)
    assert reg_poly.is_valid
    assert _ring_vertex_count(result.geometry) == 5
    assert _polygon_iou(reg_poly, chamfered) > 0.96


def test_regularize_circular_dome_falls_back_gracefully_without_squaring() -> None:
    """Circular dome roofs (like AOI_3_Paris_img997) keep smooth simplified outlines."""
    center_x, center_y, radius_m = 450050.0, 5410050.0, 15.0
    angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    dome = Polygon(
        [
            (center_x + radius_m * math.cos(a), center_y + radius_m * math.sin(a))
            for a in angles
        ]
    )
    raw_geom, _, _ = _rasterize_and_extract_utm_polygon(dome, pixel_size_m=0.3)
    raw_vertices = _ring_vertex_count(raw_geom)

    result = regularize_metric_geometry(raw_geom, PolygonRegularizationConfig())
    reg_poly = shape(result.geometry)

    assert result.outcome is RegularizationOutcome.SIMPLIFIED
    assert result.dominant_angle_deg is None
    assert isinstance(reg_poly, Polygon)
    assert reg_poly.is_valid
    assert reg_poly.exterior.is_ccw
    # Must stay circular rather than snapping to a 4-vertex box.
    reg_vertices = _ring_vertex_count(result.geometry)
    assert 8 <= reg_vertices < raw_vertices / 4
    circularity = (4.0 * math.pi * reg_poly.area) / (reg_poly.length**2)
    assert circularity > 0.90
    assert _polygon_iou(reg_poly, dome) > 0.94
    assert abs(reg_poly.area - dome.area) / dome.area < 0.04


def test_regularize_prevents_self_intersections_on_invalid_and_pinched_inputs() -> None:
    """Self-intersecting bowtie inputs and narrow pinched corridors always output valid polygons."""
    # Bowtie with unequal lobes: invalid raw geometry repaired before regularization.
    bowtie = {
        "type": "Polygon",
        "coordinates": [
            [
                [450000.0, 5410000.0],
                [450020.0, 5410000.0],
                [450020.0, 5410020.0],
                [450000.0, 5410005.0],
                [449995.0, 5410010.0],
                [449995.0, 5410000.0],
                [450000.0, 5410000.0],
            ]
        ],
    }
    res_bowtie = regularize_metric_geometry(bowtie, PolygonRegularizationConfig())
    poly_bowtie = shape(res_bowtie.geometry)
    assert poly_bowtie.is_valid
    assert poly_bowtie.area > 0.0

    # Pinched U-shape with a very narrow 0.4 m waist that could self-intersect if
    # naively snapped with a large tolerance.
    pinched = Polygon(
        [
            (450000.0, 5410000.0),
            (450012.0, 5410000.0),
            (450012.0, 5410006.0),
            (450006.2, 5410006.0),
            (450006.2, 5410009.0),
            (450012.0, 5410009.0),
            (450012.0, 5410015.0),
            (450000.0, 5410015.0),
            (450000.0, 5410009.0),
            (450005.8, 5410009.0),
            (450005.8, 5410006.0),
            (450000.0, 5410006.0),
        ]
    )
    res_pinched = regularize_metric_geometry(
        mapping(pinched), PolygonRegularizationConfig(simplify_tolerance_m=0.8)
    )
    poly_pinched = shape(res_pinched.geometry)
    assert poly_pinched.is_valid
    assert poly_pinched.area > 0.0


def test_regularize_preserves_all_parts_of_corner_touching_8_connected_roofs() -> None:
    """Two roofs touching at a single pixel corner must both survive repair as a MultiPolygon."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Two rectangular buildings touching diagonally at exactly one pixel corner (50, 50).
    mask[20:50, 20:50] = 1  # 30x30 px = 9x9 m = 81 m^2
    mask[50:74, 50:74] = 1  # 24x24 px = 7.2x7.2 m = 51.84 m^2
    transform = from_origin(450000.0, 5410100.0, 0.3, 0.3)
    probs = np.where(mask == 1, 0.9, 0.05).astype(np.float32)

    extracted = [
        geom
        for geom, val in shapes(
            mask, mask=mask == 1, connectivity=8, transform=transform
        )
        if int(val) == 1
    ]
    # rasterio connectivity=8 traces corner-touching roofs as a single self-touching Polygon.
    assert len(extracted) == 1
    assert not shape(extracted[0]).is_valid

    reg = regularize_metric_geometry(extracted[0], PolygonRegularizationConfig())
    reg_geom = shape(reg.geometry)
    assert reg_geom.is_valid
    assert isinstance(reg_geom, MultiPolygon)
    assert len(reg_geom.geoms) == 2
    expected_area = (30 * 0.3) ** 2 + (24 * 0.3) ** 2
    assert reg_geom.area == pytest.approx(expected_area, rel=0.02)

    # Also verify full polygonize_mask preserves both parts and accurate combined area_m2.
    vec = polygonize_mask(
        mask,
        probs,
        transform=transform,
        source_crs=CRS.from_epsg(32631),
        regularization=PolygonRegularizationConfig(),
    )
    assert vec.feature_count == 1
    assert vec.total_area_m2 == pytest.approx(expected_area, rel=0.02)
    feature = vec.feature_collection["features"][0]
    assert isinstance(feature, dict)
    geom_wgs84 = shape(feature["geometry"])
    assert geom_wgs84.is_valid
    assert isinstance(geom_wgs84, MultiPolygon)
    assert len(geom_wgs84.geoms) == 2


def test_export_bundle_round_trips_full_regularization_config(tmp_path: Path) -> None:
    """Exporting a bundle with custom PolygonRegularizationConfig preserves all six fields."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    save_best_model(UNet(in_channels=3, base_channels=4), run_dir / "best_model.pt")
    (run_dir / "resolved-config.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": {"name": "reg-roundtrip", "seed": 42},
                "model": {"architecture": "unet", "base_channels": 4},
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
        ),
        encoding="utf-8",
    )
    custom = PolygonRegularizationConfig(
        simplify_tolerance_m=0.35,
        angle_snap_tolerance_deg=18.0,
        min_rectilinear_concentration=0.55,
        min_rectilinear_perimeter_fraction=0.72,
        min_fidelity_iou=0.92,
        max_area_drift_fraction=0.12,
    )
    bundle_dir = tmp_path / "bundle-custom-reg"
    export_inference_bundle(run_dir, bundle_dir, regularization=custom)
    loaded = load_inference_artifact(bundle_dir, device=torch.device("cpu"))
    assert loaded.settings.regularization == custom


def test_regularization_config_validation_and_boundary_overrides() -> None:
    """Reject invalid tolerances and prevent silent no-ops when regularization is disabled."""
    with pytest.raises(ValueError, match="simplify_tolerance_m"):
        PolygonRegularizationConfig(simplify_tolerance_m=0.0)
    with pytest.raises(ValueError, match="simplify_tolerance_m"):
        PolygonRegularizationConfig(simplify_tolerance_m=float("nan"))
    with pytest.raises(ValueError, match="angle_snap_tolerance_deg"):
        PolygonRegularizationConfig(angle_snap_tolerance_deg=45.0)
    with pytest.raises(ValueError, match="min_rectilinear_concentration"):
        PolygonRegularizationConfig(min_rectilinear_concentration=1.2)
    with pytest.raises(ValueError, match="min_fidelity_iou"):
        PolygonRegularizationConfig(min_fidelity_iou=-0.1)
    with pytest.raises(ValueError, match="max_area_drift_fraction"):
        PolygonRegularizationConfig(max_area_drift_fraction=0.0)

    # Boundary override resolution: disabled + tolerance fails fast.
    with pytest.raises(InferenceError, match="requires polygon regularization"):
        resolve_regularization_override(
            None, regularize_polygons=None, regularize_tolerance_m=0.4
        )
    with pytest.raises(InferenceError, match="requires polygon regularization"):
        resolve_regularization_override(
            PolygonRegularizationConfig(0.5),
            regularize_polygons=False,
            regularize_tolerance_m=0.4,
        )

    enabled = resolve_regularization_override(
        None, regularize_polygons=True, regularize_tolerance_m=None
    )
    assert enabled == PolygonRegularizationConfig(
        simplify_tolerance_m=DEFAULT_SIMPLIFY_TOLERANCE_M
    )
    overridden = resolve_regularization_override(
        enabled, regularize_polygons=None, regularize_tolerance_m=0.75
    )
    assert overridden is not None
    assert overridden.simplify_tolerance_m == pytest.approx(0.75)
    assert (
        resolve_regularization_override(
            enabled, regularize_polygons=False, regularize_tolerance_m=None
        )
        is None
    )

    # Existing v0.7.0 bundle config omitting regularization keys defaults to disabled.
    legacy_bundle = {
        "schema_version": 1,
        "weights_file": "model.safetensors",
        "model": {"architecture": "unet", "base_channels": 4},
        "preprocessing": {"band_order": [1, 2, 3], "image_scale": 2047.0},
        "inference": {"threshold": 0.45, "tile_size": 650, "overlap": 64},
    }
    parsed, _ = parse_bundle_config(
        legacy_bundle, source_path=Path("inference-config.json")
    )
    assert parsed.regularization is None


def test_polygonize_mask_regularization_in_geographic_crs_preserves_area_and_validity() -> (
    None
):
    """polygonize_mask regularizes in local UTM and emits valid RFC 7946 EPSG:4326 GeoJSON."""
    true_rect = rotate(
        Polygon(
            [
                (450010.0, 5410010.0),
                (450030.0, 5410010.0),
                (450030.0, 5410022.0),
                (450010.0, 5410022.0),
            ]
        ),
        30.0,
        origin="centroid",
    )
    _, mask, transform = _rasterize_and_extract_utm_polygon(true_rect, pixel_size_m=0.3)
    probs = np.where(mask == 1, 0.92, 0.05).astype(np.float32)
    utm_crs = CRS.from_epsg(32631)

    raw_vec = polygonize_mask(
        mask, probs, transform=transform, source_crs=utm_crs, regularization=None
    )
    reg_vec = polygonize_mask(
        mask,
        probs,
        transform=transform,
        source_crs=utm_crs,
        regularization=PolygonRegularizationConfig(simplify_tolerance_m=0.5),
    )

    assert not raw_vec.regularized
    assert reg_vec.regularized
    assert reg_vec.feature_count == 1
    assert reg_vec.orthogonalized_count == 1
    assert reg_vec.simplified_only_count == 0
    assert reg_vec.total_area_m2 == pytest.approx(true_rect.area, rel=0.03)

    raw_feat = raw_vec.feature_collection["features"][0]
    reg_feat = reg_vec.feature_collection["features"][0]
    assert isinstance(raw_feat, dict) and isinstance(reg_feat, dict)
    raw_geom = raw_feat["geometry"]
    reg_geom = reg_feat["geometry"]
    assert isinstance(raw_geom, dict) and isinstance(reg_geom, dict)
    assert _ring_vertex_count(reg_geom) == 4
    assert _ring_vertex_count(reg_geom) < _ring_vertex_count(raw_geom) / 10
    reg_wgs84 = shape(reg_geom)
    assert reg_wgs84.is_valid
    assert isinstance(reg_wgs84, Polygon) and reg_wgs84.exterior.is_ccw


class _BrightPixelModel(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return (inputs.mean(dim=1, keepdim=True) - 0.5) * 12.0


class _SyntheticAdapter:
    def __init__(self, settings: InferenceSettings) -> None:
        self._settings = settings

    @property
    def format_name(self) -> ArtifactFormat:
        return ArtifactFormat.BUNDLE

    def can_load(self, artifact_path: Path) -> bool:
        return artifact_path.name == "synthetic-model"

    def load(
        self, artifact_path: Path, *, device: torch.device
    ) -> LoadedInferenceArtifact:
        return LoadedInferenceArtifact(
            model=_BrightPixelModel().to(device).eval(),
            settings=self._settings,
            provenance=ArtifactProvenance(
                artifact_format=ArtifactFormat.BUNDLE,
                artifact_path=artifact_path,
                weights_path=artifact_path,
                weights_sha256="0" * 64,
            ),
            device=device,
        )


def test_predict_geotiff_regularize_keeps_mask_pixel_exact_and_supports_bundle_config(
    tmp_path: Path,
) -> None:
    """Verify mask.tif invariance, metadata, quick-look, and bundle export/CLI overrides."""
    true_rect = rotate(
        Polygon(
            [
                (450012.0, 5410012.0),
                (450036.0, 5410012.0),
                (450036.0, 5410026.0),
                (450012.0, 5410026.0),
            ]
        ),
        33.0,
        origin="centroid",
    )
    _, mask, transform = _rasterize_and_extract_utm_polygon(true_rect, pixel_size_m=0.3)
    height, width = mask.shape
    rgb = np.where(mask == 1, 1800, 200).astype(np.uint16)
    image_data = np.stack([rgb, rgb, rgb], axis=0)
    image_path = tmp_path / "rotated-roof.tif"
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype="uint16",
        crs=CRS.from_epsg(32631),
        transform=transform,
    ) as dst:
        dst.write(image_data)

    marker = tmp_path / "synthetic-model"
    marker.mkdir()
    adapter = _SyntheticAdapter(
        InferenceSettings(
            model=UNetSpec(base_channels=4),
            band_order=(1, 2, 3),
            image_scale=2047.0,
            threshold=0.5,
            tile_size=128,
            overlap=16,
            min_area_m2=10.0,
            regularization=None,
        )
    )

    raw_res = predict_geotiff(
        image_path,
        marker,
        tmp_path / "out-raw",
        device="cpu",
        adapters=(adapter,),
    )
    reg_res = predict_geotiff(
        image_path,
        marker,
        tmp_path / "out-reg",
        device="cpu",
        regularize_polygons=True,
        regularize_tolerance_m=0.5,
        adapters=(adapter,),
    )

    # mask.tif must be pixel-exact identical regardless of regularization.
    with (
        rasterio.open(raw_res.mask_path) as raw_mask,
        rasterio.open(reg_res.mask_path) as reg_mask,
    ):
        assert np.array_equal(raw_mask.read(1), reg_mask.read(1))

    assert reg_res.overlay_path.is_file()
    raw_geojson = json.loads(raw_res.footprints_path.read_text(encoding="utf-8"))
    reg_geojson = json.loads(reg_res.footprints_path.read_text(encoding="utf-8"))
    assert _ring_vertex_count(reg_geojson["features"][0]["geometry"]) == 4
    assert _ring_vertex_count(raw_geojson["features"][0]["geometry"]) > 80

    reg_meta = json.loads(reg_res.metadata_path.read_text(encoding="utf-8"))
    assert reg_meta["settings"]["regularize_polygons"] is True
    assert reg_meta["settings"]["regularize_tolerance_m"] == pytest.approx(0.5)
    assert reg_meta["summary"]["orthogonalized_feature_count"] == 1

    # Export a bundle with regularization enabled and verify CLI round-trip & --no-regularize.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model = UNet(in_channels=3, base_channels=4)
    save_best_model(model, run_dir / "best_model.pt")
    (run_dir / "resolved-config.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": {"name": "reg-smoke", "seed": 42},
                "model": {"architecture": "unet", "base_channels": 4},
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
        ),
        encoding="utf-8",
    )

    bundle_dir = tmp_path / "bundle-reg"
    parser = build_parser()
    export_args = parser.parse_args(
        [
            "export-bundle",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(bundle_dir),
            "--regularize",
            "--regularize-tolerance-m",
            "0.4",
        ]
    )
    assert export_args.handler(export_args) == 0

    loaded = load_inference_artifact(bundle_dir, device=torch.device("cpu"))
    assert loaded.settings.regularization == PolygonRegularizationConfig(
        simplify_tolerance_m=0.4
    )

    # Also verify Python export_inference_bundle with explicit None writes regularize_polygons=False.
    bundle_off = tmp_path / "bundle-off"
    export_inference_bundle(run_dir, bundle_off, regularization=None)
    off_cfg = json.loads((bundle_off / "inference-config.json").read_text("utf-8"))
    assert off_cfg["inference"]["regularize_polygons"] is False
    assert "regularize_tolerance_m" not in off_cfg["inference"]
    assert (
        load_inference_artifact(
            bundle_off, device=torch.device("cpu")
        ).settings.regularization
        is None
    )

    # Verify CLI --no-regularize overrides a bundle that has regularize_polygons=True.
    infer_no_reg = parser.parse_args(
        [
            "infer",
            "--image",
            str(image_path),
            "--artifact",
            str(bundle_dir),
            "--output-dir",
            str(tmp_path / "cli-no-reg"),
            "--no-regularize",
        ]
    )
    assert infer_no_reg.handler(infer_no_reg) == 0
    no_reg_meta = json.loads(
        (tmp_path / "cli-no-reg" / "inference-metadata.json").read_text("utf-8")
    )
    assert no_reg_meta["settings"]["regularize_polygons"] is False
