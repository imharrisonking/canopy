"""Tests for polygon-derived boundary targets, instance separation, and evaluation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from affine import Affine
from rasterio.crs import CRS
from shapely.geometry import box

from canopy.data.instances import (
    GroundTruthInstance,
    extract_tile_instances,
    rasterize_boundary_target,
)
from canopy.data.spacenet2 import prepare_spacenet2
from canopy.evaluation.compare import ComparisonCandidate, compare_checkpoints
from canopy.evaluation.instances import (
    PredictedInstance,
    TileInstanceMetrics,
    _select_paired_preview_tiles,
    compare_instance_checkpoints,
    evaluate_instance_checkpoint,
    extract_binary_instances,
    extract_boundary_instances,
    match_tile_instances,
    polygonize_instance_map,
    tune_instance_thresholds,
)
from canopy.models.registry import build_model
from canopy.models.spec import model_spec_from_config
from canopy.training.benchmark import benchmark_training
from canopy.training.config import (
    BCEDiceLossSpec,
    TargetMode,
    TargetSpec,
    load_experiment_config,
)
from canopy.training.engine import train_model
from canopy.training.losses import LossAccumulator, compute_segmentation_loss

FIXTURE_ZIP = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "spacenet2"
    / "paris-tiny"
    / "smoke-data.zip"
)


def _write_synthetic_tile(
    directory: Path,
    *,
    polygons: list[list[list[float]]],
    width: int = 64,
    height: int = 64,
    pixel_size_m: float = 0.5,
) -> tuple[Path, Path]:
    """Write a synthetic projected UTM RGB GeoTIFF and paired GeoJSON polygons."""
    crs = CRS.from_epsg(32631)
    origin_x = 450000.0
    origin_y = 5410000.0
    transform = Affine.translation(origin_x, origin_y) @ Affine.scale(
        pixel_size_m, -pixel_size_m
    )
    image_path = directory / "tile.tif"
    image = np.full((3, height, width), 1000, dtype=np.uint16)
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
    ) as dst:
        dst.write(image)

    features = [
        {
            "type": "Feature",
            "properties": {"id": idx + 1},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [origin_x + x * pixel_size_m, origin_y - y * pixel_size_m]
                        for x, y in ring
                    ]
                ],
            },
        }
        for idx, ring in enumerate(polygons)
    ]
    label_path = directory / "tile.geojson"
    label_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {
                    "type": "name",
                    "properties": {"name": "urn:ogc:def:crs:EPSG::32631"},
                },
                "features": features,
            }
        ),
        encoding="utf-8",
    )
    return image_path, label_path


def test_boundary_target_and_adjoining_detection_on_touching_buildings(
    tmp_path: Path,
) -> None:
    """Touching polygons produce a shared seam and are flagged as binary-merged."""
    # Two touching 16x16 px (8m x 8m = 64 m^2) buildings sharing x=26, plus one detached building.
    poly_a = [[10, 10], [26, 10], [26, 26], [10, 26], [10, 10]]
    poly_b = [[26, 10], [42, 10], [42, 26], [26, 26], [26, 10]]
    poly_c = [[10, 40], [24, 40], [24, 54], [10, 54], [10, 40]]
    image_path, label_path = _write_synthetic_tile(
        tmp_path, polygons=[poly_a, poly_b, poly_c]
    )

    boundary = rasterize_boundary_target(
        image_path, label_path, boundary_width_px=2, contact_gap_px=2
    )
    assert boundary.shape == (64, 64)
    # Shared wall at col 26 between rows 12..24 must be marked as boundary.
    assert bool(np.all(boundary[12:24, 25:27] == 1))
    # Deep interiors must remain 0.
    assert int(boundary[18, 18]) == 0
    assert int(boundary[18, 34]) == 0
    assert int(boundary[47, 17]) == 0

    tile_instances = extract_tile_instances(
        image_path, label_path, tile_id="touching-tile", adjoining_distance_m=1.0
    )
    assert len(tile_instances.instances) == 3
    assert tile_instances.adjoining_pair_count == 1
    assert tile_instances.binary_merged_pair_count == 1
    assert tile_instances.has_adjoining_buildings
    assert tile_instances.has_binary_merged_buildings
    assert tile_instances.instances[0].is_adjoining
    assert tile_instances.instances[1].is_adjoining
    assert not tile_instances.instances[2].is_adjoining


def test_boundary_seed_grow_separates_touching_buildings_and_preserves_small_fallback() -> (
    None
):
    """Seed-and-grow separates touching interiors while retaining unseeded small roofs."""
    fg_probs = np.zeros((64, 64), dtype=np.float32)
    bnd_probs = np.zeros((64, 64), dtype=np.float32)
    valid = np.ones((64, 64), dtype=np.bool_)

    # Two touching buildings merged in binary foreground: [10:26, 10:42].
    fg_probs[10:26, 10:42] = 0.9
    # Strong boundary seam down cols 25..27 separating left and right interiors.
    bnd_probs[10:26, 25:27] = 0.95
    # One tiny detached shed whose entire area is covered by boundary prob.
    fg_probs[46:50, 46:50] = 0.9
    bnd_probs[46:50, 46:50] = 0.95

    binary_labels = extract_binary_instances(fg_probs, valid, fg_threshold=0.5)
    assert int(binary_labels.max()) == 2  # merged pair + small shed

    boundary_labels = extract_boundary_instances(
        fg_probs,
        bnd_probs,
        valid,
        fg_threshold=0.5,
        boundary_threshold=0.5,
        min_seed_pixels=16,
    )
    assert (
        int(boundary_labels.max()) == 3
    )  # separated left, separated right, small shed
    assert int(boundary_labels[18, 16]) != int(boundary_labels[18, 34])
    assert int(boundary_labels[18, 16]) > 0
    assert int(boundary_labels[18, 34]) > 0
    # Seam pixels are grown back into foreground so total foreground area is preserved.
    assert int(np.count_nonzero(boundary_labels > 0)) == int(
        np.count_nonzero(fg_probs >= 0.5)
    )


def test_instance_matching_counts_merges_splits_and_border_clipping() -> None:
    """Matching tracks optimal 1-to-1 F1, merge/split events, and border slivers."""
    # GT: two adjacent 10x10 m buildings (100 m^2 each), one standalone 10x10 m building,
    # and one tiny clipped border sliver (4 m^2 < 10 m^2).
    gt = [
        GroundTruthInstance(
            instance_id=1,
            geometry_px=box(10, 10, 30, 30),
            geometry_metric=box(0, 0, 10, 10),
            area_m2=100.0,
            touches_tile_border=False,
            is_adjoining=True,
            merged_in_binary_gt=True,
        ),
        GroundTruthInstance(
            instance_id=2,
            geometry_px=box(30, 10, 50, 30),
            geometry_metric=box(10, 0, 20, 10),
            area_m2=100.0,
            touches_tile_border=False,
            is_adjoining=True,
            merged_in_binary_gt=True,
        ),
        GroundTruthInstance(
            instance_id=3,
            geometry_px=box(10, 40, 30, 60),
            geometry_metric=box(0, 20, 10, 30),
            area_m2=100.0,
            touches_tile_border=False,
            is_adjoining=False,
            merged_in_binary_gt=False,
        ),
        GroundTruthInstance(
            instance_id=4,
            geometry_px=box(0, 0, 4, 4),
            geometry_metric=box(50, 50, 52, 52),
            area_m2=4.0,
            touches_tile_border=True,
            is_adjoining=False,
            merged_in_binary_gt=False,
        ),
    ]

    # Case 1: One merged prediction covering GT 1 & 2, plus GT 3 split into two halves.
    preds_merged_and_split = [
        PredictedInstance(
            instance_id=1,
            geometry_px=box(10, 10, 50, 30),
            geometry_metric=box(0, 0, 20, 10),
            area_m2=200.0,
            touches_tile_border=False,
        ),
        PredictedInstance(
            instance_id=2,
            geometry_px=box(10, 40, 20, 60),
            geometry_metric=box(0, 20, 5, 30),
            area_m2=50.0,
            touches_tile_border=False,
        ),
        PredictedInstance(
            instance_id=3,
            geometry_px=box(20, 40, 30, 60),
            geometry_metric=box(5, 20, 10, 30),
            area_m2=50.0,
            touches_tile_border=False,
        ),
    ]
    res = match_tile_instances(gt, preds_merged_and_split, min_area_m2=10.0)
    assert res.gt_count == 3  # 4 m^2 border sliver excluded
    assert res.pred_count == 3
    assert res.merge_events == 1
    assert res.merged_gt_count == 2
    assert res.excess_merges == 1
    assert res.split_events == 1
    assert res.split_pred_count == 2
    assert res.excess_splits == 1
    assert res.adjoining_gt_merged_count == 2

    # Case 2: Clean separation of all 3 buildings.
    preds_clean = [
        PredictedInstance(1, box(10, 10, 30, 30), box(0, 0, 10, 10), 100.0, False),
        PredictedInstance(2, box(30, 10, 50, 30), box(10, 0, 20, 10), 100.0, False),
        PredictedInstance(3, box(10, 40, 30, 60), box(0, 20, 10, 30), 100.0, False),
    ]
    clean = match_tile_instances(gt, preds_clean, min_area_m2=10.0)
    assert clean.tp_50 == 3
    assert clean.tp_75 == 3
    assert clean.merge_events == 0
    assert clean.split_events == 0
    assert clean.adjoining_gt_matched_50 == 2
    assert clean.adjoining_gt_merged_count == 0


def test_multichannel_model_and_loss_support() -> None:
    """Two-channel foreground_boundary models and losses compute finite gradients."""
    spec = model_spec_from_config(
        {"architecture": "unet", "base_channels": 4, "out_channels": 2}
    )
    model = build_model(spec, load_pretrained=False)
    images = torch.rand((2, 3, 32, 32))
    logits = model(images)
    assert logits.shape == (2, 2, 32, 32)

    targets = (torch.rand((2, 2, 32, 32)) > 0.5).float()
    valid = torch.ones((2, 1, 32, 32))
    loss_spec = BCEDiceLossSpec(positive_weight=1.0, dice_weight=0.5)
    target_spec = TargetSpec(
        mode=TargetMode.FOREGROUND_BOUNDARY,
        boundary_weight=1.0,
        boundary_positive_weight=1.0,
    )
    loss, valid_count = compute_segmentation_loss(
        logits, targets, valid, loss_spec=loss_spec, target_spec=target_spec
    )
    assert valid_count == 2 * 32 * 32
    assert torch.isfinite(loss)
    loss.backward()

    acc = LossAccumulator(loss_spec, target_spec=target_spec)
    acc.update(logits.detach(), targets, valid)
    assert np.isclose(acc.mean_loss(), float(loss.detach().item()), atol=1e-5)


def test_boundary_experiment_configs_load_and_validate() -> None:
    """Checked-in boundary experiment TOMLs parse and validate cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    for name in (
        "spacenet2-unet-boundary-smoke.toml",
        "spacenet2-convnext-tiny-unet-boundary.toml",
    ):
        cfg = load_experiment_config(repo_root / "configs" / "experiments" / name)
        assert cfg["model"]["out_channels"] == 2
        assert cfg["training"]["target_mode"] == "foreground_boundary"


def test_polygonize_instance_map_roundtrip(tmp_path: Path) -> None:
    """Polygonizing a labeled instance map preserves distinct metric polygons."""
    crs = CRS.from_epsg(32631)
    transform = Affine.translation(450000.0, 5410000.0) @ Affine.scale(0.5, -0.5)
    label_map = np.zeros((32, 32), dtype=np.int32)
    label_map[4:14, 4:14] = 1
    label_map[4:14, 14:24] = 2
    preds = polygonize_instance_map(
        label_map, transform=transform, source_crs=crs, metric_crs=crs
    )
    assert len(preds) == 2
    assert np.isclose(preds[0].area_m2, 25.0, atol=1e-3)
    assert np.isclose(preds[1].area_m2, 25.0, atol=1e-3)


@pytest.mark.skipif(
    not FIXTURE_ZIP.is_file(), reason="SpaceNet tiny smoke fixture missing"
)
def test_end_to_end_boundary_smoke_train_and_paired_instance_comparison(
    tmp_path: Path,
) -> None:
    """Real Paris smoke fixture runs 2-ch training, threshold tuning, and paired comparison."""
    raw_dir = tmp_path / "raw"
    with zipfile.ZipFile(FIXTURE_ZIP) as archive:
        archive.extractall(raw_dir)
    prepared_dir = tmp_path / "prepared"
    prepare_spacenet2(
        images_dir=raw_dir / "PS-RGB",
        labels_dir=raw_dir / "geojson_buildings",
        output_dir=prepared_dir,
        aoi="AOI_3_Paris",
        block_size_m=5000.0,
    )
    manifest_path = prepared_dir / "manifest.json"
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"

    binary_run = train_model(
        manifest_path,
        repo_root / "configs" / "experiments" / "spacenet2-unet-smoke.toml",
        device_name="cpu",
        runs_dir=runs_dir,
    )
    boundary_run = train_model(
        manifest_path,
        repo_root / "configs" / "experiments" / "spacenet2-unet-boundary-smoke.toml",
        device_name="cpu",
        runs_dir=runs_dir,
    )

    sweep = tune_instance_thresholds(
        manifest_path,
        boundary_run / "best_model.pt",
        device=torch.device("cpu"),
        fg_thresholds=(0.4, 0.5),
        boundary_thresholds=(0.4, 0.6),
    )
    assert sweep["method"] == "boundary_seed_grow"
    assert len(sweep["candidates"]) == 4

    out_dir = tmp_path / "comparison"
    report_path = compare_instance_checkpoints(
        manifest_path,
        binary_run / "best_model.pt",
        boundary_run / "best_model.pt",
        device=torch.device("cpu"),
        split="validation",
        output_dir=out_dir,
        baseline_fg_threshold=0.5,
        boundary_fg_threshold=0.5,
        boundary_threshold=0.5,
        preview_count=2,
    )
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["baseline"]["method"] == "binary_connected_components"
    assert report["boundary"]["method"] == "boundary_seed_grow"
    assert "all_f1_50_delta" in report["deltas"]
    assert len(report["paired_figure_paths"]) == 1
    assert (out_dir / report["paired_figure_paths"][0]).is_file()

    # Cross-snapshot guard rejects a checkpoint whose run.json records another snapshot.
    run_meta_path = boundary_run / "run.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    original_snapshot = run_meta["dataset_snapshot_id"]
    run_meta["dataset_snapshot_id"] = "00000000000000000000000000000000"
    run_meta_path.write_text(json.dumps(run_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="trained on snapshot"):
        evaluate_instance_checkpoint(
            manifest_path,
            boundary_run / "best_model.pt",
            device=torch.device("cpu"),
            split="validation",
        )
    # Explicit allow_cross_snapshot=True permits evaluation.
    cross_report = evaluate_instance_checkpoint(
        manifest_path,
        boundary_run / "best_model.pt",
        device=torch.device("cpu"),
        split="validation",
        allow_cross_snapshot=True,
    )
    assert cross_report["method"] == "boundary_seed_grow"
    run_meta["dataset_snapshot_id"] = original_snapshot
    run_meta_path.write_text(json.dumps(run_meta), encoding="utf-8")

    # canopy compare and canopy benchmark work cleanly with 2-channel boundary configs.
    compare_out = tmp_path / "model-compare"
    cmp_path = compare_checkpoints(
        manifest_path,
        [
            ComparisonCandidate("Binary", binary_run / "best_model.pt", threshold=0.5),
            ComparisonCandidate(
                "Boundary", boundary_run / "best_model.pt", threshold=0.5
            ),
        ],
        device=torch.device("cpu"),
        split="validation",
        output_dir=compare_out,
        gallery_count=2,
        disagreement_count=1,
        inference_warmup_tiles=1,
        inference_measure_tiles=1,
        inference_repeats=1,
    )
    assert cmp_path.is_file()

    bench_dir = benchmark_training(
        manifest_path,
        repo_root / "configs" / "experiments" / "spacenet2-unet-boundary-smoke.toml",
        device_name="cpu",
        output_dir=tmp_path / "benchmarks",
        warmup_steps=1,
        measure_steps=1,
        repeats=1,
        phase_steps=1,
        enable_profiler=False,
    )
    assert (bench_dir / "benchmark.json").is_file()


def test_extract_tile_instances_clips_and_excludes_nodata_buildings(
    tmp_path: Path,
) -> None:
    """Buildings inside image nodata are clipped/excluded rather than counted as misses."""
    crs = CRS.from_epsg(32631)
    origin_x = 450000.0
    origin_y = 5410000.0
    pixel_size_m = 0.5
    transform = Affine.translation(origin_x, origin_y) @ Affine.scale(
        pixel_size_m, -pixel_size_m
    )
    image_path = tmp_path / "nodata_tile.tif"
    image = np.full((3, 64, 64), 1000, dtype=np.uint16)
    # Right half of tile (cols 32..63) is nodata=0.
    image[:, :, 32:] = 0
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=3,
        dtype="uint16",
        nodata=0,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(image)

    # Poly 1: wholly visible [4..24, 4..24] -> 10m x 10m = 100 m^2
    # Poly 2: half visible [24..44, 4..24] -> clipped to [24..32, 4..24] = 4m x 10m = 40 m^2
    # Poly 3: wholly hidden in nodata [40..60, 4..24] -> excluded
    polys = [
        [[4, 4], [24, 4], [24, 24], [4, 24], [4, 4]],
        [[24, 4], [44, 4], [44, 24], [24, 24], [24, 4]],
        [[40, 4], [60, 4], [60, 24], [40, 24], [40, 4]],
    ]
    label_path = tmp_path / "nodata_tile.geojson"
    label_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {
                    "type": "name",
                    "properties": {"name": "urn:ogc:def:crs:EPSG::32631"},
                },
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": idx + 1},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [
                                        origin_x + x * pixel_size_m,
                                        origin_y - y * pixel_size_m,
                                    ]
                                    for x, y in ring
                                ]
                            ],
                        },
                    }
                    for idx, ring in enumerate(polys)
                ],
            }
        ),
        encoding="utf-8",
    )

    tile_instances = extract_tile_instances(
        image_path, label_path, tile_id="nodata-tile"
    )
    areas = sorted(round(inst.area_m2, 1) for inst in tile_instances.instances)
    assert areas == [40.0, 100.0]


def test_select_paired_preview_tiles_filters_categories_and_falls_back_neutrally() -> (
    None
):
    """Tiles are never assigned a false gain/regression label when conditions fail."""

    def _tile(
        tile_id: str,
        *,
        f1_50: float,
        merges: int,
        merged_gt: int,
        splits: int,
    ) -> TileInstanceMetrics:
        return {
            "tile_id": tile_id,
            "has_adjoining_buildings": True,
            "has_binary_merged_buildings": False,
            "adjoining_pair_count": 2,
            "binary_merged_pair_count": 0,
            "gt_count": 5,
            "pred_count": 5,
            "tp_50": 4,
            "fp_50": 1,
            "fn_50": 1,
            "f1_50": f1_50,
            "merge_events": merges,
            "merged_gt_count": merged_gt,
            "split_events": splits,
            "split_pred_count": splits * 2,
            "semantic_iou": 0.7,
        }

    # Boundary is worse on every tile and has zero shared merges.
    baseline = [
        _tile("t1", f1_50=0.80, merges=0, merged_gt=0, splits=0),
        _tile("t2", f1_50=0.80, merges=0, merged_gt=0, splits=0),
    ]
    boundary = [
        _tile("t1", f1_50=0.70, merges=0, merged_gt=0, splits=2),
        _tile("t2", f1_50=0.75, merges=0, merged_gt=0, splits=1),
    ]
    selected = _select_paired_preview_tiles(baseline, boundary, max_examples=2)
    categories = dict(selected)
    assert "separation_win" not in categories.values()
    assert "persistent_merge" not in categories.values()
    assert categories["t1"] == "over_split_or_regression"
    assert categories["t2"] == "representative_adjoining"
