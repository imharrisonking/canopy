"""Prepare paired SpaceNet 2 RGB imagery and official building labels."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from rasterio.crs import CRS

from canopy.data.spacenet_manifest import (
    Preparation,
    SnapshotIdentity,
    SnapshotManifest,
    SnapshotSample,
    SnapshotVisualisations,
    SplitName,
)
from canopy.data.spacenet_masks import write_footprint_mask
from canopy.data.spacenet_splits import (
    assign_spatial_splits,
    inspect_tiles_for_split,
    resolve_snapshot_crs,
    select_tile_subset,
)
from canopy.data.spacenet_tiles import (
    RawDataSource,
    SpaceNetAOI,
    SpaceNetPreparationError,
    TileMetadata,
    TileSource,
    canonical_aoi,
    find_tile_pairs,
    parse_spacenet_aoi,
    resolve_raw_aoi_directories,
    tile_id_from_name,
)
from canopy.resources import check_local_preparation_resources
from canopy.visualisation.data import (
    render_label_gallery,
    render_satellite_split_map,
    render_split_map,
)

__all__ = [
    "RawDataSource",
    "SpaceNetAOI",
    "SpaceNetPreparationError",
    "TileMetadata",
    "TileSource",
    "canonical_aoi",
    "prepare_spacenet2",
    "prepare_spacenet2_from_raw",
    "tile_id_from_name",
]

DEFAULT_IMAGE_PRODUCT = "PS-RGB"
DEFAULT_SOURCE_SPLIT = "train"
DEFAULT_BLOCK_SIZE_M = 1000.0
DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15
DEFAULT_SEED = 42
DEFAULT_GALLERY_COUNT = 12
_CHUNK_SIZE = 1024 * 1024
_PREP_LOG_INTERVAL = 1000

logger = logging.getLogger(__name__)


def _prep_worker_count(task_count: int) -> int:
    """Bound thread concurrency for snapshot file hashing and rasterization."""
    return max(1, min(16, (os.cpu_count() or 4) * 4, task_count))


def _write_prepared_samples(
    jobs: Sequence[tuple[TileMetadata, str, str, SplitName, str]],
    stage: Path,
) -> list[SnapshotSample]:
    """Write prepared images, labels, and masks deterministically in parallel."""
    total = len(jobs)
    if total <= 4:
        return [
            _write_prepared_sample(
                tile,
                stage,
                aoi_name,
                source_split,
                split,
                spatial_group_prefix=prefix,
            )
            for tile, aoi_name, source_split, split, prefix in jobs
        ]
    results: list[SnapshotSample] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=_prep_worker_count(total),
        thread_name_prefix="canopy-prepare",
    ) as executor:
        futures = [
            executor.submit(
                _write_prepared_sample,
                tile,
                stage,
                aoi_name,
                source_split,
                split,
                spatial_group_prefix=prefix,
            )
            for tile, aoi_name, source_split, split, prefix in jobs
        ]
        for completed, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            results.append(future.result())
            if completed % _PREP_LOG_INTERVAL == 0 or completed == total:
                logger.info("Prepared %d/%d tiles", completed, total)
    results.sort(key=lambda sample: sample["tile_id"])
    return results


def prepare_spacenet2(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    *,
    aoi: str,
    image_product: str = DEFAULT_IMAGE_PRODUCT,
    source_split: str = DEFAULT_SOURCE_SPLIT,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    max_tiles: int | None = None,
    allow_heavy_local: bool = False,
) -> SnapshotManifest:
    """Create a portable SpaceNet 2 snapshot with geographically grouped splits.

    Pair source imagery with per-tile annotations, rasterize masks on the exact
    image grid, assign complete projected spatial blocks to splits, and write
    a manifest with checksums and preview figures. The output is staged and
    moved into place only after the snapshot is complete; an existing output
    path is never overwritten.

    Args:
        images_dir: Root directory containing SpaceNet RGB GeoTIFFs.
        labels_dir: Root directory containing per-tile building GeoJSON files.
        output_dir: New directory in which to create the prepared snapshot.
        aoi: SpaceNet AOI identifier used to select matching sources.
        image_product: RGB product name, such as ``PS-RGB``.
        source_split: Source archive split recorded in the manifest.
        block_size_m: Side length of projected spatial split blocks.
        validation_fraction: Target share of spatial blocks assigned to validation.
        test_fraction: Target share of spatial blocks assigned to test.
        seed: Seed used for stable split assignment and preview selection.
        gallery_count: Maximum number of samples rendered in the label gallery.
        max_tiles: Optional maximum tile count for a stratified local subset.
        allow_heavy_local: Bypass the host resource guard for large local runs.

    Returns:
        The complete snapshot manifest written to ``manifest.json``.

    Raises:
        ResourceGuardError: If host RAM or free disk falls below safe thresholds
            for a non-smoke local preparation and ``allow_heavy_local`` is ``False``.
        SpaceNetPreparationError: If inputs are invalid, no safe spatial split
            can be formed, or the output path already exists.
        OSError: If source data cannot be read or snapshot files cannot be written.
    """
    images_dir = images_dir.resolve(strict=True)
    labels_dir = labels_dir.resolve(strict=True)
    output_dir = output_dir.resolve()

    _validate_snapshot_paths(images_dir, labels_dir, output_dir)
    _validate_preparation_options(
        block_size_m,
        validation_fraction,
        test_fraction,
        gallery_count,
        max_tiles,
    )
    aoi = canonical_aoi(aoi)
    pairs = find_tile_pairs(images_dir, labels_dir, aoi, image_product)
    planned_tiles = min(max_tiles, len(pairs)) if max_tiles is not None else len(pairs)
    check_local_preparation_resources(
        tile_count=planned_tiles,
        estimated_source_bytes=_estimate_source_bytes(pairs, planned_tiles),
        output_dir=output_dir,
        allow_heavy_local=allow_heavy_local,
    )
    image_crs, split_crs = resolve_snapshot_crs(pairs[0])
    metadata = inspect_tiles_for_split(pairs, block_size_m, image_crs, split_crs)

    assignments = assign_spatial_splits(
        metadata, seed, validation_fraction, test_fraction
    )
    eligible_tile_count = len(metadata)
    effective_max_tiles = (
        min(max_tiles, len(metadata)) if max_tiles is not None else None
    )
    metadata = select_tile_subset(metadata, assignments, effective_max_tiles, seed)

    preparation: Preparation = {
        "image_product": image_product,
        "source_split": source_split,
        "source_archive": _format_source_archive_name(aoi, source_split),
        "max_tiles": effective_max_tiles,
        "subset_selection": "stable-hash-spatially-stratified-by-split"
        if effective_max_tiles is not None and effective_max_tiles < eligible_tile_count
        else "all-eligible-tiles",
        "label_crs_default": "EPSG:4326 per RFC 7946 when the GeoJSON has no legacy crs member",
        "spatial_split": {
            "method": "density-stratified-projected-grid-blocks",
            "block_size_m": block_size_m,
            "fractions_apply_to": "spatial blocks rather than tile counts",
            "validation_fraction": validation_fraction,
            "test_fraction": test_fraction,
            "seed": seed,
        },
        "rasterization": {
            "foreground_value": 1,
            "background_value": 0,
            "nodata_value": 255,
            "pixel_rule": "pixel-center",
        },
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-", dir=output_dir.parent
    ) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        samples = _write_prepared_samples(
            [
                (tile, aoi, source_split, assignments[tile.cell], "")
                for tile in metadata
            ],
            stage,
        )
        manifest = _build_manifest(aoi, image_crs, split_crs, preparation, samples)
        _write_snapshot_previews(manifest, stage, gallery_count, seed)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(stage, output_dir)
    return manifest


def prepare_spacenet2_from_raw(
    raw_dir: Path,
    output_dir: Path,
    *,
    aois: Sequence[SpaceNetAOI | str],
    raw_source: RawDataSource = RawDataSource.SPACENET_S3,
    image_product: str = DEFAULT_IMAGE_PRODUCT,
    source_split: str = DEFAULT_SOURCE_SPLIT,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    max_tiles: int | None = None,
    allow_heavy_local: bool = False,
) -> SnapshotManifest:
    """Prepare a single- or multi-AOI SpaceNet 2 snapshot from ``data/raw/<AOI>/``.

    Validates every requested AOI against ``SpaceNetAOI`` and fails fast before
    any raster work if any requested raw AOI directory is missing. For a single
    AOI, delegates directly to ``prepare_spacenet2`` so manifest structure and
    snapshot IDs stay identical. For multiple AOIs, computes each AOI's spatial
    blocks in its own local UTM CRS and writes one combined ``manifest.json``.

    Args:
        raw_dir: Root directory containing per-AOI raw folders (or ``paris-tiny``).
        output_dir: New directory in which to create the prepared snapshot.
        aois: One or more official SpaceNet 2 AOIs to include.
        raw_source: Raw directory layout (``spacenet-s3`` or ``smoke-fixture``).
        image_product: RGB product name, such as ``PS-RGB``.
        source_split: Source archive split recorded in the manifest.
        block_size_m: Side length of projected spatial split blocks.
        validation_fraction: Target share of spatial blocks assigned to validation.
        test_fraction: Target share of spatial blocks assigned to test.
        seed: Seed used for stable split assignment and preview selection.
        gallery_count: Maximum number of samples rendered in the label gallery.
        max_tiles: Optional maximum total tile count across all AOIs.
        allow_heavy_local: Bypass the host resource guard for large local runs.

    Returns:
        The complete snapshot manifest written to ``manifest.json``.

    Raises:
        SpaceNetPreparationError: If no AOIs are given, an AOI is invalid or
            missing from ``raw_dir``, or output validation fails.
        ResourceGuardError: If host RAM or disk falls below safe thresholds.
    """
    if not aois:
        raise SpaceNetPreparationError("At least one SpaceNet 2 AOI is required")
    normalized_aois = tuple(dict.fromkeys(parse_spacenet_aoi(aoi) for aoi in aois))
    if raw_source is RawDataSource.SMOKE_FIXTURE and len(normalized_aois) > 1:
        raise SpaceNetPreparationError(
            "Smoke fixture preparation only supports a single AOI (AOI_3_Paris)"
        )

    resolved_raw_dir = raw_dir.resolve()
    resolved_output_dir = output_dir.resolve()
    aoi_dirs: list[tuple[SpaceNetAOI, Path, Path]] = []
    for aoi in normalized_aois:
        images_dir, labels_dir = resolve_raw_aoi_directories(
            resolved_raw_dir, aoi, raw_source=raw_source
        )
        aoi_dirs.append(
            (aoi, images_dir.resolve(strict=True), labels_dir.resolve(strict=True))
        )

    if len(aoi_dirs) == 1:
        aoi, images_dir, labels_dir = aoi_dirs[0]
        return prepare_spacenet2(
            images_dir=images_dir,
            labels_dir=labels_dir,
            output_dir=resolved_output_dir,
            aoi=aoi.value,
            image_product=image_product,
            source_split=source_split,
            block_size_m=block_size_m,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            gallery_count=gallery_count,
            max_tiles=max_tiles,
            allow_heavy_local=allow_heavy_local,
        )

    _validate_preparation_options(
        block_size_m,
        validation_fraction,
        test_fraction,
        gallery_count,
        max_tiles,
    )
    if resolved_output_dir.exists():
        raise SpaceNetPreparationError(
            f"Output directory already exists: {resolved_output_dir}; choose a new snapshot path"
        )
    for _, images_dir, labels_dir in aoi_dirs:
        _validate_snapshot_paths(images_dir, labels_dir, resolved_output_dir)

    pairs_by_aoi: dict[SpaceNetAOI, list[TileSource]] = {
        aoi: find_tile_pairs(images_dir, labels_dir, aoi.value, image_product)
        for aoi, images_dir, labels_dir in aoi_dirs
    }
    total_eligible = sum(len(pairs) for pairs in pairs_by_aoi.values())
    quotas = _allocate_multi_aoi_tile_quotas(pairs_by_aoi, max_tiles)
    planned_total = sum(quotas.values())
    estimated_bytes = sum(
        _estimate_source_bytes(pairs_by_aoi[aoi], quotas[aoi])
        for aoi in normalized_aois
    )
    check_local_preparation_resources(
        tile_count=planned_total,
        estimated_source_bytes=estimated_bytes,
        output_dir=resolved_output_dir,
        allow_heavy_local=allow_heavy_local,
    )

    shared_image_crs: CRS | None = None
    split_crs_by_aoi: dict[str, str] = {}
    planned_per_aoi: list[
        tuple[SpaceNetAOI, list[TileMetadata], dict[tuple[int, int], SplitName]]
    ] = []
    for aoi in normalized_aois:
        pairs = pairs_by_aoi[aoi]
        logger.info("Inspecting %d tile pairs for %s", len(pairs), aoi.value)
        image_crs, split_crs = resolve_snapshot_crs(pairs[0])
        if shared_image_crs is None:
            shared_image_crs = image_crs
        elif image_crs != shared_image_crs:
            raise SpaceNetPreparationError(
                f"All AOIs must share one imagery CRS; {aoi.value} uses "
                f"{image_crs}, expected {shared_image_crs}"
            )
        split_crs_by_aoi[aoi.value] = split_crs.to_string()
        metadata = inspect_tiles_for_split(pairs, block_size_m, image_crs, split_crs)
        assignments = assign_spatial_splits(
            metadata, seed, validation_fraction, test_fraction
        )
        aoi_quota = quotas[aoi]
        selected = select_tile_subset(
            metadata,
            assignments,
            aoi_quota if aoi_quota < len(metadata) else None,
            seed,
        )
        logger.info(
            "Assigned spatial splits for %s (%d selected tiles)",
            aoi.value,
            len(selected),
        )
        planned_per_aoi.append((aoi, selected, assignments))

    assert shared_image_crs is not None
    effective_max_tiles = (
        min(max_tiles, total_eligible) if max_tiles is not None else None
    )
    aoi_names = [aoi.value for aoi in normalized_aois]
    source_archives = [
        _format_source_archive_name(aoi_name, source_split) for aoi_name in aoi_names
    ]
    preparation: Preparation = {
        "image_product": image_product,
        "source_split": source_split,
        "source_archive": ",".join(source_archives),
        "source_archives": source_archives,
        "max_tiles": effective_max_tiles,
        "subset_selection": "stable-hash-spatially-stratified-by-split"
        if effective_max_tiles is not None and effective_max_tiles < total_eligible
        else "all-eligible-tiles",
        "label_crs_default": "EPSG:4326 per RFC 7946 when the GeoJSON has no legacy crs member",
        "spatial_split": {
            "method": "density-stratified-projected-grid-blocks",
            "block_size_m": block_size_m,
            "fractions_apply_to": "spatial blocks rather than tile counts",
            "validation_fraction": validation_fraction,
            "test_fraction": test_fraction,
            "seed": seed,
        },
        "rasterization": {
            "foreground_value": 1,
            "background_value": 0,
            "nodata_value": 255,
            "pixel_rule": "pixel-center",
        },
    }

    resolved_output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{resolved_output_dir.name}-", dir=resolved_output_dir.parent
    ) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        prep_jobs = [
            (
                tile,
                aoi.value,
                source_split,
                assignments[tile.cell],
                f"{aoi.value}:",
            )
            for aoi, selected_tiles, assignments in planned_per_aoi
            for tile in selected_tiles
        ]
        samples = _write_prepared_samples(prep_jobs, stage)
        manifest = _build_multi_aoi_manifest(
            aoi_names,
            shared_image_crs,
            split_crs_by_aoi,
            preparation,
            samples,
        )
        _write_snapshot_previews(manifest, stage, gallery_count, seed)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(stage, resolved_output_dir)
    return manifest


def _validate_snapshot_paths(
    images_dir: Path, labels_dir: Path, output_dir: Path
) -> None:
    """Require input directories and a new output separate from the inputs."""
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise SpaceNetPreparationError(
            "--images-dir and --labels-dir must be directories"
        )
    if output_dir.exists():
        raise SpaceNetPreparationError(
            f"Output directory already exists: {output_dir}; choose a new snapshot path"
        )
    overlaps_sources = any(
        output_dir == source_dir
        or output_dir.is_relative_to(source_dir)
        or source_dir.is_relative_to(output_dir)
        for source_dir in (images_dir, labels_dir)
    )
    if overlaps_sources:
        raise SpaceNetPreparationError(
            "Output directory must not contain or be inside the source image or "
            "label directories"
        )


def _validate_preparation_options(
    block_size_m: float,
    validation_fraction: float,
    test_fraction: float,
    gallery_count: int,
    max_tiles: int | None,
) -> None:
    """Validate the spatial split and output sample counts."""
    if block_size_m <= 0:
        raise SpaceNetPreparationError("Require --block-size-m > 0")
    if (
        validation_fraction <= 0
        or test_fraction <= 0
        or validation_fraction + test_fraction >= 1
    ):
        raise SpaceNetPreparationError(
            "Validation and test fractions must be positive and sum to less than 1"
        )
    if gallery_count < 1:
        raise SpaceNetPreparationError("--gallery-count must be at least one")
    if max_tiles is not None and max_tiles < 3:
        raise SpaceNetPreparationError("--max-tiles must be at least three")


def _write_prepared_sample(
    tile: TileMetadata,
    stage: Path,
    aoi: str,
    source_split: str,
    split: SplitName,
    *,
    spatial_group_prefix: str = "",
) -> SnapshotSample:
    """Write a paired tile and its footprint mask, returning the manifest record."""
    tile_id = tile.source.tile_id
    image_rel = Path("images") / f"{tile_id}.tif"
    label_rel = Path("labels") / f"{tile_id}.geojson"
    mask_rel = Path("masks") / f"{tile_id}.tif"
    image_sha256 = _copy_and_hash(tile.source.image_path, stage / image_rel)
    (
        label_sha256,
        mask_sha256,
        annotation_count,
        building_pixels,
    ) = write_footprint_mask(tile, tile.source.label_path, stage / mask_rel)
    _copy_and_hash(tile.source.label_path, stage / label_rel)
    return {
        "tile_id": tile_id,
        "aoi": aoi,
        "source_split": source_split,
        "source_image_name": tile.source.image_path.name,
        "source_labels_name": tile.source.label_path.name,
        "split": split,
        "spatial_group": f"{spatial_group_prefix}x{tile.cell[0]}_y{tile.cell[1]}",
        "cell_bounds_m": list(tile.cell_bounds),
        "bounds_m": list(tile.bounds_m),
        "image": image_rel.as_posix(),
        "labels": label_rel.as_posix(),
        "mask": mask_rel.as_posix(),
        "image_sha256": image_sha256,
        "labels_sha256": label_sha256,
        "mask_sha256": mask_sha256,
        "annotation_count": annotation_count,
        "building_pixels": building_pixels,
    }


def _allocate_multi_aoi_tile_quotas(
    pairs_by_aoi: dict[SpaceNetAOI, list[TileSource]],
    max_tiles: int | None,
) -> dict[SpaceNetAOI, int]:
    """Allocate a total ``max_tiles`` cap proportionally across multiple AOIs."""
    available = {aoi: len(pairs) for aoi, pairs in pairs_by_aoi.items()}
    total_available = sum(available.values())
    if max_tiles is None or max_tiles >= total_available:
        return available
    min_required = 3 * len(available)
    if max_tiles < min_required:
        raise SpaceNetPreparationError(
            f"--max-tiles must be at least {min_required} for {len(available)} AOIs "
            "(minimum 3 tiles per AOI so every split is represented)"
        )
    exact = {
        aoi: max_tiles * count / total_available for aoi, count in available.items()
    }
    quotas = {
        aoi: min(available[aoi], max(3, math.floor(target)))
        for aoi, target in exact.items()
    }
    while sum(quotas.values()) < max_tiles:
        growable = [aoi for aoi, count in quotas.items() if count < available[aoi]]
        if not growable:
            break
        chosen = max(growable, key=lambda aoi: exact[aoi] - quotas[aoi])
        quotas[chosen] += 1
    while sum(quotas.values()) > max_tiles:
        shrinkable = [aoi for aoi, count in quotas.items() if count > 3]
        chosen = min(shrinkable, key=lambda aoi: exact[aoi] - quotas[aoi])
        quotas[chosen] -= 1
    return quotas


def _build_multi_aoi_manifest(
    aois: list[str],
    image_crs: CRS,
    split_crs_by_aoi: dict[str, str],
    preparation: Preparation,
    samples: list[SnapshotSample],
) -> SnapshotManifest:
    """Record provenance and content hash for a combined multi-AOI snapshot."""
    identity: SnapshotIdentity = {
        "dataset": "SpaceNet 2 Building Detection v2",
        "aoi": ",".join(aois),
        "aois": aois,
        "crs": image_crs.to_string(),
        "split_crs": split_crs_by_aoi[aois[0]],
        "split_crs_by_aoi": split_crs_by_aoi,
        "preparation": preparation,
        "samples": samples,
    }
    snapshot_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    split_maps = {aoi: f"previews/{aoi}-split-map.png" for aoi in aois}
    split_maps_satellite = {
        aoi: f"previews/{aoi}-split-map-satellite.png" for aoi in aois
    }
    visualisations: SnapshotVisualisations = {
        "split_map": split_maps[aois[0]],
        "split_map_satellite": split_maps_satellite[aois[0]],
        "label_gallery": "previews/label-gallery.png",
        "split_maps": split_maps,
        "split_maps_satellite": split_maps_satellite,
    }
    return {
        **identity,
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "dataset_url": "https://spacenet.ai/spacenet-buildings-dataset-v2/",
        "citation": "Van Etten, Lindenbaum & Bacastow (2018), https://arxiv.org/abs/1807.01232",
        "license": "CC BY-SA 4.0",
        "visualisations": visualisations,
    }


def _build_manifest(
    aoi: str,
    image_crs: CRS,
    split_crs: CRS,
    preparation: Preparation,
    samples: list[SnapshotSample],
) -> SnapshotManifest:
    """Record snapshot provenance and hash the data and preparation settings."""
    identity: SnapshotIdentity = {
        "dataset": "SpaceNet 2 Building Detection v2",
        "aoi": aoi,
        "crs": image_crs.to_string(),
        "split_crs": split_crs.to_string(),
        "preparation": preparation,
        "samples": samples,
    }
    snapshot_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **identity,
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "dataset_url": "https://spacenet.ai/spacenet-buildings-dataset-v2/",
        "citation": "Van Etten, Lindenbaum & Bacastow (2018), https://arxiv.org/abs/1807.01232",
        "license": "CC BY-SA 4.0",
        "visualisations": {
            "split_map": "previews/split-map.png",
            "split_map_satellite": "previews/split-map-satellite.png",
            "label_gallery": "previews/label-gallery.png",
        },
    }


def _write_snapshot_previews(
    manifest: SnapshotManifest, stage: Path, gallery_count: int, seed: int
) -> None:
    """Render the maps and label gallery for a staged snapshot."""
    split_maps = manifest["visualisations"].get("split_maps")
    split_maps_satellite = manifest["visualisations"].get("split_maps_satellite")
    if split_maps and split_maps_satellite:
        for aoi_name, rel_path in split_maps.items():
            render_split_map(manifest, stage / rel_path, aoi=aoi_name)
        for aoi_name, rel_path in split_maps_satellite.items():
            render_satellite_split_map(manifest, stage, stage / rel_path, aoi=aoi_name)
    else:
        render_split_map(manifest, stage / manifest["visualisations"]["split_map"])
        render_satellite_split_map(
            manifest,
            stage,
            stage / manifest["visualisations"]["split_map_satellite"],
        )
    render_label_gallery(
        manifest,
        stage,
        stage / manifest["visualisations"]["label_gallery"],
        max_samples=gallery_count,
        seed=seed,
    )


def _format_source_archive_name(aoi: str, source_split: str) -> str:
    """Build the official archive filename for an AOI and source split.

    Args:
        aoi: SpaceNet AOI identifier.
        source_split: Archive split, normally ``train`` or ``test``.

    Returns:
        The conventional SpaceNet archive filename.
    """
    normalized = canonical_aoi(aoi)
    if source_split == "train":
        return f"SN2_buildings_train_{normalized}.tar.gz"
    return f"{normalized}_Test_public.tar.gz"


def _estimate_source_bytes(pairs: list[TileSource], planned_tiles: int) -> int:
    """Estimate combined source imagery and label bytes for ``planned_tiles``."""
    if not pairs or planned_tiles <= 0:
        return 0
    if len(pairs) <= 4:
        total_bytes = sum(
            pair.image_path.stat().st_size + pair.label_path.stat().st_size
            for pair in pairs
        )
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=_prep_worker_count(len(pairs)),
            thread_name_prefix="canopy-stat",
        ) as executor:
            total_bytes = sum(
                executor.map(
                    lambda pair: (
                        pair.image_path.stat().st_size + pair.label_path.stat().st_size
                    ),
                    pairs,
                )
            )
    if planned_tiles >= len(pairs):
        return total_bytes
    return round(total_bytes * (planned_tiles / len(pairs)))


def _copy_and_hash(source: Path, destination: Path) -> str:
    """Copy a source file and return the SHA-256 digest of its contents.

    Create destination parents as needed and preserve source file metadata.

    Args:
        source: Existing file to copy and hash.
        destination: Path at which to write the copy.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the copied bytes.

    Raises:
        OSError: If the source cannot be read or the destination cannot be written.
    """
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        while chunk := src.read(_CHUNK_SIZE):
            digest.update(chunk)
            dst.write(chunk)
    shutil.copystat(source, destination)
    return digest.hexdigest()
