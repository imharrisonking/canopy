"""Polygon-derived boundary/contact targets and ground-truth building instances.

Preserves individual SpaceNet 2 building polygons as instance ground truth and
derives raster boundary/contact targets aligned to each tile's image grid.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_geom
from shapely import Geometry, STRtree, force_2d
from shapely.affinity import affine_transform
from shapely.geometry import box as shapely_box
from shapely.geometry import mapping, shape
from shapely.validation import make_valid

from canopy.data.spacenet_masks import (
    MultiPolygon,
    Polygon,
    read_projected_footprints,
)
from canopy.data.spacenet_splits import derive_metric_crs

DEFAULT_BOUNDARY_WIDTH_PX = 2
DEFAULT_CONTACT_GAP_PX = 2
DEFAULT_ADJOINING_DISTANCE_M = 1.0
DEFAULT_BORDER_MARGIN_PX = 1.0
DEFAULT_MIN_INSTANCE_AREA_M2 = 10.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroundTruthInstance:
    """One ground-truth building polygon in both pixel and local metric CRS.

    Attributes:
        instance_id: Stable 1-based identifier within the tile.
        geometry_px: Valid polygonal geometry in tile pixel coordinates.
        geometry_metric: Valid polygonal geometry in local projected metres.
        area_m2: Planimetric footprint area in square metres.
        touches_tile_border: Whether the polygon touches or lies within
            ``border_margin_px`` of the tile edge (potentially clipped).
        is_adjoining: Whether this polygon is geometrically close to another
            distinct building polygon or merges with one in an 8-connected
            binary rasterization.
        merged_in_binary_gt: Whether this polygon merges with at least one
            other distinct GT polygon under standard 8-connected binary
            rasterization.
    """

    instance_id: int
    geometry_px: Geometry
    geometry_metric: Geometry
    area_m2: float
    touches_tile_border: bool
    is_adjoining: bool
    merged_in_binary_gt: bool


@dataclass(frozen=True)
class TileInstances:
    """Ground-truth building instances and adjoining-building diagnostics for one tile.

    Attributes:
        tile_id: Stable manifest tile identifier.
        height: Tile raster height in pixels.
        width: Tile raster width in pixels.
        source_crs: Image coordinate reference system.
        metric_crs: Local projected metre CRS used for area and distance checks.
        instances: Retained valid polygonal building instances in the tile.
        adjoining_pair_count: Number of unordered distinct GT polygon pairs
            within ``adjoining_distance_m`` or merged in binary rasterization.
        binary_merged_pair_count: Number of unordered distinct GT polygon pairs
            that collapse into a single 8-connected binary foreground component.
    """

    tile_id: str
    height: int
    width: int
    source_crs: CRS
    metric_crs: CRS
    instances: tuple[GroundTruthInstance, ...]
    adjoining_pair_count: int
    binary_merged_pair_count: int

    @property
    def has_adjoining_buildings(self) -> bool:
        """Return ``True`` if this tile contains at least one adjoining pair."""
        return self.adjoining_pair_count > 0

    @property
    def has_binary_merged_buildings(self) -> bool:
        """Return ``True`` if binary rasterization merges distinct GT buildings."""
        return self.binary_merged_pair_count > 0


def _ensure_polygonal(geometry: Geometry) -> Geometry | None:
    """Repair invalid geometries and retain only polygonal area components."""
    if geometry.is_empty:
        return None
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    if geometry.is_empty:
        return None
    geom_type = geometry.geom_type
    if geom_type in {"Polygon", "MultiPolygon"}:
        return geometry if geometry.area > 0.0 else None
    if geom_type == "GeometryCollection":
        polys = [
            member
            for member in geometry.geoms
            if member.geom_type in {"Polygon", "MultiPolygon"} and member.area > 0.0
        ]
        if not polys:
            return None
        from shapely.ops import unary_union

        merged = unary_union(polys)
        return merged if not merged.is_empty and merged.area > 0.0 else None
    return None


def _apply_affine_2d(geometry: Geometry, transform: Affine) -> Geometry:
    """Apply a 2D rasterio ``Affine`` matrix to a Shapely geometry (dropping Z)."""
    geom_2d = force_2d(geometry)
    return affine_transform(
        geom_2d,
        [
            transform.a,
            transform.b,
            transform.d,
            transform.e,
            transform.c,
            transform.f,
        ],
    )


def _to_pixel_geometry(
    geometry_in_image_crs: Polygon | MultiPolygon,
    inv_transform: Affine,
    *,
    width: int,
    height: int,
) -> Geometry | None:
    """Convert one GeoJSON geometry in image CRS into clipped pixel coordinates."""
    raw_geom = force_2d(shape(geometry_in_image_crs))
    valid_geom = _ensure_polygonal(raw_geom)
    if valid_geom is None:
        return None

    px_geom = _apply_affine_2d(valid_geom, inv_transform)
    px_geom = _ensure_polygonal(px_geom)
    if px_geom is None:
        return None
    tile_box = shapely_box(0.0, 0.0, float(width), float(height))
    clipped = px_geom.intersection(tile_box)
    return _ensure_polygonal(clipped)


def _touches_border(
    geometry_px: Geometry,
    *,
    width: int,
    height: int,
    margin_px: float,
) -> bool:
    """Return ``True`` if a pixel-space geometry comes within ``margin_px`` of an edge."""
    min_x, min_y, max_x, max_y = geometry_px.bounds
    return (
        min_x <= margin_px
        or min_y <= margin_px
        or max_x >= (float(width) - margin_px)
        or max_y >= (float(height) - margin_px)
    )


def rasterize_boundary_target_from_geometries(
    geometries: Sequence[Polygon | MultiPolygon],
    *,
    height: int,
    width: int,
    transform: Affine,
    valid: NDArray[np.bool_],
    boundary_width_px: int = DEFAULT_BOUNDARY_WIDTH_PX,
    contact_gap_px: int = DEFAULT_CONTACT_GAP_PX,
) -> NDArray[np.uint8]:
    """Rasterize a polygon-derived boundary and inter-building contact target.

    Every building polygon contributes a stroke around its exterior and
    interior rings of width ``boundary_width_px``. In addition, any narrow
    contact gap between distinct polygons within ``contact_gap_px`` pixels is
    marked so touching and near-touching roofs have an explicit separation seam.

    Args:
        geometries: Building polygons already reprojected to the image CRS.
        height: Raster height in pixels.
        width: Raster width in pixels.
        transform: Image affine transform mapping pixel coords to image CRS.
        valid: Boolean observed-pixel mask (``False`` indicates image nodata).
        boundary_width_px: Width in pixels of the perimeter stroke around each
            building polygon (must be positive).
        contact_gap_px: Maximum gap in pixels between distinct polygons to mark
            as a contact zone (``0`` disables contact-gap expansion).

    Returns:
        ``uint8`` array of shape ``(height, width)`` with ``1`` for boundary or
        contact pixels, ``0`` for observed non-boundary pixels, and ``255`` for
        nodata.

    Raises:
        ValueError: If ``boundary_width_px`` or ``contact_gap_px`` is invalid.
    """
    if boundary_width_px < 1:
        raise ValueError("boundary_width_px must be at least 1")
    if contact_gap_px < 0:
        raise ValueError("contact_gap_px must be non-negative")

    boundary_mask = np.zeros((height, width), dtype=np.uint8)
    inv_transform = ~transform
    pixel_polygons: list[Geometry] = []
    for geometry in geometries:
        px_poly = _to_pixel_geometry(
            geometry, inv_transform, width=width, height=height
        )
        if px_poly is not None:
            pixel_polygons.append(px_poly)

    shapes_to_burn: list[tuple[dict[str, object], int]] = []
    half_width = float(boundary_width_px) / 2.0
    for px_poly in pixel_polygons:
        outline = px_poly.boundary.buffer(
            half_width, cap_style="flat", join_style="mitre"
        )
        if not outline.is_empty:
            shapes_to_burn.append((mapping(outline), 1))

    if contact_gap_px > 0 and len(pixel_polygons) >= 2:
        contact_radius = float(contact_gap_px) / 2.0 + 0.5
        expanded = [poly.buffer(contact_radius) for poly in pixel_polygons]
        tree = STRtree(expanded)
        for index, expanded_poly in enumerate(expanded):
            for candidate_index in tree.query(expanded_poly):
                other_index = int(candidate_index)
                if other_index <= index:
                    continue
                overlap = expanded_poly.intersection(expanded[other_index])
                if not overlap.is_empty and overlap.area > 0.0:
                    shapes_to_burn.append((mapping(overlap), 1))

    if shapes_to_burn:
        boundary_mask = rasterize(
            shapes_to_burn,
            out_shape=(height, width),
            transform=Affine.identity(),
            fill=0,
            dtype="uint8",
            all_touched=True,
        )

    boundary_mask[~valid] = 255
    return boundary_mask


def rasterize_boundary_target(
    image_path: Path,
    label_path: Path,
    *,
    boundary_width_px: int = DEFAULT_BOUNDARY_WIDTH_PX,
    contact_gap_px: int = DEFAULT_CONTACT_GAP_PX,
) -> NDArray[np.uint8]:
    """Read a paired tile image and GeoJSON and rasterize its boundary target.

    Args:
        image_path: Georeferenced RGB tile GeoTIFF.
        label_path: Paired SpaceNet 2 building footprint GeoJSON.
        boundary_width_px: Polygon perimeter stroke width in pixels.
        contact_gap_px: Contact-zone expansion radius between distinct polygons.

    Returns:
        ``uint8`` mask of shape ``(height, width)`` with values ``0``, ``1``,
        and ``255`` (nodata).
    """
    with rasterio.open(image_path) as image:
        source_crs = image.crs
        if source_crs is None:
            raise ValueError(f"Image {image_path} has no CRS")
        valid = image.dataset_mask() > 0
        geometries = read_projected_footprints(label_path, source_crs)
        return rasterize_boundary_target_from_geometries(
            geometries,
            height=int(image.height),
            width=int(image.width),
            transform=image.transform,
            valid=valid,
            boundary_width_px=boundary_width_px,
            contact_gap_px=contact_gap_px,
        )


def _find_binary_merged_pairs(
    pixel_polygons: Sequence[Geometry],
    *,
    height: int,
    width: int,
    valid: NDArray[np.bool_],
) -> set[tuple[int, int]]:
    """Find distinct GT polygon pairs merged by 8-connected binary rasterization."""
    if len(pixel_polygons) < 2:
        return set()

    binary_mask = rasterize(
        ((mapping(poly), 1) for poly in pixel_polygons),
        out_shape=(height, width),
        transform=Affine.identity(),
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    binary_mask[~valid] = 0
    if not np.any(binary_mask):
        return set()

    comp_shapes = [
        (geom, component_id)
        for component_id, (geom, value) in enumerate(
            shapes(binary_mask, mask=binary_mask == 1, connectivity=8),
            start=1,
        )
        if int(value) == 1
    ]
    if not comp_shapes:
        return set()
    component_map = rasterize(
        comp_shapes,
        out_shape=(height, width),
        transform=Affine.identity(),
        fill=0,
        dtype="int32",
        all_touched=False,
    )

    component_members: dict[int, list[int]] = {}
    for index, poly in enumerate(pixel_polygons):
        poly_mask = rasterize(
            [(mapping(poly), 1)],
            out_shape=(height, width),
            transform=Affine.identity(),
            fill=0,
            dtype="uint8",
            all_touched=False,
        )
        comp_ids = np.unique(component_map[(poly_mask == 1) & valid])
        for raw_cid in comp_ids:
            cid = int(raw_cid)
            if cid > 0:
                component_members.setdefault(cid, []).append(index)

    merged_pairs: set[tuple[int, int]] = set()
    for members in component_members.values():
        unique_members = sorted(set(members))
        if len(unique_members) < 2:
            continue
        for pos, first in enumerate(unique_members):
            for second in unique_members[pos + 1 :]:
                merged_pairs.add((first, second))
    return merged_pairs


def extract_tile_instances(
    image_path: Path,
    label_path: Path,
    *,
    tile_id: str,
    adjoining_distance_m: float = DEFAULT_ADJOINING_DISTANCE_M,
    border_margin_px: float = DEFAULT_BORDER_MARGIN_PX,
) -> TileInstances:
    """Extract individual GT building polygons and adjoining-pair flags for one tile.

    Args:
        image_path: Georeferenced RGB tile GeoTIFF.
        label_path: Paired SpaceNet 2 GeoJSON building annotations.
        tile_id: Stable manifest tile identifier.
        adjoining_distance_m: Maximum metric distance in metres between two
            distinct buildings to classify them as adjoining.
        border_margin_px: Pixel margin along tile edges used to flag
            potentially tile-clipped buildings.

    Returns:
        ``TileInstances`` with metric/pixel geometries and adjoining statistics.
    """
    if adjoining_distance_m < 0.0:
        raise ValueError("adjoining_distance_m must be non-negative")
    if border_margin_px < 0.0:
        raise ValueError("border_margin_px must be non-negative")

    with rasterio.open(image_path) as image:
        source_crs = image.crs
        if source_crs is None:
            raise ValueError(f"Image {image_path} has no CRS")
        height = int(image.height)
        width = int(image.width)
        transform = image.transform
        inv_transform = ~transform
        bounds = image.bounds
        valid = image.dataset_mask() > 0

    metric_crs = derive_metric_crs(source_crs, bounds)
    same_metric_crs = source_crs == metric_crs
    geometries = read_projected_footprints(label_path, source_crs)

    observed_geom_px: Geometry | None = None
    if not np.all(valid):
        valid_parts = [
            shape(geom)
            for geom, val in shapes(
                valid.astype(np.uint8),
                mask=valid,
                connectivity=8,
            )
            if int(val) == 1
        ]
        if not valid_parts:
            return TileInstances(
                tile_id=tile_id,
                height=height,
                width=width,
                source_crs=source_crs,
                metric_crs=metric_crs,
                instances=(),
                adjoining_pair_count=0,
                binary_merged_pair_count=0,
            )
        from shapely.ops import unary_union

        observed_geom_px = _ensure_polygonal(unary_union(valid_parts))
        if observed_geom_px is None:
            return TileInstances(
                tile_id=tile_id,
                height=height,
                width=width,
                source_crs=source_crs,
                metric_crs=metric_crs,
                instances=(),
                adjoining_pair_count=0,
                binary_merged_pair_count=0,
            )

    pixel_geoms: list[Geometry] = []
    metric_geoms: list[Geometry] = []
    border_flags: list[bool] = []
    for geom_in_image_crs in geometries:
        px_geom = _to_pixel_geometry(
            geom_in_image_crs, inv_transform, width=width, height=height
        )
        if px_geom is None:
            continue
        if observed_geom_px is not None:
            px_geom = _ensure_polygonal(px_geom.intersection(observed_geom_px))
            if px_geom is None:
                continue
        clipped_image_crs = _apply_affine_2d(px_geom, transform)
        clipped_mapping = mapping(clipped_image_crs)
        metric_mapping = (
            clipped_mapping
            if same_metric_crs
            else transform_geom(source_crs, metric_crs, clipped_mapping, precision=-1)
        )
        metric_geom = _ensure_polygonal(shape(metric_mapping))
        if metric_geom is None or metric_geom.area <= 0.0:
            continue
        pixel_geoms.append(px_geom)
        metric_geoms.append(metric_geom)
        border_flags.append(
            _touches_border(
                px_geom,
                width=width,
                height=height,
                margin_px=border_margin_px,
            )
        )

    binary_merged_pairs = _find_binary_merged_pairs(
        pixel_geoms, height=height, width=width, valid=valid
    )
    adjoining_pairs: set[tuple[int, int]] = set(binary_merged_pairs)
    if len(metric_geoms) >= 2:
        expanded_metric = [
            geom.buffer(adjoining_distance_m / 2.0) for geom in metric_geoms
        ]
        tree = STRtree(expanded_metric)
        for index, geom in enumerate(metric_geoms):
            for candidate_index in tree.query(expanded_metric[index]):
                other_index = int(candidate_index)
                if other_index <= index:
                    continue
                if geom.distance(metric_geoms[other_index]) <= adjoining_distance_m:
                    adjoining_pairs.add((index, other_index))

    adjoining_indices = {idx for pair in adjoining_pairs for idx in pair}
    binary_merged_indices = {idx for pair in binary_merged_pairs for idx in pair}

    instances = tuple(
        GroundTruthInstance(
            instance_id=index + 1,
            geometry_px=pixel_geoms[index],
            geometry_metric=metric_geoms[index],
            area_m2=float(metric_geoms[index].area),
            touches_tile_border=border_flags[index],
            is_adjoining=index in adjoining_indices,
            merged_in_binary_gt=index in binary_merged_indices,
        )
        for index in range(len(pixel_geoms))
    )
    return TileInstances(
        tile_id=tile_id,
        height=height,
        width=width,
        source_crs=source_crs,
        metric_crs=metric_crs,
        instances=instances,
        adjoining_pair_count=len(adjoining_pairs),
        binary_merged_pair_count=len(binary_merged_pairs),
    )
