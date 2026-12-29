"""Polygonize predicted masks into RFC 7946 GeoJSON with metric areas."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import rasterio
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from canopy.inference.config import (
    MASK_BUILDING_VALUE,
    OUTPUT_GEOJSON_CRS,
    InferenceError,
)
from canopy.inference.regularize import (
    PolygonRegularizationConfig,
    RegularizationOutcome,
    ensure_valid_geojson_geometry,
    regularize_metric_geometry,
)

GEOJSON_CRS_OBJ = CRS.from_string(OUTPUT_GEOJSON_CRS)


@dataclass(frozen=True)
class VectorizationResult:
    """RFC 7946 GeoJSON footprints and aggregate metric summary.

    Attributes:
        feature_collection: GeoJSON ``FeatureCollection`` in ``EPSG:4326``.
        feature_count: Number of retained building footprint polygons.
        total_area_m2: Sum of retained polygon areas in square metres.
        metric_crs: Projected metre CRS used to measure polygon areas.
        regularized: Whether metric-UTM polygon regularization was applied.
        orthogonalized_count: Number of retained features whose exterior ring
            was orthogonalized to its dominant angle (``0`` when unregularized).
        simplified_only_count: Number of retained features that fell back to
            topology-preserving simplification only (for example circular domes
            or fidelity-guarded roofs).
    """

    feature_collection: dict[str, object]
    feature_count: int
    total_area_m2: float
    metric_crs: CRS
    regularized: bool = False
    orthogonalized_count: int = 0
    simplified_only_count: int = 0


def polygonize_mask(
    mask: NDArray[np.uint8],
    probabilities: NDArray[np.float32],
    *,
    transform: Affine,
    source_crs: CRS,
    min_area_m2: float = 0.0,
    regularization: PolygonRegularizationConfig | None = None,
) -> VectorizationResult:
    """Convert a binary building mask into RFC 7946 ``EPSG:4326`` polygons.

    Each connected building component (8-connected) is converted to a GeoJSON
    polygon, projected to a local UTM metre CRS, optionally simplified and
    orthogonalized when ``regularization`` is provided, measured for
    ``area_m2`` from the final metric polygon, enriched with
    ``mean_probability`` and ``pixel_count``, filtered by ``min_area_m2``, and
    reprojected to RFC 7946 ``EPSG:4326``.

    Note that semantic segmentation masks do not separate touching buildings;
    adjacent predicted rooftops merge into a single polygon.

    Args:
        mask: Predicted mask array (``0`` background, ``1`` building, ``255`` nodata).
        probabilities: Blended building probabilities aligned to ``mask``.
        transform: Affine transform mapping pixel coordinates to ``source_crs``.
        source_crs: Coordinate reference system of ``mask``.
        min_area_m2: Minimum final metric polygon area in square metres to
            retain.
        regularization: Optional validated metric-UTM polygon regularization
            configuration. Pass ``None`` to emit raw raster-traced polygons.

    Returns:
        RFC 7946 ``FeatureCollection``, feature count, total metric area,
        metric CRS, and regularization outcome counts.
    """
    height, width = mask.shape
    bounds = rasterio.transform.array_bounds(height, width, transform)
    metric_crs = _derive_local_utm_crs(source_crs, bounds)
    inv_transform = ~transform
    same_metric_crs = source_crs == metric_crs
    same_geojson_crs = source_crs == GEOJSON_CRS_OBJ

    foreground = mask == MASK_BUILDING_VALUE
    features: list[dict[str, object]] = []
    total_area_m2 = 0.0
    feature_id = 0
    orthogonalized_count = 0
    simplified_only_count = 0

    for raw_geom, value in shapes(
        mask,
        mask=foreground,
        connectivity=8,
        transform=transform,
    ):
        if int(value) != MASK_BUILDING_VALUE:
            continue
        metric_geom = (
            raw_geom
            if same_metric_crs
            else transform_geom(source_crs, metric_crs, raw_geom, precision=-1)
        )
        outcome: RegularizationOutcome | None = None
        if regularization is not None:
            reg_result = regularize_metric_geometry(metric_geom, regularization)
            final_metric_geom = reg_result.geometry
            outcome = reg_result.outcome
        else:
            final_metric_geom = metric_geom

        area_m2 = _geometry_area_m2(final_metric_geom)
        if area_m2 < min_area_m2:
            continue

        pixel_count, mean_prob = _polygon_probability_stats(
            raw_geom,
            mask=mask,
            probabilities=probabilities,
            transform=transform,
            inv_transform=inv_transform,
        )
        if regularization is not None:
            reprojected = transform_geom(
                metric_crs, GEOJSON_CRS_OBJ, final_metric_geom, precision=7
            )
            geojson_geom = ensure_valid_geojson_geometry(reprojected)
            if outcome is RegularizationOutcome.ORTHOGONALIZED:
                orthogonalized_count += 1
            elif outcome is RegularizationOutcome.SIMPLIFIED:
                simplified_only_count += 1
        else:
            geojson_geom = (
                raw_geom
                if same_geojson_crs
                else transform_geom(source_crs, GEOJSON_CRS_OBJ, raw_geom, precision=7)
            )

        feature_id += 1
        total_area_m2 += area_m2
        features.append(
            {
                "type": "Feature",
                "id": feature_id,
                "properties": {
                    "id": feature_id,
                    "area_m2": round(area_m2, 2),
                    "mean_probability": round(mean_prob, 4),
                    "pixel_count": pixel_count,
                },
                "geometry": geojson_geom,
            }
        )

    collection: dict[str, object] = {
        "type": "FeatureCollection",
        "features": features,
    }
    return VectorizationResult(
        feature_collection=collection,
        feature_count=len(features),
        total_area_m2=total_area_m2,
        metric_crs=metric_crs,
        regularized=regularization is not None,
        orthogonalized_count=orthogonalized_count,
        simplified_only_count=simplified_only_count,
    )


def _derive_local_utm_crs(
    source_crs: CRS, bounds: tuple[float, float, float, float]
) -> CRS:
    """Derive the local UTM CRS from raster bounds independently of ``source_crs``.

    Always projecting into local UTM avoids severe areal distortion from
    non-equal-area metre projections such as Web Mercator (``EPSG:3857``).
    """
    west, south, east, north = transform_bounds(source_crs, GEOJSON_CRS_OBJ, *bounds)
    longitude = (west + east) / 2.0
    latitude = (south + north) / 2.0
    if not -80.0 <= latitude <= 84.0:
        raise InferenceError(
            f"Cannot derive local UTM area CRS for latitude {latitude:g}"
        )
    zone = min(60, max(1, math.floor((longitude + 180.0) / 6.0) + 1))
    epsg = (32600 if latitude >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _ring_area(ring: object) -> float:
    """Compute unsigned planar area of one coordinate ring via the Shoelace formula."""
    if not isinstance(ring, (list, tuple)) or len(ring) < 3:
        return 0.0
    coords = np.asarray(ring, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        return 0.0
    x = coords[:, 0]
    y = coords[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _polygon_area(rings: object) -> float:
    """Return exterior ring area minus interior hole ring areas."""
    if not isinstance(rings, (list, tuple)) or not rings:
        return 0.0
    exterior = _ring_area(rings[0])
    holes = sum(_ring_area(hole) for hole in rings[1:])
    return max(0.0, exterior - holes)


def _geometry_area_m2(geometry: dict[str, object]) -> float:
    """Compute planar area in square metres for a projected Polygon/MultiPolygon."""
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates")
    if geom_type == "Polygon":
        return _polygon_area(coords)
    if geom_type == "MultiPolygon" and isinstance(coords, (list, tuple)):
        return sum(_polygon_area(polygon) for polygon in coords)
    return 0.0


def _polygon_probability_stats(
    geometry: dict[str, object],
    *,
    mask: NDArray[np.uint8],
    probabilities: NDArray[np.float32],
    transform: Affine,
    inv_transform: Affine,
) -> tuple[int, float]:
    """Compute exact pixel count and mean probability inside one polygon."""
    height, width = mask.shape
    coords = geometry.get("coordinates")
    if not isinstance(coords, (list, tuple)) or not coords:
        return 0, 0.0
    exterior = coords[0]
    if not isinstance(exterior, (list, tuple)) or not exterior:
        return 0, 0.0

    cols: list[float] = []
    rows: list[float] = []
    for point in exterior:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            col, row = inv_transform @ (float(point[0]), float(point[1]))
            cols.append(col)
            rows.append(row)
    if not cols or not rows:
        return 0, 0.0

    col_min = max(0, math.floor(min(cols)))
    col_max = min(width, math.ceil(max(cols)))
    row_min = max(0, math.floor(min(rows)))
    row_max = min(height, math.ceil(max(rows)))
    box_w = max(1, col_max - col_min)
    box_h = max(1, row_max - row_min)
    box_window = Window(col_min, row_min, box_w, box_h)
    box_transform = window_transform(box_window, transform)

    poly_mask = rasterize(
        [(geometry, 1)],
        out_shape=(box_h, box_w),
        transform=box_transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    )
    sub_mask = (poly_mask == 1) & (
        mask[row_min : row_min + box_h, col_min : col_min + box_w]
        == MASK_BUILDING_VALUE
    )
    pixel_count = int(sub_mask.sum())
    if pixel_count == 0:
        fallback = (
            mask[row_min : row_min + box_h, col_min : col_min + box_w]
            == MASK_BUILDING_VALUE
        )
        pixel_count = int(fallback.sum())
        if pixel_count == 0:
            return 0, 0.0
        sub_mask = fallback
    sub_probs = probabilities[row_min : row_min + box_h, col_min : col_min + box_w][
        sub_mask
    ]
    valid_probs = sub_probs[np.isfinite(sub_probs)]
    mean_prob = float(valid_probs.mean()) if valid_probs.size else 0.0
    return pixel_count, mean_prob
