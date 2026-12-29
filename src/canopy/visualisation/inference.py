"""Quick-look overlay visualization for tiled GeoTIFF inference outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import transform_geom

from canopy.inference.config import (
    MASK_BUILDING_VALUE,
    MASK_NODATA_VALUE,
    OUTPUT_GEOJSON_CRS,
)
from canopy.visualisation import FIGURE_DPI
from canopy.visualisation.data import load_pyplot, stretch_rgb_for_display

DEFAULT_QUICKLOOK_MAX_DIM = 1600
GEOJSON_CRS_OBJ = CRS.from_string(OUTPUT_GEOJSON_CRS)


def render_inference_quicklook(
    image_path: Path,
    mask: NDArray[np.uint8],
    *,
    band_order: tuple[int, ...],
    output_path: Path,
    feature_count: int,
    feature_collection: dict[str, object] | None = None,
    source_crs: CRS | None = None,
    transform: Affine | None = None,
    title: str | None = None,
    max_dimension: int = DEFAULT_QUICKLOOK_MAX_DIM,
) -> Path:
    """Save a side-by-side quick-look PNG comparing RGB imagery and footprints.

    Large rasters are downsampled before plotting so quick-look rendering stays
    lightweight on memory-constrained hosts. When ``feature_collection``,
    ``source_crs``, and ``transform`` are supplied (for example when polygon
    regularization is enabled), crisp vector polygon outlines are drawn over
    the semi-transparent raster mask fill instead of raster pixel edges.

    Args:
        image_path: Source RGB GeoTIFF path.
        mask: Predicted mask array (``0`` background, ``1`` building, ``255`` nodata).
        band_order: 1-based RGB band indices read from ``image_path``.
        output_path: Destination PNG path; parent directories are created.
        feature_count: Number of retained footprint polygons for the caption.
        feature_collection: Optional RFC 7946 ``EPSG:4326`` GeoJSON
            ``FeatureCollection`` whose outlines should be drawn on the overlay.
        source_crs: CRS of ``mask`` (required when ``feature_collection`` is set).
        transform: Affine transform of ``mask`` (required when
            ``feature_collection`` is set).
        title: Optional custom figure title.
        max_dimension: Maximum width/height in pixels for quick-look resampling.

    Returns:
        Resolved path to the saved PNG image.
    """
    height, width = mask.shape
    scale = min(1.0, max_dimension / max(height, width))
    out_h = max(1, round(height * scale))
    out_w = max(1, round(width * scale))

    with rasterio.open(image_path) as source:
        rgb_bands = source.read(
            list(band_order),
            out_shape=(len(band_order), out_h, out_w),
            resampling=Resampling.bilinear,
        ).astype(np.float32)

    if (out_h, out_w) != (height, width):
        row_idx = np.linspace(0, height - 1, out_h).round().astype(np.intp)
        col_idx = np.linspace(0, width - 1, out_w).round().astype(np.intp)
        display_mask = mask[np.ix_(row_idx, col_idx)]
    else:
        display_mask = mask

    observed = display_mask != MASK_NODATA_VALUE
    building = display_mask == MASK_BUILDING_VALUE
    rgb = stretch_rgb_for_display(rgb_bands, observed)

    overlay = rgb.copy()
    fill_color = np.asarray((0.10, 0.72, 0.34), dtype=np.float32)
    outline_color = np.asarray((1.0, 0.90, 0.15), dtype=np.float32)
    nodata_color = np.asarray((0.45, 0.45, 0.45), dtype=np.float32)

    draw_vectors = (
        feature_collection is not None
        and source_crs is not None
        and transform is not None
    )
    overlay[building] = 0.55 * rgb[building] + 0.45 * fill_color
    if not draw_vectors:
        edges = _binary_outline(building)
        overlay[edges] = outline_color
    overlay[~observed] = nodata_color

    plt = load_pyplot()
    aspect = out_w / max(1, out_h)
    panel_height = 5.5
    panel_width = max(4.0, min(8.0, panel_height * aspect))
    figure, (left_axis, right_axis) = plt.subplots(
        1, 2, figsize=(panel_width * 2 + 0.6, panel_height + 0.9)
    )
    left_axis.imshow(rgb)
    left_axis.set_title(f"Source RGB ({width} × {height})")
    left_axis.set_axis_off()

    right_axis.imshow(overlay)
    if draw_vectors:
        assert feature_collection is not None
        assert source_crs is not None
        assert transform is not None
        _plot_geojson_outlines(
            right_axis,
            feature_collection,
            source_crs=source_crs,
            transform=transform,
            scale_x=out_w / max(1, width),
            scale_y=out_h / max(1, height),
        )
        right_axis.set_xlim(-0.5, out_w - 0.5)
        right_axis.set_ylim(out_h - 0.5, -0.5)
        right_axis.set_title(
            f"Regularized footprints ({feature_count} polygons · green=mask, yellow=vectors)"
        )
    else:
        right_axis.set_title(
            f"Predicted footprints ({feature_count} polygons · green=mask, yellow=outline)"
        )
    right_axis.set_axis_off()

    figure.suptitle(title or f"Canopy inference · {image_path.name}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output_path, dpi=FIGURE_DPI, facecolor="white")
    finally:
        plt.close(figure)
    return output_path.resolve()


def _plot_geojson_outlines(
    axis: object,
    feature_collection: dict[str, object],
    *,
    source_crs: CRS,
    transform: Affine,
    scale_x: float,
    scale_y: float,
) -> None:
    """Plot exterior and interior GeoJSON polygon rings onto a raster display axis."""
    from matplotlib.axes import Axes

    if not isinstance(axis, Axes):
        return
    raw_features = feature_collection.get("features")
    if not isinstance(raw_features, list):
        return
    inv_transform = ~transform
    same_crs = source_crs == GEOJSON_CRS_OBJ

    for feature in raw_features:
        if not isinstance(feature, dict):
            continue
        geom = feature.get("geometry")
        if not isinstance(geom, dict):
            continue
        projected = (
            geom
            if same_crs
            else transform_geom(GEOJSON_CRS_OBJ, source_crs, geom, precision=-1)
        )
        for ring in _iter_polygon_rings(projected):
            cols: list[float] = []
            rows: list[float] = []
            for pt in ring:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    col, row = inv_transform @ (float(pt[0]), float(pt[1]))
                    cols.append(col * scale_x - 0.5)
                    rows.append(row * scale_y - 0.5)
            if len(cols) >= 2:
                axis.plot(cols, rows, color="#ffe626", linewidth=1.1)


def _iter_polygon_rings(geometry: dict[str, object]) -> list[list[object]]:
    """Collect coordinate rings from a GeoJSON Polygon or MultiPolygon."""
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates")
    rings: list[list[object]] = []
    if geom_type == "Polygon" and isinstance(coords, (list, tuple)):
        for ring in coords:
            if isinstance(ring, (list, tuple)):
                rings.append(list(ring))
    elif geom_type == "MultiPolygon" and isinstance(coords, (list, tuple)):
        for poly in coords:
            if isinstance(poly, (list, tuple)):
                for ring in poly:
                    if isinstance(ring, (list, tuple)):
                        rings.append(list(ring))
    return rings


def _binary_outline(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return 1-pixel inner boundary of a boolean foreground mask."""
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return mask
    eroded = np.zeros_like(mask, dtype=bool)
    eroded[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    return mask & ~eroded
