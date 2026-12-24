"""Quick-look overlay visualization for tiled GeoTIFF inference outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.enums import Resampling

from canopy.inference.config import MASK_BUILDING_VALUE, MASK_NODATA_VALUE
from canopy.visualisation import FIGURE_DPI
from canopy.visualisation.data import load_pyplot, stretch_rgb_for_display

DEFAULT_QUICKLOOK_MAX_DIM = 1600


def render_inference_quicklook(
    image_path: Path,
    mask: NDArray[np.uint8],
    *,
    band_order: tuple[int, ...],
    output_path: Path,
    feature_count: int,
    title: str | None = None,
    max_dimension: int = DEFAULT_QUICKLOOK_MAX_DIM,
) -> Path:
    """Save a side-by-side quick-look PNG comparing RGB imagery and footprints.

    Large rasters are downsampled before plotting so quick-look rendering stays
    lightweight on memory-constrained hosts.

    Args:
        image_path: Source RGB GeoTIFF path.
        mask: Predicted mask array (``0`` background, ``1`` building, ``255`` nodata).
        band_order: 1-based RGB band indices read from ``image_path``.
        output_path: Destination PNG path; parent directories are created.
        feature_count: Number of retained footprint polygons for the caption.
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

    overlay[building] = 0.55 * rgb[building] + 0.45 * fill_color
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
