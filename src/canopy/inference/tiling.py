"""Sliding-window tiled GeoTIFF inference with smooth overlap blending."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.windows import Window
from torch import nn

from canopy.inference.config import (
    MASK_BUILDING_VALUE,
    MASK_NODATA_VALUE,
    MIN_WINDOW_SIZE,
    InferenceError,
    InferenceSettings,
    validate_inference_settings,
)
from canopy.resources import check_local_inference_resources

logger = logging.getLogger(__name__)

MIN_BLEND_WEIGHT = 1e-3


@dataclass(frozen=True)
class RasterPrediction:
    """In-memory prediction arrays aligned to the input GeoTIFF grid.

    Attributes:
        mask: Binary segmentation mask with ``0`` background, ``1`` building,
            and ``255`` nodata, shaped ``(height, width)``.
        probabilities: Blended foreground probabilities in ``[0, 1]`` for
            observed pixels and ``NaN`` for nodata, shaped ``(height, width)``.
        observed: Boolean validity mask where ``True`` indicates valid imagery.
        crs: Coordinate reference system of the source raster.
        transform: Affine pixel-to-coordinate transform of the source raster.
        width: Raster width in pixels.
        height: Raster height in pixels.
        window_count: Total number of tiled inference windows evaluated.
    """

    mask: NDArray[np.uint8]
    probabilities: NDArray[np.float32]
    observed: NDArray[np.bool_]
    crs: CRS
    transform: Affine
    width: int
    height: int
    window_count: int


def compute_window_starts(length: int, tile_size: int, overlap: int) -> tuple[int, ...]:
    """Compute ordered 1D window offsets covering ``[0, length)`` with overlap.

    The final window is anchored to ``length - tile_size`` when ``length``
    exceeds ``tile_size`` so full-sized tiles are fed to the network without
    unnecessary border padding.

    Args:
        length: Total raster dimension (width or height) in pixels.
        tile_size: Window dimension in pixels.
        overlap: Overlap between consecutive windows in pixels.

    Returns:
        Sorted unique pixel start offsets.
    """
    if length <= tile_size:
        return (0,)
    stride = tile_size - overlap
    starts: list[int] = []
    pos = 0
    while pos + tile_size < length:
        starts.append(pos)
        pos += stride
    last = length - tile_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return tuple(starts)


def build_blend_weights(
    window_height: int,
    window_width: int,
    overlap: int,
    *,
    touches_top: bool,
    touches_bottom: bool,
    touches_left: bool,
    touches_right: bool,
) -> NDArray[np.float32]:
    """Build a 2D raised-cosine blending window that tapers only on internal seams.

    Outer raster borders keep weight ``1.0`` so border predictions are never
    down-weighted, while overlapping internal seams taper smoothly from
    ``MIN_BLEND_WEIGHT`` to ``1.0`` over ``overlap`` pixels.

    Args:
        window_height: Window height in pixels.
        window_width: Window width in pixels.
        overlap: Overlap width in pixels.
        touches_top: Whether this window starts at raster row ``0``.
        touches_bottom: Whether this window ends at the raster bottom edge.
        touches_left: Whether this window starts at raster column ``0``.
        touches_right: Whether this window ends at the raster right edge.

    Returns:
        Float32 weight array shaped ``(window_height, window_width)``.
    """
    wy = _axis_blend_weights(
        window_height,
        overlap,
        taper_start=not touches_top,
        taper_end=not touches_bottom,
    )
    wx = _axis_blend_weights(
        window_width,
        overlap,
        taper_start=not touches_left,
        taper_end=not touches_right,
    )
    return np.outer(wy, wx).astype(np.float32)


def _axis_blend_weights(
    length: int,
    overlap: int,
    *,
    taper_start: bool,
    taper_end: bool,
) -> NDArray[np.float32]:
    weights = np.ones(length, dtype=np.float32)
    if overlap <= 0:
        return weights
    ramp_len = min(overlap, length)
    indices = np.arange(ramp_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * (indices + 0.5) / ramp_len))
    ramp = np.clip(ramp, MIN_BLEND_WEIGHT, 1.0).astype(np.float32)
    if taper_start:
        weights[:ramp_len] = np.minimum(weights[:ramp_len], ramp)
    if taper_end:
        weights[-ramp_len:] = np.minimum(weights[-ramp_len:], ramp[::-1])
    return weights


def predict_raster_windows(
    image_path: Path,
    model: nn.Module,
    settings: InferenceSettings,
    *,
    device: torch.device,
    allow_heavy_local: bool = False,
) -> RasterPrediction:
    """Run sliding-window segmentation over a georeferenced GeoTIFF.

    Strictly validates that the input raster has a CRS and matches
    ``settings.in_channels`` bands. Preserves raster nodata as mask value
    ``255`` and probability ``NaN``.

    Args:
        image_path: Path to an existing input GeoTIFF.
        model: Loaded PyTorch model in eval mode on ``device``.
        settings: Validated inference configuration.
        device: PyTorch device hosting ``model``.
        allow_heavy_local: Bypass the local host RAM guard for very large
            CPU rasters.

    Returns:
        Blended probabilities, binary/nodata mask, validity mask, and raster
        georeferencing metadata.

    Raises:
        InferenceError: If the GeoTIFF lacks a CRS or fails strict band checks.
        ResourceGuardError: If a large CPU raster exceeds host RAM limits.
    """
    validate_inference_settings(settings)
    resolved_image = image_path.resolve(strict=True)

    with rasterio.open(resolved_image) as source:
        if source.crs is None:
            raise InferenceError(
                f"Input GeoTIFF has no coordinate reference system (CRS): {resolved_image}"
            )
        if source.count != settings.in_channels:
            raise InferenceError(
                f"Input GeoTIFF {resolved_image} has {source.count} bands; "
                f"model strictly requires {settings.in_channels} bands "
                f"(band_order={list(settings.band_order)})"
            )
        if max(settings.band_order) > source.count:
            raise InferenceError(
                f"Requested band_order {list(settings.band_order)} exceeds "
                f"raster band count ({source.count}) in {resolved_image}"
            )
        width = int(source.width)
        height = int(source.height)
        if width < 1 or height < 1:
            raise InferenceError(
                f"Input GeoTIFF has empty dimensions: {resolved_image}"
            )

        check_local_inference_resources(
            device_type=device.type,
            width=width,
            height=height,
            allow_heavy_local=allow_heavy_local,
        )

        source_crs = source.crs
        transform = source.transform
        observed = source.dataset_mask() > 0

        row_starts = compute_window_starts(height, settings.tile_size, settings.overlap)
        col_starts = compute_window_starts(width, settings.tile_size, settings.overlap)
        window_count = len(row_starts) * len(col_starts)
        logger.info(
            "Running tiled inference on %s (%dx%d, %d window(s), tile=%d, overlap=%d, device=%s)",
            resolved_image.name,
            width,
            height,
            window_count,
            settings.tile_size,
            settings.overlap,
            device,
        )

        prob_sum = np.zeros((height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        band_indices = list(settings.band_order)

        model.eval()
        with torch.inference_mode():
            for row_off in row_starts:
                win_h = min(settings.tile_size, height - row_off)
                for col_off in col_starts:
                    win_w = min(settings.tile_size, width - col_off)
                    window = Window(col_off, row_off, win_w, win_h)
                    patch = source.read(band_indices, window=window).astype(np.float32)
                    patch_valid = observed[
                        row_off : row_off + win_h, col_off : col_off + win_w
                    ]
                    if not np.any(patch_valid):
                        continue
                    # Zero out nodata pixels before normalization so non-zero
                    # sentinel values (for example -9999 or 65535) cannot
                    # distort convolutions near nodata boundaries.
                    if not np.all(patch_valid):
                        patch[:, ~patch_valid] = 0.0
                    patch /= float(settings.image_scale)

                    pad_h = max(0, MIN_WINDOW_SIZE - win_h)
                    pad_w = max(0, MIN_WINDOW_SIZE - win_w)
                    if pad_h > 0 or pad_w > 0:
                        patch = np.pad(
                            patch,
                            ((0, 0), (0, pad_h), (0, pad_w)),
                            mode="edge",
                        )

                    tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                    logits = model(tensor)
                    probs = torch.sigmoid(logits[0, 0]).cpu().numpy()[:win_h, :win_w]

                    weights = build_blend_weights(
                        win_h,
                        win_w,
                        settings.overlap,
                        touches_top=(row_off == 0),
                        touches_bottom=(row_off + win_h == height),
                        touches_left=(col_off == 0),
                        touches_right=(col_off + win_w == width),
                    )
                    prob_sum[row_off : row_off + win_h, col_off : col_off + win_w] += (
                        probs * weights
                    )
                    weight_sum[
                        row_off : row_off + win_h, col_off : col_off + win_w
                    ] += weights

    probabilities = np.full((height, width), np.nan, dtype=np.float32)
    covered = observed & (weight_sum > 0.0)
    probabilities[covered] = prob_sum[covered] / weight_sum[covered]

    mask = np.full((height, width), MASK_NODATA_VALUE, dtype=np.uint8)
    mask[observed] = 0
    mask[covered & (probabilities >= settings.threshold)] = MASK_BUILDING_VALUE

    return RasterPrediction(
        mask=mask,
        probabilities=probabilities,
        observed=observed,
        crs=source_crs,
        transform=transform,
        width=width,
        height=height,
        window_count=window_count,
    )
