"""Side-by-side multi-model prediction grids and comparison charts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from canopy.visualisation import FIGURE_DPI
from canopy.visualisation.data import load_pyplot, stretch_rgb_for_display

COMPARISON_TILES_PER_PAGE = 4


class ModelTilePrediction(TypedDict):
    """One model's prediction mask and per-tile scores on a single tile."""

    label: str
    prediction: NDArray[np.bool_]
    iou: float
    precision: float
    recall: float
    fp_pixels: int
    fn_pixels: int


class ComparisonTileRecord(TypedDict):
    """Shared imagery, reference mask, and per-model predictions for one tile."""

    tile_id: str
    image: NDArray[np.float32]
    target: NDArray[np.float32]
    valid: NDArray[np.bool_]
    has_foreground: bool
    note: str
    predictions: list[ModelTilePrediction]


def _render_error_overlay(
    rgb: NDArray[np.float32],
    target: NDArray[np.bool_],
    valid: NDArray[np.bool_],
    prediction: NDArray[np.bool_],
) -> NDArray[np.float32]:
    """Blend green=TP, red=FP, blue=FN over the stretched RGB image."""
    error_rgb = np.zeros((*target.shape, 3), dtype=np.float32)
    true_positive = target & prediction & valid
    false_positive = ~target & prediction & valid
    false_negative = target & ~prediction & valid
    error_rgb[true_positive] = (0.08, 0.65, 0.24)
    error_rgb[false_positive] = (0.90, 0.15, 0.12)
    error_rgb[false_negative] = (0.12, 0.30, 0.90)
    visible = true_positive | false_positive | false_negative
    overlay = rgb.copy()
    overlay[visible] = 0.38 * rgb[visible] + 0.62 * error_rgb[visible]
    return overlay


def render_model_comparison_grid(
    tiles: Sequence[ComparisonTileRecord],
    output_path: Path,
    *,
    title: str,
) -> Path:
    """Render a side-by-side comparison grid across multiple models on identical tiles.

    Each row shows one tile across columns: RGB imagery, binary reference mask,
    and one error-overlay panel per model (green=TP, red=FP, blue=FN) captioned
    with that tile's IoU, precision, and recall (or FP pixels on empty tiles).

    Args:
        tiles: Ordered tile records sharing the same model list.
        output_path: Destination JPEG or PNG file path.
        title: Top-level figure title describing split, snapshot, and context.

    Returns:
        Written figure path.

    Raises:
        ValueError: If ``tiles`` is empty or models differ across rows.
    """
    if not tiles:
        raise ValueError("Cannot render comparison grid with zero tiles")
    model_count = len(tiles[0]["predictions"])
    if model_count < 1:
        raise ValueError("Each comparison tile must include at least one model")
    if any(len(tile["predictions"]) != model_count for tile in tiles):
        raise ValueError("All comparison tiles must have the same number of models")

    plt = load_pyplot()
    rows = len(tiles)
    columns = 2 + model_count
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.8 * columns, 4.35 * rows + 0.9),
        squeeze=False,
    )
    for axis in axes.flat:
        axis.set_axis_off()

    for row_idx, tile in enumerate(tiles):
        image = np.asarray(tile["image"], dtype=np.float32)
        target = np.asarray(tile["target"], dtype=bool)
        valid = np.asarray(tile["valid"], dtype=bool)
        rgb = stretch_rgb_for_display(image, valid)

        reference_rgb = np.full((*target.shape, 3), 0.94, dtype=np.float32)
        reference_rgb[target & valid] = (0.08, 0.55, 0.27)
        reference_rgb[~valid] = (0.55, 0.55, 0.55)

        axes[row_idx, 0].imshow(rgb)
        tile_label = tile["tile_id"]
        note = tile["note"]
        rgb_title = f"RGB · {tile_label}" if not note else f"RGB · {tile_label}\n{note}"
        axes[row_idx, 0].set_title(rgb_title, fontsize=9.5)

        axes[row_idx, 1].imshow(reference_rgb)
        fg_pct = (
            100.0
            * float(np.count_nonzero(target & valid))
            / float(np.count_nonzero(valid))
            if np.any(valid)
            else 0.0
        )
        axes[row_idx, 1].set_title(f"Reference ({fg_pct:.1f}% bldg)", fontsize=9.5)

        for col_offset, pred in enumerate(tile["predictions"]):
            overlay = _render_error_overlay(
                rgb,
                target,
                valid,
                np.asarray(pred["prediction"], dtype=bool),
            )
            axis = axes[row_idx, 2 + col_offset]
            axis.imshow(overlay)
            if tile["has_foreground"]:
                caption = (
                    f"{pred['label']}\n"
                    f"IoU={pred['iou']:.3f}  P={pred['precision']:.2f}  R={pred['recall']:.2f}"
                )
            else:
                caption = f"{pred['label']}\nEmpty tile · FP={pred['fp_pixels']:,} px"
            axis.set_title(caption, fontsize=9.5)

    figure.suptitle(
        f"{title}\nError overlay: green = TP, red = FP, blue = FN",
        fontsize=12,
        y=0.992,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.955), h_pad=1.6, w_pad=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, object] = {"dpi": FIGURE_DPI, "facecolor": "white"}
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        save_kwargs["pil_kwargs"] = {
            "quality": 92,
            "subsampling": 0,
            "optimize": True,
        }
    try:
        figure.savefig(output_path, **save_kwargs)  # type: ignore[arg-type]
    finally:
        plt.close(figure)
    return output_path


def render_comparison_pages(
    tiles: Sequence[ComparisonTileRecord],
    output_dir: Path,
    *,
    prefix: str,
    title: str,
    tiles_per_page: int = COMPARISON_TILES_PER_PAGE,
) -> list[Path]:
    """Split comparison tiles into multi-page JPEG grids of ``tiles_per_page`` rows."""
    if not tiles:
        raise ValueError("Cannot render comparison pages with zero tiles")
    pages: list[Path] = []
    for start in range(0, len(tiles), tiles_per_page):
        page_num = start // tiles_per_page + 1
        page_path = output_dir / f"{prefix}-{page_num:02d}.jpg"
        render_model_comparison_grid(
            tiles[start : start + tiles_per_page],
            page_path,
            title=f"{title} · page {page_num}",
        )
        pages.append(page_path)
    return pages


def render_comparison_summary_chart(
    model_rows: Sequence[dict[str, object]],
    output_path: Path,
    *,
    title: str,
) -> Path:
    """Render a side-by-side bar chart of segmentation metrics and inference latency.

    Args:
        model_rows: List of candidate summary dicts containing ``label``,
            ``metrics`` (``iou``, ``dice``, ``precision``, ``recall``), and
            ``inference_benchmark`` (``median_ms_per_tile``) plus
            ``parameter_count`` (``total``).
        output_path: Destination PNG path.
        title: Figure title.

    Returns:
        Written chart path.
    """
    if not model_rows:
        raise ValueError("model_rows must be non-empty")

    plt = load_pyplot()
    labels = [str(row["label"]) for row in model_rows]
    x = np.arange(len(labels))
    metric_keys = ("iou", "dice", "precision", "recall")
    metric_names = ("IoU", "Dice", "Precision", "Recall")
    colors = ("#1b7f5c", "#3b82f6", "#f59e0b", "#8b5cf6")

    fig_width = max(12.5, 2.2 * len(labels) + 5.0)
    figure, (ax_quality, ax_cost) = plt.subplots(
        1, 2, figsize=(fig_width, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    width = 0.19
    for idx, (key, name, color) in enumerate(
        zip(metric_keys, metric_names, colors, strict=True)
    ):
        values = [float(row["metrics"][key]) for row in model_rows]  # type: ignore[index]
        offset = (idx - 1.5) * width
        bars = ax_quality.bar(x + offset, values, width=width, label=name, color=color)
        for bar, value in zip(bars, values, strict=True):
            ax_quality.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    tick_rotation = 18 if len(labels) > 4 else 0
    tick_ha = "right" if len(labels) > 4 else "center"
    ax_quality.set_xticks(x)
    ax_quality.set_xticklabels(labels, fontsize=9.0, rotation=tick_rotation, ha=tick_ha)
    ax_quality.set_ylim(0.0, 1.16)
    ax_quality.set_ylabel("Score (micro over observed pixels)")
    ax_quality.set_title("Held-out segmentation quality")
    ax_quality.grid(axis="y", linestyle="--", alpha=0.35)
    ax_quality.legend(loc="upper left", ncol=4, fontsize=8.5, frameon=True)

    latencies = [
        float(row["inference_benchmark"]["median_ms_per_tile"])  # type: ignore[index]
        for row in model_rows
    ]
    params_m = [
        float(row["parameter_count"]["total"]) / 1_000_000.0  # type: ignore[index]
        for row in model_rows
    ]
    palette = (
        "#334155",
        "#0ea5e9",
        "#0284c7",
        "#059669",
        "#d97706",
        "#7c3aed",
        "#e11d48",
        "#4f46e5",
    )
    bar_colors = [palette[idx % len(palette)] for idx in range(len(labels))]
    bars_lat = ax_cost.bar(x, latencies, width=0.52, color=bar_colors)
    for bar, lat, params in zip(bars_lat, latencies, params_m, strict=True):
        ax_cost.text(
            bar.get_x() + bar.get_width() / 2.0,
            lat * 1.02 + 0.3,
            f"{lat:.1f} ms\n({params:.1f}M)",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax_cost.set_xticks(x)
    ax_cost.set_xticklabels(labels, fontsize=9.0, rotation=tick_rotation, ha=tick_ha)
    ax_cost.set_ylim(0.0, max(latencies) * 1.28 + 1.0)
    ax_cost.set_ylabel("Median inference latency (ms / 650×650 tile)")
    ax_cost.set_title("Inference latency & model size")
    ax_cost.grid(axis="y", linestyle="--", alpha=0.35)

    figure.suptitle(title, fontsize=11.5)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output_path, dpi=FIGURE_DPI, facecolor="white")
    finally:
        plt.close(figure)
    return output_path
