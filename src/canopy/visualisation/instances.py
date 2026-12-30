"""Paired qualitative visualisations for building instance separation experiments."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon as MplPolygon
from numpy.typing import NDArray
from shapely import Geometry

from canopy.evaluation.instances import PairedTilePreviewData
from canopy.visualisation.data import stretch_rgb_for_display

# High-contrast categorical palette for distinct building instances.
_INSTANCE_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.18, 0.62, 0.85),
    (0.95, 0.56, 0.14),
    (0.24, 0.74, 0.40),
    (0.84, 0.28, 0.45),
    (0.58, 0.40, 0.82),
    (0.92, 0.78, 0.16),
    (0.16, 0.72, 0.72),
    (0.88, 0.44, 0.66),
    (0.48, 0.76, 0.22),
    (0.74, 0.48, 0.30),
    (0.32, 0.50, 0.88),
    (0.94, 0.40, 0.30),
)

_CATEGORY_LABELS: dict[str, str] = {
    "separation_win": "Boundary separation gain",
    "over_split_or_regression": "Over-split / regression",
    "persistent_merge": "Persistent merge",
    "representative_adjoining": "Representative adjoining tile",
}


def _colorize_label_map(
    rgb: NDArray[np.float32],
    label_map: NDArray[np.int32],
    *,
    highlighted_ids: set[int],
    alpha: float = 0.52,
) -> NDArray[np.float32]:
    """Blend categorical instance colors onto an RGB tile with crisp outlines."""
    canvas = rgb.copy()
    unique_ids = [int(val) for val in np.unique(label_map) if int(val) > 0]
    for inst_id in unique_ids:
        mask = label_map == inst_id
        color = np.array(
            _INSTANCE_COLORS[(inst_id - 1) % len(_INSTANCE_COLORS)],
            dtype=np.float32,
        )
        canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color

        # Crisp 1-pixel interior border around each separated instance.
        eroded = mask.copy()
        eroded[1:, :] &= mask[:-1, :]
        eroded[:-1, :] &= mask[1:, :]
        eroded[:, 1:] &= mask[:, :-1]
        eroded[:, :-1] &= mask[:, 1:]
        eroded[0, :] = False
        eroded[-1, :] = False
        eroded[:, 0] = False
        eroded[:, -1] = False
        outline = mask & ~eroded
        if inst_id in highlighted_ids:
            canvas[outline] = np.array([1.0, 0.12, 0.12], dtype=np.float32)
        else:
            canvas[outline] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    return np.clip(canvas, 0.0, 1.0)


def _draw_shapely_geometry(
    axis: Axes,
    geometry: Geometry,
    *,
    facecolor: tuple[float, float, float],
    edgecolor: str,
    linewidth: float,
    alpha: float,
) -> None:
    """Draw a pixel-space Shapely Polygon or MultiPolygon onto ``axis``."""
    if geometry.geom_type == "Polygon":
        polygons = [geometry]
    elif geometry.geom_type == "MultiPolygon":
        polygons = list(geometry.geoms)
    else:
        return
    for poly in polygons:
        coords = np.asarray(poly.exterior.coords, dtype=np.float32)
        if coords.shape[0] >= 3:
            patch = MplPolygon(
                coords[:, :2],
                closed=True,
                facecolor=(*facecolor, alpha),
                edgecolor=edgecolor,
                linewidth=linewidth,
            )
            axis.add_patch(patch)


def render_paired_instance_examples(
    examples: Sequence[PairedTilePreviewData],
    output_dir: Path,
    *,
    tiles_per_page: int = 4,
) -> list[Path]:
    """Render 5-column paired qualitative comparison pages for instance separation.

    Columns:
    1. Satellite RGB
    2. Ground-truth building polygons (adjoining buildings outlined in gold)
    3. Binary connected-components baseline (merged predictions outlined in red)
    4. Boundary model predicted boundary probability heatmap
    5. Boundary model separated instances (merged predictions outlined in red)

    Args:
        examples: Ordered paired tile arrays and per-tile instance metrics.
        output_dir: Destination directory for rendered PNG pages.
        tiles_per_page: Number of tiles stacked vertically per figure page.

    Returns:
        Paths to generated PNG pages.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if not examples:
        return []

    written: list[Path] = []
    page_count = (len(examples) + tiles_per_page - 1) // tiles_per_page
    column_titles = (
        "Satellite RGB",
        "GT Polygons (gold = adjoining)",
        "Binary CC Baseline (red = merge)",
        "Predicted Boundary Prob",
        "Boundary Seed-Grow (red = merge)",
    )

    for page_idx in range(page_count):
        batch = examples[page_idx * tiles_per_page : (page_idx + 1) * tiles_per_page]
        rows = len(batch)
        fig, axes = plt.subplots(
            rows,
            5,
            figsize=(20.0, 4.1 * rows + 0.7),
            squeeze=False,
            dpi=150,
        )
        fig.patch.set_facecolor("#ffffff")

        for row_idx, item in enumerate(batch):
            rgb = stretch_rgb_for_display(item["image"], item["valid"])
            base_m = item["baseline_metrics"]
            bnd_m = item["boundary_metrics"]
            cat_label = _CATEGORY_LABELS.get(item["category"], item["category"])

            # Col 0: RGB
            ax0 = axes[row_idx, 0]
            ax0.imshow(rgb)
            ax0.set_ylabel(
                f"{item['tile_id']}\n[{cat_label}]",
                fontsize=8.5,
                fontweight="bold",
                color="#1f2937",
            )

            # Col 1: GT polygons
            ax1 = axes[row_idx, 1]
            ax1.imshow(rgb)
            for gt in item["gt_instances"]:
                color = _INSTANCE_COLORS[(gt.instance_id - 1) % len(_INSTANCE_COLORS)]
                edge = "#ffd60a" if gt.is_adjoining else "#ffffff"
                lw = 1.15 if gt.is_adjoining else 0.75
                _draw_shapely_geometry(
                    ax1,
                    gt.geometry_px,
                    facecolor=color,
                    edgecolor=edge,
                    linewidth=lw,
                    alpha=0.45,
                )
            ax1.set_xlabel(
                f"GT={base_m['gt_count']} | adj pairs={base_m['adjoining_pair_count']} "
                f"(bin-merged={base_m['binary_merged_pair_count']})",
                fontsize=8.0,
                color="#374151",
            )

            # Col 2: Binary connected-components baseline
            ax2 = axes[row_idx, 2]
            base_overlay = _colorize_label_map(
                rgb,
                item["baseline_label_map"],
                highlighted_ids=item["baseline_merged_pred_ids"],
            )
            ax2.imshow(base_overlay)
            ax2.set_xlabel(
                f"Pred={base_m['pred_count']} | F1@50={base_m['f1_50']:.2f} | "
                f"merges={base_m['merge_events']} splits={base_m['split_events']}",
                fontsize=8.0,
                color="#374151",
            )

            # Col 3: Predicted boundary probability heatmap
            ax3 = axes[row_idx, 3]
            bnd_probs = np.where(item["valid"], item["boundary_probs"], 0.0)
            ax3.imshow(bnd_probs, cmap="magma", vmin=0.0, vmax=1.0)
            ax3.set_xlabel(
                f"max p_bnd={float(bnd_probs.max()):.2f} | "
                f"mean p_bnd={float(bnd_probs.mean()):.3f}",
                fontsize=8.0,
                color="#374151",
            )

            # Col 4: Boundary seed-grow predictions
            ax4 = axes[row_idx, 4]
            bnd_overlay = _colorize_label_map(
                rgb,
                item["boundary_label_map"],
                highlighted_ids=item["boundary_merged_pred_ids"],
            )
            ax4.imshow(bnd_overlay)
            ax4.set_xlabel(
                f"Pred={bnd_m['pred_count']} | F1@50={bnd_m['f1_50']:.2f} | "
                f"merges={bnd_m['merge_events']} splits={bnd_m['split_events']}",
                fontsize=8.0,
                color="#374151",
            )

            for col_idx in range(5):
                ax = axes[row_idx, col_idx]
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(
                        column_titles[col_idx],
                        fontsize=10.0,
                        fontweight="bold",
                        pad=6,
                        color="#111827",
                    )

        fig.suptitle(
            "Paired Building Instance Separation: Binary CC Baseline vs Boundary Seed-Grow "
            f"(Page {page_idx + 1}/{page_count})",
            fontsize=12.0,
            fontweight="bold",
            color="#111827",
            y=0.995,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
        destination = output_dir / f"paired-instances-page-{page_idx + 1:02d}.png"
        fig.savefig(destination, dpi=150)
        plt.close(fig)
        written.append(destination)

    return written
