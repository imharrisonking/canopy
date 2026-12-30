"""Instance-level building extraction, matching, and merge/split evaluation.

Compares a standard binary-mask connected-components baseline against a
polygon-derived boundary/contact target with seed-and-grow separation on the
same SpaceNet 2 spatial split.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np
import rasterio
import torch
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_geom
from shapely import Geometry, STRtree, force_2d
from shapely.affinity import affine_transform
from shapely.geometry import mapping, shape
from shapely.validation import make_valid

from canopy.data.instances import (
    DEFAULT_ADJOINING_DISTANCE_M,
    DEFAULT_BORDER_MARGIN_PX,
    DEFAULT_MIN_INSTANCE_AREA_M2,
    GroundTruthInstance,
    TileInstances,
    extract_tile_instances,
)
from canopy.evaluation.metrics import BinaryCounts
from canopy.models.registry import build_model, count_parameters
from canopy.models.spec import model_spec_from_config
from canopy.resources import check_local_evaluation_resources
from canopy.training.config import (
    ExperimentConfig,
    TargetMode,
    target_spec_from_config,
    validate_experiment_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, build_data_loader

DEFAULT_IOU_THRESHOLD = 0.50
STRICT_IOU_THRESHOLD = 0.75
DEFAULT_MERGE_SPLIT_OVERLAP = 0.25
DEFAULT_MIN_SEED_PIXELS = 25
DEFAULT_FG_THRESHOLD_GRID: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60)
DEFAULT_BOUNDARY_THRESHOLD_GRID: tuple[float, ...] = (
    0.25,
    0.35,
    0.45,
    0.55,
    0.65,
    0.75,
)
TILE_BORDER_CLIPPING_POLICY = (
    "All observed pixels are scored in semantic metrics. For instance "
    "evaluation, ground-truth polygons are clipped to observed image pixels "
    "(excluding image nodata), and all ground-truth and predicted buildings "
    "below min_area_m2 (default 10.0 m^2, including tiny clipped border "
    "slivers and tiny interior structures) are excluded from instance "
    "matching; substantial edge-clipped buildings (>= min_area_m2) are "
    "retained in primary instance metrics and isolated via a separate "
    "interior-only breakdown."
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictedInstance:
    """One predicted building instance vectorized in pixel and metric coordinates.

    Attributes:
        instance_id: Positive integer label in the tile's instance map.
        geometry_px: Valid polygonal geometry in tile pixel coordinates.
        geometry_metric: Valid polygonal geometry in local UTM metres.
        area_m2: Planimetric footprint area in square metres.
        touches_tile_border: Whether this instance touches the tile boundary.
    """

    instance_id: int
    geometry_px: Geometry
    geometry_metric: Geometry
    area_m2: float
    touches_tile_border: bool


class InstanceMetricSummary(TypedDict):
    """Micro-aggregated instance matching, merge/split, and semantic metrics."""

    tile_count: int
    gt_count: int
    pred_count: int
    tp_50: int
    fp_50: int
    fn_50: int
    precision_50: float
    recall_50: float
    f1_50: float
    tp_75: int
    fp_75: int
    fn_75: int
    precision_75: float
    recall_75: float
    f1_75: float
    merge_events: int
    merged_gt_count: int
    excess_merges: int
    split_events: int
    split_pred_count: int
    excess_splits: int
    merge_rate_per_gt: float
    split_rate_per_gt: float


class AdjoiningInstanceSummary(TypedDict):
    """Instance recall and merge rates focused specifically on adjoining GT buildings."""

    adjoining_gt_count: int
    adjoining_gt_matched_50: int
    adjoining_gt_recall_50: float
    adjoining_gt_merged_count: int
    adjoining_gt_merge_rate: float
    binary_merged_gt_count: int
    binary_merged_gt_matched_50: int
    binary_merged_gt_recall_50: float
    binary_merged_gt_merged_count: int
    binary_merged_gt_merge_rate: float


class TileInstanceMetrics(TypedDict):
    """Per-tile instance and merge/split counts for diagnostics and example selection."""

    tile_id: str
    has_adjoining_buildings: bool
    has_binary_merged_buildings: bool
    adjoining_pair_count: int
    binary_merged_pair_count: int
    gt_count: int
    pred_count: int
    tp_50: int
    fp_50: int
    fn_50: int
    f1_50: float
    merge_events: int
    merged_gt_count: int
    split_events: int
    split_pred_count: int
    semantic_iou: float


class InstanceEvaluationReport(TypedDict):
    """Full provenance and multi-breakdown instance evaluation report."""

    dataset_snapshot_id: str
    split: Literal["validation", "test"]
    checkpoint: str
    best_epoch: int | None
    device: str
    method: Literal["binary_connected_components", "boundary_seed_grow"]
    fg_threshold: float
    boundary_threshold: float | None
    min_seed_pixels: int
    min_area_m2: float
    adjoining_distance_m: float
    merge_split_overlap: float
    clipping_policy: str
    model: dict[str, object]
    parameter_count: dict[str, int]
    semantic_metrics: dict[str, float | int]
    semantic_metrics_adjoining_tiles: dict[str, float | int]
    all_tiles: InstanceMetricSummary
    adjoining_tiles: InstanceMetricSummary
    interior_only: InstanceMetricSummary
    adjoining_instances: AdjoiningInstanceSummary
    adjoining_subset_summary: dict[str, int]
    per_tile: list[TileInstanceMetrics]


class InstanceThresholdCandidate(TypedDict):
    """Validation instance and semantic metrics for one threshold setting."""

    fg_threshold: float
    boundary_threshold: float | None
    f1_50: float
    precision_50: float
    recall_50: float
    f1_75: float
    adjoining_f1_50: float
    adjoining_gt_merge_rate: float
    merge_events: int
    split_events: int
    semantic_iou: float


class InstanceThresholdSweepReport(TypedDict):
    """Validation-only sweep selecting optimal instance post-processing thresholds."""

    dataset_snapshot_id: str
    split: Literal["validation"]
    checkpoint: str
    method: Literal["binary_connected_components", "boundary_seed_grow"]
    selection_rule: str
    best_candidate: InstanceThresholdCandidate
    candidates: list[InstanceThresholdCandidate]


class PairedTilePreviewData(TypedDict):
    """Arrays and per-tile metrics needed to render a paired qualitative panel."""

    tile_id: str
    image: NDArray[np.float32]
    valid: NDArray[np.bool_]
    gt_instances: list[GroundTruthInstance]
    baseline_label_map: NDArray[np.int32]
    boundary_label_map: NDArray[np.int32]
    boundary_probs: NDArray[np.float32]
    baseline_merged_pred_ids: set[int]
    boundary_merged_pred_ids: set[int]
    boundary_split_gt_ids: set[int]
    baseline_metrics: TileInstanceMetrics
    boundary_metrics: TileInstanceMetrics
    category: str


class PairedInstanceComparisonReport(TypedDict):
    """Side-by-side comparison of binary CC baseline vs boundary-separated model."""

    dataset_snapshot_id: str
    split: Literal["validation", "test"]
    device: str
    baseline: InstanceEvaluationReport
    boundary: InstanceEvaluationReport
    deltas: dict[str, float | int]
    selected_preview_tiles: list[dict[str, object]]
    paired_figure_paths: NotRequired[list[str]]


def label_connected_components(
    mask: NDArray[np.bool_],
    *,
    connectivity: Literal[4, 8] = 8,
) -> NDArray[np.int32]:
    """Label connected True regions in a 2D boolean mask using GDAL raster shapes.

    Args:
        mask: 2D boolean mask of shape ``(H, W)``.
        connectivity: Pixel neighborhood connectivity (``4`` or ``8``).

    Returns:
        ``int32`` label map of shape ``(H, W)`` with ``0`` for background and
        contiguous positive integers ``1..K`` for components.
    """
    height, width = mask.shape
    if not np.any(mask):
        return np.zeros((height, width), dtype=np.int32)

    binary = mask.astype(np.uint8, copy=False)
    comp_shapes = [
        (geom, comp_id)
        for comp_id, (geom, value) in enumerate(
            shapes(binary, mask=mask, connectivity=connectivity),
            start=1,
        )
        if int(value) == 1
    ]
    if not comp_shapes:
        return np.zeros((height, width), dtype=np.int32)
    return rasterize(
        comp_shapes,
        out_shape=(height, width),
        transform=Affine.identity(),
        fill=0,
        dtype="int32",
        all_touched=False,
    )


def _grow_seeds_into_foreground(
    seed_labels: NDArray[np.int32],
    foreground: NDArray[np.bool_],
    fg_probs: NDArray[np.float32],
) -> NDArray[np.int32]:
    """Expand labeled interior seeds simultaneously inside ``foreground``.

    Uses vectorized 8-neighbor ring dilation where ties between competing
    adjacent seed labels are resolved by highest foreground probability of the
    source neighbor (then deterministic smaller label ID). Because polygon
    boundary bands are only a few pixels wide, convergence typically completes
    in under ten iterations.
    """
    labels = seed_labels.copy()
    if not np.any(labels > 0):
        return labels

    height, width = labels.shape
    offsets = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    )

    while True:
        unlabeled = foreground & (labels == 0)
        if not np.any(unlabeled):
            break

        best_label = np.zeros((height, width), dtype=np.int32)
        best_score = np.full((height, width), -1.0, dtype=np.float32)

        for dy, dx in offsets:
            src_y0 = max(0, -dy)
            src_y1 = height - max(0, dy)
            src_x0 = max(0, -dx)
            src_x1 = width - max(0, dx)
            dst_y0 = max(0, dy)
            dst_y1 = height - max(0, -dy)
            dst_x0 = max(0, dx)
            dst_x1 = width - max(0, -dx)

            neighbor_labels = labels[src_y0:src_y1, src_x0:src_x1]
            neighbor_scores = fg_probs[src_y0:src_y1, src_x0:src_x1]
            target_unlabeled = unlabeled[dst_y0:dst_y1, dst_x0:dst_x1]
            candidate = target_unlabeled & (neighbor_labels > 0)
            if not np.any(candidate):
                continue

            cur_scores = best_score[dst_y0:dst_y1, dst_x0:dst_x1]
            cur_labels = best_label[dst_y0:dst_y1, dst_x0:dst_x1]
            better = candidate & (
                (neighbor_scores > cur_scores)
                | (
                    (neighbor_scores == cur_scores)
                    & ((cur_labels == 0) | (neighbor_labels < cur_labels))
                )
            )
            if np.any(better):
                cur_scores[better] = neighbor_scores[better]
                cur_labels[better] = neighbor_labels[better]

        updated = best_label > 0
        if not np.any(updated):
            break
        labels[updated] = best_label[updated]

    return labels


def extract_binary_instances(
    fg_probs: NDArray[np.float32],
    valid: NDArray[np.bool_],
    *,
    fg_threshold: float,
) -> NDArray[np.int32]:
    """Extract building instances as 8-connected components of the binary mask.

    Args:
        fg_probs: Predicted foreground probabilities of shape ``(H, W)``.
        valid: Boolean observed-pixel mask of shape ``(H, W)``.
        fg_threshold: Probability cutoff classifying building foreground.

    Returns:
        ``int32`` instance label map of shape ``(H, W)`` (``0`` background,
        ``1..K`` instances).
    """
    foreground = (fg_probs >= fg_threshold) & valid
    return label_connected_components(foreground, connectivity=8)


def extract_boundary_instances(
    fg_probs: NDArray[np.float32],
    bnd_probs: NDArray[np.float32],
    valid: NDArray[np.bool_],
    *,
    fg_threshold: float,
    boundary_threshold: float,
    min_seed_pixels: int = DEFAULT_MIN_SEED_PIXELS,
) -> NDArray[np.int32]:
    """Separate touching buildings using interior seeds and foreground region growing.

    1. Build foreground mask ``fg = (fg_probs >= fg_threshold) & valid``.
    2. Extract interior seeds ``fg & (bnd_probs < boundary_threshold)``.
    3. Label 4-connected seed components and drop tiny seeds below
       ``min_seed_pixels`` to prevent spurious fragmentation.
    4. Expand retained seeds simultaneously back into ``fg`` so boundary seams
       are recovered without shrinking footprint area.
    5. Retain any remaining unseeded connected foreground components (such as
       small detached buildings covered by boundary width) as fallback instances.

    Args:
        fg_probs: Predicted foreground probabilities of shape ``(H, W)``.
        bnd_probs: Predicted boundary/contact probabilities of shape ``(H, W)``.
        valid: Boolean observed-pixel mask of shape ``(H, W)``.
        fg_threshold: Foreground probability threshold.
        boundary_threshold: Boundary probability threshold separating interiors.
        min_seed_pixels: Minimum pixel area required for an interior seed.

    Returns:
        ``int32`` instance label map of shape ``(H, W)`` (``0`` background,
        ``1..K`` instances).
    """
    if min_seed_pixels < 1:
        raise ValueError("min_seed_pixels must be at least 1")
    foreground = (fg_probs >= fg_threshold) & valid
    if not np.any(foreground):
        return np.zeros(fg_probs.shape, dtype=np.int32)

    seeds = foreground & (bnd_probs < boundary_threshold)
    raw_seed_labels = label_connected_components(seeds, connectivity=4)

    # Filter out tiny noise seeds so thin boundary jitter does not create splits.
    filtered_seeds = np.zeros_like(raw_seed_labels)
    next_id = 1
    if raw_seed_labels.max() > 0:
        counts = np.bincount(raw_seed_labels.ravel())
        remap = np.zeros(len(counts), dtype=np.int32)
        for comp_id in range(1, len(counts)):
            if int(counts[comp_id]) >= min_seed_pixels:
                remap[comp_id] = next_id
                next_id += 1
        filtered_seeds = remap[raw_seed_labels]

    labels = _grow_seeds_into_foreground(filtered_seeds, foreground, fg_probs)

    # Fallback: preserve unseeded foreground components (for example small sheds).
    remaining = foreground & (labels == 0)
    if np.any(remaining):
        fallback_labels = label_connected_components(remaining, connectivity=8)
        fallback_mask = fallback_labels > 0
        labels[fallback_mask] = fallback_labels[fallback_mask] + (next_id - 1)

    return labels


def polygonize_instance_map(
    label_map: NDArray[np.int32],
    *,
    transform: Affine,
    source_crs: CRS,
    metric_crs: CRS,
    border_margin_px: float = DEFAULT_BORDER_MARGIN_PX,
) -> list[PredictedInstance]:
    """Convert an integer instance label map into valid pixel and metric polygons.

    Args:
        label_map: ``int32`` instance map (``0`` background, ``1..K`` instances).
        transform: Affine transform mapping pixel coordinates to ``source_crs``.
        source_crs: Raster coordinate reference system.
        metric_crs: Local UTM projected metre CRS for area/IoU computation.
        border_margin_px: Edge margin in pixels for border-touching flag.

    Returns:
        Predicted instances ordered by ascending ``instance_id``.
    """
    height, width = label_map.shape
    if not np.any(label_map > 0):
        return []

    same_metric_crs = source_crs == metric_crs
    geoms_by_id: dict[int, list[Geometry]] = {}
    for raw_geom, raw_val in shapes(
        label_map,
        mask=label_map > 0,
        connectivity=8,
    ):
        inst_id = int(raw_val)
        if inst_id <= 0:
            continue
        geom = shape(raw_geom)
        if not geom.is_valid:
            geom = make_valid(geom)
        if not geom.is_empty and geom.area > 0.0:
            geoms_by_id.setdefault(inst_id, []).append(geom)

    from shapely.ops import unary_union

    instances: list[PredictedInstance] = []
    for inst_id in sorted(geoms_by_id):
        parts = geoms_by_id[inst_id]
        px_geom = parts[0] if len(parts) == 1 else unary_union(parts)
        if not px_geom.is_valid:
            px_geom = make_valid(px_geom)
        if px_geom.is_empty or px_geom.area <= 0.0:
            continue

        image_crs_geom = affine_transform(
            force_2d(px_geom),
            [
                transform.a,
                transform.b,
                transform.d,
                transform.e,
                transform.c,
                transform.f,
            ],
        )
        raw_mapping = mapping(image_crs_geom)
        metric_mapping = (
            raw_mapping
            if same_metric_crs
            else transform_geom(source_crs, metric_crs, raw_mapping, precision=-1)
        )
        metric_geom = shape(metric_mapping)
        if not metric_geom.is_valid:
            metric_geom = make_valid(metric_geom)
        if metric_geom.is_empty or metric_geom.area <= 0.0:
            continue

        min_x, min_y, max_x, max_y = px_geom.bounds
        touches_border = (
            min_x <= border_margin_px
            or min_y <= border_margin_px
            or max_x >= (float(width) - border_margin_px)
            or max_y >= (float(height) - border_margin_px)
        )
        instances.append(
            PredictedInstance(
                instance_id=inst_id,
                geometry_px=px_geom,
                geometry_metric=metric_geom,
                area_m2=float(metric_geom.area),
                touches_tile_border=touches_border,
            )
        )
    return instances


def _hungarian_max_weight_assignment(
    weights: NDArray[np.float64],
) -> list[tuple[int, int]]:
    """Compute exact maximum-weight 1-to-1 assignment on a rectangular matrix.

    Implements the classical $O(n^3)$ Jonker–Volgenant / Kuhn–Munkres potential
    formulation in pure Python/NumPy so Canopy needs no ``scipy`` dependency.
    Only positive-weight edges are returned.
    """
    n_rows, n_cols = weights.shape
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    matrix = weights
    if n_rows > n_cols:
        matrix = weights.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    max_weight = float(matrix.max())
    if max_weight <= 0.0:
        return []
    cost = max_weight - np.maximum(matrix, 0.0)

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for row in range(1, n_rows + 1):
        p[0] = row
        col0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=np.bool_)
        while True:
            used[col0] = True
            i0 = int(p[col0])
            delta = float("inf")
            col1 = 0
            row_costs = cost[i0 - 1]
            for col in range(1, n_cols + 1):
                if not used[col]:
                    cur = float(row_costs[col - 1]) - float(u[i0]) - float(v[col])
                    if cur < float(minv[col]):
                        minv[col] = cur
                        way[col] = col0
                    if float(minv[col]) < delta:
                        delta = float(minv[col])
                        col1 = col
            for col in range(n_cols + 1):
                if used[col]:
                    u[int(p[col])] += delta
                    v[col] -= delta
                else:
                    minv[col] -= delta
            col0 = col1
            if int(p[col0]) == 0:
                break
        while True:
            col1 = int(way[col0])
            p[col0] = p[col1]
            col0 = col1
            if col0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for col in range(1, n_cols + 1):
        row = int(p[col])
        if row > 0:
            r_idx = row - 1
            c_idx = col - 1
            if float(matrix[r_idx, c_idx]) > 0.0:
                if transposed:
                    pairs.append((c_idx, r_idx))
                else:
                    pairs.append((r_idx, c_idx))
    return pairs


@dataclass(frozen=True)
class _TileMatchBreakdown:
    """Detailed per-tile matching, merge/split, and adjoining-instance counts."""

    gt_count: int
    pred_count: int
    tp_50: int
    fp_50: int
    fn_50: int
    tp_75: int
    fp_75: int
    fn_75: int
    merge_events: int
    merged_gt_count: int
    excess_merges: int
    split_events: int
    split_pred_count: int
    excess_splits: int
    adjoining_gt_count: int
    adjoining_gt_matched_50: int
    adjoining_gt_merged_count: int
    binary_merged_gt_count: int
    binary_merged_gt_matched_50: int
    binary_merged_gt_merged_count: int
    merged_pred_ids: frozenset[int]
    split_gt_ids: frozenset[int]


def match_tile_instances(
    gt_instances: Sequence[GroundTruthInstance],
    pred_instances: Sequence[PredictedInstance],
    *,
    min_area_m2: float = DEFAULT_MIN_INSTANCE_AREA_M2,
    interior_only: bool = False,
    merge_split_overlap: float = DEFAULT_MERGE_SPLIT_OVERLAP,
) -> _TileMatchBreakdown:
    """Match predicted building instances to GT polygons on one tile.

    Applies the documented instance-scoring and tile-border policy:
    - Excludes all GT and predicted buildings with ``area_m2 < min_area_m2``
      (including clipped border slivers and tiny interior structures).
    - Keeps substantial border-clipped buildings (``>= min_area_m2``) unless
      ``interior_only=True``, in which case only instances with
      ``not touches_tile_border`` are scored.

    Args:
        gt_instances: Ground-truth instances extracted from tile GeoJSON.
        pred_instances: Predicted instances polygonized from label map.
        min_area_m2: Minimum planimetric area in m² for retained instances.
        interior_only: Exclude all tile-border-touching buildings when ``True``.
        merge_split_overlap: Minimum fraction of a building's area overlapped
            to count toward a merge or split error.

    Returns:
        Counts for IoU >= 0.50, IoU >= 0.75, merge/split errors, and adjoining
        GT breakdown.
    """
    filtered_gt = [
        inst
        for inst in gt_instances
        if inst.area_m2 >= min_area_m2
        and (not interior_only or not inst.touches_tile_border)
    ]
    filtered_pred = [
        inst
        for inst in pred_instances
        if inst.area_m2 >= min_area_m2
        and (not interior_only or not inst.touches_tile_border)
    ]

    n_gt = len(filtered_gt)
    n_pred = len(filtered_pred)
    adjoining_gt_total = sum(1 for inst in filtered_gt if inst.is_adjoining)
    binary_merged_gt_total = sum(1 for inst in filtered_gt if inst.merged_in_binary_gt)

    if n_gt == 0 or n_pred == 0:
        return _TileMatchBreakdown(
            gt_count=n_gt,
            pred_count=n_pred,
            tp_50=0,
            fp_50=n_pred,
            fn_50=n_gt,
            tp_75=0,
            fp_75=n_pred,
            fn_75=n_gt,
            merge_events=0,
            merged_gt_count=0,
            excess_merges=0,
            split_events=0,
            split_pred_count=0,
            excess_splits=0,
            adjoining_gt_count=adjoining_gt_total,
            adjoining_gt_matched_50=0,
            adjoining_gt_merged_count=0,
            binary_merged_gt_count=binary_merged_gt_total,
            binary_merged_gt_matched_50=0,
            binary_merged_gt_merged_count=0,
            merged_pred_ids=frozenset(),
            split_gt_ids=frozenset(),
        )

    iou_matrix = np.zeros((n_gt, n_pred), dtype=np.float64)
    gt_overlap_by_pred: list[list[int]] = [[] for _ in range(n_pred)]
    pred_overlap_by_gt: list[list[int]] = [[] for _ in range(n_gt)]

    pred_tree = STRtree([inst.geometry_metric for inst in filtered_pred])
    for gt_idx, gt_inst in enumerate(filtered_gt):
        gt_geom = gt_inst.geometry_metric
        gt_area = gt_inst.area_m2
        for candidate_idx in pred_tree.query(gt_geom):
            pred_idx = int(candidate_idx)
            pred_inst = filtered_pred[pred_idx]
            inter_area = float(gt_geom.intersection(pred_inst.geometry_metric).area)
            if inter_area <= 0.0:
                continue
            union_area = gt_area + pred_inst.area_m2 - inter_area
            if union_area > 0.0:
                iou_matrix[gt_idx, pred_idx] = inter_area / union_area
            if inter_area / gt_area >= merge_split_overlap:
                gt_overlap_by_pred[pred_idx].append(gt_idx)
            if inter_area / pred_inst.area_m2 >= merge_split_overlap:
                pred_overlap_by_gt[gt_idx].append(pred_idx)

    # Optimal 1-to-1 matching maximizing IoU at >= 0.50 and >= 0.75.
    weights_50 = np.where(iou_matrix >= DEFAULT_IOU_THRESHOLD, iou_matrix, 0.0)
    matched_50 = _hungarian_max_weight_assignment(weights_50)
    matched_gt_50 = {gt_idx for gt_idx, _ in matched_50}
    tp_50 = len(matched_50)

    weights_75 = np.where(iou_matrix >= STRICT_IOU_THRESHOLD, iou_matrix, 0.0)
    matched_75 = _hungarian_max_weight_assignment(weights_75)
    tp_75 = len(matched_75)

    # Merge errors: one prediction significantly overlaps >= 2 distinct GT buildings.
    merge_events = 0
    merged_gt_indices: set[int] = set()
    excess_merges = 0
    merged_pred_ids: set[int] = set()
    for pred_idx, covered_gt in enumerate(gt_overlap_by_pred):
        if len(covered_gt) >= 2:
            merge_events += 1
            merged_gt_indices.update(covered_gt)
            excess_merges += len(covered_gt) - 1
            merged_pred_ids.add(filtered_pred[pred_idx].instance_id)

    # Split errors: one GT building is fragmented into >= 2 distinct predictions.
    split_events = 0
    split_pred_indices: set[int] = set()
    excess_splits = 0
    split_gt_ids: set[int] = set()
    for gt_idx, covering_preds in enumerate(pred_overlap_by_gt):
        if len(covering_preds) >= 2:
            split_events += 1
            split_pred_indices.update(covering_preds)
            excess_splits += len(covering_preds) - 1
            split_gt_ids.add(filtered_gt[gt_idx].instance_id)

    adjoining_gt_matched_50 = sum(
        1 for idx in matched_gt_50 if filtered_gt[idx].is_adjoining
    )
    adjoining_gt_merged = sum(
        1 for idx in merged_gt_indices if filtered_gt[idx].is_adjoining
    )
    binary_merged_gt_matched_50 = sum(
        1 for idx in matched_gt_50 if filtered_gt[idx].merged_in_binary_gt
    )
    binary_merged_gt_merged = sum(
        1 for idx in merged_gt_indices if filtered_gt[idx].merged_in_binary_gt
    )

    return _TileMatchBreakdown(
        gt_count=n_gt,
        pred_count=n_pred,
        tp_50=tp_50,
        fp_50=n_pred - tp_50,
        fn_50=n_gt - tp_50,
        tp_75=tp_75,
        fp_75=n_pred - tp_75,
        fn_75=n_gt - tp_75,
        merge_events=merge_events,
        merged_gt_count=len(merged_gt_indices),
        excess_merges=excess_merges,
        split_events=split_events,
        split_pred_count=len(split_pred_indices),
        excess_splits=excess_splits,
        adjoining_gt_count=adjoining_gt_total,
        adjoining_gt_matched_50=adjoining_gt_matched_50,
        adjoining_gt_merged_count=adjoining_gt_merged,
        binary_merged_gt_count=binary_merged_gt_total,
        binary_merged_gt_matched_50=binary_merged_gt_matched_50,
        binary_merged_gt_merged_count=binary_merged_gt_merged,
        merged_pred_ids=frozenset(merged_pred_ids),
        split_gt_ids=frozenset(split_gt_ids),
    )


def _safe_ratio(
    numerator: int, denominator: int, *, zero_default: float = 1.0
) -> float:
    return numerator / denominator if denominator > 0 else zero_default


def _aggregate_breakdowns(
    breakdowns: Sequence[_TileMatchBreakdown],
) -> InstanceMetricSummary:
    """Micro-aggregate per-tile matching and merge/split counts."""
    gt_count = sum(item.gt_count for item in breakdowns)
    pred_count = sum(item.pred_count for item in breakdowns)
    tp_50 = sum(item.tp_50 for item in breakdowns)
    fp_50 = sum(item.fp_50 for item in breakdowns)
    fn_50 = sum(item.fn_50 for item in breakdowns)
    tp_75 = sum(item.tp_75 for item in breakdowns)
    fp_75 = sum(item.fp_75 for item in breakdowns)
    fn_75 = sum(item.fn_75 for item in breakdowns)
    merge_events = sum(item.merge_events for item in breakdowns)
    merged_gt_count = sum(item.merged_gt_count for item in breakdowns)
    excess_merges = sum(item.excess_merges for item in breakdowns)
    split_events = sum(item.split_events for item in breakdowns)
    split_pred_count = sum(item.split_pred_count for item in breakdowns)
    excess_splits = sum(item.excess_splits for item in breakdowns)

    p50 = _safe_ratio(tp_50, tp_50 + fp_50)
    r50 = _safe_ratio(tp_50, tp_50 + fn_50)
    f1_50 = (2.0 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0.0 else 0.0

    p75 = _safe_ratio(tp_75, tp_75 + fp_75)
    r75 = _safe_ratio(tp_75, tp_75 + fn_75)
    f1_75 = (2.0 * p75 * r75 / (p75 + r75)) if (p75 + r75) > 0.0 else 0.0

    return {
        "tile_count": len(breakdowns),
        "gt_count": gt_count,
        "pred_count": pred_count,
        "tp_50": tp_50,
        "fp_50": fp_50,
        "fn_50": fn_50,
        "precision_50": p50,
        "recall_50": r50,
        "f1_50": f1_50,
        "tp_75": tp_75,
        "fp_75": fp_75,
        "fn_75": fn_75,
        "precision_75": p75,
        "recall_75": r75,
        "f1_75": f1_75,
        "merge_events": merge_events,
        "merged_gt_count": merged_gt_count,
        "excess_merges": excess_merges,
        "split_events": split_events,
        "split_pred_count": split_pred_count,
        "excess_splits": excess_splits,
        "merge_rate_per_gt": _safe_ratio(merged_gt_count, gt_count, zero_default=0.0),
        "split_rate_per_gt": _safe_ratio(split_events, gt_count, zero_default=0.0),
    }


def _aggregate_adjoining_instances(
    breakdowns: Sequence[_TileMatchBreakdown],
) -> AdjoiningInstanceSummary:
    """Aggregate recall and merge rates specifically on adjoining GT buildings."""
    adj_total = sum(item.adjoining_gt_count for item in breakdowns)
    adj_matched = sum(item.adjoining_gt_matched_50 for item in breakdowns)
    adj_merged = sum(item.adjoining_gt_merged_count for item in breakdowns)
    bin_total = sum(item.binary_merged_gt_count for item in breakdowns)
    bin_matched = sum(item.binary_merged_gt_matched_50 for item in breakdowns)
    bin_merged = sum(item.binary_merged_gt_merged_count for item in breakdowns)
    return {
        "adjoining_gt_count": adj_total,
        "adjoining_gt_matched_50": adj_matched,
        "adjoining_gt_recall_50": _safe_ratio(adj_matched, adj_total, zero_default=1.0),
        "adjoining_gt_merged_count": adj_merged,
        "adjoining_gt_merge_rate": _safe_ratio(adj_merged, adj_total, zero_default=0.0),
        "binary_merged_gt_count": bin_total,
        "binary_merged_gt_matched_50": bin_matched,
        "binary_merged_gt_recall_50": _safe_ratio(
            bin_matched, bin_total, zero_default=1.0
        ),
        "binary_merged_gt_merged_count": bin_merged,
        "binary_merged_gt_merge_rate": _safe_ratio(
            bin_merged, bin_total, zero_default=0.0
        ),
    }


@dataclass(frozen=True)
class _CachedTilePrediction:
    """In-memory probabilities and raster metadata for fast single-pass scoring."""

    tile_id: str
    image: NDArray[np.float32]
    fg_target: NDArray[np.float32]
    valid: NDArray[np.bool_]
    fg_probs: NDArray[np.float32]
    bnd_probs: NDArray[np.float32] | None
    transform: Affine
    source_crs: CRS
    gt_tile: TileInstances


def _load_checkpoint_and_predict_tiles(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    split: Literal["validation", "test"],
    adjoining_distance_m: float = DEFAULT_ADJOINING_DISTANCE_M,
    allow_cross_snapshot: bool = False,
    allow_heavy_local: bool = False,
    gt_cache: dict[str, TileInstances] | None = None,
) -> tuple[
    ExperimentConfig,
    dict[str, int],
    int | None,
    str,
    TargetMode,
    list[_CachedTilePrediction],
]:
    """Run one inference pass over ``split`` and extract paired GT instances."""
    checkpoint_path = checkpoint_path.resolve(strict=True)
    run_dir = checkpoint_path.parent
    config_path = run_dir / "resolved-config.json"
    if not config_path.is_file():
        raise ValueError(f"Checkpoint run is missing {config_path.name}")
    config = cast(ExperimentConfig, json.loads(config_path.read_text(encoding="utf-8")))
    validate_experiment_config(config)
    validate_spatial_split_matches_manifest(config, manifest_path)
    target_spec = target_spec_from_config(config["training"])

    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_snapshot_id = str(manifest_payload.get("snapshot_id", "unknown"))
    run_metadata_path = run_dir / "run.json"
    run_metadata = (
        json.loads(run_metadata_path.read_text(encoding="utf-8"))
        if run_metadata_path.is_file()
        else None
    )
    run_snapshot = (
        run_metadata.get("dataset_snapshot_id")
        if isinstance(run_metadata, dict)
        else None
    )
    if run_snapshot is not None and str(run_snapshot) != manifest_snapshot_id:
        if not allow_cross_snapshot:
            raise ValueError(
                f"Checkpoint {checkpoint_path.parent.name!r} trained on snapshot "
                f"{str(run_snapshot)[:12]}, which differs from manifest "
                f"{manifest_snapshot_id[:12]} (pass --allow-cross-snapshot to "
                "explicitly permit cross-snapshot evaluation)"
            )
        logger.warning(
            "Cross-snapshot instance evaluation enabled: checkpoint %r trained on %s "
            "evaluated on manifest %s",
            checkpoint_path.parent.name,
            str(run_snapshot)[:12],
            manifest_snapshot_id[:12],
        )

    best_metadata_path = run_dir / "best_model.json"
    best_metadata = (
        json.loads(best_metadata_path.read_text(encoding="utf-8"))
        if best_metadata_path.is_file()
        else None
    )
    best_epoch = (
        int(best_metadata["epoch"])
        if isinstance(best_metadata, dict) and "epoch" in best_metadata
        else None
    )

    dataset = SpaceNetDataset(
        manifest_path,
        split,
        image_scale=float(config["dataset"]["image_scale"]),
        augment=False,
        target_mode=target_spec.mode,
        boundary_width_px=target_spec.boundary_width_px,
        contact_gap_px=target_spec.contact_gap_px,
    )
    check_local_evaluation_resources(
        device_type=device.type,
        tile_count=len(dataset),
        allow_heavy_local=allow_heavy_local,
    )

    model_spec = model_spec_from_config(config["model"])
    model = build_model(model_spec, load_pretrained=False).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    param_counts = count_parameters(model)

    sample_by_tile_id = {sample.tile_id: sample for sample in dataset.samples}
    loader = build_data_loader(
        dataset,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    predictions: list[_CachedTilePrediction] = []
    with torch.inference_mode():
        for images, targets, valid, tile_ids in loader:
            images_dev = images.to(device, non_blocking=device.type == "cuda")
            logits = model(images_dev)
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            images_np = images.numpy()
            targets_np = targets.numpy()
            valid_np = valid.numpy()

            for idx, tile_id in enumerate(tile_ids):
                sample = sample_by_tile_id[tile_id]
                if sample.label_path is None:
                    raise ValueError(
                        f"Manifest sample {tile_id} is missing 'labels' GeoJSON"
                    )
                with rasterio.open(sample.image_path) as image_src:
                    transform = image_src.transform
                    source_crs = image_src.crs
                    if source_crs is None:
                        raise ValueError(f"Image {sample.image_path} has no CRS")

                if gt_cache is not None and tile_id in gt_cache:
                    gt_tile = gt_cache[tile_id]
                else:
                    gt_tile = extract_tile_instances(
                        sample.image_path,
                        sample.label_path,
                        tile_id=tile_id,
                        adjoining_distance_m=adjoining_distance_m,
                    )
                    if gt_cache is not None:
                        gt_cache[tile_id] = gt_tile

                fg_probs = probs[idx, 0].astype(np.float32, copy=False)
                bnd_probs = (
                    probs[idx, 1].astype(np.float32, copy=False)
                    if probs.shape[1] >= 2
                    else None
                )
                predictions.append(
                    _CachedTilePrediction(
                        tile_id=tile_id,
                        image=images_np[idx].astype(np.float32, copy=False),
                        fg_target=targets_np[idx, 0].astype(np.float32, copy=False),
                        valid=valid_np[idx, 0] >= 0.5,
                        fg_probs=fg_probs,
                        bnd_probs=bnd_probs,
                        transform=transform,
                        source_crs=source_crs,
                        gt_tile=gt_tile,
                    )
                )

    return (
        config,
        {"total": param_counts.total, "trainable": param_counts.trainable},
        best_epoch,
        dataset.snapshot_id,
        target_spec.mode,
        predictions,
    )


def _score_cached_predictions(
    predictions: Sequence[_CachedTilePrediction],
    *,
    method: Literal["binary_connected_components", "boundary_seed_grow"],
    fg_threshold: float,
    boundary_threshold: float | None,
    min_seed_pixels: int,
    min_area_m2: float,
    merge_split_overlap: float,
    collect_label_maps: bool = False,
) -> tuple[
    dict[str, float | int],
    dict[str, float | int],
    InstanceMetricSummary,
    InstanceMetricSummary,
    InstanceMetricSummary,
    AdjoiningInstanceSummary,
    list[TileInstanceMetrics],
    dict[str, tuple[NDArray[np.int32], _TileMatchBreakdown]],
]:
    """Score cached tile predictions for one threshold configuration."""
    semantic_all = BinaryCounts()
    semantic_adjoining = BinaryCounts()
    all_breakdowns: list[_TileMatchBreakdown] = []
    adjoining_breakdowns: list[_TileMatchBreakdown] = []
    interior_breakdowns: list[_TileMatchBreakdown] = []
    per_tile_records: list[TileInstanceMetrics] = []
    label_maps: dict[str, tuple[NDArray[np.int32], _TileMatchBreakdown]] = {}

    for pred in predictions:
        fg_binary = (pred.fg_probs >= fg_threshold) & pred.valid
        gt_binary = (pred.fg_target >= 0.5) & pred.valid
        tile_tp = int(np.count_nonzero(fg_binary & gt_binary))
        tile_fp = int(np.count_nonzero(fg_binary & ~gt_binary & pred.valid))
        tile_fn = int(np.count_nonzero(~fg_binary & gt_binary & pred.valid))
        semantic_all.true_positive += tile_tp
        semantic_all.false_positive += tile_fp
        semantic_all.false_negative += tile_fn
        if pred.gt_tile.has_adjoining_buildings:
            semantic_adjoining.true_positive += tile_tp
            semantic_adjoining.false_positive += tile_fp
            semantic_adjoining.false_negative += tile_fn

        if method == "boundary_seed_grow":
            if pred.bnd_probs is None or boundary_threshold is None:
                raise ValueError(
                    "boundary_seed_grow requires a 2-channel boundary checkpoint "
                    "and a non-None boundary_threshold"
                )
            label_map = extract_boundary_instances(
                pred.fg_probs,
                pred.bnd_probs,
                pred.valid,
                fg_threshold=fg_threshold,
                boundary_threshold=boundary_threshold,
                min_seed_pixels=min_seed_pixels,
            )
        else:
            label_map = extract_binary_instances(
                pred.fg_probs,
                pred.valid,
                fg_threshold=fg_threshold,
            )

        pred_instances = polygonize_instance_map(
            label_map,
            transform=pred.transform,
            source_crs=pred.source_crs,
            metric_crs=pred.gt_tile.metric_crs,
        )
        tile_all = match_tile_instances(
            pred.gt_tile.instances,
            pred_instances,
            min_area_m2=min_area_m2,
            interior_only=False,
            merge_split_overlap=merge_split_overlap,
        )
        tile_interior = match_tile_instances(
            pred.gt_tile.instances,
            pred_instances,
            min_area_m2=min_area_m2,
            interior_only=True,
            merge_split_overlap=merge_split_overlap,
        )
        all_breakdowns.append(tile_all)
        interior_breakdowns.append(tile_interior)
        if pred.gt_tile.has_adjoining_buildings:
            adjoining_breakdowns.append(tile_all)

        tile_union = tile_tp + tile_fp + tile_fn
        tile_sem_iou = tile_tp / tile_union if tile_union > 0 else 1.0
        p50 = _safe_ratio(tile_all.tp_50, tile_all.tp_50 + tile_all.fp_50)
        r50 = _safe_ratio(tile_all.tp_50, tile_all.tp_50 + tile_all.fn_50)
        f1_50 = (2.0 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0.0 else 0.0

        per_tile_records.append(
            {
                "tile_id": pred.tile_id,
                "has_adjoining_buildings": pred.gt_tile.has_adjoining_buildings,
                "has_binary_merged_buildings": pred.gt_tile.has_binary_merged_buildings,
                "adjoining_pair_count": pred.gt_tile.adjoining_pair_count,
                "binary_merged_pair_count": pred.gt_tile.binary_merged_pair_count,
                "gt_count": tile_all.gt_count,
                "pred_count": tile_all.pred_count,
                "tp_50": tile_all.tp_50,
                "fp_50": tile_all.fp_50,
                "fn_50": tile_all.fn_50,
                "f1_50": f1_50,
                "merge_events": tile_all.merge_events,
                "merged_gt_count": tile_all.merged_gt_count,
                "split_events": tile_all.split_events,
                "split_pred_count": tile_all.split_pred_count,
                "semantic_iou": tile_sem_iou,
            }
        )
        if collect_label_maps:
            label_maps[pred.tile_id] = (label_map, tile_all)

    return (
        semantic_all.as_metrics(),
        semantic_adjoining.as_metrics(),
        _aggregate_breakdowns(all_breakdowns),
        _aggregate_breakdowns(adjoining_breakdowns),
        _aggregate_breakdowns(interior_breakdowns),
        _aggregate_adjoining_instances(all_breakdowns),
        per_tile_records,
        label_maps,
    )


def evaluate_instance_checkpoint(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    split: Literal["validation", "test"],
    fg_threshold: float | None = None,
    boundary_threshold: float | None = None,
    min_seed_pixels: int = DEFAULT_MIN_SEED_PIXELS,
    min_area_m2: float = DEFAULT_MIN_INSTANCE_AREA_M2,
    adjoining_distance_m: float = DEFAULT_ADJOINING_DISTANCE_M,
    merge_split_overlap: float = DEFAULT_MERGE_SPLIT_OVERLAP,
    allow_cross_snapshot: bool = False,
    allow_heavy_local: bool = False,
    gt_cache: dict[str, TileInstances] | None = None,
) -> InstanceEvaluationReport:
    """Evaluate one checkpoint for instance separation, merges, splits, and semantic IoU.

    Binary checkpoints use 8-connected components; ``foreground_boundary``
    checkpoints use interior seed-and-grow separation unless ``boundary_threshold``
    is omitted on a binary model.
    """
    (
        config,
        param_counts,
        best_epoch,
        snapshot_id,
        target_mode,
        predictions,
    ) = _load_checkpoint_and_predict_tiles(
        manifest_path,
        checkpoint_path,
        device=device,
        split=split,
        adjoining_distance_m=adjoining_distance_m,
        allow_cross_snapshot=allow_cross_snapshot,
        allow_heavy_local=allow_heavy_local,
        gt_cache=gt_cache,
    )
    resolved_fg = (
        float(config["training"]["threshold"])
        if fg_threshold is None
        else float(fg_threshold)
    )
    method: Literal["binary_connected_components", "boundary_seed_grow"]
    if target_mode is TargetMode.FOREGROUND_BOUNDARY:
        method = "boundary_seed_grow"
        resolved_bnd: float | None = (
            0.50 if boundary_threshold is None else float(boundary_threshold)
        )
    else:
        method = "binary_connected_components"
        resolved_bnd = None

    (
        semantic_all,
        semantic_adjoining,
        all_tiles,
        adjoining_tiles,
        interior_only,
        adjoining_instances,
        per_tile,
        _,
    ) = _score_cached_predictions(
        predictions,
        method=method,
        fg_threshold=resolved_fg,
        boundary_threshold=resolved_bnd,
        min_seed_pixels=min_seed_pixels,
        min_area_m2=min_area_m2,
        merge_split_overlap=merge_split_overlap,
    )
    adjoining_subset_summary = {
        "total_tiles": len(predictions),
        "adjoining_tiles": sum(
            1 for item in predictions if item.gt_tile.has_adjoining_buildings
        ),
        "binary_merged_tiles": sum(
            1 for item in predictions if item.gt_tile.has_binary_merged_buildings
        ),
        "total_adjoining_pairs": sum(
            item.gt_tile.adjoining_pair_count for item in predictions
        ),
        "total_binary_merged_pairs": sum(
            item.gt_tile.binary_merged_pair_count for item in predictions
        ),
    }

    return {
        "dataset_snapshot_id": snapshot_id,
        "split": split,
        "checkpoint": str(checkpoint_path.resolve()),
        "best_epoch": best_epoch,
        "device": str(device),
        "method": method,
        "fg_threshold": resolved_fg,
        "boundary_threshold": resolved_bnd,
        "min_seed_pixels": min_seed_pixels,
        "min_area_m2": min_area_m2,
        "adjoining_distance_m": adjoining_distance_m,
        "merge_split_overlap": merge_split_overlap,
        "clipping_policy": TILE_BORDER_CLIPPING_POLICY,
        "model": dict(config["model"]),
        "parameter_count": param_counts,
        "semantic_metrics": semantic_all,
        "semantic_metrics_adjoining_tiles": semantic_adjoining,
        "all_tiles": all_tiles,
        "adjoining_tiles": adjoining_tiles,
        "interior_only": interior_only,
        "adjoining_instances": adjoining_instances,
        "adjoining_subset_summary": adjoining_subset_summary,
        "per_tile": per_tile,
    }


def tune_instance_thresholds(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    fg_thresholds: Sequence[float] = DEFAULT_FG_THRESHOLD_GRID,
    boundary_thresholds: Sequence[float] = DEFAULT_BOUNDARY_THRESHOLD_GRID,
    min_seed_pixels: int = DEFAULT_MIN_SEED_PIXELS,
    min_area_m2: float = DEFAULT_MIN_INSTANCE_AREA_M2,
    adjoining_distance_m: float = DEFAULT_ADJOINING_DISTANCE_M,
    merge_split_overlap: float = DEFAULT_MERGE_SPLIT_OVERLAP,
    allow_cross_snapshot: bool = False,
    allow_heavy_local: bool = False,
    gt_cache: dict[str, TileInstances] | None = None,
) -> InstanceThresholdSweepReport:
    """Tune foreground (and boundary) thresholds strictly on the validation split.

    Selects the threshold tuple maximizing validation instance F1@0.50 across
    all tiles (tie-breaking by adjoining-tile F1@0.50, then lower total
    merge + split events, then semantic IoU).
    """
    (
        _config,
        _param_counts,
        _best_epoch,
        snapshot_id,
        target_mode,
        predictions,
    ) = _load_checkpoint_and_predict_tiles(
        manifest_path,
        checkpoint_path,
        device=device,
        split="validation",
        adjoining_distance_m=adjoining_distance_m,
        allow_cross_snapshot=allow_cross_snapshot,
        allow_heavy_local=allow_heavy_local,
        gt_cache=gt_cache,
    )
    method: Literal["binary_connected_components", "boundary_seed_grow"] = (
        "boundary_seed_grow"
        if target_mode is TargetMode.FOREGROUND_BOUNDARY
        else "binary_connected_components"
    )
    bnd_grid: Sequence[float | None] = (
        tuple(boundary_thresholds) if method == "boundary_seed_grow" else (None,)
    )

    candidates: list[InstanceThresholdCandidate] = []
    for fg_thr in fg_thresholds:
        for bnd_thr in bnd_grid:
            (
                semantic_all,
                _sem_adj,
                all_tiles,
                adjoining_tiles,
                _interior,
                adjoining_instances,
                _per_tile,
                _,
            ) = _score_cached_predictions(
                predictions,
                method=method,
                fg_threshold=float(fg_thr),
                boundary_threshold=float(bnd_thr) if bnd_thr is not None else None,
                min_seed_pixels=min_seed_pixels,
                min_area_m2=min_area_m2,
                merge_split_overlap=merge_split_overlap,
            )
            candidates.append(
                {
                    "fg_threshold": float(fg_thr),
                    "boundary_threshold": float(bnd_thr)
                    if bnd_thr is not None
                    else None,
                    "f1_50": float(all_tiles["f1_50"]),
                    "precision_50": float(all_tiles["precision_50"]),
                    "recall_50": float(all_tiles["recall_50"]),
                    "f1_75": float(all_tiles["f1_75"]),
                    "adjoining_f1_50": float(adjoining_tiles["f1_50"]),
                    "adjoining_gt_merge_rate": float(
                        adjoining_instances["adjoining_gt_merge_rate"]
                    ),
                    "merge_events": int(all_tiles["merge_events"]),
                    "split_events": int(all_tiles["split_events"]),
                    "semantic_iou": float(semantic_all["iou"]),
                }
            )

    best_candidate = max(
        candidates,
        key=lambda item: (
            item["f1_50"],
            item["adjoining_f1_50"],
            -(item["merge_events"] + item["split_events"]),
            item["semantic_iou"],
        ),
    )
    logger.info(
        "Validation instance threshold sweep (%s): best fg=%.2f bnd=%s -> "
        "F1@50=%.4f (P=%.4f R=%.4f) adj_F1@50=%.4f merges=%d splits=%d sem_IoU=%.4f",
        method,
        best_candidate["fg_threshold"],
        best_candidate["boundary_threshold"],
        best_candidate["f1_50"],
        best_candidate["precision_50"],
        best_candidate["recall_50"],
        best_candidate["adjoining_f1_50"],
        best_candidate["merge_events"],
        best_candidate["split_events"],
        best_candidate["semantic_iou"],
    )
    return {
        "dataset_snapshot_id": snapshot_id,
        "split": "validation",
        "checkpoint": str(checkpoint_path.resolve()),
        "method": method,
        "selection_rule": (
            "Maximize validation instance F1@0.50; break ties by highest "
            "adjoining-tile F1@0.50, fewest total merge+split events, then "
            "highest semantic IoU."
        ),
        "best_candidate": best_candidate,
        "candidates": candidates,
    }


def _select_paired_preview_tiles(
    baseline_per_tile: Sequence[TileInstanceMetrics],
    boundary_per_tile: Sequence[TileInstanceMetrics],
    *,
    max_examples: int = 8,
) -> list[tuple[str, str]]:
    """Select balanced paired qualitative tiles (wins, regressions, persistent merges)."""
    base_by_id = {item["tile_id"]: item for item in baseline_per_tile}
    bnd_by_id = {item["tile_id"]: item for item in boundary_per_tile}
    adjoining_ids = [
        item["tile_id"]
        for item in baseline_per_tile
        if item["has_adjoining_buildings"] and item["gt_count"] >= 2
    ]
    if not adjoining_ids:
        adjoining_ids = [item["tile_id"] for item in baseline_per_tile]

    # Category 1: clearest boundary-separation wins (fewer merges or higher F1, no net F1 drop).
    wins = sorted(
        [
            tid
            for tid in adjoining_ids
            if (
                bnd_by_id[tid]["merged_gt_count"] < base_by_id[tid]["merged_gt_count"]
                and bnd_by_id[tid]["f1_50"] >= base_by_id[tid]["f1_50"]
            )
            or bnd_by_id[tid]["f1_50"] > base_by_id[tid]["f1_50"]
        ],
        key=lambda tid: (
            base_by_id[tid]["merged_gt_count"] - bnd_by_id[tid]["merged_gt_count"],
            bnd_by_id[tid]["f1_50"] - base_by_id[tid]["f1_50"],
            base_by_id[tid]["binary_merged_pair_count"],
        ),
        reverse=True,
    )
    # Category 2: honest regressions (more splits or lower F1 on boundary model).
    regressions = sorted(
        [
            tid
            for tid in adjoining_ids
            if bnd_by_id[tid]["split_events"] > base_by_id[tid]["split_events"]
            or bnd_by_id[tid]["f1_50"] < base_by_id[tid]["f1_50"]
        ],
        key=lambda tid: (
            bnd_by_id[tid]["split_events"] - base_by_id[tid]["split_events"],
            base_by_id[tid]["f1_50"] - bnd_by_id[tid]["f1_50"],
        ),
        reverse=True,
    )
    # Category 3: hardest persistent merges (still merged under both methods).
    hard_cases = sorted(
        [
            tid
            for tid in adjoining_ids
            if base_by_id[tid]["merge_events"] > 0
            and bnd_by_id[tid]["merge_events"] > 0
        ],
        key=lambda tid: (
            min(base_by_id[tid]["merged_gt_count"], bnd_by_id[tid]["merged_gt_count"]),
            base_by_id[tid]["binary_merged_pair_count"],
        ),
        reverse=True,
    )
    # Neutral fallback ranked by adjoining density when a category pool is empty.
    fallback = sorted(
        adjoining_ids,
        key=lambda tid: (
            base_by_id[tid]["adjoining_pair_count"],
            base_by_id[tid]["gt_count"],
        ),
        reverse=True,
    )

    selected: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _take(pool: Sequence[str], label: str, quota: int) -> None:
        taken = 0
        for tid in pool:
            if tid in seen:
                continue
            selected.append((tid, label))
            seen.add(tid)
            taken += 1
            if taken >= quota or len(selected) >= max_examples:
                break

    win_quota = max(1, max_examples // 2)
    reg_quota = max(1, max_examples // 4)
    _take(wins, "separation_win", win_quota)
    _take(regressions, "over_split_or_regression", reg_quota)
    _take(hard_cases, "persistent_merge", max_examples - len(selected))
    if len(selected) < max_examples:
        _take(fallback, "representative_adjoining", max_examples - len(selected))
    return selected[:max_examples]


def compare_instance_checkpoints(
    manifest_path: Path,
    baseline_checkpoint: Path,
    boundary_checkpoint: Path,
    *,
    device: torch.device,
    split: Literal["validation", "test"],
    output_dir: Path,
    baseline_fg_threshold: float | None = None,
    boundary_fg_threshold: float | None = None,
    boundary_threshold: float | None = None,
    min_seed_pixels: int = DEFAULT_MIN_SEED_PIXELS,
    min_area_m2: float = DEFAULT_MIN_INSTANCE_AREA_M2,
    adjoining_distance_m: float = DEFAULT_ADJOINING_DISTANCE_M,
    merge_split_overlap: float = DEFAULT_MERGE_SPLIT_OVERLAP,
    preview_count: int = 8,
    allow_cross_snapshot: bool = False,
    allow_heavy_local: bool = False,
) -> Path:
    """Run paired baseline-vs-boundary instance evaluation and render qualitative grids.

    Args:
        manifest_path: Prepared SpaceNet 2 snapshot manifest.
        baseline_checkpoint: Binary foreground checkpoint (connected-components baseline).
        boundary_checkpoint: Two-channel ``foreground_boundary`` checkpoint.
        device: Explicit PyTorch device.
        split: ``validation`` or frozen ``test`` split.
        output_dir: Directory where JSON reports and paired PNGs are written.
        baseline_fg_threshold: Foreground threshold for baseline (defaults to config).
        boundary_fg_threshold: Foreground threshold for boundary model (defaults to config).
        boundary_threshold: Boundary threshold for seed separation (default 0.50).
        min_seed_pixels: Minimum pixel area for interior seeds.
        min_area_m2: Minimum metric area (m²) for retained building instances.
        adjoining_distance_m: UTM distance threshold defining adjoining buildings.
        merge_split_overlap: Minimum overlap fraction defining merge/split errors.
        preview_count: Maximum number of paired qualitative tiles to render.
        allow_heavy_local: Bypass local host RAM guard when True.

    Returns:
        Path to the written ``instance-comparison.json`` report.
    """
    from canopy.visualisation.instances import render_paired_instance_examples

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_cache: dict[str, TileInstances] = {}

    (
        base_config,
        base_params,
        base_epoch,
        snapshot_id,
        base_mode,
        base_preds,
    ) = _load_checkpoint_and_predict_tiles(
        manifest_path,
        baseline_checkpoint,
        device=device,
        split=split,
        adjoining_distance_m=adjoining_distance_m,
        allow_cross_snapshot=allow_cross_snapshot,
        allow_heavy_local=allow_heavy_local,
        gt_cache=gt_cache,
    )
    if base_mode is not TargetMode.BINARY:
        raise ValueError(
            "Baseline checkpoint must use target_mode='binary'; "
            f"received {base_mode.value!r}"
        )

    (
        bnd_config,
        bnd_params,
        bnd_epoch,
        bnd_snapshot_id,
        bnd_mode,
        bnd_preds,
    ) = _load_checkpoint_and_predict_tiles(
        manifest_path,
        boundary_checkpoint,
        device=device,
        split=split,
        adjoining_distance_m=adjoining_distance_m,
        allow_cross_snapshot=allow_cross_snapshot,
        allow_heavy_local=allow_heavy_local,
        gt_cache=gt_cache,
    )
    if bnd_mode is not TargetMode.FOREGROUND_BOUNDARY:
        raise ValueError(
            "Boundary checkpoint must use target_mode='foreground_boundary'; "
            f"received {bnd_mode.value!r}"
        )
    if snapshot_id != bnd_snapshot_id:
        raise ValueError(
            "Baseline and boundary checkpoints evaluated different snapshots"
        )

    resolved_base_fg = (
        float(base_config["training"]["threshold"])
        if baseline_fg_threshold is None
        else float(baseline_fg_threshold)
    )
    resolved_bnd_fg = (
        float(bnd_config["training"]["threshold"])
        if boundary_fg_threshold is None
        else float(boundary_fg_threshold)
    )
    resolved_bnd_thr = 0.50 if boundary_threshold is None else float(boundary_threshold)

    (
        base_sem,
        base_sem_adj,
        base_all,
        base_adj,
        base_int,
        base_adj_inst,
        base_per_tile,
        base_maps,
    ) = _score_cached_predictions(
        base_preds,
        method="binary_connected_components",
        fg_threshold=resolved_base_fg,
        boundary_threshold=None,
        min_seed_pixels=min_seed_pixels,
        min_area_m2=min_area_m2,
        merge_split_overlap=merge_split_overlap,
        collect_label_maps=True,
    )
    (
        bnd_sem,
        bnd_sem_adj,
        bnd_all,
        bnd_adj,
        bnd_int,
        bnd_adj_inst,
        bnd_per_tile,
        bnd_maps,
    ) = _score_cached_predictions(
        bnd_preds,
        method="boundary_seed_grow",
        fg_threshold=resolved_bnd_fg,
        boundary_threshold=resolved_bnd_thr,
        min_seed_pixels=min_seed_pixels,
        min_area_m2=min_area_m2,
        merge_split_overlap=merge_split_overlap,
        collect_label_maps=True,
    )

    adjoining_subset_summary = {
        "total_tiles": len(base_preds),
        "adjoining_tiles": sum(
            1 for item in base_preds if item.gt_tile.has_adjoining_buildings
        ),
        "binary_merged_tiles": sum(
            1 for item in base_preds if item.gt_tile.has_binary_merged_buildings
        ),
        "total_adjoining_pairs": sum(
            item.gt_tile.adjoining_pair_count for item in base_preds
        ),
        "total_binary_merged_pairs": sum(
            item.gt_tile.binary_merged_pair_count for item in base_preds
        ),
    }

    baseline_report: InstanceEvaluationReport = {
        "dataset_snapshot_id": snapshot_id,
        "split": split,
        "checkpoint": str(baseline_checkpoint.resolve()),
        "best_epoch": base_epoch,
        "device": str(device),
        "method": "binary_connected_components",
        "fg_threshold": resolved_base_fg,
        "boundary_threshold": None,
        "min_seed_pixels": min_seed_pixels,
        "min_area_m2": min_area_m2,
        "adjoining_distance_m": adjoining_distance_m,
        "merge_split_overlap": merge_split_overlap,
        "clipping_policy": TILE_BORDER_CLIPPING_POLICY,
        "model": dict(base_config["model"]),
        "parameter_count": base_params,
        "semantic_metrics": base_sem,
        "semantic_metrics_adjoining_tiles": base_sem_adj,
        "all_tiles": base_all,
        "adjoining_tiles": base_adj,
        "interior_only": base_int,
        "adjoining_instances": base_adj_inst,
        "adjoining_subset_summary": adjoining_subset_summary,
        "per_tile": base_per_tile,
    }
    boundary_report: InstanceEvaluationReport = {
        "dataset_snapshot_id": snapshot_id,
        "split": split,
        "checkpoint": str(boundary_checkpoint.resolve()),
        "best_epoch": bnd_epoch,
        "device": str(device),
        "method": "boundary_seed_grow",
        "fg_threshold": resolved_bnd_fg,
        "boundary_threshold": resolved_bnd_thr,
        "min_seed_pixels": min_seed_pixels,
        "min_area_m2": min_area_m2,
        "adjoining_distance_m": adjoining_distance_m,
        "merge_split_overlap": merge_split_overlap,
        "clipping_policy": TILE_BORDER_CLIPPING_POLICY,
        "model": dict(bnd_config["model"]),
        "parameter_count": bnd_params,
        "semantic_metrics": bnd_sem,
        "semantic_metrics_adjoining_tiles": bnd_sem_adj,
        "all_tiles": bnd_all,
        "adjoining_tiles": bnd_adj,
        "interior_only": bnd_int,
        "adjoining_instances": bnd_adj_inst,
        "adjoining_subset_summary": adjoining_subset_summary,
        "per_tile": bnd_per_tile,
    }

    deltas: dict[str, float | int] = {
        "semantic_iou_delta": float(bnd_sem["iou"]) - float(base_sem["iou"]),
        "all_f1_50_delta": float(bnd_all["f1_50"]) - float(base_all["f1_50"]),
        "all_f1_75_delta": float(bnd_all["f1_75"]) - float(base_all["f1_75"]),
        "adjoining_f1_50_delta": float(bnd_adj["f1_50"]) - float(base_adj["f1_50"]),
        "interior_f1_50_delta": float(bnd_int["f1_50"]) - float(base_int["f1_50"]),
        "adjoining_gt_recall_50_delta": float(bnd_adj_inst["adjoining_gt_recall_50"])
        - float(base_adj_inst["adjoining_gt_recall_50"]),
        "adjoining_gt_merge_rate_delta": float(bnd_adj_inst["adjoining_gt_merge_rate"])
        - float(base_adj_inst["adjoining_gt_merge_rate"]),
        "binary_merged_gt_recall_50_delta": float(
            bnd_adj_inst["binary_merged_gt_recall_50"]
        )
        - float(base_adj_inst["binary_merged_gt_recall_50"]),
        "binary_merged_gt_merge_rate_delta": float(
            bnd_adj_inst["binary_merged_gt_merge_rate"]
        )
        - float(base_adj_inst["binary_merged_gt_merge_rate"]),
        "merge_events_delta": int(bnd_all["merge_events"])
        - int(base_all["merge_events"]),
        "merged_gt_count_delta": int(bnd_all["merged_gt_count"])
        - int(base_all["merged_gt_count"]),
        "split_events_delta": int(bnd_all["split_events"])
        - int(base_all["split_events"]),
    }

    selected_pairs = _select_paired_preview_tiles(
        base_per_tile, bnd_per_tile, max_examples=preview_count
    )
    base_pred_by_id = {item.tile_id: item for item in base_preds}
    bnd_pred_by_id = {item.tile_id: item for item in bnd_preds}
    base_tile_by_id = {item["tile_id"]: item for item in base_per_tile}
    bnd_tile_by_id = {item["tile_id"]: item for item in bnd_per_tile}

    preview_items: list[PairedTilePreviewData] = []
    selected_meta: list[dict[str, object]] = []
    for tile_id, category in selected_pairs:
        base_pred = base_pred_by_id[tile_id]
        bnd_pred = bnd_pred_by_id[tile_id]
        if bnd_pred.bnd_probs is None:
            continue
        base_map, base_breakdown = base_maps[tile_id]
        bnd_map, bnd_breakdown = bnd_maps[tile_id]
        preview_items.append(
            {
                "tile_id": tile_id,
                "image": base_pred.image,
                "valid": base_pred.valid,
                "gt_instances": list(base_pred.gt_tile.instances),
                "baseline_label_map": base_map,
                "boundary_label_map": bnd_map,
                "boundary_probs": bnd_pred.bnd_probs,
                "baseline_merged_pred_ids": set(base_breakdown.merged_pred_ids),
                "boundary_merged_pred_ids": set(bnd_breakdown.merged_pred_ids),
                "boundary_split_gt_ids": set(bnd_breakdown.split_gt_ids),
                "baseline_metrics": base_tile_by_id[tile_id],
                "boundary_metrics": bnd_tile_by_id[tile_id],
                "category": category,
            }
        )
        selected_meta.append(
            {
                "tile_id": tile_id,
                "category": category,
                "baseline_f1_50": base_tile_by_id[tile_id]["f1_50"],
                "boundary_f1_50": bnd_tile_by_id[tile_id]["f1_50"],
                "baseline_merges": base_tile_by_id[tile_id]["merge_events"],
                "boundary_merges": bnd_tile_by_id[tile_id]["merge_events"],
                "baseline_splits": base_tile_by_id[tile_id]["split_events"],
                "boundary_splits": bnd_tile_by_id[tile_id]["split_events"],
            }
        )

    figure_paths = render_paired_instance_examples(
        preview_items,
        output_dir,
        tiles_per_page=4,
    )

    comparison: PairedInstanceComparisonReport = {
        "dataset_snapshot_id": snapshot_id,
        "split": split,
        "device": str(device),
        "baseline": baseline_report,
        "boundary": boundary_report,
        "deltas": deltas,
        "selected_preview_tiles": selected_meta,
        "paired_figure_paths": [path.name for path in figure_paths],
    }
    report_path = output_dir / "instance-comparison.json"
    report_path.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Paired instance comparison complete (%s): "
        "all F1@50 %.4f -> %.4f (%+.4f), adjoining F1@50 %.4f -> %.4f (%+.4f), "
        "merges %d -> %d, splits %d -> %d, sem IoU %.4f -> %.4f",
        split,
        base_all["f1_50"],
        bnd_all["f1_50"],
        float(deltas["all_f1_50_delta"]),
        base_adj["f1_50"],
        bnd_adj["f1_50"],
        float(deltas["adjoining_f1_50_delta"]),
        base_all["merge_events"],
        bnd_all["merge_events"],
        base_all["split_events"],
        bnd_all["split_events"],
        float(base_sem["iou"]),
        float(bnd_sem["iou"]),
    )
    return report_path
