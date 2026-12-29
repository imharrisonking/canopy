"""Metric-UTM polygon simplification and dominant-angle orthogonalization.

Converts pixel-staircased building polygons produced by raster-to-vector
extraction into clean, topologically valid building footprints in local UTM
metre coordinates while preserving curved/circular roofs (such as domes) via
graceful fallback to topology-preserving simplification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.validation import make_valid

DEFAULT_SIMPLIFY_TOLERANCE_M = 0.5
DEFAULT_ANGLE_SNAP_TOLERANCE_DEG = 15.0
DEFAULT_MIN_RECTILINEAR_CONCENTRATION = 0.45
DEFAULT_MIN_RECTILINEAR_PERIMETER_FRACTION = 0.65
DEFAULT_MIN_FIDELITY_IOU = 0.70
DEFAULT_MAX_AREA_DRIFT_FRACTION = 0.25

_MIN_EDGE_LENGTH_M = 1e-6
_COLLINEAR_DISTANCE_EPS_M = 1e-4
_MIN_CORNER_SHIFT_CAP_M = 1.5
_CORNER_SHIFT_TOLERANCE_MULTIPLIER = 2.0
_SHORT_BEVEL_TOLERANCE_MULTIPLIER = 2.5
_CORNER_CUT_ALTITUDE_MULTIPLIER = 1.5
_CORNER_CUT_LENGTH_MULTIPLIER = 4.0


class RegularizationOutcome(StrEnum):
    """Classification of how a metric polygon was regularized.

    Attributes:
        ORTHOGONALIZED: The exterior ring was classified as rectilinear,
            snapped to its dominant orthogonal axes, and passed all validity
            and fidelity checks.
        SIMPLIFIED: Orthogonal snapping was skipped (for example on a curved or
            circular dome roof) or rejected by validity/fidelity guards, so the
            topology-preserving Douglas-Peucker simplified polygon was kept.
        RAW_FALLBACK: Even simplification produced an invalid or empty result
            on a degenerate input, so the repaired raw polygon was preserved.
    """

    ORTHOGONALIZED = "orthogonalized"
    SIMPLIFIED = "simplified"
    RAW_FALLBACK = "raw_fallback"


class _EdgeKind(StrEnum):
    """Orientation class of one simplified edge in the dominant-angle frame."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    DIAGONAL = "diagonal"


@dataclass(frozen=True)
class PolygonRegularizationConfig:
    """Validated parameters governing metric-UTM polygon regularization.

    All linear distances are measured in **metres** in the local projected UTM
    CRS derived for the raster tile, so behavior is independent of latitude and
    input CRS.

    Attributes:
        simplify_tolerance_m: Maximum perpendicular deviation (in metres)
            permitted during topology-preserving Douglas-Peucker
            simplification. Also sets the step-merge threshold below which
            consecutive parallel wall segments are collapsed into a single
            length-weighted line. On ~0.3 m/px WorldView-3 imagery, ``0.5`` m
            (~1.5 pixels) removes single-pixel staircasing while preserving
            architectural recesses larger than ~1.5 m. Must be finite and
            strictly positive.
        angle_snap_tolerance_deg: Maximum angular deviation (in degrees,
            strictly between ``0`` and ``45``) from a ring's dominant
            orthogonal axes (``theta`` and ``theta + 90 deg``) for an edge to
            be snapped onto an orthogonal axis. Edges angled further from both
            axes (such as 45-degree chamfered corners or angled building wings)
            are preserved as diagonal segments rather than staircased.
        min_rectilinear_concentration: Minimum 4-fold circular orientation
            concentration ``R4`` in ``[0, 1]`` required to treat a ring as
            rectilinear and apply orthogonal snapping. Defined as
            ``|sum(L_i * exp(i * 4 * alpha_i))| / sum(L_i)``, ``R4`` equals
            ``1.0`` for exact orthogonal shapes (rectangles, L-shapes,
            courtyards) and approaches ``0.0`` for circles, domes, triangles,
            and regular ``n``-gons (``n >= 5``). Rings below this threshold
            skip orthogonal snapping and retain smooth simplification only.
        min_rectilinear_perimeter_fraction: Minimum fraction in ``[0, 1]`` of a
            simplified ring's perimeter whose edges fall within
            ``angle_snap_tolerance_deg`` of the dominant orthogonal axes before
            orthogonal snapping is applied. Works alongside
            ``min_rectilinear_concentration`` to prevent curved roofs from
            being squared off.
        min_fidelity_iou: Minimum intersection-over-union in ``[0, 1]`` between
            the orthogonalized candidate polygon and the raw metric polygon
            required to accept orthogonalization. If snapping degrades geometric
            fidelity below this threshold (for example on narrow pinched
            corridors), the regularizer falls back to the valid simplified
            polygon.
        max_area_drift_fraction: Maximum relative area change
            ``|area_reg - area_raw| / area_raw`` in ``(0, 1]`` allowed when
            accepting an orthogonalized polygon. Protects downstream roof-area
            and solar PV screening estimates from distortion by falling back to
            the simplified polygon if exceeded.
    """

    simplify_tolerance_m: float = DEFAULT_SIMPLIFY_TOLERANCE_M
    angle_snap_tolerance_deg: float = DEFAULT_ANGLE_SNAP_TOLERANCE_DEG
    min_rectilinear_concentration: float = DEFAULT_MIN_RECTILINEAR_CONCENTRATION
    min_rectilinear_perimeter_fraction: float = (
        DEFAULT_MIN_RECTILINEAR_PERIMETER_FRACTION
    )
    min_fidelity_iou: float = DEFAULT_MIN_FIDELITY_IOU
    max_area_drift_fraction: float = DEFAULT_MAX_AREA_DRIFT_FRACTION

    def __post_init__(self) -> None:
        """Validate all geometric tolerances and guard thresholds."""
        validate_regularization_config(self)

    def to_config_dict(self) -> dict[str, float]:
        """Serialize all regularization tolerances into a plain JSON-ready mapping."""
        return {
            "simplify_tolerance_m": self.simplify_tolerance_m,
            "angle_snap_tolerance_deg": self.angle_snap_tolerance_deg,
            "min_rectilinear_concentration": self.min_rectilinear_concentration,
            "min_rectilinear_perimeter_fraction": self.min_rectilinear_perimeter_fraction,
            "min_fidelity_iou": self.min_fidelity_iou,
            "max_area_drift_fraction": self.max_area_drift_fraction,
        }


@dataclass(frozen=True)
class RegularizedGeometry:
    """Output of regularizing one metric GeoJSON polygon geometry.

    Attributes:
        geometry: Valid, RFC-7946-oriented GeoJSON mapping in local UTM metres.
        outcome: Regularization path taken (orthogonalized, simplified, or
            raw fallback).
        dominant_angle_deg: Dominant building orientation in ``[0, 90)``
            degrees when orthogonalized, or ``None`` when simplified-only or
            raw fallback was used.
    """

    geometry: dict[str, object]
    outcome: RegularizationOutcome
    dominant_angle_deg: float | None


@dataclass(frozen=True)
class _ClassifiedEdge:
    """Internal representation of one edge in the dominant-angle rotated frame."""

    kind: _EdgeKind
    start: tuple[float, float]
    end: tuple[float, float]
    length: float
    axis_coord: float | None


def validate_regularization_config(config: PolygonRegularizationConfig) -> None:
    """Validate that all regularization tolerances lie in well-defined ranges.

    Args:
        config: Regularization configuration to check.

    Raises:
        ValueError: If any tolerance or guard threshold is non-finite or out
            of range.
    """
    if (
        not math.isfinite(config.simplify_tolerance_m)
        or config.simplify_tolerance_m <= 0.0
    ):
        raise ValueError(
            "simplify_tolerance_m must be a finite positive number in metres"
        )
    if (
        not math.isfinite(config.angle_snap_tolerance_deg)
        or not 0.0 < config.angle_snap_tolerance_deg < 45.0
    ):
        raise ValueError(
            "angle_snap_tolerance_deg must be finite and strictly between 0 and 45 degrees"
        )
    if (
        not math.isfinite(config.min_rectilinear_concentration)
        or not 0.0 <= config.min_rectilinear_concentration <= 1.0
    ):
        raise ValueError(
            "min_rectilinear_concentration must be finite and lie in [0.0, 1.0]"
        )
    if (
        not math.isfinite(config.min_rectilinear_perimeter_fraction)
        or not 0.0 <= config.min_rectilinear_perimeter_fraction <= 1.0
    ):
        raise ValueError(
            "min_rectilinear_perimeter_fraction must be finite and lie in [0.0, 1.0]"
        )
    if (
        not math.isfinite(config.min_fidelity_iou)
        or not 0.0 <= config.min_fidelity_iou <= 1.0
    ):
        raise ValueError("min_fidelity_iou must be finite and lie in [0.0, 1.0]")
    if (
        not math.isfinite(config.max_area_drift_fraction)
        or not 0.0 < config.max_area_drift_fraction <= 1.0
    ):
        raise ValueError("max_area_drift_fraction must be finite and lie in (0.0, 1.0]")


def regularize_metric_geometry(
    geometry: dict[str, object],
    config: PolygonRegularizationConfig,
) -> RegularizedGeometry:
    """Regularize a local-UTM GeoJSON ``Polygon`` or ``MultiPolygon``.

    Applies topology-preserving Douglas-Peucker simplification followed by
    dominant-orientation orthogonalization for rectilinear roofs, while
    preserving curved roofs (such as domes) via graceful fallback and enforcing
    strict geometry validity and area/IoU fidelity guards.

    Args:
        geometry: GeoJSON geometry mapping in local projected UTM metres.
        config: Validated regularization tolerances and fallback thresholds.

    Returns:
        A valid, RFC-7946-oriented metric GeoJSON geometry together with the
        regularization outcome and optional dominant orientation angle.

    Raises:
        TypeError: If ``geometry`` is not a ``Polygon`` or ``MultiPolygon``.
        ValueError: If ``config`` is invalid or ``geometry`` cannot be
            repaired into a valid positive-area polygon.
    """
    validate_regularization_config(config)
    parsed = shape(geometry)
    if not isinstance(parsed, (Polygon, MultiPolygon)):
        raise TypeError(
            f"Expected Polygon or MultiPolygon for regularization, got {parsed.geom_type}"
        )

    repaired_parts = _extract_repaired_polygons(parsed)
    if not repaired_parts:
        raise ValueError("Input polygon has zero area or cannot be repaired")

    if len(repaired_parts) == 1:
        poly, outcome, angle_deg = _regularize_polygon(repaired_parts[0], config)
        return RegularizedGeometry(
            geometry=_to_geojson_dict(orient(poly, sign=1.0)),
            outcome=outcome,
            dominant_angle_deg=angle_deg,
        )

    parts: list[Polygon] = []
    outcomes: list[RegularizationOutcome] = []
    dominant_angle: float | None = None
    largest_area = -1.0
    for part in repaired_parts:
        reg_part, part_outcome, part_angle = _regularize_polygon(part, config)
        parts.append(orient(reg_part, sign=1.0))
        outcomes.append(part_outcome)
        if part_angle is not None and reg_part.area > largest_area:
            largest_area = reg_part.area
            dominant_angle = part_angle

    merged = unary_union(parts)
    repaired_merged = _ensure_polygonal_geometry(merged)
    if isinstance(repaired_merged, Polygon):
        oriented: BaseGeometry = orient(repaired_merged, sign=1.0)
    elif isinstance(repaired_merged, MultiPolygon):
        oriented = MultiPolygon(
            [orient(part, sign=1.0) for part in repaired_merged.geoms]
        )
    else:
        raise TypeError("Regularized MultiPolygon collapsed to non-polygonal type")

    if any(item is RegularizationOutcome.ORTHOGONALIZED for item in outcomes):
        summary_outcome = RegularizationOutcome.ORTHOGONALIZED
    elif any(item is RegularizationOutcome.SIMPLIFIED for item in outcomes):
        summary_outcome = RegularizationOutcome.SIMPLIFIED
    else:
        summary_outcome = RegularizationOutcome.RAW_FALLBACK
    return RegularizedGeometry(
        geometry=_to_geojson_dict(oriented),
        outcome=summary_outcome,
        dominant_angle_deg=dominant_angle,
    )


def ensure_valid_geojson_geometry(geometry: dict[str, object]) -> dict[str, object]:
    """Repair and RFC-7946-orient a GeoJSON ``Polygon`` or ``MultiPolygon``.

    Used after reprojecting regularized UTM polygons back to ``EPSG:4326`` with
    coordinate rounding so rounding can never leave duplicate vertices,
    reversed winding order, or micro self-intersections.

    Args:
        geometry: GeoJSON geometry mapping to validate and orient.

    Returns:
        Valid GeoJSON mapping with counter-clockwise exterior rings and
        clockwise interior rings.
    """
    parsed = shape(geometry)
    cleaned = _ensure_polygonal_geometry(parsed)
    if isinstance(cleaned, Polygon):
        return _to_geojson_dict(orient(cleaned, sign=1.0))
    if isinstance(cleaned, MultiPolygon):
        return _to_geojson_dict(
            MultiPolygon([orient(part, sign=1.0) for part in cleaned.geoms])
        )
    return geometry


def _regularize_polygon(
    raw_polygon: Polygon,
    config: PolygonRegularizationConfig,
) -> tuple[Polygon, RegularizationOutcome, float | None]:
    """Regularize one Shapely Polygon in local UTM metres with strict fallbacks."""
    valid_raw = _repair_single_polygon(raw_polygon)
    if valid_raw is None or valid_raw.area <= 0.0:
        raise ValueError("Input polygon has zero area or cannot be repaired")

    simplified_candidate = valid_raw.simplify(
        config.simplify_tolerance_m, preserve_topology=True
    )
    simplified = _repair_single_polygon(simplified_candidate)
    if simplified is None or simplified.area <= 0.0:
        return valid_raw, RegularizationOutcome.RAW_FALLBACK, None

    ext_coords = _ring_coords_array(simplified.exterior.coords)
    dominant_rad = _estimate_dominant_angle_if_rectilinear(ext_coords, config)
    if dominant_rad is None:
        return simplified, RegularizationOutcome.SIMPLIFIED, None

    ortho_ext = _orthogonalize_ring(ext_coords, dominant_rad, config)
    if ortho_ext is None:
        return simplified, RegularizationOutcome.SIMPLIFIED, None

    ext_polygon = _repair_single_polygon(Polygon(ortho_ext))
    if ext_polygon is None or ext_polygon.area <= 0.0:
        return simplified, RegularizationOutcome.SIMPLIFIED, None

    hole_polygons: list[Polygon] = []
    for interior in simplified.interiors:
        hole_poly = _regularize_hole_ring(
            _ring_coords_array(interior.coords),
            preferred_angle_rad=dominant_rad,
            config=config,
        )
        if hole_poly is not None and hole_poly.area > 0.0:
            hole_polygons.append(hole_poly)

    candidate = _assemble_polygon_with_holes(ext_polygon, hole_polygons)
    if candidate is None or not _passes_fidelity_checks(candidate, valid_raw, config):
        return simplified, RegularizationOutcome.SIMPLIFIED, None

    return (
        candidate,
        RegularizationOutcome.ORTHOGONALIZED,
        round(math.degrees(dominant_rad), 3),
    )


def _regularize_hole_ring(
    hole_coords: NDArray[np.float64],
    *,
    preferred_angle_rad: float,
    config: PolygonRegularizationConfig,
) -> Polygon | None:
    """Regularize an interior courtyard ring, falling back to its simplified shape."""
    simplified_hole = _repair_single_polygon(Polygon(hole_coords))
    if simplified_hole is None or simplified_hole.area <= 0.0:
        return None

    hole_angle = _estimate_dominant_angle_if_rectilinear(hole_coords, config)
    if hole_angle is None:
        return simplified_hole

    # Prefer the exterior facade's orientation when the courtyard aligns closely
    # with it so interior walls stay strictly parallel to outer walls.
    angle_diff = _folded_angle_diff_rad(hole_angle, preferred_angle_rad)
    chosen_angle = (
        preferred_angle_rad
        if angle_diff <= math.radians(config.angle_snap_tolerance_deg)
        else hole_angle
    )
    ortho_hole_coords = _orthogonalize_ring(hole_coords, chosen_angle, config)
    if ortho_hole_coords is None:
        return simplified_hole

    ortho_hole = _repair_single_polygon(Polygon(ortho_hole_coords))
    if ortho_hole is None or not _passes_fidelity_checks(
        ortho_hole, simplified_hole, config
    ):
        return simplified_hole
    return ortho_hole


def _assemble_polygon_with_holes(
    exterior_poly: Polygon,
    hole_polygons: list[Polygon],
) -> Polygon | None:
    """Subtract interior courtyard holes cleanly while guaranteeing validity."""
    if not hole_polygons:
        return exterior_poly

    valid_holes: list[Polygon] = []
    for hole in hole_polygons:
        if exterior_poly.contains(hole):
            valid_holes.append(hole)
        else:
            clipped = _repair_single_polygon(exterior_poly.intersection(hole))
            if clipped is not None and clipped.area > 0.0:
                valid_holes.append(clipped)

    if not valid_holes:
        return exterior_poly

    # Direct Polygon construction works cleanly when holes are strictly interior
    # and mutually disjoint; otherwise fall back to exact GEOS difference.
    holes_disjoint = True
    for idx, first in enumerate(valid_holes):
        if not exterior_poly.contains_properly(first):
            holes_disjoint = False
            break
        for second in valid_holes[idx + 1 :]:
            if first.intersects(second):
                holes_disjoint = False
                break
        if not holes_disjoint:
            break

    if holes_disjoint:
        direct = Polygon(
            exterior_poly.exterior.coords,
            [hole.exterior.coords for hole in valid_holes],
        )
        if direct.is_valid and not direct.is_empty and direct.area > 0.0:
            return direct

    subtracted = exterior_poly.difference(unary_union(valid_holes))
    return _repair_single_polygon(subtracted)


def _passes_fidelity_checks(
    candidate: Polygon,
    reference: Polygon,
    config: PolygonRegularizationConfig,
) -> bool:
    """Verify geometry validity, bounded area drift, and IoU against reference."""
    if not candidate.is_valid or candidate.is_empty or candidate.area <= 0.0:
        return False
    ref_area = reference.area
    if ref_area <= 0.0:
        return False
    area_drift = abs(candidate.area - ref_area) / ref_area
    if area_drift > config.max_area_drift_fraction:
        return False
    inter_area = candidate.intersection(reference).area
    union_area = candidate.area + ref_area - inter_area
    if union_area <= 0.0:
        return False
    iou = inter_area / union_area
    return iou >= config.min_fidelity_iou


def _estimate_dominant_angle_if_rectilinear(
    ring_coords: NDArray[np.float64],
    config: PolygonRegularizationConfig,
) -> float | None:
    """Estimate dominant orientation modulo 90 degrees if the ring is rectilinear.

    Uses the length-weighted 4-fold circular resultant ``R4`` together with the
    fraction of perimeter aligned to the dominant orthogonal axes. Curved and
    circular roofs (as well as regular ``n``-gons with ``n >= 5`` or triangles)
    have low ``R4`` and low aligned-perimeter fraction, returning ``None`` so
    callers preserve smooth simplified curves instead of squaring them off.
    """
    if ring_coords.shape[0] < 4:
        return None
    diffs = np.diff(ring_coords, axis=0)
    lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    valid = lengths > _MIN_EDGE_LENGTH_M
    if not np.any(valid):
        return None

    diffs = diffs[valid]
    lengths = lengths[valid]
    total_length = float(np.sum(lengths))
    if total_length <= _MIN_EDGE_LENGTH_M:
        return None

    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    cos4 = float(np.sum(lengths * np.cos(4.0 * angles)))
    sin4 = float(np.sum(lengths * np.sin(4.0 * angles)))
    concentration_r4 = math.hypot(cos4, sin4) / total_length
    if concentration_r4 < config.min_rectilinear_concentration:
        return None

    dominant_rad = (0.25 * math.atan2(sin4, cos4)) % (0.5 * math.pi)
    snap_rad = math.radians(config.angle_snap_tolerance_deg)
    folded_deltas = np.abs(
        ((angles - dominant_rad + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    )
    aligned_length = float(np.sum(lengths[folded_deltas <= snap_rad]))
    aligned_fraction = aligned_length / total_length
    if aligned_fraction < config.min_rectilinear_perimeter_fraction:
        return None
    return dominant_rad


def _orthogonalize_ring(
    ring_coords: NDArray[np.float64],
    dominant_rad: float,
    config: PolygonRegularizationConfig,
) -> list[tuple[float, float]] | None:
    """Snap near-axis edges of a closed ring onto orthogonal lines at ``dominant_rad``."""
    vertices = ring_coords[:-1]
    if vertices.shape[0] < 3:
        return None

    # Center coordinates before rotating to preserve float64 precision at large
    # UTM coordinates (~500 km easting / ~5,400 km northing).
    origin = vertices.mean(axis=0)
    centered = vertices - origin
    cos_t = math.cos(dominant_rad)
    sin_t = math.sin(dominant_rad)
    rot_x = centered[:, 0] * cos_t + centered[:, 1] * sin_t
    rot_y = -centered[:, 0] * sin_t + centered[:, 1] * cos_t

    edges = _classify_rotated_edges(rot_x, rot_y, config)
    if len(edges) < 3:
        return None

    edges = _drop_short_corner_bevels(
        edges,
        simplify_tolerance_m=config.simplify_tolerance_m,
    )
    if len(edges) < 3:
        return None

    merged = _merge_consecutive_same_axis_edges(edges, config.simplify_tolerance_m)
    if len(merged) < 3:
        return None

    max_shift_m = max(
        _CORNER_SHIFT_TOLERANCE_MULTIPLIER * config.simplify_tolerance_m,
        _MIN_CORNER_SHIFT_CAP_M,
    )
    snapped_rot = _intersect_ring_edges(merged, max_shift_m=max_shift_m)
    cleaned_rot = _prune_collinear_and_duplicate_vertices(snapped_rot)
    if len(cleaned_rot) < 3:
        return None

    world_ring: list[tuple[float, float]] = []
    ox = float(origin[0])
    oy = float(origin[1])
    for rx, ry in cleaned_rot:
        wx = rx * cos_t - ry * sin_t + ox
        wy = rx * sin_t + ry * cos_t + oy
        world_ring.append((wx, wy))
    world_ring.append(world_ring[0])
    return world_ring


def _classify_rotated_edges(
    rot_x: NDArray[np.float64],
    rot_y: NDArray[np.float64],
    config: PolygonRegularizationConfig,
) -> list[_ClassifiedEdge]:
    """Classify each edge in the rotated frame as horizontal, vertical, or diagonal."""
    snap_rad = math.radians(config.angle_snap_tolerance_deg)
    n_verts = int(rot_x.shape[0])
    edges: list[_ClassifiedEdge] = []
    for idx in range(n_verts):
        nxt = (idx + 1) % n_verts
        x0, y0 = float(rot_x[idx]), float(rot_y[idx])
        x1, y1 = float(rot_x[nxt]), float(rot_y[nxt])
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length <= _MIN_EDGE_LENGTH_M:
            continue
        dev_horizontal = math.atan2(abs(dy), abs(dx))
        dev_vertical = 0.5 * math.pi - dev_horizontal
        if dev_horizontal <= snap_rad:
            edges.append(
                _ClassifiedEdge(
                    kind=_EdgeKind.HORIZONTAL,
                    start=(x0, y0),
                    end=(x1, y1),
                    length=length,
                    axis_coord=0.5 * (y0 + y1),
                )
            )
        elif dev_vertical <= snap_rad:
            edges.append(
                _ClassifiedEdge(
                    kind=_EdgeKind.VERTICAL,
                    start=(x0, y0),
                    end=(x1, y1),
                    length=length,
                    axis_coord=0.5 * (x0 + x1),
                )
            )
        else:
            edges.append(
                _ClassifiedEdge(
                    kind=_EdgeKind.DIAGONAL,
                    start=(x0, y0),
                    end=(x1, y1),
                    length=length,
                    axis_coord=None,
                )
            )
    return edges


def _drop_short_corner_bevels(
    edges: list[_ClassifiedEdge],
    *,
    simplify_tolerance_m: float,
) -> list[_ClassifiedEdge]:
    """Drop raster and Douglas-Peucker corner-cutting bevels between snapped walls.

    Two artifacts occur when a rotated rectilinear roof is rasterized and
    simplified with tolerance ``t``:

    1. A 1-2 pixel flat tip at a corner (``length <= 2.5 * t``).
    2. A Douglas-Peucker chord cutting across a 90-degree corner between a
       horizontal and a vertical wall, which can reach length
       ``2 * sqrt(2) * t`` (plus raster quantization) while staying within
       perpendicular distance ``~1.5 * t`` of the virtual 90-degree corner.

    Removing these micro-bevels lets perpendicular walls meet cleanly at their
    true 90-degree corner while preserving genuine architectural chamfers and
    angled wings whose offset from the virtual corner exceeds the tolerance.
    """
    max_short_len = _SHORT_BEVEL_TOLERANCE_MULTIPLIER * simplify_tolerance_m
    max_corner_altitude = _CORNER_CUT_ALTITUDE_MULTIPLIER * simplify_tolerance_m
    max_corner_cut_len = _CORNER_CUT_LENGTH_MULTIPLIER * simplify_tolerance_m
    n_edges = len(edges)
    filtered: list[_ClassifiedEdge] = []

    for idx, edge in enumerate(edges):
        if edge.kind is not _EdgeKind.DIAGONAL:
            filtered.append(edge)
            continue
        if edge.length <= max_short_len:
            continue
        prev_edge = edges[(idx - 1) % n_edges]
        next_edge = edges[(idx + 1) % n_edges]
        virtual_corner = _virtual_orthogonal_corner(prev_edge, next_edge)
        if (
            virtual_corner is not None
            and edge.length <= max_corner_cut_len
            and _point_to_segment_distance(virtual_corner, edge.start, edge.end)
            <= max_corner_altitude
        ):
            continue
        filtered.append(edge)

    return filtered if len(filtered) >= 3 else edges


def _virtual_orthogonal_corner(
    first: _ClassifiedEdge,
    second: _ClassifiedEdge,
) -> tuple[float, float] | None:
    """Return the 90-degree intersection of perpendicular snapped edges, or None."""
    if (
        first.kind is _EdgeKind.HORIZONTAL
        and second.kind is _EdgeKind.VERTICAL
        and first.axis_coord is not None
        and second.axis_coord is not None
    ):
        return (second.axis_coord, first.axis_coord)
    if (
        first.kind is _EdgeKind.VERTICAL
        and second.kind is _EdgeKind.HORIZONTAL
        and first.axis_coord is not None
        and second.axis_coord is not None
    ):
        return (first.axis_coord, second.axis_coord)
    return None


def _point_to_segment_distance(
    point: tuple[float, float],
    seg_start: tuple[float, float],
    seg_end: tuple[float, float],
) -> float:
    """Return Euclidean distance from ``point`` to the finite segment ``[seg_start, seg_end]``."""
    vx = seg_end[0] - seg_start[0]
    vy = seg_end[1] - seg_start[1]
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= _MIN_EDGE_LENGTH_M**2:
        return math.hypot(point[0] - seg_start[0], point[1] - seg_start[1])
    t = max(
        0.0,
        min(
            1.0,
            ((point[0] - seg_start[0]) * vx + (point[1] - seg_start[1]) * vy)
            / seg_len_sq,
        ),
    )
    proj_x = seg_start[0] + t * vx
    proj_y = seg_start[1] + t * vy
    return math.hypot(point[0] - proj_x, point[1] - proj_y)


def _merge_consecutive_same_axis_edges(
    edges: list[_ClassifiedEdge],
    step_merge_m: float,
) -> list[_ClassifiedEdge]:
    """Merge near-collinear consecutive same-axis edges or insert orthogonal steps."""
    if not edges:
        return []
    distinct_kinds = {edge.kind for edge in edges}
    if (
        len(distinct_kinds) == 1
        and next(iter(distinct_kinds)) is not _EdgeKind.DIAGONAL
    ):
        return []

    # Rotate edge list so a wrap-around run of identical axis edges starts at 0.
    rotated = list(edges)
    if (
        rotated[0].kind is rotated[-1].kind
        and rotated[0].kind is not _EdgeKind.DIAGONAL
    ):
        split_idx = next(
            (
                idx
                for idx, edge in enumerate(rotated)
                if edge.kind is not rotated[0].kind
            ),
            0,
        )
        rotated = rotated[split_idx:] + rotated[:split_idx]

    merged: list[_ClassifiedEdge] = []
    for edge in rotated:
        if not merged:
            merged.append(edge)
            continue
        prev = merged[-1]
        if (
            edge.kind is prev.kind
            and edge.kind is not _EdgeKind.DIAGONAL
            and prev.axis_coord is not None
            and edge.axis_coord is not None
        ):
            if abs(edge.axis_coord - prev.axis_coord) <= step_merge_m:
                total_len = prev.length + edge.length
                weighted_coord = (
                    prev.axis_coord * prev.length + edge.axis_coord * edge.length
                ) / total_len
                merged[-1] = _ClassifiedEdge(
                    kind=prev.kind,
                    start=prev.start,
                    end=edge.end,
                    length=total_len,
                    axis_coord=weighted_coord,
                )
            else:
                merged.append(_make_orthogonal_connector(prev.kind, prev.end))
                merged.append(edge)
        else:
            merged.append(edge)

    # Handle wrap-around if the last and first merged edges still share an axis.
    if (
        len(merged) >= 2
        and merged[0].kind is merged[-1].kind
        and merged[0].kind is not _EdgeKind.DIAGONAL
        and merged[0].axis_coord is not None
        and merged[-1].axis_coord is not None
    ):
        first = merged[0]
        last = merged[-1]
        if abs(first.axis_coord - last.axis_coord) <= step_merge_m:
            total_len = first.length + last.length
            weighted_coord = (
                first.axis_coord * first.length + last.axis_coord * last.length
            ) / total_len
            merged[0] = _ClassifiedEdge(
                kind=first.kind,
                start=last.start,
                end=first.end,
                length=total_len,
                axis_coord=weighted_coord,
            )
            merged.pop()
        else:
            merged.append(_make_orthogonal_connector(last.kind, last.end))
    return merged


def _make_orthogonal_connector(
    axis_kind: _EdgeKind,
    shared_vertex: tuple[float, float],
) -> _ClassifiedEdge:
    """Insert a perpendicular step edge between two offset parallel walls."""
    if axis_kind is _EdgeKind.HORIZONTAL:
        return _ClassifiedEdge(
            kind=_EdgeKind.VERTICAL,
            start=shared_vertex,
            end=shared_vertex,
            length=0.0,
            axis_coord=shared_vertex[0],
        )
    return _ClassifiedEdge(
        kind=_EdgeKind.HORIZONTAL,
        start=shared_vertex,
        end=shared_vertex,
        length=0.0,
        axis_coord=shared_vertex[1],
    )


def _intersect_ring_edges(
    edges: list[_ClassifiedEdge],
    *,
    max_shift_m: float,
) -> list[tuple[float, float]]:
    """Compute corner vertices by intersecting each consecutive pair of edges."""
    n_edges = len(edges)
    vertices: list[tuple[float, float]] = []
    for idx in range(n_edges):
        prev = edges[idx]
        curr = edges[(idx + 1) % n_edges]
        shared = curr.start
        vertices.extend(_intersect_edge_pair(prev, curr, shared, max_shift_m))
    return vertices


def _intersect_edge_pair(
    first: _ClassifiedEdge,
    second: _ClassifiedEdge,
    shared: tuple[float, float],
    max_shift_m: float,
) -> list[tuple[float, float]]:
    """Return one (or two fallback) corner vertices joining ``first`` and ``second``."""
    if (
        first.kind is _EdgeKind.HORIZONTAL
        and second.kind is _EdgeKind.VERTICAL
        and first.axis_coord is not None
        and second.axis_coord is not None
    ):
        return [(second.axis_coord, first.axis_coord)]
    if (
        first.kind is _EdgeKind.VERTICAL
        and second.kind is _EdgeKind.HORIZONTAL
        and first.axis_coord is not None
        and second.axis_coord is not None
    ):
        return [(first.axis_coord, second.axis_coord)]

    if first.kind is _EdgeKind.HORIZONTAL and second.kind is _EdgeKind.DIAGONAL:
        assert first.axis_coord is not None
        return _intersect_horizontal_and_diagonal(
            first.axis_coord, second, shared, max_shift_m
        )
    if first.kind is _EdgeKind.DIAGONAL and second.kind is _EdgeKind.HORIZONTAL:
        assert second.axis_coord is not None
        return _intersect_horizontal_and_diagonal(
            second.axis_coord, first, shared, max_shift_m
        )
    if first.kind is _EdgeKind.VERTICAL and second.kind is _EdgeKind.DIAGONAL:
        assert first.axis_coord is not None
        return _intersect_vertical_and_diagonal(
            first.axis_coord, second, shared, max_shift_m
        )
    if first.kind is _EdgeKind.DIAGONAL and second.kind is _EdgeKind.VERTICAL:
        assert second.axis_coord is not None
        return _intersect_vertical_and_diagonal(
            second.axis_coord, first, shared, max_shift_m
        )
    return [shared]


def _intersect_horizontal_and_diagonal(
    y_line: float,
    diagonal: _ClassifiedEdge,
    shared: tuple[float, float],
    max_shift_m: float,
) -> list[tuple[float, float]]:
    x0, y0 = diagonal.start
    x1, y1 = diagonal.end
    dy = y1 - y0
    if abs(dy) <= _MIN_EDGE_LENGTH_M:
        return [(shared[0], y_line)]
    x_int = x0 + (y_line - y0) * (x1 - x0) / dy
    if math.hypot(x_int - shared[0], y_line - shared[1]) <= max_shift_m:
        return [(x_int, y_line)]
    return [(shared[0], y_line), shared]


def _intersect_vertical_and_diagonal(
    x_line: float,
    diagonal: _ClassifiedEdge,
    shared: tuple[float, float],
    max_shift_m: float,
) -> list[tuple[float, float]]:
    x0, y0 = diagonal.start
    x1, y1 = diagonal.end
    dx = x1 - x0
    if abs(dx) <= _MIN_EDGE_LENGTH_M:
        return [(x_line, shared[1])]
    y_int = y0 + (x_line - x0) * (y1 - y0) / dx
    if math.hypot(x_line - shared[0], y_int - shared[1]) <= max_shift_m:
        return [(x_line, y_int)]
    return [(x_line, shared[1]), shared]


def _prune_collinear_and_duplicate_vertices(
    vertices: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Remove consecutive duplicate points and redundant collinear ring vertices."""
    deduped: list[tuple[float, float]] = []
    for pt in vertices:
        if (
            not deduped
            or math.hypot(pt[0] - deduped[-1][0], pt[1] - deduped[-1][1])
            > _MIN_EDGE_LENGTH_M
        ):
            deduped.append(pt)
    if (
        len(deduped) > 1
        and math.hypot(deduped[0][0] - deduped[-1][0], deduped[0][1] - deduped[-1][1])
        <= _MIN_EDGE_LENGTH_M
    ):
        deduped.pop()

    # Iteratively prune collinear or 180-degree fold-back vertices.
    cleaned = deduped
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        next_pass: list[tuple[float, float]] = []
        n = len(cleaned)
        for idx in range(n):
            prev_pt = cleaned[(idx - 1) % n]
            curr_pt = cleaned[idx]
            next_pt = cleaned[(idx + 1) % n]
            if _is_point_collinear_with_segment(prev_pt, curr_pt, next_pt):
                changed = True
                continue
            next_pass.append(curr_pt)
        cleaned = next_pass
    return cleaned


def _is_point_collinear_with_segment(
    prev_pt: tuple[float, float],
    curr_pt: tuple[float, float],
    next_pt: tuple[float, float],
) -> bool:
    """Return True if ``curr_pt`` lies within epsilon of the line through neighbors."""
    ax = curr_pt[0] - prev_pt[0]
    ay = curr_pt[1] - prev_pt[1]
    bx = next_pt[0] - prev_pt[0]
    by = next_pt[1] - prev_pt[1]
    span = math.hypot(bx, by)
    if span <= _MIN_EDGE_LENGTH_M:
        return True
    perp_dist = abs(ax * by - ay * bx) / span
    return perp_dist <= _COLLINEAR_DISTANCE_EPS_M


def _folded_angle_diff_rad(first_rad: float, second_rad: float) -> float:
    """Return shortest angular distance modulo 90 degrees in ``[0, pi/4]``."""
    return abs(
        ((first_rad - second_rad + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    )


def _ring_coords_array(coords: object) -> NDArray[np.float64]:
    """Convert a Shapely coordinate sequence to an ``(N, 2)`` float64 array."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    return arr[:, :2]


def _extract_repaired_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Repair ``geom`` and return every positive-area Polygon component without dropping parts."""
    if geom.is_empty:
        return []
    repaired = geom if geom.is_valid else make_valid(geom)
    return _extract_polygons(repaired)


def _repair_single_polygon(geom: BaseGeometry) -> Polygon | None:
    """Return a valid single Polygon from ``geom``, selecting the largest part if split."""
    if geom.is_empty:
        return None
    repaired = geom if geom.is_valid else make_valid(geom)
    if isinstance(repaired, Polygon):
        return repaired if not repaired.is_empty and repaired.area > 0.0 else None
    polygons = _extract_polygons(repaired)
    if not polygons:
        return None
    return max(polygons, key=lambda poly: poly.area)


def _ensure_polygonal_geometry(geom: BaseGeometry) -> BaseGeometry:
    """Repair ``geom`` and drop non-polygonal artifacts (points/lines) if any."""
    repaired = geom if geom.is_valid else make_valid(geom)
    if isinstance(repaired, (Polygon, MultiPolygon)):
        return repaired
    polygons = _extract_polygons(repaired)
    if not polygons:
        return repaired
    if len(polygons) == 1:
        return polygons[0]
    return MultiPolygon(polygons)


def _extract_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Recursively collect positive-area Polygon components from any geometry."""
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0.0 else []
    if hasattr(geom, "geoms"):
        collected: list[Polygon] = []
        for sub in geom.geoms:
            collected.extend(_extract_polygons(sub))
        return collected
    return []


def _to_geojson_dict(geom: BaseGeometry) -> dict[str, object]:
    """Convert a Shapely geometry into a JSON-serializable GeoJSON dict with lists."""
    raw = cast(dict[str, object], mapping(geom))
    return {
        "type": raw["type"],
        "coordinates": _tuples_to_lists(raw["coordinates"]),
    }


def _tuples_to_lists(value: object) -> object:
    """Recursively convert nested coordinate tuples to plain Python lists."""
    if isinstance(value, (tuple, list)):
        return [_tuples_to_lists(item) for item in value]
    return value
