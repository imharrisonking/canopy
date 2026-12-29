"""Versioned inference settings, artifact metadata, and validation."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from canopy.inference.regularize import (
    DEFAULT_ANGLE_SNAP_TOLERANCE_DEG,
    DEFAULT_MAX_AREA_DRIFT_FRACTION,
    DEFAULT_MIN_FIDELITY_IOU,
    DEFAULT_MIN_RECTILINEAR_CONCENTRATION,
    DEFAULT_MIN_RECTILINEAR_PERIMETER_FRACTION,
    DEFAULT_SIMPLIFY_TOLERANCE_M,
    PolygonRegularizationConfig,
    validate_regularization_config,
)
from canopy.models.spec import (
    RGB_IN_CHANNELS,
    InputNormalization,
    ModelArchitecture,
    ModelSpec,
    model_spec_from_config,
)

INFERENCE_CONFIG_SCHEMA_VERSION = 1
BUNDLE_CONFIG_FILENAME = "inference-config.json"
BUNDLE_WEIGHTS_FILENAME = "model.safetensors"
BUNDLE_MODEL_CARD_FILENAME = "MODEL_CARD.md"
BUNDLE_CHECKSUMS_FILENAME = "SHA256SUMS.txt"

DEFAULT_BAND_ORDER: tuple[int, ...] = (1, 2, 3)
DEFAULT_TILE_SIZE = 650
DEFAULT_OVERLAP = 64
DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_AREA_M2 = 0.0
MIN_WINDOW_SIZE = 16

MASK_BACKGROUND_VALUE = 0
MASK_BUILDING_VALUE = 1
MASK_NODATA_VALUE = 255
OUTPUT_GEOJSON_CRS = "EPSG:4326"


class ArtifactFormat(StrEnum):
    """Supported local model artifact formats for inference."""

    BUNDLE = "bundle"
    TRAINING_RUN = "training-run"


class InferenceError(ValueError):
    """Raised when an inference artifact, input raster, or option is invalid."""


@dataclass(frozen=True)
class InferenceSettings:
    """Validated model, preprocessing, tiling, and post-processing parameters.

    Attributes:
        model: Concrete validated segmentation model specification.
        band_order: 1-based raster band indices to read in channel order.
        image_scale: Positive divisor normalizing raw digital numbers to floats.
        threshold: Probability threshold classifying building foreground.
        tile_size: Sliding-window tile width and height in pixels.
        overlap: Pixel overlap between adjacent inference windows for blending.
        min_area_m2: Minimum polygon area in square metres retained in GeoJSON.
        regularization: Optional metric-UTM polygon regularization settings.
            ``None`` disables regularization and preserves raw pixel-grid
            polygons from ``rasterio.features.shapes``.
    """

    model: ModelSpec
    band_order: tuple[int, ...]
    image_scale: float
    threshold: float
    tile_size: int = DEFAULT_TILE_SIZE
    overlap: int = DEFAULT_OVERLAP
    min_area_m2: float = DEFAULT_MIN_AREA_M2
    regularization: PolygonRegularizationConfig | None = None

    @property
    def architecture(self) -> ModelArchitecture:
        """Return the configured segmentation architecture."""
        return self.model.architecture

    @property
    def in_channels(self) -> int:
        """Return the expected number of input image bands."""
        return self.model.in_channels

    @property
    def input_normalization(self) -> InputNormalization:
        """Return the model-side RGB channel normalization policy."""
        return self.model.input_normalization


@dataclass(frozen=True)
class ArtifactProvenance:
    """Traceability metadata captured from a loaded inference artifact.

    Attributes:
        artifact_format: Whether weights came from a portable bundle or run dir.
        artifact_path: Resolved user-provided artifact directory or file.
        weights_path: Resolved weights file (``.safetensors`` or ``.pt``).
        weights_sha256: Hex SHA-256 digest of ``weights_path``.
        experiment_name: Optional experiment identifier from training metadata.
        run_id: Optional Canopy training run directory name.
        dataset_snapshot_id: Optional SpaceNet 2 snapshot hash used for training.
        imagery_product: Optional imagery product label (for example ``PS-RGB``).
        git_revision: Optional Git commit hash recorded at training time.
        best_epoch: Optional selected validation epoch number.
        input_resolution: Optional ``(height, width)`` training tile resolution.
    """

    artifact_format: ArtifactFormat
    artifact_path: Path
    weights_path: Path
    weights_sha256: str
    experiment_name: str | None = None
    run_id: str | None = None
    dataset_snapshot_id: str | None = None
    imagery_product: str | None = None
    git_revision: str | None = None
    best_epoch: int | None = None
    input_resolution: tuple[int, int] | None = None


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads.

    Args:
        path: Existing file path to hash.

    Returns:
        Lowercase 64-character SHA-256 hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inference_settings(settings: InferenceSettings) -> None:
    """Validate model, preprocessing, tiling, and post-processing settings.

    Args:
        settings: Candidate inference settings to check.

    Raises:
        InferenceError: If any field is out of range or inconsistent.
    """
    if settings.in_channels != RGB_IN_CHANNELS:
        raise InferenceError(
            f"Inference currently requires {RGB_IN_CHANNELS}-band RGB inputs; "
            f"received in_channels={settings.in_channels}"
        )
    if len(settings.band_order) != settings.in_channels:
        raise InferenceError(
            f"band_order length ({len(settings.band_order)}) must match "
            f"in_channels ({settings.in_channels})"
        )
    if any(band < 1 for band in settings.band_order):
        raise InferenceError("band_order indices must be 1-based positive integers")
    if len(set(settings.band_order)) != len(settings.band_order):
        raise InferenceError("band_order indices must be distinct")
    if not math.isfinite(settings.image_scale) or settings.image_scale <= 0.0:
        raise InferenceError("image_scale must be a finite positive number")
    if not math.isfinite(settings.threshold) or not 0.0 <= settings.threshold <= 1.0:
        raise InferenceError("threshold must be finite and lie between 0.0 and 1.0")
    if settings.tile_size < MIN_WINDOW_SIZE:
        raise InferenceError(f"tile_size must be at least {MIN_WINDOW_SIZE} pixels")
    if settings.overlap < 0 or settings.overlap >= settings.tile_size:
        raise InferenceError("overlap must satisfy 0 <= overlap < tile_size")
    if not math.isfinite(settings.min_area_m2) or settings.min_area_m2 < 0.0:
        raise InferenceError("min_area_m2 must be a finite non-negative number")
    if settings.regularization is not None:
        try:
            validate_regularization_config(settings.regularization)
        except ValueError as exc:
            raise InferenceError(str(exc)) from exc


def resolve_regularization_override(
    base: PolygonRegularizationConfig | None,
    *,
    regularize_polygons: bool | None,
    regularize_tolerance_m: float | None,
) -> PolygonRegularizationConfig | None:
    """Resolve CLI or Python-API regularization overrides against an artifact default.

    Applies ``DEFAULT_SIMPLIFY_TOLERANCE_M`` once at this external boundary when
    regularization is enabled without an explicit tolerance. Fails fast if a
    tolerance override is supplied while regularization is disabled so callers
    never get a silent no-op.

    Args:
        base: Artifact-level regularization config, or ``None`` if disabled.
        regularize_polygons: ``True`` to enable, ``False`` to disable, or
            ``None`` to inherit ``base``.
        regularize_tolerance_m: Optional Douglas-Peucker simplification
            tolerance override in metres (local UTM).

    Returns:
        Resolved ``PolygonRegularizationConfig`` when active, or ``None`` when
        regularization is disabled.

    Raises:
        InferenceError: If ``regularize_tolerance_m`` is provided while
            regularization is disabled, or if the tolerance is invalid.
    """
    enabled = (base is not None) if regularize_polygons is None else regularize_polygons
    if not enabled:
        if regularize_tolerance_m is not None:
            raise InferenceError(
                "regularize_tolerance_m requires polygon regularization to be enabled "
                "(pass --regularize or set regularize_polygons=True)"
            )
        return None

    tolerance_m = (
        regularize_tolerance_m
        if regularize_tolerance_m is not None
        else (
            base.simplify_tolerance_m
            if base is not None
            else DEFAULT_SIMPLIFY_TOLERANCE_M
        )
    )
    try:
        if base is not None:
            return PolygonRegularizationConfig(
                simplify_tolerance_m=tolerance_m,
                angle_snap_tolerance_deg=base.angle_snap_tolerance_deg,
                min_rectilinear_concentration=base.min_rectilinear_concentration,
                min_rectilinear_perimeter_fraction=base.min_rectilinear_perimeter_fraction,
                min_fidelity_iou=base.min_fidelity_iou,
                max_area_drift_fraction=base.max_area_drift_fraction,
            )
        return PolygonRegularizationConfig(simplify_tolerance_m=tolerance_m)
    except ValueError as exc:
        raise InferenceError(str(exc)) from exc


def inference_settings_to_bundle_dict(
    settings: InferenceSettings,
    provenance: ArtifactProvenance,
) -> dict[str, object]:
    """Serialize validated settings and provenance into a bundle config dict.

    Args:
        settings: Validated inference settings.
        provenance: Artifact provenance including the exported weights SHA-256.

    Returns:
        JSON-serializable ``inference-config.json`` dictionary.
    """
    validate_inference_settings(settings)
    provenance_payload: dict[str, object] = {
        "experiment_name": provenance.experiment_name,
        "run_id": provenance.run_id,
        "dataset_snapshot_id": provenance.dataset_snapshot_id,
        "imagery_product": provenance.imagery_product,
        "git_revision": provenance.git_revision,
        "best_epoch": provenance.best_epoch,
        "input_resolution": (
            list(provenance.input_resolution)
            if provenance.input_resolution is not None
            else None
        ),
    }
    return {
        "schema_version": INFERENCE_CONFIG_SCHEMA_VERSION,
        "weights_file": BUNDLE_WEIGHTS_FILENAME,
        "weights_format": "safetensors",
        "weights_sha256": provenance.weights_sha256,
        "model": settings.model.to_config_dict(),
        "preprocessing": {
            "band_order": list(settings.band_order),
            "image_scale": settings.image_scale,
        },
        "inference": {
            "threshold": settings.threshold,
            "tile_size": settings.tile_size,
            "overlap": settings.overlap,
            "min_area_m2": settings.min_area_m2,
            "regularize_polygons": settings.regularization is not None,
            **(
                {
                    "regularize_tolerance_m": settings.regularization.simplify_tolerance_m,
                    "regularize_angle_snap_tolerance_deg": settings.regularization.angle_snap_tolerance_deg,
                    "regularize_min_rectilinear_concentration": settings.regularization.min_rectilinear_concentration,
                    "regularize_min_rectilinear_perimeter_fraction": settings.regularization.min_rectilinear_perimeter_fraction,
                    "regularize_min_fidelity_iou": settings.regularization.min_fidelity_iou,
                    "regularize_max_area_drift_fraction": settings.regularization.max_area_drift_fraction,
                }
                if settings.regularization is not None
                else {}
            ),
        },
        "provenance": provenance_payload,
    }


def parse_bundle_config(
    raw: object,
    *,
    source_path: Path,
) -> tuple[InferenceSettings, dict[str, object]]:
    """Parse and validate an ``inference-config.json`` object.

    Args:
        raw: Decoded JSON object loaded from a bundle directory.
        source_path: Config file path used in error diagnostics.

    Returns:
        A ``(settings, metadata)`` pair where ``metadata`` includes
        ``weights_file``, optional ``weights_sha256``, and ``provenance`` fields.

    Raises:
        InferenceError: If the schema version, types, or values are invalid.
    """
    if not isinstance(raw, dict):
        raise InferenceError(
            f"Inference bundle config must be an object: {source_path}"
        )
    schema_version = raw.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or schema_version != INFERENCE_CONFIG_SCHEMA_VERSION
    ):
        raise InferenceError(
            f"Unsupported inference-config schema_version {schema_version!r} in "
            f"{source_path}; expected {INFERENCE_CONFIG_SCHEMA_VERSION}"
        )

    weights_file = raw.get("weights_file", BUNDLE_WEIGHTS_FILENAME)
    if not isinstance(weights_file, str) or not weights_file.strip():
        raise InferenceError(f"weights_file must be a non-empty string: {source_path}")
    if Path(weights_file).name != weights_file:
        raise InferenceError(
            f"weights_file must be a filename inside the bundle directory: {weights_file!r}"
        )

    weights_sha256 = raw.get("weights_sha256")
    if weights_sha256 is not None and (
        not isinstance(weights_sha256, str) or not weights_sha256.strip()
    ):
        raise InferenceError(
            f"weights_sha256 must be a non-empty string: {source_path}"
        )

    model_section = _require_table(raw, "model", source_path)
    preprocessing = _require_table(raw, "preprocessing", source_path)
    inference = _require_table(raw, "inference", source_path)

    try:
        model_spec = model_spec_from_config(model_section, allow_pretrained=False)
    except (TypeError, ValueError) as exc:
        raise InferenceError(f"{exc}: {source_path}") from exc

    band_order = _require_int_tuple(
        preprocessing, "band_order", source_path, default=DEFAULT_BAND_ORDER
    )
    image_scale = _require_float(preprocessing, "image_scale", source_path)
    threshold = _require_float(inference, "threshold", source_path)
    tile_size = _require_int(
        inference, "tile_size", source_path, default=DEFAULT_TILE_SIZE
    )
    overlap = _require_int(inference, "overlap", source_path, default=DEFAULT_OVERLAP)
    min_area_m2 = _require_float(
        inference, "min_area_m2", source_path, default=DEFAULT_MIN_AREA_M2
    )
    regularize_polygons = _require_bool(
        inference, "regularize_polygons", source_path, default=False
    )
    regularization: PolygonRegularizationConfig | None = None
    if regularize_polygons:
        try:
            regularization = PolygonRegularizationConfig(
                simplify_tolerance_m=_require_float(
                    inference,
                    "regularize_tolerance_m",
                    source_path,
                    default=DEFAULT_SIMPLIFY_TOLERANCE_M,
                ),
                angle_snap_tolerance_deg=_require_float(
                    inference,
                    "regularize_angle_snap_tolerance_deg",
                    source_path,
                    default=DEFAULT_ANGLE_SNAP_TOLERANCE_DEG,
                ),
                min_rectilinear_concentration=_require_float(
                    inference,
                    "regularize_min_rectilinear_concentration",
                    source_path,
                    default=DEFAULT_MIN_RECTILINEAR_CONCENTRATION,
                ),
                min_rectilinear_perimeter_fraction=_require_float(
                    inference,
                    "regularize_min_rectilinear_perimeter_fraction",
                    source_path,
                    default=DEFAULT_MIN_RECTILINEAR_PERIMETER_FRACTION,
                ),
                min_fidelity_iou=_require_float(
                    inference,
                    "regularize_min_fidelity_iou",
                    source_path,
                    default=DEFAULT_MIN_FIDELITY_IOU,
                ),
                max_area_drift_fraction=_require_float(
                    inference,
                    "regularize_max_area_drift_fraction",
                    source_path,
                    default=DEFAULT_MAX_AREA_DRIFT_FRACTION,
                ),
            )
        except ValueError as exc:
            raise InferenceError(f"{exc}: {source_path}") from exc
    else:
        for key in (
            "regularize_tolerance_m",
            "regularize_angle_snap_tolerance_deg",
            "regularize_min_rectilinear_concentration",
            "regularize_min_rectilinear_perimeter_fraction",
            "regularize_min_fidelity_iou",
            "regularize_max_area_drift_fraction",
        ):
            raw_val = inference.get(key)
            if raw_val is not None and (
                isinstance(raw_val, bool) or not isinstance(raw_val, (int, float))
            ):
                raise InferenceError(f"{key} must be a number in {source_path}")

    settings = InferenceSettings(
        model=model_spec,
        band_order=band_order,
        image_scale=image_scale,
        threshold=threshold,
        tile_size=tile_size,
        overlap=overlap,
        min_area_m2=min_area_m2,
        regularization=regularization,
    )
    validate_inference_settings(settings)

    provenance_raw = raw.get("provenance", {})
    if provenance_raw is None:
        provenance_raw = {}
    if not isinstance(provenance_raw, dict):
        raise InferenceError(f"provenance must be an object: {source_path}")

    metadata: dict[str, object] = {
        "weights_file": weights_file,
        "weights_sha256": weights_sha256,
        "provenance": provenance_raw,
    }
    return settings, metadata


def _require_table(
    mapping: dict[str, object], key: str, source_path: Path
) -> dict[str, object]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise InferenceError(f"Missing or invalid {key!r} table in {source_path}")
    return value


def _require_int(
    mapping: dict[str, object],
    key: str,
    source_path: Path,
    *,
    default: int | None = None,
) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise InferenceError(f"{key} must be an integer in {source_path}")
    return value


def _require_float(
    mapping: dict[str, object],
    key: str,
    source_path: Path,
    *,
    default: float | None = None,
) -> float:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InferenceError(f"{key} must be a number in {source_path}")
    return float(value)


def _require_bool(
    mapping: dict[str, object],
    key: str,
    source_path: Path,
    *,
    default: bool,
) -> bool:
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise InferenceError(f"{key} must be a boolean in {source_path}")
    return value


def _require_int_tuple(
    mapping: dict[str, object],
    key: str,
    source_path: Path,
    *,
    default: tuple[int, ...],
) -> tuple[int, ...]:
    value = mapping.get(key)
    if value is None:
        return default
    if not isinstance(value, list) or not all(
        not isinstance(item, bool) and isinstance(item, int) for item in value
    ):
        raise InferenceError(f"{key} must be a list of integers in {source_path}")
    return tuple(int(item) for item in value)
