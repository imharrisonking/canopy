"""Public Python API for tiled GeoTIFF building-footprint inference."""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.crs import CRS

from canopy.inference.adapters import (
    DEFAULT_ARTIFACT_ADAPTERS,
    InferenceArtifactAdapter,
    LoadedInferenceArtifact,
    load_inference_artifact,
    resolve_inference_device,
)
from canopy.inference.config import (
    MASK_BUILDING_VALUE,
    MASK_NODATA_VALUE,
    OUTPUT_GEOJSON_CRS,
    ArtifactProvenance,
    InferenceError,
    resolve_regularization_override,
    validate_inference_settings,
)
from canopy.inference.tiling import predict_raster_windows
from canopy.inference.vectorize import polygonize_mask
from canopy.training.run_artifacts import write_json_atomically
from canopy.visualisation.inference import render_inference_quicklook

logger = logging.getLogger(__name__)

MASK_FILENAME = "mask.tif"
PROBABILITIES_FILENAME = "probabilities.tif"
FOOTPRINTS_FILENAME = "footprints.geojson"
QUICKLOOK_FILENAME = "quicklook-overlay.png"
METADATA_FILENAME = "inference-metadata.json"


@dataclass(frozen=True)
class InferenceResult:
    """Artifacts, summary metrics, and provenance from one GeoTIFF prediction run.

    Attributes:
        image_path: Resolved input GeoTIFF path.
        output_dir: Resolved directory containing all generated artifacts.
        mask_path: Georeferenced uint8 mask GeoTIFF (``0/1/255``) in source CRS.
        footprints_path: RFC 7946 ``EPSG:4326`` GeoJSON building footprints.
        overlay_path: Quick-look PNG comparing RGB imagery and predictions.
        metadata_path: JSON record of settings, provenance, counts, and timing.
        probabilities_path: Optional float32 probability GeoTIFF in source CRS.
        feature_count: Number of retained building polygons in ``footprints.geojson``.
        building_pixel_count: Total observed pixels predicted as building.
        observed_pixel_count: Total observed (non-nodata) pixels in the raster.
        total_building_area_m2: Sum of retained polygon areas in square metres.
        window_count: Number of tiled inference windows evaluated.
        elapsed_seconds: End-to-end wall-clock inference and export latency.
        device: PyTorch device string used for prediction.
        source_crs: CRS string of the input GeoTIFF and output mask.
        metric_crs: Projected metre CRS used to compute polygon areas.
        provenance: Loaded model artifact provenance.
    """

    image_path: Path
    output_dir: Path
    mask_path: Path
    footprints_path: Path
    overlay_path: Path
    metadata_path: Path
    probabilities_path: Path | None
    feature_count: int
    building_pixel_count: int
    observed_pixel_count: int
    total_building_area_m2: float
    window_count: int
    elapsed_seconds: float
    device: str
    source_crs: str
    metric_crs: str
    provenance: ArtifactProvenance


class FootprintPredictor:
    """Reusable building-footprint predictor backed by a loaded model artifact."""

    def __init__(self, artifact: LoadedInferenceArtifact) -> None:
        """Wrap an already-loaded model artifact for repeated GeoTIFF inference.

        Args:
            artifact: Normalized model, validated settings, provenance, and
                compute device returned by an artifact adapter.
        """
        self.artifact = artifact

    @classmethod
    def from_artifact(
        cls,
        artifact_path: Path,
        *,
        device: str = "cpu",
        adapters: Sequence[InferenceArtifactAdapter] = DEFAULT_ARTIFACT_ADAPTERS,
    ) -> FootprintPredictor:
        """Load a portable bundle or training run via the registered adapters.

        Args:
            artifact_path: Path to a portable bundle directory, Canopy training
                run directory, or weights file inside either layout.
            device: Explicit PyTorch device name (``cpu``, ``mps``, or ``cuda``).
            adapters: Ordered artifact adapters checked during resolution.

        Returns:
            A ready-to-run ``FootprintPredictor``.
        """
        resolved_device = resolve_inference_device(device)
        loaded = load_inference_artifact(
            artifact_path, device=resolved_device, adapters=adapters
        )
        return cls(loaded)

    def predict_geotiff(
        self,
        image_path: Path,
        output_dir: Path,
        *,
        tile_size: int | None = None,
        overlap: int | None = None,
        threshold: float | None = None,
        image_scale: float | None = None,
        min_area_m2: float | None = None,
        regularize_polygons: bool | None = None,
        regularize_tolerance_m: float | None = None,
        save_probabilities: bool = False,
        allow_heavy_local: bool = False,
    ) -> InferenceResult:
        """Predict building footprints on one GeoTIFF and write georeferenced outputs.

        Args:
            image_path: Path to a compatible 3-band georeferenced GeoTIFF.
            output_dir: Destination directory for ``mask.tif``,
                ``footprints.geojson``, ``quicklook-overlay.png``, and metadata.
            tile_size: Optional sliding-window size override in pixels.
            overlap: Optional overlap override between adjacent windows.
            threshold: Optional probability threshold override.
            image_scale: Optional normalization divisor override.
            min_area_m2: Optional minimum polygon area filter in square metres.
            regularize_polygons: Optional override to enable (``True``) or
                disable (``False``) metric-UTM polygon simplification and
                dominant-angle orthogonalization. ``None`` inherits the loaded
                artifact's setting (defaulting to disabled). Raw ``mask.tif``
                always stays pixel-exact.
            regularize_tolerance_m: Optional Douglas-Peucker simplification
                tolerance override in metres (local UTM). Requires polygon
                regularization to be active.
            save_probabilities: Also write ``probabilities.tif`` (float32).
            allow_heavy_local: Bypass the local host RAM guard for huge CPU rasters.

        Returns:
            Paths, summary statistics, latency, and provenance of the run.
        """
        started = time.perf_counter()
        resolved_regularization = resolve_regularization_override(
            self.artifact.settings.regularization,
            regularize_polygons=regularize_polygons,
            regularize_tolerance_m=regularize_tolerance_m,
        )
        settings = replace(
            self.artifact.settings,
            tile_size=(
                self.artifact.settings.tile_size if tile_size is None else tile_size
            ),
            overlap=self.artifact.settings.overlap if overlap is None else overlap,
            threshold=(
                self.artifact.settings.threshold if threshold is None else threshold
            ),
            image_scale=(
                self.artifact.settings.image_scale
                if image_scale is None
                else image_scale
            ),
            min_area_m2=(
                self.artifact.settings.min_area_m2
                if min_area_m2 is None
                else min_area_m2
            ),
            regularization=resolved_regularization,
        )
        validate_inference_settings(settings)

        resolved_image = image_path.resolve(strict=True)
        resolved_out = output_dir.resolve()
        mask_path = resolved_out / MASK_FILENAME
        probabilities_candidate = resolved_out / PROBABILITIES_FILENAME
        footprints_path = resolved_out / FOOTPRINTS_FILENAME
        overlay_path_target = resolved_out / QUICKLOOK_FILENAME
        metadata_path = resolved_out / METADATA_FILENAME
        if resolved_image in {
            mask_path,
            probabilities_candidate,
            footprints_path,
            overlay_path_target,
            metadata_path,
        }:
            raise InferenceError(
                f"Output directory {resolved_out} would overwrite or remove "
                f"the input image {resolved_image}; choose a separate --output-dir"
            )
        resolved_out.mkdir(parents=True, exist_ok=True)

        prediction = predict_raster_windows(
            resolved_image,
            self.artifact.model,
            settings,
            device=self.artifact.device,
            allow_heavy_local=allow_heavy_local,
        )

        _write_geotiff(
            prediction.mask,
            mask_path,
            crs=prediction.crs,
            transform=prediction.transform,
            nodata=MASK_NODATA_VALUE,
        )

        probabilities_path: Path | None = None
        if save_probabilities:
            probabilities_path = probabilities_candidate
            _write_geotiff(
                prediction.probabilities,
                probabilities_path,
                crs=prediction.crs,
                transform=prediction.transform,
                nodata=float("nan"),
            )
        elif (
            probabilities_candidate.exists()
            and probabilities_candidate != resolved_image
        ):
            probabilities_candidate.unlink()

        vectorized = polygonize_mask(
            prediction.mask,
            prediction.probabilities,
            transform=prediction.transform,
            source_crs=prediction.crs,
            min_area_m2=settings.min_area_m2,
            regularization=settings.regularization,
        )
        _write_json_atomic(vectorized.feature_collection, footprints_path)

        overlay_path = render_inference_quicklook(
            resolved_image,
            prediction.mask,
            band_order=settings.band_order,
            output_path=overlay_path_target,
            feature_count=vectorized.feature_count,
            feature_collection=(
                vectorized.feature_collection if vectorized.regularized else None
            ),
            source_crs=prediction.crs if vectorized.regularized else None,
            transform=prediction.transform if vectorized.regularized else None,
        )

        elapsed_seconds = time.perf_counter() - started
        building_pixel_count = int(
            np.count_nonzero(prediction.mask == MASK_BUILDING_VALUE)
        )
        observed_pixel_count = int(np.count_nonzero(prediction.observed))

        metadata_payload: dict[str, object] = {
            "image_path": str(resolved_image),
            "image_dimensions": [prediction.height, prediction.width],
            "source_crs": prediction.crs.to_string(),
            "output_geojson_crs": OUTPUT_GEOJSON_CRS,
            "metric_crs": vectorized.metric_crs.to_string(),
            "device": str(self.artifact.device),
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
            },
            "settings": {
                **settings.model.to_config_dict(),
                "band_order": list(settings.band_order),
                "image_scale": settings.image_scale,
                "threshold": settings.threshold,
                "tile_size": settings.tile_size,
                "overlap": settings.overlap,
                "min_area_m2": settings.min_area_m2,
                "regularize_polygons": settings.regularization is not None,
                "regularize_tolerance_m": (
                    settings.regularization.simplify_tolerance_m
                    if settings.regularization is not None
                    else None
                ),
                **(
                    {"regularization": settings.regularization.to_config_dict()}
                    if settings.regularization is not None
                    else {}
                ),
            },
            "provenance": {
                "artifact_format": self.artifact.provenance.artifact_format.value,
                "artifact_path": str(self.artifact.provenance.artifact_path),
                "weights_path": str(self.artifact.provenance.weights_path),
                "weights_sha256": self.artifact.provenance.weights_sha256,
                "experiment_name": self.artifact.provenance.experiment_name,
                "run_id": self.artifact.provenance.run_id,
                "dataset_snapshot_id": self.artifact.provenance.dataset_snapshot_id,
                "imagery_product": self.artifact.provenance.imagery_product,
                "git_revision": self.artifact.provenance.git_revision,
                "best_epoch": self.artifact.provenance.best_epoch,
            },
            "summary": {
                "window_count": prediction.window_count,
                "feature_count": vectorized.feature_count,
                "building_pixel_count": building_pixel_count,
                "observed_pixel_count": observed_pixel_count,
                "total_building_area_m2": round(vectorized.total_area_m2, 2),
                "elapsed_seconds": round(elapsed_seconds, 3),
                **(
                    {
                        "orthogonalized_feature_count": vectorized.orthogonalized_count,
                        "simplified_only_feature_count": vectorized.simplified_only_count,
                    }
                    if vectorized.regularized
                    else {}
                ),
            },
            "outputs": {
                "mask": mask_path.name,
                "footprints": footprints_path.name,
                "overlay": overlay_path.name,
                "probabilities": (
                    probabilities_path.name if probabilities_path is not None else None
                ),
            },
        }
        write_json_atomically(metadata_payload, metadata_path)
        logger.info(
            "Inference complete in %.2fs: features=%d area=%.1f m^2 output=%s",
            elapsed_seconds,
            vectorized.feature_count,
            vectorized.total_area_m2,
            resolved_out,
        )
        return InferenceResult(
            image_path=resolved_image,
            output_dir=resolved_out,
            mask_path=mask_path,
            footprints_path=footprints_path,
            overlay_path=overlay_path,
            metadata_path=metadata_path,
            probabilities_path=probabilities_path,
            feature_count=vectorized.feature_count,
            building_pixel_count=building_pixel_count,
            observed_pixel_count=observed_pixel_count,
            total_building_area_m2=vectorized.total_area_m2,
            window_count=prediction.window_count,
            elapsed_seconds=elapsed_seconds,
            device=str(self.artifact.device),
            source_crs=prediction.crs.to_string(),
            metric_crs=vectorized.metric_crs.to_string(),
            provenance=self.artifact.provenance,
        )


def predict_geotiff(
    image_path: Path,
    artifact_path: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    tile_size: int | None = None,
    overlap: int | None = None,
    threshold: float | None = None,
    image_scale: float | None = None,
    min_area_m2: float | None = None,
    regularize_polygons: bool | None = None,
    regularize_tolerance_m: float | None = None,
    save_probabilities: bool = False,
    allow_heavy_local: bool = False,
    adapters: Sequence[InferenceArtifactAdapter] = DEFAULT_ARTIFACT_ADAPTERS,
) -> InferenceResult:
    """Convenience API to load a model artifact and infer footprints on a GeoTIFF."""
    predictor = FootprintPredictor.from_artifact(
        artifact_path, device=device, adapters=adapters
    )
    return predictor.predict_geotiff(
        image_path,
        output_dir,
        tile_size=tile_size,
        overlap=overlap,
        threshold=threshold,
        image_scale=image_scale,
        min_area_m2=min_area_m2,
        regularize_polygons=regularize_polygons,
        regularize_tolerance_m=regularize_tolerance_m,
        save_probabilities=save_probabilities,
        allow_heavy_local=allow_heavy_local,
    )


def _write_geotiff(
    array: NDArray[np.uint8] | NDArray[np.float32],
    path: Path,
    *,
    crs: CRS,
    transform: rasterio.Affine,
    nodata: float,
) -> None:
    """Write a single-band georeferenced GeoTIFF atomically with DEFLATE compression."""
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with rasterio.open(
        temp_path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="deflate",
    ) as dst:
        dst.write(array, 1)
    os.replace(temp_path, path)


def _write_json_atomic(payload: dict[str, object], path: Path) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, path)
