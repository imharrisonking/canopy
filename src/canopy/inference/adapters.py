"""Model artifact adapters for loading training runs and portable bundles."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, cast

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import nn

from canopy.inference.config import (
    BUNDLE_CONFIG_FILENAME,
    BUNDLE_WEIGHTS_FILENAME,
    DEFAULT_BAND_ORDER,
    DEFAULT_MIN_AREA_M2,
    DEFAULT_OVERLAP,
    DEFAULT_TILE_SIZE,
    ArtifactFormat,
    ArtifactProvenance,
    InferenceError,
    InferenceSettings,
    inference_settings_to_bundle_dict,
    parse_bundle_config,
    sha256_file,
    validate_inference_settings,
)
from canopy.models.registry import build_model
from canopy.models.spec import ModelSpec, model_spec_from_config
from canopy.training.config import ExperimentConfig, validate_experiment_config
from canopy.training.run_artifacts import write_json_atomically

TRAINING_RUN_CONFIG_FILENAME = "resolved-config.json"
TRAINING_RUN_WEIGHTS_FILENAME = "best_model.pt"
TRAINING_RUN_METADATA_FILENAME = "run.json"
TRAINING_RUN_BEST_METADATA_FILENAME = "best_model.json"


@dataclass(frozen=True)
class LoadedInferenceArtifact:
    """Normalized model, validated settings, and provenance loaded via an adapter.

    Attributes:
        model: Ready-to-infer PyTorch module placed on ``device`` in eval mode.
        settings: Validated model, preprocessing, tiling, and filter settings.
        provenance: Source artifact format, file paths, weights hash, and metadata.
        device: Explicit PyTorch device hosting the loaded model.
    """

    model: nn.Module
    settings: InferenceSettings
    provenance: ArtifactProvenance
    device: torch.device


@dataclass(frozen=True)
class ExportedBundle:
    """Summary of a portable weights-only inference bundle exported from a run.

    Attributes:
        bundle_dir: Directory containing ``model.safetensors`` and
            ``inference-config.json``.
        weights_path: Path to the written ``safetensors`` file.
        config_path: Path to the written ``inference-config.json`` file.
        weights_sha256: Hex SHA-256 digest of ``weights_path``.
        settings: Validated inference settings recorded in the bundle.
        provenance: Provenance metadata recorded in the bundle.
    """

    bundle_dir: Path
    weights_path: Path
    config_path: Path
    weights_sha256: str
    settings: InferenceSettings
    provenance: ArtifactProvenance


class InferenceArtifactAdapter(Protocol):
    """Adapter contract for loading one local model artifact format."""

    @property
    def format_name(self) -> ArtifactFormat:
        """Identifier of the artifact layout handled by this adapter."""

    def can_load(self, artifact_path: Path) -> bool:
        """Return whether ``artifact_path`` matches this adapter's layout."""

    def load(
        self, artifact_path: Path, *, device: torch.device
    ) -> LoadedInferenceArtifact:
        """Load weights, settings, and provenance into eval mode on ``device``."""


def resolve_inference_device(device_name: str) -> torch.device:
    """Validate and resolve an explicit inference device without silent fallback.

    Args:
        device_name: One of ``cpu``, ``mps``, or ``cuda``.

    Returns:
        The requested PyTorch device.

    Raises:
        InferenceError: If the device name is unsupported or unavailable.
    """
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise InferenceError("Requested device 'mps' is not available on this host")
        return torch.device("mps")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise InferenceError(
                "Requested device 'cuda' is not available on this host"
            )
        return torch.device("cuda")
    raise InferenceError(
        f"Unsupported device {device_name!r}; expected 'cpu', 'mps', or 'cuda'"
    )


def build_inference_model(settings: InferenceSettings) -> nn.Module:
    """Construct the segmentation model described by ``settings``.

    Args:
        settings: Validated inference configuration.

    Returns:
        An initialized PyTorch model matching ``settings.architecture``.

    Raises:
        InferenceError: If the architecture is unsupported.
    """
    validate_inference_settings(settings)
    spec = ModelSpec(
        architecture=settings.architecture,
        in_channels=settings.in_channels,
        base_channels=settings.base_channels,
        backbone=settings.backbone,
        pretrained=False,
        input_normalization=settings.input_normalization,
    )
    try:
        return build_model(spec, load_pretrained=False)
    except ValueError as exc:
        raise InferenceError(str(exc)) from exc


class BundleArtifactAdapter:
    """Load a portable inference bundle (``inference-config.json`` + ``safetensors``)."""

    @property
    def format_name(self) -> ArtifactFormat:
        """Return ``ArtifactFormat.BUNDLE``."""
        return ArtifactFormat.BUNDLE

    def can_load(self, artifact_path: Path) -> bool:
        """Detect a portable bundle directory or direct config/weights path inside one."""
        bundle_dir = self._resolve_bundle_dir(artifact_path)
        if bundle_dir is None:
            return False
        return (bundle_dir / BUNDLE_CONFIG_FILENAME).is_file()

    def load(
        self, artifact_path: Path, *, device: torch.device
    ) -> LoadedInferenceArtifact:
        """Load a portable ``safetensors`` bundle and verify its config and digest."""
        resolved = artifact_path.resolve(strict=True)
        bundle_dir = self._resolve_bundle_dir(resolved)
        if bundle_dir is None:
            raise InferenceError(f"Not a portable inference bundle: {resolved}")
        config_path = bundle_dir / BUNDLE_CONFIG_FILENAME
        if not config_path.is_file():
            raise InferenceError(
                f"Inference bundle {bundle_dir} is missing {BUNDLE_CONFIG_FILENAME}"
            )
        raw_config: object = json.loads(config_path.read_text(encoding="utf-8"))
        settings, metadata = parse_bundle_config(raw_config, source_path=config_path)
        weights_file = str(metadata["weights_file"])
        weights_path = (bundle_dir / weights_file).resolve()
        if not weights_path.is_file() or not weights_path.is_relative_to(bundle_dir):
            raise InferenceError(
                f"Inference bundle {bundle_dir} is missing weights file {weights_file!r}"
            )

        actual_sha256 = sha256_file(weights_path)
        expected_sha256 = metadata.get("weights_sha256")
        if isinstance(expected_sha256, str) and expected_sha256 != actual_sha256:
            raise InferenceError(
                f"Weights checksum mismatch for {weights_path}: expected "
                f"{expected_sha256}, computed {actual_sha256}"
            )

        model = build_inference_model(settings).to(device)
        state_dict = load_safetensors(str(weights_path), device=str(device))
        model.load_state_dict(state_dict)
        model.eval()

        prov_raw = metadata["provenance"]
        prov_map = prov_raw if isinstance(prov_raw, dict) else {}
        provenance = ArtifactProvenance(
            artifact_format=ArtifactFormat.BUNDLE,
            artifact_path=bundle_dir,
            weights_path=weights_path,
            weights_sha256=actual_sha256,
            experiment_name=_optional_str(prov_map.get("experiment_name")),
            run_id=_optional_str(prov_map.get("run_id")),
            dataset_snapshot_id=_optional_str(prov_map.get("dataset_snapshot_id")),
            imagery_product=_optional_str(prov_map.get("imagery_product")),
            git_revision=_optional_str(prov_map.get("git_revision")),
            best_epoch=_optional_int(prov_map.get("best_epoch")),
            input_resolution=_optional_resolution(prov_map.get("input_resolution")),
        )
        return LoadedInferenceArtifact(
            model=model,
            settings=settings,
            provenance=provenance,
            device=device,
        )

    @staticmethod
    def _resolve_bundle_dir(artifact_path: Path) -> Path | None:
        if artifact_path.is_dir():
            return artifact_path
        if artifact_path.is_file() and artifact_path.name in {
            BUNDLE_CONFIG_FILENAME,
            BUNDLE_WEIGHTS_FILENAME,
        }:
            return artifact_path.parent
        return None


class TrainingRunArtifactAdapter:
    """Load a Canopy training run directory (``best_model.pt`` + ``resolved-config.json``)."""

    @property
    def format_name(self) -> ArtifactFormat:
        """Return ``ArtifactFormat.TRAINING_RUN``."""
        return ArtifactFormat.TRAINING_RUN

    def can_load(self, artifact_path: Path) -> bool:
        """Detect a Canopy training run directory or a ``.pt`` checkpoint inside one."""
        resolved = self._resolve_run_paths(artifact_path)
        if resolved is None:
            return False
        run_dir, weights_path = resolved
        return (
            run_dir / TRAINING_RUN_CONFIG_FILENAME
        ).is_file() and weights_path.is_file()

    def load(
        self, artifact_path: Path, *, device: torch.device
    ) -> LoadedInferenceArtifact:
        """Load weights and resolved experiment settings from a Canopy training run."""
        resolved = artifact_path.resolve(strict=True)
        run_paths = self._resolve_run_paths(resolved)
        if run_paths is None:
            raise InferenceError(f"Not a Canopy training run artifact: {resolved}")
        run_dir, weights_path = run_paths
        config_path = run_dir / TRAINING_RUN_CONFIG_FILENAME
        if not config_path.is_file():
            raise InferenceError(
                f"Training run {run_dir} is missing {TRAINING_RUN_CONFIG_FILENAME}"
            )
        if not weights_path.is_file():
            raise InferenceError(f"Training run weights not found: {weights_path}")

        raw_config: object = json.loads(config_path.read_text(encoding="utf-8"))
        config = cast(ExperimentConfig, raw_config)
        validate_experiment_config(config)

        model_spec = model_spec_from_config(config["model"])
        settings = InferenceSettings(
            architecture=model_spec.architecture,
            base_channels=model_spec.base_channels,
            in_channels=model_spec.in_channels,
            band_order=DEFAULT_BAND_ORDER,
            image_scale=float(config["dataset"]["image_scale"]),
            threshold=float(config["training"]["threshold"]),
            tile_size=DEFAULT_TILE_SIZE,
            overlap=DEFAULT_OVERLAP,
            min_area_m2=DEFAULT_MIN_AREA_M2,
            backbone=model_spec.backbone,
            input_normalization=model_spec.input_normalization,
        )
        validate_inference_settings(settings)

        model = build_inference_model(settings).to(device)
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        if not isinstance(state_dict, dict):
            raise InferenceError(
                f"Expected weights-only state_dict in {weights_path}; "
                "do not pass optimizer-bearing resume checkpoints"
            )
        if "model_state_dict" in state_dict and "optimizer_state_dict" in state_dict:
            raise InferenceError(
                f"{weights_path.name} appears to be a training resume checkpoint; "
                f"pass {TRAINING_RUN_WEIGHTS_FILENAME} or the run directory instead"
            )
        model.load_state_dict(state_dict)
        model.eval()

        run_meta = _read_optional_json_dict(run_dir / TRAINING_RUN_METADATA_FILENAME)
        best_meta = _read_optional_json_dict(
            run_dir / TRAINING_RUN_BEST_METADATA_FILENAME
        )
        provenance = ArtifactProvenance(
            artifact_format=ArtifactFormat.TRAINING_RUN,
            artifact_path=run_dir,
            weights_path=weights_path,
            weights_sha256=sha256_file(weights_path),
            experiment_name=(
                _optional_str(run_meta.get("experiment"))
                or str(config["experiment"]["name"])
            ),
            run_id=_optional_str(run_meta.get("run_id")) or run_dir.name,
            dataset_snapshot_id=_optional_str(run_meta.get("dataset_snapshot_id")),
            imagery_product=_optional_str(run_meta.get("imagery_product")),
            git_revision=_optional_str(run_meta.get("git_revision")),
            best_epoch=_optional_int(best_meta.get("epoch")),
            input_resolution=_optional_resolution(run_meta.get("input_resolution")),
        )
        return LoadedInferenceArtifact(
            model=model,
            settings=settings,
            provenance=provenance,
            device=device,
        )

    @staticmethod
    def _resolve_run_paths(artifact_path: Path) -> tuple[Path, Path] | None:
        if artifact_path.is_dir():
            return artifact_path, artifact_path / TRAINING_RUN_WEIGHTS_FILENAME
        if artifact_path.is_file() and artifact_path.suffix == ".pt":
            return artifact_path.parent, artifact_path
        return None


DEFAULT_ARTIFACT_ADAPTERS: tuple[InferenceArtifactAdapter, ...] = (
    BundleArtifactAdapter(),
    TrainingRunArtifactAdapter(),
)


def load_inference_artifact(
    artifact_path: Path,
    *,
    device: torch.device,
    adapters: Sequence[InferenceArtifactAdapter] = DEFAULT_ARTIFACT_ADAPTERS,
) -> LoadedInferenceArtifact:
    """Resolve the matching artifact adapter and load the model into eval mode.

    Args:
        artifact_path: Portable bundle directory, Canopy training run directory,
            or explicit weights file inside either layout.
        device: Explicit PyTorch device hosting inference.
        adapters: Ordered adapters checked via ``can_load``.

    Returns:
        Loaded model, validated settings, and artifact provenance.

    Raises:
        FileNotFoundError: If ``artifact_path`` does not exist.
        InferenceError: If no adapter recognizes ``artifact_path`` or validation fails.
    """
    resolved = artifact_path.resolve(strict=True)
    for adapter in adapters:
        if adapter.can_load(resolved):
            return adapter.load(resolved, device=device)
    raise InferenceError(
        f"Unrecognized inference artifact at {resolved}. Expected either a portable "
        f"bundle directory ({BUNDLE_CONFIG_FILENAME} + {BUNDLE_WEIGHTS_FILENAME}) or "
        f"a Canopy training run directory ({TRAINING_RUN_CONFIG_FILENAME} + "
        f"{TRAINING_RUN_WEIGHTS_FILENAME})."
    )


def export_inference_bundle(
    run_dir: Path,
    output_dir: Path,
    *,
    threshold: float | None = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    min_area_m2: float = DEFAULT_MIN_AREA_M2,
) -> ExportedBundle:
    """Export a Canopy training run into a portable weights-only ``safetensors`` bundle.

    Args:
        run_dir: Completed Canopy training run directory (or ``best_model.pt`` path).
        output_dir: Destination directory for ``model.safetensors`` and
            ``inference-config.json``.
        threshold: Optional validation-selected threshold override.
        tile_size: Default inference window size recorded in the bundle.
        overlap: Default inference window overlap recorded in the bundle.
        min_area_m2: Default minimum polygon area recorded in the bundle.

    Returns:
        Paths, checksum, settings, and provenance of the exported bundle.

    Raises:
        FileNotFoundError: If ``run_dir`` does not exist.
        InferenceError: If the source run is invalid or settings fail validation.
    """
    loaded = TrainingRunArtifactAdapter().load(run_dir, device=torch.device("cpu"))
    exported_settings = replace(
        loaded.settings,
        threshold=loaded.settings.threshold if threshold is None else threshold,
        tile_size=tile_size,
        overlap=overlap,
        min_area_m2=min_area_m2,
    )
    validate_inference_settings(exported_settings)

    bundle_dir = output_dir.resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    weights_path = bundle_dir / BUNDLE_WEIGHTS_FILENAME
    config_path = bundle_dir / BUNDLE_CONFIG_FILENAME

    cpu_state = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in loaded.model.state_dict().items()
    }
    temp_weights = weights_path.with_suffix(weights_path.suffix + ".tmp")
    save_safetensors(cpu_state, str(temp_weights))
    os.replace(temp_weights, weights_path)

    weights_sha256 = sha256_file(weights_path)
    exported_provenance = replace(
        loaded.provenance,
        artifact_format=ArtifactFormat.BUNDLE,
        artifact_path=bundle_dir,
        weights_path=weights_path,
        weights_sha256=weights_sha256,
    )
    bundle_payload = inference_settings_to_bundle_dict(
        exported_settings, exported_provenance
    )
    write_json_atomically(bundle_payload, config_path)
    return ExportedBundle(
        bundle_dir=bundle_dir,
        weights_path=weights_path,
        config_path=config_path,
        weights_sha256=weights_sha256,
        settings=exported_settings,
        provenance=exported_provenance,
    )


def _read_optional_json_dict(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _optional_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _optional_int(value: object) -> int | None:
    if not isinstance(value, bool) and isinstance(value, int):
        return value
    return None


def _optional_resolution(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(not isinstance(item, bool) and isinstance(item, int) for item in value)
    ):
        return int(value[0]), int(value[1])
    return None
