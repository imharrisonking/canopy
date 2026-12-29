"""Model artifact adapters for loading training runs and portable bundles."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, cast

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import nn

from canopy.inference.config import (
    BUNDLE_CHECKSUMS_FILENAME,
    BUNDLE_CONFIG_FILENAME,
    BUNDLE_MODEL_CARD_FILENAME,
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
from canopy.inference.regularize import PolygonRegularizationConfig
from canopy.models.registry import build_model
from canopy.models.spec import model_spec_from_config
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
        model_card_path: Optional copied ``MODEL_CARD.md`` inside ``bundle_dir``.
        notice_paths: Copied license or third-party notice files inside ``bundle_dir``.
    """

    bundle_dir: Path
    weights_path: Path
    config_path: Path
    weights_sha256: str
    settings: InferenceSettings
    provenance: ArtifactProvenance
    model_card_path: Path | None = None
    notice_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class PackagedReleaseBundle:
    """Deterministic archive and checksum file packaged from an inference bundle.

    Attributes:
        archive_path: Path to the written ``.tar.gz`` release archive.
        checksum_path: Path to the written SHA-256 checksum file.
        archive_sha256: Lowercase hex SHA-256 digest of ``archive_path``.
        bundle_dir: Source bundle directory packaged into the archive.
        members: Archive member paths relative to the tar root.
    """

    archive_path: Path
    checksum_path: Path
    archive_sha256: str
    bundle_dir: Path
    members: tuple[str, ...]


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
    try:
        return build_model(settings.model, load_pretrained=False)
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

        model_spec = model_spec_from_config(config["model"], allow_pretrained=False)
        settings = InferenceSettings(
            model=model_spec,
            band_order=DEFAULT_BAND_ORDER,
            image_scale=float(config["dataset"]["image_scale"]),
            threshold=float(config["training"]["threshold"]),
            tile_size=DEFAULT_TILE_SIZE,
            overlap=DEFAULT_OVERLAP,
            min_area_m2=DEFAULT_MIN_AREA_M2,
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
    regularization: PolygonRegularizationConfig | None = None,
    model_card_path: Path | None = None,
    notice_paths: Sequence[Path] = (),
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
        regularization: Optional default metric-UTM polygon regularization
            configuration recorded in ``inference-config.json``. ``None``
            records regularization as disabled by default.
        model_card_path: Optional Markdown model card copied into the bundle as
            ``MODEL_CARD.md``.
        notice_paths: Optional license or attribution files copied into the bundle
            root under their original filenames.

    Returns:
        Paths, checksum, settings, and provenance of the exported bundle.

    Raises:
        FileNotFoundError: If ``run_dir`` or an auxiliary file does not exist.
        InferenceError: If the source run is invalid, settings fail validation,
            or notice filenames collide with reserved bundle files.
    """
    resolved_model_card = _resolve_regular_file(model_card_path, label="Model card")
    resolved_notices = _validate_notice_files(notice_paths)

    loaded = TrainingRunArtifactAdapter().load(run_dir, device=torch.device("cpu"))
    exported_settings = replace(
        loaded.settings,
        threshold=loaded.settings.threshold if threshold is None else threshold,
        tile_size=tile_size,
        overlap=overlap,
        min_area_m2=min_area_m2,
        regularization=regularization,
    )
    validate_inference_settings(exported_settings)

    bundle_dir = output_dir.resolve()
    if (
        bundle_dir == loaded.provenance.artifact_path
        or (bundle_dir / TRAINING_RUN_WEIGHTS_FILENAME).exists()
        or (bundle_dir / "latest_checkpoint.pt").exists()
    ):
        raise InferenceError(
            f"Refusing to export a portable bundle into training run directory: {bundle_dir}"
        )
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

    copied_model_card: Path | None = None
    if resolved_model_card is not None:
        copied_model_card = _copy_file_atomically(
            resolved_model_card, bundle_dir / BUNDLE_MODEL_CARD_FILENAME
        )
    copied_notices = tuple(
        _copy_file_atomically(notice, bundle_dir / notice.name)
        for notice in resolved_notices
    )

    return ExportedBundle(
        bundle_dir=bundle_dir,
        weights_path=weights_path,
        config_path=config_path,
        weights_sha256=weights_sha256,
        settings=exported_settings,
        provenance=exported_provenance,
        model_card_path=copied_model_card,
        notice_paths=copied_notices,
    )


def package_bundle_archive(
    bundle_dir: Path,
    archive_path: Path,
    *,
    checksum_path: Path | None = None,
    include_files: Sequence[Path] | None = None,
) -> PackagedReleaseBundle:
    """Package a validated portable bundle into a deterministic ``.tar.gz`` and checksum file.

    Args:
        bundle_dir: Portable bundle directory containing ``inference-config.json``
            and ``model.safetensors`` (plus optional model card and notices).
        archive_path: Destination ``.tar.gz`` archive path.
        checksum_path: Optional destination SHA-256 checksum file path. Defaults
            to ``SHA256SUMS.txt`` beside ``archive_path``.
        include_files: Optional explicit list of files inside ``bundle_dir`` to
            package. When omitted, all top-level bundle files are validated and
            packaged while rejecting symlinks, subdirectories, hidden files, and
            training checkpoint files.

    Returns:
        Paths, SHA-256 digest, and member list of the packaged release archive.

    Raises:
        FileNotFoundError: If ``bundle_dir`` does not exist.
        InferenceError: If ``bundle_dir`` fails bundle or checksum validation,
            ``archive_path`` does not end with ``.tar.gz``, output paths collide
            or lie inside ``bundle_dir``, or unexpected/unsafe member paths exist.
    """
    resolved_bundle = bundle_dir.resolve(strict=True)
    if not resolved_bundle.is_dir():
        raise InferenceError(f"Bundle path is not a directory: {resolved_bundle}")

    config_path = resolved_bundle / BUNDLE_CONFIG_FILENAME
    if config_path.is_symlink() or not config_path.is_file():
        raise InferenceError(
            f"Inference bundle {resolved_bundle} is missing {BUNDLE_CONFIG_FILENAME}"
        )
    raw_config: object = json.loads(config_path.read_text(encoding="utf-8"))
    _, metadata = parse_bundle_config(raw_config, source_path=config_path)
    weights_file = str(metadata["weights_file"])
    weights_entry = resolved_bundle / weights_file
    weights_path = weights_entry.resolve()
    if (
        weights_entry.is_symlink()
        or not weights_path.is_file()
        or not weights_path.is_relative_to(resolved_bundle)
    ):
        raise InferenceError(
            f"Inference bundle {resolved_bundle} is missing weights file {weights_file!r}"
        )
    actual_weights_sha256 = sha256_file(weights_path)
    expected_weights_sha256 = metadata.get("weights_sha256")
    if (
        isinstance(expected_weights_sha256, str)
        and expected_weights_sha256 != actual_weights_sha256
    ):
        raise InferenceError(
            f"Weights checksum mismatch for {weights_path}: expected "
            f"{expected_weights_sha256}, computed {actual_weights_sha256}"
        )

    resolved_archive = archive_path.resolve()
    if not resolved_archive.name.endswith(".tar.gz"):
        raise InferenceError(
            f"Release bundle archive must end with '.tar.gz': {resolved_archive}"
        )
    resolved_checksum = (
        (resolved_archive.parent / BUNDLE_CHECKSUMS_FILENAME)
        if checksum_path is None
        else checksum_path.resolve()
    )
    if resolved_checksum == resolved_archive:
        raise InferenceError(
            f"Checksum path {resolved_checksum} must differ from archive path "
            f"{resolved_archive}"
        )
    if resolved_archive.is_relative_to(resolved_bundle):
        raise InferenceError(
            f"Archive path {resolved_archive} must not lie inside bundle directory "
            f"{resolved_bundle}"
        )
    if resolved_checksum.is_relative_to(resolved_bundle):
        raise InferenceError(
            f"Checksum path {resolved_checksum} must not lie inside bundle directory "
            f"{resolved_bundle}"
        )

    bundle_files = _collect_bundle_archive_members(
        resolved_bundle,
        required_files=(config_path, weights_path),
        include_files=include_files,
    )

    resolved_archive.parent.mkdir(parents=True, exist_ok=True)
    resolved_checksum.parent.mkdir(parents=True, exist_ok=True)
    root_name = resolved_bundle.name
    temp_archive = resolved_archive.with_name(resolved_archive.name + ".tmp")
    members: list[str] = []
    with (
        temp_archive.open("wb") as raw_out,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out,
        tarfile.open(fileobj=gz_out, mode="w") as archive,
    ):
        for source_file in bundle_files:
            rel_posix = source_file.relative_to(resolved_bundle).as_posix()
            arcname = f"{root_name}/{rel_posix}"
            info = tarfile.TarInfo(name=arcname)
            info.size = source_file.stat().st_size
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with source_file.open("rb") as stream:
                archive.addfile(info, stream)
            members.append(arcname)
    os.replace(temp_archive, resolved_archive)

    archive_sha256 = sha256_file(resolved_archive)
    temp_checksum = resolved_checksum.with_name(resolved_checksum.name + ".tmp")
    temp_checksum.write_text(
        f"{archive_sha256}  {resolved_archive.name}\n", encoding="utf-8"
    )
    os.replace(temp_checksum, resolved_checksum)

    return PackagedReleaseBundle(
        archive_path=resolved_archive,
        checksum_path=resolved_checksum,
        archive_sha256=archive_sha256,
        bundle_dir=resolved_bundle,
        members=tuple(members),
    )


def _collect_bundle_archive_members(
    resolved_bundle: Path,
    *,
    required_files: tuple[Path, ...],
    include_files: Sequence[Path] | None,
) -> list[Path]:
    forbidden_suffixes = {".pt", ".pth", ".ckpt", ".tmp"}
    if include_files is not None:
        candidates = list(include_files)
    else:
        candidates = list(resolved_bundle.iterdir())

    validated: dict[str, Path] = {}
    for entry in candidates:
        if entry.is_symlink():
            raise InferenceError(
                f"Refusing to package symbolic link inside bundle directory: {entry}"
            )
        resolved = entry.resolve(strict=True)
        if (
            not resolved.is_relative_to(resolved_bundle)
            or resolved.parent != resolved_bundle
        ):
            raise InferenceError(
                f"Archive member must be a top-level regular file inside "
                f"{resolved_bundle}: {entry}"
            )
        if not resolved.is_file():
            raise InferenceError(
                f"Unexpected non-file entry in bundle directory: {resolved}"
            )
        if resolved.name.startswith("."):
            raise InferenceError(
                f"Refusing to package hidden file in bundle directory: {resolved.name!r}"
            )
        if resolved.suffix.lower() in forbidden_suffixes:
            raise InferenceError(
                f"Refusing to package unsupported/checkpoint file in bundle directory: "
                f"{resolved.name!r}"
            )
        validated[resolved.name] = resolved

    for required in required_files:
        if required.name not in validated:
            raise InferenceError(
                f"Archive member list is missing required bundle file: {required.name!r}"
            )
    return [validated[name] for name in sorted(validated)]


def _resolve_regular_file(path: Path | None, *, label: str) -> Path | None:
    if path is None:
        return None
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise InferenceError(f"{label} path is not a regular file: {resolved}")
    return resolved


def _validate_notice_files(notice_paths: Sequence[Path]) -> tuple[Path, ...]:
    reserved = {
        BUNDLE_WEIGHTS_FILENAME,
        BUNDLE_CONFIG_FILENAME,
        BUNDLE_MODEL_CARD_FILENAME,
    }
    forbidden_suffixes = {".pt", ".pth", ".ckpt", ".tmp"}
    seen: set[str] = set()
    resolved_files: list[Path] = []
    for raw_path in notice_paths:
        resolved = raw_path.resolve(strict=True)
        if not resolved.is_file():
            raise InferenceError(f"Notice path is not a regular file: {resolved}")
        if resolved.name.startswith("."):
            raise InferenceError(
                f"Notice filename must not be hidden: {resolved.name!r}"
            )
        if resolved.suffix.lower() in forbidden_suffixes:
            raise InferenceError(
                f"Notice filename has unsupported extension: {resolved.name!r}"
            )
        if resolved.name in reserved:
            raise InferenceError(
                f"Notice filename {resolved.name!r} conflicts with a reserved bundle file"
            )
        if resolved.name in seen:
            raise InferenceError(f"Duplicate notice filename: {resolved.name!r}")
        seen.add(resolved.name)
        resolved_files.append(resolved)
    return tuple(resolved_files)


def _copy_file_atomically(source: Path, destination: Path) -> Path:
    resolved_dest = destination.resolve()
    if source == resolved_dest:
        return resolved_dest
    temp_path = resolved_dest.with_name(resolved_dest.name + ".tmp")
    shutil.copyfile(source, temp_path)
    os.replace(temp_path, resolved_dest)
    return resolved_dest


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
