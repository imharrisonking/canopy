"""Manifest-backed SpaceNet samples and train-only augmentations."""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch import Tensor
from torch.nn import functional
from torch.utils.data import Dataset

from canopy.data.instances import (
    DEFAULT_BOUNDARY_WIDTH_PX,
    DEFAULT_CONTACT_GAP_PX,
    rasterize_boundary_target_from_geometries,
)
from canopy.data.spacenet_manifest import SplitName
from canopy.data.spacenet_masks import read_projected_footprints
from canopy.training.config import AugmentationConfig, TargetMode

type TileSample = tuple[Tensor, Tensor, Tensor, str]

_SCALE_NOOP_EPSILON = 1e-4
_BILINEAR_VALID_THRESHOLD = 1.0 - 1e-4


@dataclass(frozen=True)
class _Sample:
    """Resolved source and target paths for one manifest sample."""

    tile_id: str
    image_path: Path
    mask_path: Path
    label_path: Path | None = None
    aoi: str = "unknown"


def apply_geometric_augmentation(
    image: Tensor,
    target: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply random joint flips and right-angle rotations without interpolation.

    Args:
        image: Three-channel float image tensor ``(C, H, W)``.
        target: Binary target mask ``(1, H, W)``.
        valid: Binary valid-pixel mask ``(1, H, W)``.

    Returns:
        Transformed ``(image, target, valid)`` sharing identical spatial alignment.
    """
    if torch.rand(()) < 0.5:
        image, target, valid = (
            torch.flip(value, (-1,)) for value in (image, target, valid)
        )
    if torch.rand(()) < 0.5:
        image, target, valid = (
            torch.flip(value, (-2,)) for value in (image, target, valid)
        )
    turns = (
        int(torch.randint(0, 4, ()).item()) if image.shape[-2] == image.shape[-1] else 0
    )
    if turns:
        image, target, valid = (
            torch.rot90(value, turns, (-2, -1)) for value in (image, target, valid)
        )
    return image, target, valid


def _axis_crop_or_pad(scaled_size: int, output_size: int) -> tuple[int, int, int]:
    """Compute source offset, destination offset, and span along one axis."""
    if scaled_size >= output_size:
        src_start = int(torch.randint(0, scaled_size - output_size + 1, ()).item())
        return src_start, 0, output_size
    dst_start = int(torch.randint(0, output_size - scaled_size + 1, ()).item())
    return 0, dst_start, scaled_size


def apply_scale_augmentation(
    image: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    scale_min: float,
    scale_max: float,
    scale_prob: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply mild random zoom-in crop or zero-padded zoom-out preserving alignment.

    Images use antialiased bilinear interpolation while targets and validity
    masks use nearest-neighbor resizing. Any output pixel whose bilinear
    footprint touched an unobserved pixel or falls in the zoom-out padding
    margin is marked invalid (``valid = 0``) so nodata never leaks into loss.

    Args:
        image: Three-channel float image tensor ``(C, H, W)``.
        target: Binary target mask ``(1, H, W)``.
        valid: Binary valid-pixel mask ``(1, H, W)``.
        scale_min: Minimum random scale factor (``> 0``).
        scale_max: Maximum random scale factor (``>= scale_min``).
        scale_prob: Probability of applying scaling to this sample.

    Returns:
        Rescaled and cropped/padded ``(image, target, valid)`` matching the
        input spatial shape. Falls back to the original sample if a random crop
        would contain zero observed pixels.
    """
    if scale_prob <= 0.0 or torch.rand(()).item() >= scale_prob:
        return image, target, valid
    scale = scale_min + (scale_max - scale_min) * float(torch.rand(()).item())
    if abs(scale - 1.0) < _SCALE_NOOP_EPSILON:
        return image, target, valid

    channels, height, width = image.shape
    scaled_h = max(1, round(height * scale))
    scaled_w = max(1, round(width * scale))

    valid_mask = (valid >= 0.5).to(dtype=image.dtype)
    clean_image = image * valid_mask
    image_scaled = functional.interpolate(
        clean_image.unsqueeze(0),
        size=(scaled_h, scaled_w),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    target_scaled = functional.interpolate(
        target.unsqueeze(0),
        size=(scaled_h, scaled_w),
        mode="nearest-exact",
    ).squeeze(0)
    valid_nearest = functional.interpolate(
        valid_mask.unsqueeze(0),
        size=(scaled_h, scaled_w),
        mode="nearest-exact",
    ).squeeze(0)
    valid_bilinear = functional.interpolate(
        valid_mask.unsqueeze(0),
        size=(scaled_h, scaled_w),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    valid_scaled = (
        (valid_nearest >= 0.5) & (valid_bilinear >= _BILINEAR_VALID_THRESHOLD)
    ).to(dtype=valid.dtype)
    image_scaled = image_scaled * valid_scaled
    target_scaled = target_scaled * valid_scaled

    src_top, dst_top, copy_h = _axis_crop_or_pad(scaled_h, height)
    src_left, dst_left, copy_w = _axis_crop_or_pad(scaled_w, width)

    out_image = torch.zeros((channels, height, width), dtype=image.dtype)
    out_target = torch.zeros((target.shape[0], height, width), dtype=target.dtype)
    out_valid = torch.zeros((1, height, width), dtype=valid.dtype)

    out_image[:, dst_top : dst_top + copy_h, dst_left : dst_left + copy_w] = (
        image_scaled[:, src_top : src_top + copy_h, src_left : src_left + copy_w]
    )
    out_target[:, dst_top : dst_top + copy_h, dst_left : dst_left + copy_w] = (
        target_scaled[:, src_top : src_top + copy_h, src_left : src_left + copy_w]
    )
    out_valid[:, dst_top : dst_top + copy_h, dst_left : dst_left + copy_w] = (
        valid_scaled[:, src_top : src_top + copy_h, src_left : src_left + copy_w]
    )
    if float(out_valid.sum().item()) <= 0.0:
        return image, target, valid
    return out_image, out_target, out_valid


def apply_photometric_augmentation(
    image: Tensor,
    valid: Tensor,
    *,
    brightness_jitter: float,
    contrast_jitter: float,
    gamma_jitter: float,
    photometric_prob: float,
) -> Tensor:
    """Apply gamma, contrast, and brightness jitter strictly to observed pixels.

    Unobserved (nodata) pixels where ``valid < 0.5`` are never modified.

    Args:
        image: Three-channel float image tensor ``(C, H, W)``.
        valid: Binary valid-pixel mask ``(1, H, W)``.
        brightness_jitter: Maximum multiplicative gain deviation around ``1.0``.
        contrast_jitter: Maximum contrast deviation around ``1.0``.
        gamma_jitter: Maximum gamma exponent deviation around ``1.0``.
        photometric_prob: Probability of applying photometric jitter.

    Returns:
        Photometrically jittered image tensor with nodata pixels untouched.
    """
    if photometric_prob <= 0.0 or torch.rand(()).item() >= photometric_prob:
        return image
    observed = valid[0] >= 0.5
    if not bool(observed.any().item()):
        return image

    upper_bound = max(1.0, float(image[:, observed].max().item()))
    augmented = image.clone()
    pixels = augmented[:, observed]

    if gamma_jitter > 0.0:
        gamma = 1.0 + (2.0 * float(torch.rand(()).item()) - 1.0) * gamma_jitter
        pixels = pixels.clamp(min=0.0).pow(gamma)
    if contrast_jitter > 0.0:
        contrast = 1.0 + (2.0 * float(torch.rand(()).item()) - 1.0) * contrast_jitter
        channel_mean = pixels.mean(dim=1, keepdim=True)
        pixels = (pixels - channel_mean) * contrast + channel_mean
    if brightness_jitter > 0.0:
        brightness = (
            1.0 + (2.0 * float(torch.rand(()).item()) - 1.0) * brightness_jitter
        )
        pixels = pixels * brightness

    augmented[:, observed] = pixels.clamp(min=0.0, max=upper_bound)
    return augmented


def apply_sample_augmentations(
    image: Tensor,
    target: Tensor,
    valid: Tensor,
    config: AugmentationConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the configured geometric, scale, and photometric augmentations.

    Args:
        image: Three-channel float image tensor ``(C, H, W)``.
        target: Binary target mask ``(1, H, W)``.
        valid: Binary valid-pixel mask ``(1, H, W)``.
        config: Validated augmentation settings.

    Returns:
        Augmented ``(image, target, valid)`` tuple.
    """
    if config.geometric:
        image, target, valid = apply_geometric_augmentation(image, target, valid)
    if config.scale:
        image, target, valid = apply_scale_augmentation(
            image,
            target,
            valid,
            scale_min=config.scale_min,
            scale_max=config.scale_max,
            scale_prob=config.scale_prob,
        )
    if config.photometric:
        image = apply_photometric_augmentation(
            image,
            valid,
            brightness_jitter=config.brightness_jitter,
            contrast_jitter=config.contrast_jitter,
            gamma_jitter=config.gamma_jitter,
            photometric_prob=config.photometric_prob,
        )
    return image, target, valid


class SpaceNetDataset(Dataset[TileSample]):
    """Read aligned RGB images and binary masks from a prepared snapshot.

    Images are converted to float32 and divided by ``image_scale``. Labels
    remain binary; value 255 and the raster dataset mask are excluded from
    loss and metrics. Augmentations apply exclusively on the ``train`` split.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: SplitName,
        *,
        image_scale: float,
        augment: bool = False,
        augmentation: AugmentationConfig | None = None,
        target_mode: TargetMode = TargetMode.BINARY,
        boundary_width_px: int = DEFAULT_BOUNDARY_WIDTH_PX,
        contact_gap_px: int = DEFAULT_CONTACT_GAP_PX,
    ) -> None:
        """Index all samples for one split and validate image/mask alignment.

        Args:
            manifest_path: Path to the prepared snapshot's ``manifest.json``.
            split: Dataset split to load.
            image_scale: Divisor that converts source digital numbers to floats.
            augment: Shorthand for geometric flips and quarter turns when
                ``augmentation`` is not explicitly provided.
            augmentation: Full train-split augmentation policy (geometric,
                photometric, and mild scale/crop). Ignored on validation/test.

        Raises:
            ValueError: If the manifest is malformed or selected pairs do not
                share image dimensions, transform, and coordinate system.
            OSError: If the manifest or raster files cannot be read.
        """
        if image_scale <= 0:
            raise ValueError("image_scale must be positive")
        self.root = manifest_path.resolve(strict=True).parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError(f"Snapshot manifest must be a JSON object: {manifest_path}")
        entries = manifest.get("samples")
        if not isinstance(entries, list) or not all(
            isinstance(entry, dict) for entry in entries
        ):
            raise TypeError(
                f"Manifest samples must be a list of objects: {manifest_path}"
            )
        self.snapshot_id = str(manifest.get("snapshot_id", "unknown"))
        preparation = manifest.get("preparation", {})
        if not isinstance(preparation, dict):
            raise TypeError("Manifest preparation metadata must be an object")
        self.imagery_product = str(preparation.get("image_product", "unknown"))
        self.split_counts = {
            name: sum(sample.get("split") == name for sample in entries)
            for name in ("train", "validation", "test")
        }
        self.split = split
        self.image_scale = image_scale
        self.target_mode = target_mode
        self.boundary_width_px = boundary_width_px
        self.contact_gap_px = contact_gap_px
        requested_aug = (
            augmentation
            if augmentation is not None
            else AugmentationConfig(geometric=augment)
        )
        self.augmentation = requested_aug if split == "train" else AugmentationConfig()
        self.augment = (
            self.augmentation.geometric
            or self.augmentation.photometric
            or self.augmentation.scale
        )
        default_aoi = str(manifest.get("aoi", "unknown"))
        self.samples = [
            self._resolve_sample(entry, default_aoi=default_aoi)
            for entry in entries
            if entry.get("split") == split
        ]
        if not self.samples:
            raise ValueError(f"Snapshot has no samples in the {split!r} split")
        self.aoi_by_tile_id: dict[str, str] = {
            sample.tile_id: sample.aoi for sample in self.samples
        }
        self.aois: tuple[str, ...] = tuple(
            sorted({sample.aoi for sample in self.samples})
        )
        self.resolution: tuple[int, int] | None = None
        self._boundary_targets_compressed: list[bytes] = []

        def _validate_sample_alignment(
            sample: _Sample,
        ) -> tuple[tuple[int, int], bytes | None]:
            with (
                rasterio.open(sample.image_path) as image,
                rasterio.open(sample.mask_path) as mask,
            ):
                if image.count != 3:
                    raise ValueError(
                        f"{sample.image_path} must have exactly three bands"
                    )
                if (
                    image.shape != mask.shape
                    or image.transform != mask.transform
                    or image.crs != mask.crs
                ):
                    raise ValueError(
                        f"Image/mask grids are not aligned for {sample.tile_id}"
                    )
                compressed_boundary: bytes | None = None
                if self.target_mode is TargetMode.FOREGROUND_BOUNDARY:
                    if sample.label_path is None:
                        raise ValueError(
                            f"Sample {sample.tile_id} is missing 'labels' GeoJSON "
                            "required for target_mode='foreground_boundary'"
                        )
                    if image.crs is None:
                        raise ValueError(f"Image {sample.image_path} has no CRS")
                    geometries = read_projected_footprints(sample.label_path, image.crs)
                    boundary_mask = rasterize_boundary_target_from_geometries(
                        geometries,
                        height=int(image.shape[0]),
                        width=int(image.shape[1]),
                        transform=image.transform,
                        valid=image.dataset_mask() > 0,
                        boundary_width_px=self.boundary_width_px,
                        contact_gap_px=self.contact_gap_px,
                    )
                    compressed_boundary = zlib.compress(
                        boundary_mask.tobytes(), level=1
                    )
                return (int(image.shape[0]), int(image.shape[1])), compressed_boundary

        if len(self.samples) <= 4:
            inspected = [_validate_sample_alignment(sample) for sample in self.samples]
        else:
            workers = max(1, min(16, (os.cpu_count() or 4) * 4, len(self.samples)))
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="canopy-verify",
            ) as executor:
                inspected = list(executor.map(_validate_sample_alignment, self.samples))

        for shape, compressed_boundary in inspected:
            if self.resolution is None:
                self.resolution = shape
            elif shape != self.resolution:
                raise ValueError(
                    "All samples in a split must share one image resolution"
                )
            if compressed_boundary is not None:
                self._boundary_targets_compressed.append(compressed_boundary)

    def _resolve_sample(
        self, entry: dict[str, object], *, default_aoi: str = "unknown"
    ) -> _Sample:
        """Resolve manifest-relative image and mask paths safely.

        Args:
            entry: Manifest record containing tile ID and relative file paths.
            default_aoi: Fallback AOI identifier when the sample omits ``aoi``.

        Returns:
            Paths to the sample's image and rasterized mask plus AOI label.

        Raises:
            ValueError: If required paths are missing or resolve outside the snapshot.
        """
        try:
            tile_id = str(entry["tile_id"])
            image = entry["image"]
            mask = entry["mask"]
            if not isinstance(image, str) or not isinstance(mask, str):
                raise TypeError("Image and mask paths must be strings")
            image_path = (self.root / image).resolve(strict=True)
            mask_path = (self.root / mask).resolve(strict=True)
            raw_labels = entry.get("labels")
            label_path: Path | None = None
            if isinstance(raw_labels, str) and raw_labels.strip():
                candidate_label = (self.root / raw_labels).resolve(strict=True)
                if not candidate_label.is_relative_to(self.root):
                    raise ValueError(
                        f"Sample label path must stay inside snapshot: {tile_id}"
                    )
                label_path = candidate_label
            raw_aoi = entry.get("aoi")
            aoi = (
                raw_aoi.strip()
                if isinstance(raw_aoi, str) and raw_aoi.strip()
                else default_aoi
            )
        except (KeyError, OSError, TypeError) as error:
            raise ValueError(
                f"Invalid sample entry in {self.root / 'manifest.json'}"
            ) from error
        if not image_path.is_relative_to(self.root) or not mask_path.is_relative_to(
            self.root
        ):
            raise ValueError(f"Sample paths must stay inside snapshot: {tile_id}")
        return _Sample(tile_id, image_path, mask_path, label_path=label_path, aoi=aoi)

    def __len__(self) -> int:
        """Return the number of paired samples in the selected split.

        Returns:
            Number of image/mask pairs indexed by this dataset.
        """
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, str]:
        """Load an image, target mask, valid-pixel mask, and tile ID.

        Args:
            index: Position of the sample in this split.

        Returns:
            Image tensor, binary target tensor, validity tensor, and stable tile ID.
        """
        sample = self.samples[index]
        with rasterio.open(sample.image_path) as image_source:
            image_array = image_source.read([1, 2, 3]).astype(np.float32)
            observed = image_source.dataset_mask() > 0
        with rasterio.open(sample.mask_path) as mask_source:
            mask_array = mask_source.read(1)
        image = torch.from_numpy(image_array / self.image_scale)
        fg_target = torch.from_numpy((mask_array == 1).astype(np.float32))[None, ...]
        if self.target_mode is TargetMode.FOREGROUND_BOUNDARY:
            raw_boundary = np.frombuffer(
                zlib.decompress(self._boundary_targets_compressed[index]),
                dtype=np.uint8,
            ).reshape(mask_array.shape)
            bnd_target = torch.from_numpy((raw_boundary == 1).astype(np.float32))[
                None, ...
            ]
            target = torch.cat((fg_target, bnd_target), dim=0)
        else:
            target = fg_target
        valid = torch.from_numpy(((mask_array != 255) & observed).astype(np.float32))[
            None, ...
        ]
        if self.augment:
            image, target, valid = apply_sample_augmentations(
                image, target, valid, self.augmentation
            )
        return image, target, valid, sample.tile_id


def build_data_loader(
    dataset: SpaceNetDataset,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
) -> torch.utils.data.DataLoader[tuple[Tensor, Tensor, Tensor, list[str]]]:
    """Create a loader with seeded worker initialization and optional shuffling.

    Args:
        dataset: Manifest-backed split to iterate over.
        batch_size: Number of complete images in each batch.
        num_workers: Number of worker processes used to load samples.
        shuffle: Whether to reshuffle sample order each epoch.
        generator: Generator controlling shuffle order and worker seeds.
        pin_memory: Whether to pin host tensors for accelerator transfers.
        persistent_workers: Keep worker processes alive across epochs when
            ``num_workers > 0``.
        prefetch_factor: Number of batches loaded in advance by each worker
            when ``num_workers > 0`` (``None`` uses PyTorch's default).

    Returns:
        A PyTorch data loader that collates image, target, validity, and tile IDs.
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_data_worker if num_workers else None,
        generator=generator,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )


def seed_data_worker(worker_id: int) -> None:
    """Seed Python and NumPy random generators inside a data-loader worker.

    Args:
        worker_id: Worker index assigned by the data loader.
    """
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
