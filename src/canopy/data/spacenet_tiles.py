"""SpaceNet image and label pairing and tile records."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rasterio.crs import CRS
from rasterio.transform import Affine

SMOKE_FIXTURE_DIR_NAME = "paris-tiny"
_IMAGE_DIR_CANDIDATES = ("PS-RGB", "RGB-PanSharpen")
_LABEL_DIR_CANDIDATES = ("geojson_buildings", "geojson/buildings")

_AOI_PATTERN = re.compile(r"AOI[_-](\d+)[_-]([A-Za-z]+)", re.IGNORECASE)
_IMAGE_PATTERN = re.compile(r"img[_-]?(\d+)", re.IGNORECASE)
_RGB_PRODUCTS = {
    "ps-rgb": {"ps-rgb", "rgb-pansharpen"},
    "rgb-pansharpen": {"ps-rgb", "rgb-pansharpen"},
}


class SpaceNetAOI(StrEnum):
    """Official SpaceNet 2 Building Detection v2 Areas of Interest."""

    VEGAS = "AOI_2_Vegas"
    PARIS = "AOI_3_Paris"
    SHANGHAI = "AOI_4_Shanghai"
    KHARTOUM = "AOI_5_Khartoum"


class RawDataSource(StrEnum):
    """Origin used to populate raw SpaceNet 2 files before preparation."""

    SPACENET_S3 = "spacenet-s3"
    SMOKE_FIXTURE = "smoke-fixture"


@dataclass(frozen=True)
class TileSource:
    """An imagery tile paired with its per-tile GeoJSON label.

    Attributes:
        tile_id: Stable AOI and image-index identifier used for pairing.
        image_path: Path to the source RGB GeoTIFF.
        label_path: Path to the matching source GeoJSON.
    """

    tile_id: str
    image_path: Path
    label_path: Path


@dataclass(frozen=True)
class TileMetadata:
    """Georeferencing and split-group information read from one tile.

    Attributes:
        source: Paired input paths and stable tile identifier.
        crs: Coordinate reference system used by the source image.
        transform: Affine transform mapping pixels to source coordinates.
        width: Source image width in pixels.
        height: Source image height in pixels.
        split_crs: Projected metre-based CRS used to assign spatial blocks.
        bounds_m: Source image bounds transformed to the split CRS.
        cell: Integer grid coordinates of the assigned spatial block.
        cell_bounds: Spatial block bounds in the split CRS.
    """

    source: TileSource
    crs: CRS
    transform: Affine
    width: int
    height: int
    split_crs: CRS
    bounds_m: tuple[float, float, float, float]
    cell: tuple[int, int]
    cell_bounds: tuple[float, float, float, float]


class SpaceNetPreparationError(ValueError):
    """Raised when inputs cannot form a safe, aligned dataset snapshot."""


def canonical_aoi(value: str) -> str:
    """Normalize an AOI name to the canonical SpaceNet form.

    Args:
        value: AOI name or filename fragment containing its number and name.

    Returns:
        A normalized identifier such as ``AOI_3_Paris``.

    Raises:
        SpaceNetPreparationError: If the value does not contain a valid AOI.
    """
    match = _AOI_PATTERN.search(value)
    if not match:
        raise SpaceNetPreparationError(
            f"Invalid AOI {value!r}; expected a value such as AOI_3_Paris"
        )
    return f"AOI_{match.group(1)}_{match.group(2).title()}"


def parse_spacenet_aoi(value: str | SpaceNetAOI) -> SpaceNetAOI:
    """Validate and normalize an AOI string into a ``SpaceNetAOI`` enum member.

    Args:
        value: Official SpaceNet 2 AOI identifier (case-insensitive).

    Returns:
        Matching ``SpaceNetAOI`` member.

    Raises:
        SpaceNetPreparationError: If ``value`` is not one of the four official
            SpaceNet 2 AOIs.
    """
    if isinstance(value, SpaceNetAOI):
        return value
    normalized = canonical_aoi(value)
    try:
        return SpaceNetAOI(normalized)
    except ValueError as error:
        valid = ", ".join(member.value for member in SpaceNetAOI)
        raise SpaceNetPreparationError(
            f"Unsupported SpaceNet 2 AOI {value!r}; valid AOIs are: {valid}"
        ) from error


def resolve_raw_aoi_directories(
    raw_dir: Path,
    aoi: SpaceNetAOI,
    *,
    raw_source: RawDataSource = RawDataSource.SPACENET_S3,
) -> tuple[Path, Path]:
    """Locate the imagery and GeoJSON directories for one raw AOI, failing fast if absent.

    Looks under ``<raw_dir>/<AOI>/`` for standard SpaceNet 2 AOIs, or
    ``<raw_dir>/paris-tiny/`` when ``raw_source`` is ``RawDataSource.SMOKE_FIXTURE``.

    Args:
        raw_dir: Parent directory holding raw SpaceNet 2 AOI folders.
        aoi: Validated SpaceNet 2 AOI to locate.
        raw_source: Whether raw files come from SpaceNet S3 or the smoke fixture.

    Returns:
        A ``(images_dir, labels_dir)`` pair pointing to existing directories.

    Raises:
        SpaceNetPreparationError: If the AOI folder or its imagery/label
            subdirectories are missing.
    """
    subdir_name = (
        SMOKE_FIXTURE_DIR_NAME
        if raw_source is RawDataSource.SMOKE_FIXTURE
        else aoi.value
    )
    aoi_root = raw_dir / subdir_name
    if not aoi_root.is_dir():
        raise SpaceNetPreparationError(
            f"Raw data for {aoi.value} is missing at {aoi_root}. "
            "Run the manual `canopy-workflow download <experiment>` command "
            f"(or extract/download the raw files into {aoi_root}) before preparing the dataset."
        )
    images_dir = next(
        (
            aoi_root / name
            for name in _IMAGE_DIR_CANDIDATES
            if (aoi_root / name).is_dir()
        ),
        None,
    )
    labels_dir = next(
        (
            aoi_root / name
            for name in _LABEL_DIR_CANDIDATES
            if (aoi_root / name).is_dir()
        ),
        None,
    )
    if images_dir is None or labels_dir is None:
        missing_parts: list[str] = []
        if images_dir is None:
            missing_parts.append("imagery (PS-RGB/ or RGB-PanSharpen/)")
        if labels_dir is None:
            missing_parts.append("labels (geojson_buildings/ or geojson/buildings/)")
        raise SpaceNetPreparationError(
            f"Raw directory {aoi_root} for {aoi.value} is incomplete; missing "
            f"{' and '.join(missing_parts)}. Re-run `canopy-workflow download <experiment>` "
            "to populate the raw AOI directory."
        )
    return images_dir, labels_dir


def tile_id_from_name(path: Path) -> str:
    """Extract a stable AOI and image-index ID from a SpaceNet filename.

    Args:
        path: Image or label path whose name contains an AOI and image index.

    Returns:
        A canonical identifier such as ``AOI_3_Paris_img1``.

    Raises:
        SpaceNetPreparationError: If the filename lacks an AOI or image index.
    """
    aoi_match = _AOI_PATTERN.search(path.stem)
    image_match = _IMAGE_PATTERN.search(path.stem)
    if aoi_match is None or image_match is None:
        raise SpaceNetPreparationError(
            f"Cannot find both AOI and img index in {path.name!r}; expected a SpaceNet 2 name such as RGB-PanSharpen_AOI_3_Paris_img1.tif"
        )
    return (
        f"AOI_{aoi_match.group(1)}_{aoi_match.group(2).title()}_"
        f"img{int(image_match.group(1))}"
    )


def _image_matches_product(path: Path, product: str) -> bool:
    """Check whether an image filename matches the requested RGB product.

    Recognized aliases allow ``PS-RGB`` and ``RGB-PanSharpen`` to refer to
    the same SpaceNet product.

    Args:
        path: Candidate imagery path.
        product: Requested product name.

    Returns:
        Whether the path name contains the product or one of its aliases.
    """
    aliases = _RGB_PRODUCTS.get(product.lower(), {product.lower()})
    name = path.stem.lower()
    return any(alias in name for alias in aliases)


def find_tile_pairs(
    images_dir: Path,
    labels_dir: Path,
    aoi: str,
    image_product: str,
) -> list[TileSource]:
    """Pair imagery and GeoJSON labels for one AOI and RGB product.

    Search recursively below both input directories and identify files by
    their AOI and image index. Ambiguous pairs and imagery without labels fail
    rather than silently producing incomplete samples.

    Args:
        images_dir: Root directory containing source GeoTIFFs.
        labels_dir: Root directory containing source building annotations.
        aoi: AOI name used to filter both input collections.
        image_product: RGB product name used to filter source imagery.

    Returns:
        Paired sources sorted by their stable tile identifiers.

    Raises:
        SpaceNetPreparationError: If no imagery is found, a match is ambiguous,
            or a selected image has no corresponding label.
    """
    wanted_aoi = canonical_aoi(aoi)
    labels_by_id: dict[str, Path] = {}
    for label_path in sorted(labels_dir.rglob("*.geojson")):
        label_aoi = _AOI_PATTERN.search(label_path.stem)
        if label_aoi is None:
            continue
        if canonical_aoi(label_path.stem) != wanted_aoi:
            continue
        tile_id = tile_id_from_name(label_path)
        if tile_id in labels_by_id:
            raise SpaceNetPreparationError(
                f"Multiple GeoJSON labels match {tile_id}: {labels_by_id[tile_id]} and {label_path}"
            )
        labels_by_id[tile_id] = label_path

    images_by_id: dict[str, Path] = {}
    for image_path in sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ):
        image_aoi = _AOI_PATTERN.search(image_path.stem)
        if image_aoi is None or canonical_aoi(image_path.stem) != wanted_aoi:
            continue
        if not _image_matches_product(image_path, image_product):
            continue
        tile_id = tile_id_from_name(image_path)
        if tile_id in images_by_id:
            raise SpaceNetPreparationError(
                f"Multiple imagery files match {tile_id}; point --images-dir at one RGB product directory"
            )
        images_by_id[tile_id] = image_path

    if not images_by_id:
        raise SpaceNetPreparationError(
            f"No {image_product} GeoTIFF images for {wanted_aoi} found under {images_dir}"
        )

    missing = sorted(images_by_id.keys() - labels_by_id.keys())
    if missing:
        preview = ", ".join(missing[:5])
        more = " ..." if len(missing) > 5 else ""
        raise SpaceNetPreparationError(
            f"Missing GeoJSON labels for {len(missing)} imagery tiles: {preview}{more}"
        )

    return [
        TileSource(tile_id, image_path, labels_by_id[tile_id])
        for tile_id, image_path in sorted(images_by_id.items())
    ]
