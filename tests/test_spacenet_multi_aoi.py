"""Offline tests for SpaceNetAOI enum, multi-AOI preparation, and async downloads."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from canopy.cli import build_parser
from canopy.data import spacenet_download
from canopy.data.spacenet2 import prepare_spacenet2_from_raw
from canopy.data.spacenet_download import (
    RemoteObject,
    _download_object_sync,
    _KeepAliveHTTPSPool,
    _parse_list_objects_v2,
    download_spacenet2_aois_async,
    extract_smoke_fixture,
)
from canopy.data.spacenet_tiles import (
    RawDataSource,
    SpaceNetAOI,
    SpaceNetPreparationError,
    parse_spacenet_aoi,
    resolve_raw_aoi_directories,
)
from canopy.resources import HostResources, ResourceGuardError
from canopy.training.config import load_experiment_config
from workflows.backends.local import LocalBackend

SMOKE_ARCHIVE = (
    Path(__file__).parent / "fixtures" / "spacenet2" / "paris-tiny" / "smoke-data.zip"
)


def _write_synthetic_aoi_tiles(
    raw_dir: Path,
    aoi: SpaceNetAOI,
    *,
    base_lon: float,
    base_lat: float,
    count: int = 4,
) -> None:
    """Create minimal EPSG:4326 GeoTIFF + GeoJSON pairs separated by ~2 km blocks."""
    images_dir = raw_dir / aoi.value / "PS-RGB"
    labels_dir = raw_dir / aoi.value / "geojson_buildings"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    pixel_deg = 0.0001
    for index in range(count):
        lon = base_lon + index * 0.03
        lat = base_lat + (index % 2) * 0.02
        image_path = (
            images_dir / f"SN2_buildings_train_{aoi.value}_PS-RGB_img{index + 1}.tif"
        )
        label_path = (
            labels_dir
            / f"SN2_buildings_train_{aoi.value}_geojson_buildings_img{index + 1}.geojson"
        )
        transform = from_origin(lon, lat + 16 * pixel_deg, pixel_deg, pixel_deg)
        with rasterio.open(
            image_path,
            "w",
            driver="GTiff",
            height=16,
            width=16,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(np.full((3, 16, 16), 120, dtype=np.uint8))

        poly = [
            [lon + 2 * pixel_deg, lat + 2 * pixel_deg],
            [lon + 8 * pixel_deg, lat + 2 * pixel_deg],
            [lon + 8 * pixel_deg, lat + 8 * pixel_deg],
            [lon + 2 * pixel_deg, lat + 8 * pixel_deg],
            [lon + 2 * pixel_deg, lat + 2 * pixel_deg],
        ]
        label_path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"id": index},
                            "geometry": {"type": "Polygon", "coordinates": [poly]},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )


def test_parse_spacenet_aoi_validates_official_aois() -> None:
    """Accept canonical/case-insensitive SpaceNet 2 AOIs and reject unknown ones."""
    assert parse_spacenet_aoi("AOI_2_Vegas") is SpaceNetAOI.VEGAS
    assert parse_spacenet_aoi("aoi_3_paris") is SpaceNetAOI.PARIS
    assert parse_spacenet_aoi("AOI_4_Shanghai") is SpaceNetAOI.SHANGHAI
    assert parse_spacenet_aoi("AOI_5_Khartoum") is SpaceNetAOI.KHARTOUM

    with pytest.raises(SpaceNetPreparationError, match="Unsupported SpaceNet 2 AOI"):
        parse_spacenet_aoi("AOI_9_London")
    with pytest.raises(SpaceNetPreparationError, match="Invalid AOI"):
        parse_spacenet_aoi("paris-tiny")


def test_resolve_raw_aoi_directories_fails_fast_when_missing(tmp_path: Path) -> None:
    """Fail with an actionable message when raw AOI directories are absent or incomplete."""
    with pytest.raises(SpaceNetPreparationError, match="canopy-workflow download"):
        resolve_raw_aoi_directories(tmp_path, SpaceNetAOI.VEGAS)

    incomplete = tmp_path / "AOI_2_Vegas"
    (incomplete / "PS-RGB").mkdir(parents=True)
    with pytest.raises(SpaceNetPreparationError, match="incomplete"):
        resolve_raw_aoi_directories(tmp_path, SpaceNetAOI.VEGAS)


def test_multi_aoi_preparation_preserves_per_aoi_utm_splits_and_previews(
    tmp_path: Path,
) -> None:
    """Combine Paris and Vegas into one manifest with independent local UTM splits."""
    raw_dir = tmp_path / "raw"
    _write_synthetic_aoi_tiles(
        raw_dir, SpaceNetAOI.PARIS, base_lon=2.30, base_lat=48.80, count=4
    )
    _write_synthetic_aoi_tiles(
        raw_dir, SpaceNetAOI.VEGAS, base_lon=-115.20, base_lat=36.10, count=4
    )

    output_dir = tmp_path / "prepared" / "paris-vegas"
    manifest = prepare_spacenet2_from_raw(
        raw_dir=raw_dir,
        output_dir=output_dir,
        aois=[SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS],
        block_size_m=1000.0,
        max_tiles=6,
    )

    assert manifest["aois"] == ["AOI_3_Paris", "AOI_2_Vegas"]
    assert manifest["split_crs_by_aoi"] == {
        "AOI_3_Paris": "EPSG:32631",
        "AOI_2_Vegas": "EPSG:32611",
    }
    assert len(manifest["samples"]) == 6
    paris_samples = [s for s in manifest["samples"] if s["aoi"] == "AOI_3_Paris"]
    vegas_samples = [s for s in manifest["samples"] if s["aoi"] == "AOI_2_Vegas"]
    assert len(paris_samples) == 3
    assert len(vegas_samples) == 3
    assert {s["split"] for s in paris_samples} == {"train", "validation", "test"}
    assert {s["split"] for s in vegas_samples} == {"train", "validation", "test"}
    assert all(s["spatial_group"].startswith("AOI_3_Paris:") for s in paris_samples)
    assert all(s["spatial_group"].startswith("AOI_2_Vegas:") for s in vegas_samples)

    split_maps = manifest["visualisations"]["split_maps"]
    split_maps_sat = manifest["visualisations"]["split_maps_satellite"]
    assert set(split_maps) == {"AOI_3_Paris", "AOI_2_Vegas"}
    for rel_path in [*split_maps.values(), *split_maps_sat.values()]:
        assert (output_dir / rel_path).is_file()
    assert (output_dir / manifest["visualisations"]["label_gallery"]).is_file()


def test_multi_aoi_preparation_fails_fast_if_any_requested_aoi_missing(
    tmp_path: Path,
) -> None:
    """Do not create output_dir or process Paris if Vegas is missing from raw_dir."""
    raw_dir = tmp_path / "raw"
    _write_synthetic_aoi_tiles(
        raw_dir, SpaceNetAOI.PARIS, base_lon=2.30, base_lat=48.80, count=4
    )
    output_dir = tmp_path / "prepared" / "paris-vegas"

    with pytest.raises(SpaceNetPreparationError, match="AOI_2_Vegas"):
        prepare_spacenet2_from_raw(
            raw_dir=raw_dir,
            output_dir=output_dir,
            aois=[SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS],
        )
    assert not output_dir.exists()


def test_parse_list_objects_v2_handles_pagination_and_directories() -> None:
    """Parse S3 XML pages, skip folder markers, and expose continuation tokens."""
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>true</IsTruncated>
      <NextContinuationToken>tok-2</NextContinuationToken>
      <Contents>
        <Key>spacenet/SN2_buildings/train/AOI_3_Paris/PS-RGB/</Key>
        <Size>0</Size>
      </Contents>
      <Contents>
        <Key>spacenet/SN2_buildings/train/AOI_3_Paris/PS-RGB/img1.tif</Key>
        <Size>42</Size>
      </Contents>
    </ListBucketResult>"""
    objects, next_token = _parse_list_objects_v2(
        xml,
        aoi=SpaceNetAOI.PARIS,
        aoi_prefix="spacenet/SN2_buildings/train/AOI_3_Paris/",
    )
    assert next_token == "tok-2"
    assert objects == [
        RemoteObject(
            aoi=SpaceNetAOI.PARIS,
            key="spacenet/SN2_buildings/train/AOI_3_Paris/PS-RGB/img1.tif",
            size=42,
            relative_path=Path("PS-RGB/img1.tif"),
        )
    ]


def test_parse_list_objects_v2_rejects_parent_escaping_keys() -> None:
    """Reject S3 object keys containing parent traversal segments."""
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <Contents>
        <Key>spacenet/SN2_buildings/train/AOI_3_Paris/PS-RGB/../../../outside.tif</Key>
        <Size>42</Size>
      </Contents>
    </ListBucketResult>"""
    with pytest.raises(SpaceNetPreparationError, match="Unsafe remote object key"):
        _parse_list_objects_v2(
            xml,
            aoi=SpaceNetAOI.PARIS,
            aoi_prefix="spacenet/SN2_buildings/train/AOI_3_Paris/",
        )


def test_download_object_sync_rejects_truncated_response(tmp_path: Path) -> None:
    """Raise retryable TimeoutError and remove temp file when fewer bytes arrive."""

    class TruncatedResponse:
        status = 200
        will_close = True

        def __init__(self) -> None:
            self._chunks = [b"abc"]

        def read(self, _size: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    class FakeConnection:
        def request(self, *_args: object, **_kwargs: object) -> None:
            pass

        def getresponse(self) -> TruncatedResponse:
            return TruncatedResponse()

        def close(self) -> None:
            pass

    pool = _KeepAliveHTTPSPool("example.com", timeout=5.0)
    pool.release(FakeConnection())  # type: ignore[arg-type]
    destination = tmp_path / "img1.tif"
    remote = RemoteObject(SpaceNetAOI.PARIS, "k1", 10, Path("PS-RGB/img1.tif"))

    with pytest.raises(TimeoutError, match="Incomplete download"):
        _download_object_sync(pool, remote, destination)

    assert not destination.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_async_downloader_runs_multi_aoi_concurrently_with_skip_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrently sync multiple AOIs, retry listing & download errors, and skip matches."""
    raw_dir = tmp_path / "raw"
    existing = raw_dir / "AOI_3_Paris" / "PS-RGB" / "img1.tif"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"1234")

    list_attempts: dict[str, int] = {}
    download_attempts: dict[str, int] = {}

    def fake_fetch_listing(pool, *, prefix: str, continuation_token: str | None = None):
        del pool, continuation_token
        list_attempts[prefix] = list_attempts.get(prefix, 0) + 1
        if "AOI_2_Vegas/PS-RGB/" in prefix and list_attempts[prefix] == 1:
            raise TimeoutError("transient 503 on listing")
        if "AOI_3_Paris/PS-RGB/" in prefix:
            entries = (
                "<Contents>"
                "<Key>spacenet/SN2_buildings/train/AOI_3_Paris/PS-RGB/img1.tif</Key>"
                "<Size>4</Size>"
                "</Contents>"
            )
        elif "AOI_3_Paris/geojson_buildings/" in prefix:
            entries = (
                "<Contents>"
                "<Key>spacenet/SN2_buildings/train/AOI_3_Paris/geojson_buildings/img1.geojson</Key>"
                "<Size>5</Size>"
                "</Contents>"
            )
        elif "AOI_2_Vegas/PS-RGB/" in prefix:
            entries = (
                "<Contents>"
                "<Key>spacenet/SN2_buildings/train/AOI_2_Vegas/PS-RGB/img2.tif</Key>"
                "<Size>6</Size>"
                "</Contents>"
            )
        else:
            entries = ""
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            "<IsTruncated>false</IsTruncated>"
            f"{entries}</ListBucketResult>"
        ).encode()

    def fake_download(
        pool, remote: RemoteObject, destination: Path, *, cancel_event=None
    ) -> int:
        del pool, cancel_event
        download_attempts[remote.key] = download_attempts.get(remote.key, 0) + 1
        if remote.key.endswith("img2.tif") and download_attempts[remote.key] == 1:
            raise TimeoutError("transient network hiccup")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = b"x" * remote.size
        destination.write_bytes(payload)
        return len(payload)

    monkeypatch.setattr(spacenet_download, "_fetch_s3_listing_page", fake_fetch_listing)
    monkeypatch.setattr(spacenet_download, "_download_object_sync", fake_download)
    monkeypatch.setattr(spacenet_download, "RETRY_BASE_DELAY_SECONDS", 0.001)

    summary = asyncio.run(
        download_spacenet2_aois_async(
            [SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS],
            raw_dir,
            max_concurrency=4,
            retries=2,
        )
    )
    assert summary.aois == (SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS)
    assert summary.skipped_files == 1
    assert summary.downloaded_files == 2
    assert summary.downloaded_bytes == 11
    assert list_attempts["spacenet/SN2_buildings/train/AOI_2_Vegas/PS-RGB/"] == 2
    assert (
        download_attempts["spacenet/SN2_buildings/train/AOI_2_Vegas/PS-RGB/img2.tif"]
        == 2
    )
    assert (raw_dir / "AOI_2_Vegas" / "PS-RGB" / "img2.tif").read_bytes() == b"xxxxxx"


def test_async_downloader_enforces_disk_resource_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block huge local downloads when host free disk space is too low."""
    size_bytes = 5 * 1024**3
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<IsTruncated>false</IsTruncated>"
        "<Contents>"
        "<Key>spacenet/SN2_buildings/train/AOI_3_Paris/PS-RGB/big.tif</Key>"
        f"<Size>{size_bytes}</Size>"
        "</Contents></ListBucketResult>"
    ).encode()
    monkeypatch.setattr(
        spacenet_download,
        "_fetch_s3_listing_page",
        lambda pool, *, prefix, continuation_token=None: (
            xml
            if "PS-RGB" in prefix
            else b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated></ListBucketResult>'
        ),
    )
    monkeypatch.setattr(
        "canopy.resources.detect_host_resources",
        lambda **kwargs: HostResources(
            cpu_count=2, available_ram_gib=1.6, free_disk_gib=2.0
        ),
    )

    with pytest.raises(ResourceGuardError, match="--allow-heavy-local"):
        asyncio.run(
            download_spacenet2_aois_async([SpaceNetAOI.PARIS], tmp_path / "raw")
        )


def test_local_backend_rejects_reusing_summary_only_snapshot(tmp_path: Path) -> None:
    """Refuse local reuse if manifest.json exists without local image/mask files."""
    prepared_dir = tmp_path / "prepared"
    summary_dir = prepared_dir / "paris-full-1km"
    summary_dir.mkdir(parents=True)
    (summary_dir / "manifest.json").write_text(
        json.dumps(
            {
                "snapshot_id": "summary-only-123",
                "aoi": "AOI_3_Paris",
                "preparation": {"spatial_split": {"block_size_m": 1000.0}},
                "samples": [
                    {
                        "tile_id": "AOI_3_Paris_img1",
                        "split": "train",
                        "image": "images/AOI_3_Paris_img1.tif",
                        "mask": "masks/AOI_3_Paris_img1.tif",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    backend = LocalBackend(runs_dir=tmp_path / "runs")
    with pytest.raises(SpaceNetPreparationError, match="missing local image/mask"):
        backend.prepare_dataset(
            dataset_name="paris-full-1km",
            aois=(SpaceNetAOI.PARIS,),
            raw_source=RawDataSource.SPACENET_S3,
            raw_dir=tmp_path / "raw",
            prepared_dir=prepared_dir,
            block_size_m=1000.0,
            validation_fraction=0.15,
            test_fraction=0.15,
            seed=42,
            max_tiles=None,
            reuse_existing=True,
        )


def test_extract_smoke_fixture_is_idempotent(tmp_path: Path) -> None:
    """Extract smoke-data.zip into data/raw/paris-tiny and skip on second run."""
    raw_dir = tmp_path / "raw"
    first = extract_smoke_fixture(raw_dir, archive_path=SMOKE_ARCHIVE)
    assert first.downloaded_files == 8
    assert first.skipped_files == 0
    assert (raw_dir / "paris-tiny" / "PS-RGB").is_dir()

    second = extract_smoke_fixture(raw_dir, archive_path=SMOKE_ARCHIVE)
    assert second.downloaded_files == 0
    assert second.skipped_files == 8


def test_experiment_config_validates_dataset_aois_and_cli_uses_raw_dir(
    tmp_path: Path,
) -> None:
    """Validate dataset.aois in TOML and prepare from data/raw via CLI --config."""
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        (
            Path(__file__).parents[1]
            / "configs"
            / "experiments"
            / "spacenet2-unet-smoke.toml"
        )
        .read_text(encoding="utf-8")
        .replace('aois = ["AOI_3_Paris"]', 'aois = ["AOI_9_Mars"]'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported SpaceNet 2 AOI"):
        load_experiment_config(bad_toml)

    raw_dir = tmp_path / "raw"
    extract_smoke_fixture(raw_dir, archive_path=SMOKE_ARCHIVE)
    output_dir = tmp_path / "prepared" / "smoke"
    parser = build_parser()
    args = parser.parse_args(
        [
            "prepare-spacenet2",
            "--config",
            str(
                Path(__file__).parents[1]
                / "configs"
                / "experiments"
                / "spacenet2-unet-smoke.toml"
            ),
            "--raw-dir",
            str(raw_dir),
            "--output-dir",
            str(output_dir),
        ]
    )
    assert args.handler(args) == 0
    assert (output_dir / "manifest.json").is_file()


def test_preparation_skips_degenerate_clip_geometries_and_subpixel_slivers(
    tmp_path: Path,
) -> None:
    """Skip zero-area Point/LineString clipping artifacts and sub-pixel edge slivers."""
    raw_dir = tmp_path / "raw"
    _write_synthetic_aoi_tiles(
        raw_dir, SpaceNetAOI.VEGAS, base_lon=-115.20, base_lat=36.10, count=4
    )
    labels_dir = raw_dir / "AOI_2_Vegas" / "geojson_buildings"
    img1_label = (
        labels_dir / "SN2_buildings_train_AOI_2_Vegas_geojson_buildings_img1.geojson"
    )
    payload = json.loads(img1_label.read_text(encoding="utf-8"))
    poly_feature = payload["features"][0]
    payload["features"].extend(
        [
            {
                "type": "Feature",
                "properties": {"id": "clip-point"},
                "geometry": {"type": "Point", "coordinates": [-115.20, 36.10, 0.0]},
            },
            {
                "type": "Feature",
                "properties": {"id": "clip-line"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-115.20, 36.10], [-115.1999, 36.10]],
                },
            },
            {
                "type": "Feature",
                "properties": {"id": "clip-gc"},
                "geometry": {
                    "type": "GeometryCollection",
                    "geometries": [
                        {"type": "Point", "coordinates": [-115.20, 36.10]},
                        poly_feature["geometry"],
                    ],
                },
            },
        ]
    )
    img1_label.write_text(json.dumps(payload), encoding="utf-8")

    # Replace img2's polygon with an in-bounds sub-pixel edge sliver (valid CRS, 0 rasterized px).
    img2_label = (
        labels_dir / "SN2_buildings_train_AOI_2_Vegas_geojson_buildings_img2.geojson"
    )
    lon2, lat2 = -115.20 + 0.03, 36.10 + 0.02
    tiny = 1e-6
    img2_label.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "sliver"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [lon2, lat2],
                                    [lon2 + tiny, lat2],
                                    [lon2 + tiny, lat2 + tiny],
                                    [lon2, lat2 + tiny],
                                    [lon2, lat2],
                                ]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "prepared" / "vegas-degenerate"
    manifest = prepare_spacenet2_from_raw(
        raw_dir=raw_dir,
        output_dir=output_dir,
        aois=[SpaceNetAOI.VEGAS],
        block_size_m=1000.0,
    )
    by_id = {sample["tile_id"]: sample for sample in manifest["samples"]}
    assert by_id["AOI_2_Vegas_img1"]["annotation_count"] == 2
    assert by_id["AOI_2_Vegas_img1"]["building_pixels"] > 0
    assert by_id["AOI_2_Vegas_img2"]["annotation_count"] == 1
    assert by_id["AOI_2_Vegas_img2"]["building_pixels"] == 0

    # Truly out-of-bounds / misprojected polygons must still fail fast.
    bad_raw = tmp_path / "bad-raw"
    _write_synthetic_aoi_tiles(
        bad_raw, SpaceNetAOI.VEGAS, base_lon=-115.20, base_lat=36.10, count=4
    )
    bad_label = (
        bad_raw
        / "AOI_2_Vegas"
        / "geojson_buildings"
        / "SN2_buildings_train_AOI_2_Vegas_geojson_buildings_img1.geojson"
    )
    bad_label.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "wrong-crs"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [10.0, 10.0],
                                    [10.01, 10.0],
                                    [10.01, 10.01],
                                    [10.0, 10.01],
                                    [10.0, 10.0],
                                ]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SpaceNetPreparationError, match="no valid pixels"):
        prepare_spacenet2_from_raw(
            raw_dir=bad_raw,
            output_dir=tmp_path / "prepared" / "vegas-bad",
            aois=[SpaceNetAOI.VEGAS],
            block_size_m=1000.0,
        )

    # A MultiPolygon whose disjoint parts lie outside opposite sides of the tile
    # (so its combined bounding box straddles the tile) must also fail fast.
    straddle_raw = tmp_path / "straddle-raw"
    _write_synthetic_aoi_tiles(
        straddle_raw, SpaceNetAOI.VEGAS, base_lon=-115.20, base_lat=36.10, count=4
    )
    straddle_label = (
        straddle_raw
        / "AOI_2_Vegas"
        / "geojson_buildings"
        / "SN2_buildings_train_AOI_2_Vegas_geojson_buildings_img1.geojson"
    )
    straddle_label.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "straddling-multipolygon"},
                        "geometry": {
                            "type": "MultiPolygon",
                            "coordinates": [
                                [
                                    [
                                        [-115.21, 36.10],
                                        [-115.205, 36.10],
                                        [-115.205, 36.101],
                                        [-115.21, 36.101],
                                        [-115.21, 36.10],
                                    ]
                                ],
                                [
                                    [
                                        [-115.19, 36.10],
                                        [-115.185, 36.10],
                                        [-115.185, 36.101],
                                        [-115.19, 36.101],
                                        [-115.19, 36.10],
                                    ]
                                ],
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SpaceNetPreparationError, match="no valid pixels"):
        prepare_spacenet2_from_raw(
            raw_dir=straddle_raw,
            output_dir=tmp_path / "prepared" / "vegas-straddle",
            aois=[SpaceNetAOI.VEGAS],
            block_size_m=1000.0,
        )
