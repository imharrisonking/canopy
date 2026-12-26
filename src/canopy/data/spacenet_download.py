"""Scalable asyncio SpaceNet 2 public-S3 HTTPS downloader and smoke extractor."""

from __future__ import annotations

import asyncio
import concurrent.futures
import http.client
import logging
import os
import queue
import tempfile
import threading
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from canopy.data.spacenet_tiles import (
    SMOKE_FIXTURE_DIR_NAME,
    SpaceNetAOI,
    SpaceNetPreparationError,
    parse_spacenet_aoi,
)
from canopy.resources import check_local_download_resources

SPACENET_S3_HOST = "spacenet-dataset.s3.amazonaws.com"
SPACENET_S3_PREFIX = "spacenet/SN2_buildings"
SPACENET_S3_XML_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SPACENET_RAW_SUBDIRS = ("PS-RGB", "geojson_buildings")
DEFAULT_SOURCE_SPLIT = "train"
DEFAULT_DOWNLOAD_CONCURRENCY = 32
DEFAULT_DOWNLOAD_RETRIES = 3
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
RETRY_BASE_DELAY_SECONDS = 0.5
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteObject:
    """One public SpaceNet 2 object to download from S3 over HTTPS.

    Attributes:
        aoi: SpaceNet 2 AOI owning this object.
        key: Full S3 object key relative to the bucket root.
        size: Content length in bytes reported by S3 listing.
        relative_path: Destination path relative to ``<raw_dir>/<AOI>/``.
    """

    aoi: SpaceNetAOI
    key: str
    size: int
    relative_path: Path


@dataclass(frozen=True)
class RawDownloadSummary:
    """Result summary for a raw SpaceNet 2 download or smoke-fixture extraction.

    Attributes:
        aois: Requested SpaceNet 2 AOIs processed.
        raw_dir: Root raw directory where AOI folders were written.
        downloaded_files: Count of files newly fetched or extracted.
        skipped_files: Count of files already present with matching size.
        downloaded_bytes: Total bytes written for newly fetched/extracted files.
    """

    aois: tuple[SpaceNetAOI, ...]
    raw_dir: Path
    downloaded_files: int
    skipped_files: int
    downloaded_bytes: int


class _KeepAliveHTTPSPool:
    """Bounded thread-safe pool of persistent ``HTTPSConnection`` instances.

    Reuses TLS connections across thousands of SpaceNet 2 tiles while letting
    an ``asyncio.Semaphore`` bound total in-flight requests across all AOIs.
    """

    def __init__(self, host: str, *, timeout: float) -> None:
        """Initialize an empty keep-alive connection pool for ``host``.

        Args:
            host: Target HTTPS hostname.
            timeout: Per-socket connection and read timeout in seconds.
        """
        self._host = host
        self._timeout = timeout
        self._pool: queue.LifoQueue[http.client.HTTPSConnection] = queue.LifoQueue()

    def acquire(self) -> http.client.HTTPSConnection:
        """Pop an idle connection from the pool or open a fresh HTTPS connection."""
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            return http.client.HTTPSConnection(self._host, timeout=self._timeout)

    def release(self, connection: http.client.HTTPSConnection) -> None:
        """Return a healthy keep-alive connection to the pool."""
        self._pool.put(connection)

    def discard(self, connection: http.client.HTTPSConnection) -> None:
        """Close and drop a broken or closed connection."""
        try:
            connection.close()
        except OSError:
            pass

    def close_all(self) -> None:
        """Close every pooled connection when the download batch completes."""
        while True:
            try:
                connection = self._pool.get_nowait()
            except queue.Empty:
                return
            self.discard(connection)


def _validate_relative_object_path(relative_str: str, *, key: str) -> Path:
    """Reject absolute or parent-escaping object keys before constructing paths."""
    posix_path = PurePosixPath(relative_str)
    if (
        posix_path.is_absolute()
        or ".." in posix_path.parts
        or any(part in {"", "."} for part in posix_path.parts)
    ):
        raise SpaceNetPreparationError(
            f"Unsafe remote object key escapes raw AOI directory: {key!r}"
        )
    return Path(*posix_path.parts)


def _resolve_contained_destination(aoi_root: Path, remote: RemoteObject) -> Path:
    """Resolve destination path and verify it stays strictly inside ``aoi_root``."""
    if remote.relative_path.is_absolute() or ".." in remote.relative_path.parts:
        raise SpaceNetPreparationError(
            f"Unsafe remote object path escapes {aoi_root}: {remote.key!r}"
        )
    resolved_root = aoi_root.resolve()
    destination = (resolved_root / remote.relative_path).resolve()
    if not destination.is_relative_to(resolved_root) or destination == resolved_root:
        raise SpaceNetPreparationError(
            f"Remote object path escapes {resolved_root}: {remote.key!r}"
        )
    return destination


def _parse_list_objects_v2(
    xml_bytes: bytes,
    *,
    aoi: SpaceNetAOI,
    aoi_prefix: str,
) -> tuple[list[RemoteObject], str | None]:
    """Parse one S3 ListObjectsV2 XML page into ``RemoteObject`` entries."""
    root = ET.fromstring(xml_bytes)
    objects: list[RemoteObject] = []
    for entry in root.findall("s3:Contents", SPACENET_S3_XML_NS):
        key = entry.findtext("s3:Key", "", SPACENET_S3_XML_NS)
        size_text = entry.findtext("s3:Size", "0", SPACENET_S3_XML_NS)
        if not key or key.endswith("/"):
            continue
        if not key.startswith(aoi_prefix):
            continue
        relative_str = key.removeprefix(aoi_prefix).lstrip("/")
        if not relative_str:
            continue
        relative_path = _validate_relative_object_path(relative_str, key=key)
        objects.append(
            RemoteObject(
                aoi=aoi,
                key=key,
                size=int(size_text),
                relative_path=relative_path,
            )
        )
    is_truncated = (
        root.findtext("s3:IsTruncated", "false", SPACENET_S3_XML_NS).lower() == "true"
    )
    next_token = (
        root.findtext("s3:NextContinuationToken", None, SPACENET_S3_XML_NS)
        if is_truncated
        else None
    )
    return objects, next_token


def _fetch_s3_listing_page(
    pool: _KeepAliveHTTPSPool,
    *,
    prefix: str,
    continuation_token: str | None = None,
) -> bytes:
    """Fetch one S3 ListObjectsV2 XML page over a pooled HTTPS connection."""
    params: dict[str, str] = {"list-type": "2", "prefix": prefix}
    if continuation_token is not None:
        params["continuation-token"] = continuation_token
    query = urllib.parse.urlencode(params)
    path = f"/?{query}"
    connection = pool.acquire()
    try:
        connection.request("GET", path, headers={"Connection": "keep-alive"})
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            status = response.status
            pool.discard(connection)
            error = RuntimeError(
                f"SpaceNet S3 listing failed with HTTP {status} for prefix {prefix!r}"
            )
            if status in RETRYABLE_HTTP_STATUSES:
                raise TimeoutError(str(error)) from error
            raise error
        if response.will_close:
            pool.discard(connection)
        else:
            pool.release(connection)
        return body
    except Exception:
        pool.discard(connection)
        raise


def _list_aoi_objects_sync(
    pool: _KeepAliveHTTPSPool,
    aoi: SpaceNetAOI,
    *,
    source_split: str,
    subdirs: Sequence[str],
) -> list[RemoteObject]:
    """List all remote objects for one AOI across the selected product subfolders."""
    aoi_prefix = f"{SPACENET_S3_PREFIX}/{source_split}/{aoi.value}/"
    discovered: list[RemoteObject] = []
    for subdir in subdirs:
        prefix = f"{aoi_prefix}{subdir}/"
        token: str | None = None
        while True:
            xml_bytes = _fetch_s3_listing_page(
                pool, prefix=prefix, continuation_token=token
            )
            page_objects, token = _parse_list_objects_v2(
                xml_bytes, aoi=aoi, aoi_prefix=aoi_prefix
            )
            discovered.extend(page_objects)
            if token is None:
                break
    return discovered


async def _fetch_listing_page_with_retries(
    loop: asyncio.AbstractEventLoop,
    executor: concurrent.futures.ThreadPoolExecutor,
    pool: _KeepAliveHTTPSPool,
    *,
    prefix: str,
    continuation_token: str | None,
    retries: int,
    cancel_event: threading.Event,
) -> bytes:
    """Fetch one S3 listing page with exponential backoff on transient failures."""
    attempt = 0
    while True:
        if cancel_event.is_set():
            raise asyncio.CancelledError
        attempt += 1
        try:
            return await loop.run_in_executor(
                executor,
                lambda: _fetch_s3_listing_page(
                    pool, prefix=prefix, continuation_token=continuation_token
                ),
            )
        except OSError, TimeoutError, http.client.HTTPException:
            if attempt > retries or cancel_event.is_set():
                raise
            delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            await asyncio.sleep(delay)


async def _list_aoi_objects_async(
    loop: asyncio.AbstractEventLoop,
    executor: concurrent.futures.ThreadPoolExecutor,
    pool: _KeepAliveHTTPSPool,
    aoi: SpaceNetAOI,
    *,
    source_split: str,
    subdirs: Sequence[str],
    retries: int,
    cancel_event: threading.Event,
) -> list[RemoteObject]:
    """List all remote objects for one AOI, retrying transient listing page errors."""
    aoi_prefix = f"{SPACENET_S3_PREFIX}/{source_split}/{aoi.value}/"
    discovered: list[RemoteObject] = []
    for subdir in subdirs:
        prefix = f"{aoi_prefix}{subdir}/"
        token: str | None = None
        while True:
            xml_bytes = await _fetch_listing_page_with_retries(
                loop,
                executor,
                pool,
                prefix=prefix,
                continuation_token=token,
                retries=retries,
                cancel_event=cancel_event,
            )
            page_objects, token = _parse_list_objects_v2(
                xml_bytes, aoi=aoi, aoi_prefix=aoi_prefix
            )
            discovered.extend(page_objects)
            if token is None:
                break
    return discovered


def _download_object_sync(
    pool: _KeepAliveHTTPSPool,
    remote: RemoteObject,
    destination: Path,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Stream one object to a unique temp file, verify byte count, and atomically rename."""
    if cancel_event is not None and cancel_event.is_set():
        return 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded_path = "/" + urllib.parse.quote(remote.key, safe="/")
    connection = pool.acquire()
    part_path: Path | None = None
    bytes_written = 0
    try:
        connection.request("GET", encoded_path, headers={"Connection": "keep-alive"})
        response = connection.getresponse()
        if response.status != 200:
            response.read()
            status = response.status
            pool.discard(connection)
            error = RuntimeError(f"HTTP {status} fetching {remote.key}")
            if status in RETRYABLE_HTTP_STATUSES:
                raise TimeoutError(str(error)) from error
            raise error
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".part",
            dir=destination.parent,
            delete=False,
        ) as stream:
            part_path = Path(stream.name)
            while chunk := response.read(DOWNLOAD_CHUNK_SIZE):
                if cancel_event is not None and cancel_event.is_set():
                    pool.discard(connection)
                    stream.close()
                    part_path.unlink(missing_ok=True)
                    return 0
                stream.write(chunk)
                bytes_written += len(chunk)
        if bytes_written != remote.size:
            pool.discard(connection)
            raise TimeoutError(
                f"Incomplete download for {remote.key}: expected {remote.size} "
                f"bytes, received {bytes_written}"
            )
        if response.will_close:
            pool.discard(connection)
        else:
            pool.release(connection)
        if cancel_event is not None and cancel_event.is_set():
            part_path.unlink(missing_ok=True)
            return 0
        os.replace(part_path, destination)
        part_path = None
        return bytes_written
    except Exception:
        pool.discard(connection)
        if part_path is not None:
            part_path.unlink(missing_ok=True)
        raise


async def _download_with_retries(
    loop: asyncio.AbstractEventLoop,
    executor: concurrent.futures.ThreadPoolExecutor,
    semaphore: asyncio.Semaphore,
    pool: _KeepAliveHTTPSPool,
    remote: RemoteObject,
    destination: Path,
    *,
    retries: int,
    cancel_event: threading.Event,
) -> int:
    """Download one remote object under the shared concurrency semaphore with backoff."""
    async with semaphore:
        attempt = 0
        while True:
            if cancel_event.is_set():
                raise asyncio.CancelledError
            attempt += 1
            try:
                return await loop.run_in_executor(
                    executor,
                    lambda: _download_object_sync(
                        pool, remote, destination, cancel_event=cancel_event
                    ),
                )
            except OSError, TimeoutError, http.client.HTTPException:
                if attempt > retries or cancel_event.is_set():
                    raise
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                await asyncio.sleep(delay)


async def download_spacenet2_aois_async(
    aois: Sequence[SpaceNetAOI | str],
    raw_dir: Path,
    *,
    source_split: str = DEFAULT_SOURCE_SPLIT,
    subdirs: Sequence[str] = SPACENET_RAW_SUBDIRS,
    host: str = SPACENET_S3_HOST,
    max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    retries: int = DEFAULT_DOWNLOAD_RETRIES,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    allow_heavy_local: bool = False,
) -> RawDownloadSummary:
    """Concurrently download raw SpaceNet 2 AOIs from public S3 HTTPS via ``asyncio``.

    Lists all requested AOIs concurrently (with retries), verifies host free
    disk space before writing, skips files already present with matching byte
    sizes, validates every destination stays inside the AOI folder, verifies
    exact downloaded byte sizes before atomic rename, and streams remaining
    objects across all AOIs through a single bounded concurrency pool with
    keep-alive HTTPS connections.

    Args:
        aois: One or more official SpaceNet 2 AOI identifiers.
        raw_dir: Root directory where ``<AOI>/PS-RGB`` and ``<AOI>/geojson_buildings``
            are populated.
        source_split: SpaceNet S3 split prefix (normally ``train``).
        subdirs: Product subdirectories to sync under each AOI.
        host: Public S3 HTTPS hostname.
        max_concurrency: Maximum concurrent in-flight file downloads across all AOIs.
        retries: Retry attempts per listing page or file on transient errors.
        timeout: Per-request socket timeout in seconds.
        allow_heavy_local: Bypass the local free-disk resource guard.

    Returns:
        Summary of downloaded and skipped file counts and total written bytes.

    Raises:
        SpaceNetPreparationError: If no AOIs are given, an AOI is invalid, a
            remote path escapes its AOI directory, or an AOI listing is empty.
        ResourceGuardError: If free disk space is below the required safety margin.
    """
    if not aois:
        raise SpaceNetPreparationError("At least one SpaceNet 2 AOI must be specified")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least one")
    if retries < 0:
        raise ValueError("retries must be non-negative")

    normalized_aois = tuple(dict.fromkeys(parse_spacenet_aoi(aoi) for aoi in aois))
    resolved_raw_dir = raw_dir.resolve()
    pool = _KeepAliveHTTPSPool(host, timeout=timeout)
    cancel_event = threading.Event()
    loop = asyncio.get_running_loop()
    worker_count = max(max_concurrency, len(normalized_aois))
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix="canopy-s3"
    )

    try:
        logger.info(
            "Listing SpaceNet 2 objects from https://%s for AOIs: %s",
            host,
            ", ".join(aoi.value for aoi in normalized_aois),
        )
        list_tasks: dict[SpaceNetAOI, asyncio.Task[list[RemoteObject]]] = {}
        try:
            async with asyncio.TaskGroup() as group:
                for aoi in normalized_aois:
                    list_tasks[aoi] = group.create_task(
                        _list_aoi_objects_async(
                            loop,
                            executor,
                            pool,
                            aoi,
                            source_split=source_split,
                            subdirs=subdirs,
                            retries=retries,
                            cancel_event=cancel_event,
                        )
                    )
        except BaseException:
            cancel_event.set()
            raise

        pending: list[tuple[RemoteObject, Path]] = []
        skipped_files = 0
        for aoi in normalized_aois:
            objects = list_tasks[aoi].result()
            if not objects:
                raise SpaceNetPreparationError(
                    f"No SpaceNet 2 objects found for {aoi.value} under "
                    f"https://{host}/{SPACENET_S3_PREFIX}/{source_split}/{aoi.value}/"
                )
            aoi_root = (resolved_raw_dir / aoi.value).resolve()
            for remote in objects:
                destination = _resolve_contained_destination(aoi_root, remote)
                if destination.is_file() and destination.stat().st_size == remote.size:
                    skipped_files += 1
                else:
                    pending.append((remote, destination))

        pending_bytes = sum(remote.size for remote, _ in pending)
        check_local_download_resources(
            download_bytes=pending_bytes,
            target_dir=resolved_raw_dir,
            allow_heavy_local=allow_heavy_local,
        )

        if not pending:
            logger.info(
                "All %d raw files already present under %s; skipping download",
                skipped_files,
                resolved_raw_dir,
            )
            return RawDownloadSummary(
                aois=normalized_aois,
                raw_dir=resolved_raw_dir,
                downloaded_files=0,
                skipped_files=skipped_files,
                downloaded_bytes=0,
            )

        logger.info(
            "Downloading %d files (%.2f GiB, %d skipped) with concurrency=%d",
            len(pending),
            pending_bytes / (1024**3),
            skipped_files,
            max_concurrency,
        )
        semaphore = asyncio.Semaphore(max_concurrency)
        download_tasks: list[asyncio.Task[int]] = []
        try:
            async with asyncio.TaskGroup() as group:
                for remote, destination in pending:
                    download_tasks.append(
                        group.create_task(
                            _download_with_retries(
                                loop,
                                executor,
                                semaphore,
                                pool,
                                remote,
                                destination,
                                retries=retries,
                                cancel_event=cancel_event,
                            )
                        )
                    )
        except BaseException:
            cancel_event.set()
            raise

        downloaded_bytes = sum(task.result() for task in download_tasks)
        logger.info(
            "Downloaded %d files (%.2f MiB) into %s",
            len(download_tasks),
            downloaded_bytes / (1024**2),
            resolved_raw_dir,
        )
        return RawDownloadSummary(
            aois=normalized_aois,
            raw_dir=resolved_raw_dir,
            downloaded_files=len(download_tasks),
            skipped_files=skipped_files,
            downloaded_bytes=downloaded_bytes,
        )
    finally:
        cancel_event.set()
        executor.shutdown(wait=True, cancel_futures=True)
        pool.close_all()


def download_spacenet2_aois(
    aois: Sequence[SpaceNetAOI | str],
    raw_dir: Path,
    *,
    source_split: str = DEFAULT_SOURCE_SPLIT,
    subdirs: Sequence[str] = SPACENET_RAW_SUBDIRS,
    host: str = SPACENET_S3_HOST,
    max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    retries: int = DEFAULT_DOWNLOAD_RETRIES,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    allow_heavy_local: bool = False,
) -> RawDownloadSummary:
    """Synchronous entry point wrapping ``download_spacenet2_aois_async``."""
    return asyncio.run(
        download_spacenet2_aois_async(
            aois,
            raw_dir,
            source_split=source_split,
            subdirs=subdirs,
            host=host,
            max_concurrency=max_concurrency,
            retries=retries,
            timeout=timeout,
            allow_heavy_local=allow_heavy_local,
        )
    )


def extract_smoke_fixture(
    raw_dir: Path,
    *,
    archive_path: Path,
) -> RawDownloadSummary:
    """Safely extract the committed 4-tile Paris smoke fixture into ``<raw_dir>/paris-tiny``.

    Skips files already extracted with matching byte sizes. Rejects zip members
    whose resolved path would escape the target directory.

    Args:
        raw_dir: Root raw directory where ``paris-tiny/`` will be created.
        archive_path: Path to ``smoke-data.zip``.

    Returns:
        Summary of extracted and skipped files.

    Raises:
        SpaceNetPreparationError: If the archive is missing or contains unsafe paths.
    """
    resolved_archive = archive_path.resolve()
    if not resolved_archive.is_file():
        raise SpaceNetPreparationError(
            f"Smoke fixture archive not found: {resolved_archive}"
        )
    target_root = (raw_dir.resolve() / SMOKE_FIXTURE_DIR_NAME).resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    extracted_files = 0
    skipped_files = 0
    extracted_bytes = 0
    with ZipFile(resolved_archive) as archive:
        for member in archive.infolist():
            destination = (target_root / member.filename).resolve()
            if not destination.is_relative_to(target_root):
                raise SpaceNetPreparationError(
                    f"Unsafe archive member path in {resolved_archive}: {member.filename!r}"
                )
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            if destination.is_file() and destination.stat().st_size == member.file_size:
                skipped_files += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source_stream, destination.open("wb") as out:
                while chunk := source_stream.read(DOWNLOAD_CHUNK_SIZE):
                    out.write(chunk)
                    extracted_bytes += len(chunk)
            extracted_files += 1

    return RawDownloadSummary(
        aois=(SpaceNetAOI.PARIS,),
        raw_dir=raw_dir.resolve(),
        downloaded_files=extracted_files,
        skipped_files=skipped_files,
        downloaded_bytes=extracted_bytes,
    )
