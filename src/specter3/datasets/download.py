"""Resumable, checksum-verified downloads into a reusable cache."""

from __future__ import annotations

import http.client
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from specter3.datasets.manifest import file_sha256

USER_AGENT = "specter3-datasets"
CHUNK_SIZE = 1 << 20


class DownloadError(RuntimeError):
    pass


class ChecksumMismatch(DownloadError):
    pass


class CorruptDownload(ChecksumMismatch):
    """A body that fails its content check, for services without fixed checksums."""


@dataclass(frozen=True)
class FileSpec:
    """One file to fetch. ``url`` may be http(s), file:// or a local path."""

    url: str
    filename: str
    sha256: str | None = None
    size: int | None = None
    # Form body for services that take long id lists by POST (no resume).
    post_data: str | None = None
    # Raises CorruptDownload on a bad body. Some services (NCBI E-utilities)
    # report errors inside a 200 response, mid-stream.
    check: Callable[[Path], None] | None = field(default=None, compare=False, repr=False)
    # Fallback copies tried in order when ``url`` fails; only for checksum-pinned
    # files, so a mirror can never change the bytes.
    mirrors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mirrors and self.sha256 is None:
            raise ValueError(f"{self.filename}: mirrors need a pinned sha256")


def wayback(url: str, timestamp: str) -> str:
    """The Internet Archive's original-bytes copy of ``url`` captured at ``timestamp``."""
    return f"https://web.archive.org/web/{timestamp}id_/{url}"


def software_heritage(sha256: str) -> str:
    """Software Heritage's content-addressed copy of a file (anonymous limit: 120 requests per hour)."""
    return f"https://archive.softwareheritage.org/api/1/content/sha256:{sha256}/raw/"


def _is_remote(url: str) -> bool:
    return urllib.parse.urlparse(url).scheme in ("http", "https")


HF_PREFIX = "hf://datasets/"


def hf_dataset_file(repo_id: str, revision: str, path: str) -> str:
    """A file of a Hugging Face dataset repository at a pinned revision.

    Fetched with ``huggingface_hub`` and the user's login (``hf auth login`` or
    ``HF_TOKEN``), so gated datasets work once the user accepted their terms.
    """
    return f"{HF_PREFIX}{repo_id}@{revision}/{path}"


def _download_hf(url: str, directory: Path) -> Path:
    # hf://datasets/<owner>/<name>@<revision>/<path>
    owner, _, rest = url[len(HF_PREFIX):].partition("/")
    name_and_revision, _, path = rest.partition("/")
    name, _, revision = name_and_revision.partition("@")
    repo_id = f"{owner}/{name}"
    if not (owner and name and revision and path):
        raise DownloadError(f"{url}: expected hf://datasets/<owner>/<name>@<revision>/<path>")
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
    except ImportError as error:  # pragma: no cover - a declared dependency
        raise DownloadError(f"{url}: huggingface_hub is not installed") from error
    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=path,
                repo_type="dataset",
                revision=revision,
                local_dir=directory,
            )
        )
    except GatedRepoError as error:
        raise DownloadError(
            f"{repo_id} is gated: accept its terms at https://huggingface.co/datasets/{repo_id} "
            "and log in with that account (`hf auth login`, or set HF_TOKEN)"
        ) from error
    except HfHubHTTPError as error:
        raise DownloadError(f"{url}: {error}; rerun to resume") from error


def _local_path(url: str) -> Path:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path))
    return Path(url)


# (path, size, mtime) -> sha256, so a large local file is hashed once per process.
_HASHED: dict[tuple[str, int, float], str] = {}
# (path, size, mtime, check) that passed a content check in this process.
_CHECKED: set[tuple[str, int, float, Callable[[Path], None]]] = set()


def verify(path: Path, spec: FileSpec) -> None:
    stat = path.stat()
    identity = (str(path.resolve()), stat.st_size, stat.st_mtime)
    if spec.size is not None and stat.st_size != spec.size:
        raise ChecksumMismatch(f"{path}: expected {spec.size} bytes, found {stat.st_size}")
    if spec.sha256 is not None:
        if identity not in _HASHED:
            _HASHED[identity] = file_sha256(path)
        if _HASHED[identity] != spec.sha256:
            raise ChecksumMismatch(
                f"{path}: expected sha256 {spec.sha256}, found {_HASHED[identity]}"
            )
    if spec.check is not None and (*identity, spec.check) not in _CHECKED:
        spec.check(path)
        _CHECKED.add((*identity, spec.check))


RETRY_STATUSES = {429, 500, 502, 503, 504}
# NCBI E-utilities answers some valid requests with a 400 under load; the same request then succeeds.
TRANSIENT_400_HOSTS = {"eutils.ncbi.nlm.nih.gov"}
TIMEOUT_SECONDS = 300
MAX_ATTEMPTS = 6


def _retryable(error: Exception, url: str) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        if error.code == 400:
            return urllib.parse.urlsplit(url).hostname in TRANSIENT_400_HOSTS
        return error.code in RETRY_STATUSES
    # Dropped connections, truncated or corrupt bodies and timeouts are transient.
    return isinstance(
        error,
        (
            urllib.error.URLError,
            http.client.HTTPException,
            ConnectionError,
            TimeoutError,
            CorruptDownload,
        ),
    )


def _download_http(
    url: str,
    partial: Path,
    post_data: str | None = None,
    check: Callable[[Path], None] | None = None,
) -> None:
    for attempt in range(MAX_ATTEMPTS):
        try:
            if post_data is not None and partial.exists():
                partial.unlink()
            _download_http_once(url, partial, post_data)
            if check is not None:
                check(partial)
            return
        except Exception as error:  # noqa: BLE001 - filtered by _retryable
            if not _retryable(error, url) or attempt == MAX_ATTEMPTS - 1:
                if isinstance(error, CorruptDownload):
                    partial.unlink(missing_ok=True)
                raise
            time.sleep(min(60, 2**attempt))


def _download_http_once(url: str, partial: Path, post_data: str | None = None) -> None:
    offset = partial.stat().st_size if partial.exists() else 0
    data = post_data.encode("utf-8") if post_data is not None else None
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        status = getattr(response, "status", 200)
        if offset and status != 206:
            # The server ignored the range request; start over.
            offset = 0
        mode = "ab" if offset else "wb"
        expected = response.headers.get("Content-Length")
        received = 0
        with partial.open(mode) as handle:
            while chunk := response.read(CHUNK_SIZE):
                handle.write(chunk)
                received += len(chunk)
        # Chunked reads return short data instead of raising when the server
        # drops the connection, so a short body is checked explicitly.
        if expected is not None and received < int(expected):
            raise http.client.IncompleteRead(b"", int(expected) - received)


def fetch(
    spec: FileSpec, directory: Path, *, override: Path | None = None, quiet: bool = False
) -> Path:
    """Return a verified local copy of ``spec`` inside ``directory``.

    A verified file already in the cache is reused. An ``override`` path is used
    in place of the URL but must still pass the checksum. Interrupted http(s)
    downloads resume from the ``.part`` file.
    """
    if override is not None:
        if not override.exists():
            raise DownloadError(f"local source {override} does not exist")
        verify(override, spec)
        return override
    target = directory / spec.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        try:
            verify(target, spec)
            return target
        except ChecksumMismatch:
            target.unlink()
    if spec.url.startswith(HF_PREFIX):
        local = _download_hf(spec.url, target.parent / ".hf")
        verify(local, spec)
        shutil.copyfile(local, target)
        return target
    if not _is_remote(spec.url):
        source = _local_path(spec.url)
        if not source.exists():
            raise DownloadError(f"{spec.url} does not exist")
        verify(source, spec)
        shutil.copyfile(source, target)
        return target
    partial = target.with_name(target.name + ".part")
    failures = []
    for number, url in enumerate((spec.url, *spec.mirrors)):
        if number:
            # A partial body from another source is not resumed.
            partial.unlink(missing_ok=True)
        if not quiet or number:
            print(f"downloading {url}", file=sys.stderr)
        try:
            _download_http(url, partial, spec.post_data if not number else None, spec.check)
            verify(partial, spec)
        except ChecksumMismatch as error:
            partial.unlink(missing_ok=True)
            failures.append(error)
            continue
        except (OSError, http.client.HTTPException) as error:
            failures.append(DownloadError(f"{url}: {error}"))
            continue
        partial.replace(target)
        return target
    if len(failures) == 1:
        error = failures[0]
        if isinstance(error, ChecksumMismatch):
            raise error
        raise DownloadError(f"{error}; rerun to resume") from error
    raise DownloadError(
        f"{spec.filename}: every source failed:\n" + "\n".join(f"    {error}" for error in failures)
    )


def fetch_many(specs: list[FileSpec], directory: Path, *, workers: int = 8) -> dict[str, Path]:
    """Fetch many small files in parallel; returns paths keyed by filename."""
    from concurrent.futures import ThreadPoolExecutor

    unique = {spec.filename: spec for spec in specs}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(lambda spec: fetch(spec, directory, quiet=True), unique.values()))
    return dict(zip(unique, paths))


def join_url(base: str, relative: str) -> str:
    if _is_remote(base) or base.startswith("file://"):
        return base.rstrip("/") + "/" + relative
    return str(Path(base) / relative)
