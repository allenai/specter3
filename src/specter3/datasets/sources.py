"""Where a release lives, and fetching its files into the cache.

``--release`` accepts:

- ``<owner>/<name>@<revision>`` or ``hf://datasets/<owner>/<name>[@<revision>]``:
  a Hugging Face dataset repository at a tag, branch or commit. Private
  repositories use the token from ``HF_TOKEN`` or from ``hf auth login``
  (``huggingface-cli login`` in older versions of ``huggingface_hub``).
- a local directory, a ``file://`` URL or an ``http(s)://`` prefix.
- an ``s3://`` prefix, mirrored with the AWS CLI (for sharing inside an
  organization that already has bucket access).

Every file a release lists is fetched once into the cache and checked against
the release manifest's sha256 and size; a verified cached copy is reused
without network access.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import urllib.parse
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from specter3.datasets.download import DownloadError, FileSpec, fetch, join_url, verify
from specter3.datasets.manifest import RELEASE_INDEX, ReleaseIndex
from specter3.datasets.release import RELEASE_MANIFEST, Release, ReleaseError, Split

_HUB = re.compile(
    r"^(?:hf://(?:datasets/)?)?(?P<repo>[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)(?:@(?P<revision>\S+))?$"
)
DEFAULT_REVISION = "main"
LOGIN_HINT = (
    "if the repository is private, log in with an account that has access "
    "(`hf auth login`, or set HF_TOKEN)"
)


class Source(ABC):
    """A release location."""

    location: str

    @abstractmethod
    def fetch(self, path: str, sha256: str | None = None, size: int | None = None) -> Path:
        """Return a verified local copy of the release file at ``path``."""

    @abstractmethod
    def fetch_index(self, name: str) -> Path:
        """Fetch a top-level index file afresh (indexes carry no checksum)."""


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class UrlSource(Source):
    """A local directory or URL prefix (``file://``, ``http(s)://``)."""

    def __init__(self, base: str, cache: Path, location: str | None = None):
        self.base = base
        self.location = location or base
        self.directory = cache / "releases" / _cache_key(self.location)

    def fetch(self, path: str, sha256: str | None = None, size: int | None = None) -> Path:
        spec = FileSpec(url=join_url(self.base, path), filename=path, sha256=sha256, size=size)
        return fetch(spec, self.directory, quiet=True)

    def fetch_index(self, name: str) -> Path:
        target = self.directory / name
        if target.exists():
            target.unlink()
        return fetch(
            FileSpec(url=join_url(self.base, name), filename=name), self.directory, quiet=True
        )


def hf_hub_download(**kwargs: Any) -> str:
    """``huggingface_hub.hf_hub_download``, imported only when a Hub release is used."""
    try:
        from huggingface_hub import hf_hub_download as download
    except ImportError as error:  # pragma: no cover - huggingface_hub is a dependency
        raise ReleaseError(
            'a Hugging Face release needs huggingface_hub: pip install "specter3[datasets]"'
        ) from error
    return download(**kwargs)


def _hub_error(repo_id: str, revision: str, path: str, error: Exception) -> Exception:
    """Turn a huggingface_hub error into a message a user can act on."""
    try:
        from huggingface_hub.utils import (
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except ImportError:  # pragma: no cover
        return DownloadError(f"{repo_id}@{revision}/{path}: {error}")
    where = f"{repo_id}@{revision}"
    if isinstance(error, GatedRepoError):
        return ReleaseError(
            f"{where}: access to this repository must be requested on huggingface.co"
        )
    if isinstance(error, RepositoryNotFoundError):
        return ReleaseError(f"dataset repository {repo_id} not found; {LOGIN_HINT}")
    if isinstance(error, RevisionNotFoundError):
        return ReleaseError(f"{repo_id} has no version {revision!r}")
    if isinstance(error, LocalEntryNotFoundError):
        return DownloadError(
            f"{where}/{path}: cannot reach huggingface.co and no cached copy; rerun to resume"
        )
    if isinstance(error, EntryNotFoundError):
        return DownloadError(f"{where} has no file {path}")
    if isinstance(error, HfHubHTTPError):
        return DownloadError(f"{where}/{path}: {error}; rerun to resume")
    return error


class HubSource(Source):
    """A Hugging Face dataset repository at one revision."""

    def __init__(self, repo_id: str, revision: str, cache: Path):
        self.repo_id = repo_id
        self.revision = revision
        self.location = f"{repo_id}@{revision}"
        safe_revision = re.sub(r"[^\w.-]", "_", revision)
        self.directory = cache / "hub" / repo_id.replace("/", "--") / safe_revision

    def _download(self, path: str, **extra: Any) -> Path:
        try:
            local = hf_hub_download(
                repo_id=self.repo_id,
                filename=path,
                repo_type="dataset",
                revision=self.revision,
                local_dir=self.directory,
                **extra,
            )
        except Exception as error:  # noqa: BLE001 - mapped to a user-facing error
            mapped = _hub_error(self.repo_id, self.revision, path, error)
            if mapped is error:
                raise
            raise mapped from error
        return Path(local)

    def fetch(self, path: str, sha256: str | None = None, size: int | None = None) -> Path:
        spec = FileSpec(
            url=f"hf://datasets/{self.location}/{path}", filename=path, sha256=sha256, size=size
        )
        target = self.directory / path
        if target.exists() and sha256 is not None:
            try:
                verify(target, spec)
                return target
            except DownloadError:
                pass
        local = self._download(path)
        try:
            verify(local, spec)
        except DownloadError:
            # A stale local copy whose metadata still matched the Hub; fetch it again.
            local = self._download(path, force_download=True)
            verify(local, spec)
        return local

    def fetch_index(self, name: str) -> Path:
        return self._download(name)


def mirror_s3(location: str, cache: Path) -> Path:
    """Mirror an ``s3://`` release into the cache with the AWS CLI."""
    if shutil.which("aws") is None:
        raise ReleaseError(
            "an s3:// release needs the AWS CLI (`aws`) on PATH and read access to the bucket"
        )
    target = cache / "releases" / _cache_key(location) / "mirror"
    subprocess.run(
        ["aws", "s3", "sync", "--only-show-errors", location.rstrip("/"), str(target)], check=True
    )
    return target


def open_source(location: str, cache: Path) -> Source:
    """Resolve ``--release`` to a source; see the module docstring for the forms."""
    scheme = urllib.parse.urlparse(location).scheme
    if location.startswith("hf://"):
        match = _HUB.match(location)
        if not match:
            raise ReleaseError(f"{location!r} is not hf://datasets/<owner>/<name>[@<revision>]")
        return HubSource(match["repo"], match["revision"] or DEFAULT_REVISION, cache)
    if scheme in ("http", "https", "file"):
        return UrlSource(location, cache)
    if scheme == "s3":
        return UrlSource(str(mirror_s3(location, cache)), cache, location=location)
    local = Path(location).expanduser()
    if local.exists():
        return UrlSource(str(local), cache)
    match = _HUB.match(location)
    if match and match["revision"]:
        return HubSource(match["repo"], match["revision"], cache)
    raise ReleaseError(
        f"release {location!r} is not a local directory, a URL or <hf_repo>@<version> "
        "(for example allenai/<dataset>@<version>)"
    )


def open_release(source: Source) -> Release:
    """Read the release manifest, or a reconstruction-only ``release.json``."""
    errors = []
    for name in (RELEASE_MANIFEST, RELEASE_INDEX):
        try:
            path = source.fetch_index(name)
        except DownloadError as error:
            errors.append(str(error))
            continue
        try:
            payload = json.loads(path.read_text())
        except ValueError as error:
            raise ReleaseError(f"{source.location}/{name} is not valid JSON: {error}") from error
        if name == RELEASE_MANIFEST:
            return Release.from_json(payload)
        try:
            return Release.from_reconstruction_index(ReleaseIndex.from_json(payload))
        except (KeyError, TypeError, ValueError) as error:
            raise ReleaseError(f"{source.location}/{name}: {error}") from error
    detail = "\n".join(f"    {error}" for error in errors)
    raise ReleaseError(
        f"no release found at {source.location} ({RELEASE_MANIFEST} or {RELEASE_INDEX}):\n{detail}"
    )


def fetch_split(source: Source, split: Split, *, workers: int = 1) -> dict[str, Path]:
    """Fetch every file of one split; returns verified local paths by relative path."""

    def one(item: tuple[str, dict[str, Any]]) -> Path:
        relative, info = item
        return source.fetch(split.repo_path(relative), info.get("sha256"), info.get("size"))

    items = sorted(split.files.items())
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return dict(zip((relative for relative, _ in items), pool.map(one, items)))
