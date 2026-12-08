"""Dataset adapters: upstream pins plus text recreation for one source.

An adapter declares the upstream files it needs and, given verified local
copies, returns a resolver that recreates every restricted text column named
in an artifact manifest. Identifiers, labels, splits and candidate order always
come from the manifest; adapters only supply text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from specter3.datasets.download import FileSpec, fetch, fetch_many
from specter3.datasets.manifest import ArtifactManifest


@dataclass(frozen=True)
class UpstreamFile:
    """A pinned upstream input.

    ``user_supplied`` files (for example licensed UMLS archives) have no public
    URL; the user passes them with ``--source <key>=<path>``.
    """

    key: str
    filename: str
    sha256: str | None
    url: str | None = None
    size: int | None = None
    user_supplied: bool = False
    description: str = ""
    license: str = ""
    # Cap on parallel downloads when this file comes from a rate-limited service.
    max_workers: int | None = None
    # Form body when the service takes the request by POST.
    post_data: str | None = None
    # Content check for files without a pinned checksum (see FileSpec.check).
    check: Callable[[Path], None] | None = field(default=None, compare=False, repr=False)
    # Checksum-verified fallback copies (see FileSpec.mirrors).
    mirrors: tuple[str, ...] = ()
    # How a user obtains a ``user_supplied`` file; printed when it is missing.
    instructions: str = ""
    # Page where the user must request access before the file can be downloaded
    # (a gated Hugging Face dataset). ``list`` names it.
    access_url: str = ""

    def spec(self) -> FileSpec:
        return FileSpec(
            url=self.url or "",
            filename=self.filename,
            sha256=self.sha256,
            size=self.size,
            post_data=self.post_data,
            check=self.check,
            mirrors=self.mirrors,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "filename": self.filename,
            "sha256": self.sha256,
            "url": self.url,
            "size": self.size,
            "user_supplied": self.user_supplied,
            "license": self.license,
            "mirrors": list(self.mirrors),
        }


FetchFiles = Callable[[list["UpstreamFile"]], dict[str, Path]]


class TextResolver(Protocol):
    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        """Recreate a restricted query_records column for one manifest row."""

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        """Recreate a restricted document column for one manifest row."""


class Adapter(ABC):
    name: str
    datasets: tuple[str, ...]
    upstream_files: tuple[UpstreamFile, ...] = ()
    # True when the upstream is a live service without snapshots (e.g. NCBI
    # EFetch): records can change after publication, so drift is expected and
    # reported rather than treated as a publishing error.
    live_upstream: bool = False
    # True when drift is routine enough that ``pull`` writes the rows that still
    # match (as with --allow-partial) unless the user passes --exact. Mesh: most
    # of its text comes from live PubMed records, which NCBI revises daily, and
    # no durable public snapshot exists to pin instead.
    partial_by_default: bool = False
    # True when the published text cannot be recreated from public sources and
    # the release instead ships hashes of upstream-derived text (see
    # ``derived_texts``). The reconstruction then differs from the internal
    # artifact, which ``release_notes`` must say.
    derived_text: bool = False
    release_notes: tuple[str, ...] = ()

    @abstractmethod
    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> TextResolver:
        """Parse the verified upstream files for one artifact.

        ``files`` holds ``upstream_files`` by key plus ``extra_files`` by
        filename.
        """

    def access_pages(self, part: str) -> tuple[str, ...]:
        """Pages where the user must request access before ``part`` can be rebuilt.

        The default is the ``access_url`` of every fixed upstream file; adapters
        whose gated files depend on the part (``extra_files``) override it.
        """
        return tuple(dict.fromkeys(f.access_url for f in self.upstream_files if f.access_url))

    def extra_files(
        self,
        manifest: ArtifactManifest,
        query_rows: list[dict[str, Any]],
        document_rows: list[dict[str, Any]],
    ) -> list[UpstreamFile]:
        """Per-artifact files named by the manifest, e.g. individual papers."""
        return []

    def references(
        self,
        fetch: FetchFiles,
        dataset: str,
        query_rows: list[dict[str, Any]],
        document_rows: list[dict[str, Any]],
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Publish time only: manifest-only reference columns for the source rows.

        Returns ``{"query_records": {column: {row_id: value}}, "documents":
        {column: {doc_id: value}}}``. The rows still hold the restricted text, so
        an adapter can pick the upstream record whose rendering matches.
        ``fetch`` downloads upstream files and returns their paths by key.
        """
        return {}

    def public_id(self, value: str) -> str:
        """Publish time only: the shipped form of a copied value (ids, sources).

        Lets an adapter strip text embedded in ids. Must be deterministic and
        keep keys unique; the default ships values unchanged.
        """
        return value

    def derived_texts(
        self,
        fetch: FetchFiles,
        dataset: str,
        query_rows: list[dict[str, Any]],
        document_rows: list[dict[str, Any]],
        references: Mapping[str, Mapping[str, Mapping[str, Any]]],
    ) -> dict[str, dict[str, dict[str, str | None]]]:
        """Publish time only, for ``derived_text`` adapters: replacement text.

        Returns ``{"query_records" | "documents": {column: {key: text}}}`` with
        an entry for every row of each listed column.
        """
        raise NotImplementedError


class UpstreamReferenceError(ValueError):
    pass


def match_reference(text: str, locators: list[Any], render) -> Any:
    """Return the first locator whose rendering equals ``text`` exactly."""
    for locator in locators:
        if render(locator) == text:
            return locator
    raise UpstreamReferenceError(
        f"no upstream record renders to this text (tried {len(locators)} locators: {locators[:3]})"
    )


_REGISTRY: dict[str, Adapter] = {}
BUILTIN_MODULES = tuple(
    f"specter3.datasets.adapters.{name}"
    for name in (
        "belb",
        "gsrm",
        "healthver",
        "lrbench",
        "mesh",
        "nfcorpus",
        "patenteb",
        "scidocs",
        "trec_biogen",
        "trec_covid",
    )
)


def fetch_upstream(
    upstreams: list[UpstreamFile],
    directory: Path,
    overrides: Mapping[str, Path] | None = None,
    *,
    workers: int = 8,
) -> dict[str, Path]:
    """Fetch upstream files into ``directory``; returns paths by key."""
    overrides = overrides or {}
    workers = (
        min(workers, adapter_workers) if (adapter_workers := _workers_cap(upstreams)) else workers
    )
    paths = {
        upstream.key: fetch(upstream.spec(), directory, override=overrides[upstream.key])
        for upstream in upstreams
        if upstream.key in overrides
    }
    remote = [upstream for upstream in upstreams if upstream.key not in paths]
    fetched = fetch_many([upstream.spec() for upstream in remote], directory, workers=workers)
    paths.update({upstream.key: fetched[upstream.filename] for upstream in remote})
    return paths


def _workers_cap(upstreams: list[UpstreamFile]) -> int | None:
    caps = [upstream.max_workers for upstream in upstreams if upstream.max_workers]
    return min(caps) if caps else None


def load_builtin_adapters() -> None:
    import importlib

    for module in BUILTIN_MODULES:
        importlib.import_module(module)


def register(adapter: Adapter) -> Adapter:
    _REGISTRY[adapter.name] = adapter
    return adapter


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def get_adapter(name: str) -> Adapter | None:
    return _REGISTRY.get(name)


def registered() -> dict[str, Adapter]:
    return dict(_REGISTRY)
