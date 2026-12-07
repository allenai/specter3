"""HealthVer: evidence-sentence relevance for COVID-19 health claims (Sarrouti et al.).

Upstream: the MultiVerS/LongChecker SciFact-format repack of HealthVer
(``data.tar.gz`` of 2022-01-24, md5 ``1af64219cf405b9428d558e0c3a92016``),
pinned by SHA-256 and size. Only ``data/healthver/corpus.jsonl`` and
``data/healthver/claims_{train,dev,test}.jsonl`` are read; the sentence
segmentation comes from this tarball, not from the original HealthVer CSVs.

The user supplies the archive (``--source longchecker_data=...``); this
package never downloads it. Its titles and abstracts come from CORD-19 and are
not in the original HealthVer release, so no other public source reproduces
the text.

Every id needed to find the text is in the manifest, so there is no reference
column:

- Query ``healthver:{split}:claim:{id}`` is the stripped ``claim`` of record
  ``id`` in ``claims_{split}.jsonl``.
- Document ``healthver:document:{doc_id}:snippet:{i}`` is abstract sentence
  ``i`` of corpus record ``doc_id``, rendered ``{title}\\n\\n{sentence}`` with
  both parts stripped.
"""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path
from typing import Any, Iterator, Mapping

from specter3.datasets.adapters import Adapter, UpstreamFile, register
from specter3.datasets.manifest import ArtifactManifest

LICENSE = (
    "Not stated in the upstream archive (HealthVer; see the HealthVer and MultiVerS repositories)"
)
MEMBER_PREFIX = "data/healthver/"
SPLITS = ("train", "dev", "test")
CLAIM_ID = re.compile(r"^healthver:(?P<split>train|dev|test):claim:(?P<claim>\d+)$")
SNIPPET_ID = re.compile(r"^healthver:document:(?P<document>\d+):snippet:(?P<sentence>\d+)$")

INSTRUCTIONS = """\
HealthVer is read from the MultiVerS processed-data archive, which this tool
does not download; get it yourself (one time, 3.6 MB):
  1. Download data.tar.gz as the MultiVerS project describes (its
     script/get_data.sh, linked from "Running inference" in the README):
     https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/script/get_data.sh
     Keep the archive (the script extracts and deletes it). It must be the
     January 2022 archive: 3,610,222 bytes, sha256
     0ce25066f18572af3307438a08d0d318a734d97d1d8c27ca43b51e81ae3d683c.
  2. Pass it with --source longchecker_data=/path/to/data.tar.gz (do not extract it)."""
UPSTREAM = UpstreamFile(
    key="longchecker_data",
    filename="data.tar.gz",
    sha256="0ce25066f18572af3307438a08d0d318a734d97d1d8c27ca43b51e81ae3d683c",
    size=3610222,
    user_supplied=True,
    description="the MultiVerS/LongChecker data archive data.tar.gz (HealthVer, SciFact, CovidFact)",
    license=LICENSE,
    instructions=INSTRUCTIONS,
)


def snippet_text(title: Any, sentence: Any) -> str:
    return f"{(title or '').strip()}\n\n{(sentence or '').strip()}"


def _jsonl(archive: tarfile.TarFile, name: str) -> Iterator[dict[str, Any]]:
    member = archive.extractfile(MEMBER_PREFIX + name)
    if member is None:
        raise FileNotFoundError(f"{MEMBER_PREFIX}{name} is not a file in the HealthVer archive")
    for line in member.read().decode("utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def load(path: Path) -> tuple[dict[int, dict[str, Any]], dict[tuple[str, int], str]]:
    """Corpus records by ``doc_id`` and claim text by ``(split, id)``."""
    with tarfile.open(path, "r:gz") as archive:
        corpus = {int(record["doc_id"]): record for record in _jsonl(archive, "corpus.jsonl")}
        claims = {
            (split, int(record["id"])): record["claim"]
            for split in SPLITS
            for record in _jsonl(archive, f"claims_{split}.jsonl")
        }
    return corpus, claims


class HealthVerResolver:
    def __init__(
        self, corpus: Mapping[int, Mapping[str, Any]], claims: Mapping[tuple[str, int], str]
    ):
        self.corpus = corpus
        self.claims = claims

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        match = CLAIM_ID.match(row.get("query_id") or "")
        if column != "query_text" or not match:
            return None
        claim = self.claims.get((match.group("split"), int(match.group("claim"))))
        return None if claim is None else claim.strip()

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        match = SNIPPET_ID.match(row.get("doc_id") or "")
        if not match:
            return None
        if column == "section_title":
            return ""
        if column != "text":
            return None
        record = self.corpus.get(int(match.group("document")))
        sentence = int(match.group("sentence"))
        if record is None or sentence >= len(record["abstract"]):
            return None
        return snippet_text(record.get("title"), record["abstract"][sentence])


class HealthVerAdapter(Adapter):
    name = "healthver"
    datasets = ("healthver_snippet_relevance",)
    upstream_files = (UPSTREAM,)

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> HealthVerResolver:
        return HealthVerResolver(*load(files[UPSTREAM.key]))


register(HealthVerAdapter())
