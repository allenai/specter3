"""PubMed records through NCBI E-utilities EFetch.

EFetch serves the current version of each record; there is no snapshot. PMIDs
are fetched in deterministic batches (sorted numerically, 1,000 per request,
sent by POST as NCBI recommends for long id lists) so cached batch files are
reused across runs. Requests carry ``tool=`` and, when the ``NCBI_API_KEY``
environment variable is set, ``api_key=``; without a key NCBI allows 3
requests per second, so downloads use at most 2 workers.

Batches come as PubMed XML (``rettype="xml"``) or as MEDLINE text
(``rettype="medline"``), which is about 3.6 times smaller and carries the
title (``TI``) and abstract (``AB``, section labels inline) that large derived
releases need.

EFetch can fail mid-stream and still answer 200, splicing a proxy error or an
HTML error page into the body, so every batch is checked for well-formed
content when downloaded and again when read from the cache.
"""

from __future__ import annotations

import hashlib
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from specter3.datasets.adapters import UpstreamFile
from specter3.datasets.download import CorruptDownload

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH_SIZE = 1000
TOOL = "specter3-datasets"
LICENSE = "PubMed/MEDLINE: NLM terms; abstracts may be under publisher copyright"
FORMATS = {"xml": "retmode=xml", "medline": "rettype=medline&retmode=text"}


def _form(pmids: list[str], rettype: str) -> str:
    form = f"db=pubmed&{FORMATS[rettype]}&tool={TOOL}&id={','.join(pmids)}"
    api_key = os.environ.get("NCBI_API_KEY")
    return f"{form}&api_key={api_key}" if api_key else form


def check_medline(path: Path) -> None:
    """Every non-blank line must be a ``TAG - value`` line or a six-space continuation."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            if (
                line.strip()
                and not (line[4:6] == "- " and line[:4].strip())
                and not line.startswith("      ")
            ):
                raise CorruptDownload(f"{path.name}: line {number} is not MEDLINE: {line[:80]!r}")


def check_xml(path: Path) -> None:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise CorruptDownload(f"{path.name}: malformed PubMed XML: {error}") from error
    if root.tag != "PubmedArticleSet":
        raise CorruptDownload(f"{path.name}: expected <PubmedArticleSet>, found <{root.tag}>")


def efetch_batches(
    pmids: Iterable[str], *, rettype: str = "xml", prefix: str = "efetch"
) -> list[UpstreamFile]:
    ordered = sorted({str(pmid) for pmid in pmids}, key=int)
    workers = 6 if os.environ.get("NCBI_API_KEY") else 2
    suffix = "xml" if rettype == "xml" else "txt"
    batches = []
    for start in range(0, len(ordered), BATCH_SIZE):
        batch = ordered[start : start + BATCH_SIZE]
        digest = hashlib.sha1(",".join(batch).encode()).hexdigest()[:20]
        path = f"{prefix}/{batch[0]}-{digest}.{suffix}"
        batches.append(
            UpstreamFile(
                key=path,
                filename=path,
                sha256=None,
                url=EFETCH,
                post_data=_form(batch, rettype),
                license=LICENSE,
                max_workers=workers,
                check=check_medline if rettype == "medline" else check_xml,
            )
        )
    return batches


def parse_medline(path: Path) -> dict[str, dict[str, str]]:
    """PMID -> {tag: value} for the TI and AB fields of every MEDLINE record.

    Continuation lines (six-space indent) are joined with single spaces.
    """
    records: dict[str, dict[str, str]] = {}
    fields: dict[str, list[str]] = {}
    tag = None

    def flush() -> None:
        if "PMID" in fields:
            records[" ".join(fields["PMID"])] = {
                key: " ".join(fields.get(key, [])) for key in ("TI", "AB")
            }

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line.strip():
                flush()
                fields, tag = {}, None
            elif line[4:6] == "- " and line[:4].strip():
                tag = line[:4].strip()
                fields.setdefault(tag, []).append(line[6:].strip())
            elif line.startswith("      ") and tag:
                fields[tag][-1] = f"{fields[tag][-1]} {line.strip()}".strip()
    flush()
    return records


def render_medline(record: dict[str, str]) -> str:
    """``Title: {TI}\\n\\nAbstract: {AB}``, stripped (empty abstracts end at ``Abstract:``)."""
    return (
        f"Title: {record.get('TI', '').strip()}\n\nAbstract: {record.get('AB', '').strip()}".strip()
    )
