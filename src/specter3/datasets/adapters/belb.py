"""BELB entity linking: MedMentions ST21PV mentions linked to UMLS 2017AA concepts.

Upstream:

- MedMentions (https://github.com/chanzuckerberg/MedMentions, CC0), pinned at
  commit ``14578232`` (master since 2021-11). ``st21pv/data/corpus_pubtator.txt.gz``
  holds titles, abstracts and mention annotations; ``full/data/
  corpus_pubtator_pmids_{trng,dev,test}.txt`` assign PMIDs to splits. Each file
  is fetched from ``raw.githubusercontent.com`` at the commit and pinned by
  SHA-256 and size.
- UMLS 2017AA ``umls-2017AA-full.zip`` (NLM md5
  ``3bce3a8c87acabccf6c729e703fd7a20``), pinned by SHA-256 and size. It is
  licensed, so the user supplies it with ``--source umls_2017aa=PATH``. Only
  ``MRCONSO.RRF.{aa,ab}.gz`` and ``MRDEF.RRF.gz`` inside the nested
  ``2017AA-full/2017aa-1-meta.nlm`` archive are read, streamed without
  extracting anything to disk, and only for the gold CUIs of the MedMentions
  split documents (the concept vocabulary of the task).

Query ids are ``belb:medmentions_st21pv:{split}:mention:{pmid}:{annotation_index}``
and query text is ``Context:\\n{left}[MS] {mention} [ME]{right}`` over the
document ``{title}\\n{abstract}`` (U+200E replaced by a space; a span whose
start offset is one character early is shifted by one, as upstream BELB does).

Document ids are ``belb:umls:{CUI}``. A concept renders as ``Preferred name:``
(the shortest English ``TTY=PN`` string, first seen on ties, else the shortest
English name), an optional ``Definition:`` (one MRDEF definition: MSH before
NCI before other sources, then fewest words, capped at 200 words) and
``Aliases:`` (up to 5 of the sorted English names, case-folded dedup against
the preferred name and each other), joined by newlines.
"""

from __future__ import annotations

import gzip
import itertools
import re
import struct
import sys
import zipfile
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator, Mapping

from specter3.datasets.adapters import Adapter, UpstreamFile, register
from specter3.datasets.download import software_heritage
from specter3.datasets.manifest import ArtifactManifest

REPOSITORY = "chanzuckerberg/MedMentions"
COMMIT = "14578232bb6cdf290fea9dd7fee60a3e01ee6fd5"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}"
MEDMENTIONS_LICENSE = "CC0 1.0"
UMLS_LICENSE = "UMLS Metathesaurus License (licensed users only; not redistributed)"

SPLIT_FILES = {"train": "trng", "dev": "dev", "test": "test"}


def _medmentions_file(key: str, path: str, sha256: str, size: int) -> UpstreamFile:
    return UpstreamFile(
        key=key,
        filename=f"medmentions/{COMMIT}/{path}",
        sha256=sha256,
        size=size,
        url=f"{RAW}/{path}",
        license=MEDMENTIONS_LICENSE,
        mirrors=(software_heritage(sha256),),
    )


CORPUS = _medmentions_file(
    "medmentions_st21pv_pubtator",
    "st21pv/data/corpus_pubtator.txt.gz",
    "66c89275ec6f68ad402f1289167126e1cd5fc1e024c256a201255d60b961c271",
    5098267,
)
SPLIT_PMIDS = {
    "train": _medmentions_file(
        "medmentions_pmids_trng",
        "full/data/corpus_pubtator_pmids_trng.txt",
        "ab037fc5606588b4294fa1ead987a66652fe8f3c81e7832e6a02d0c1cdb1c7e6",
        23715,
    ),
    "dev": _medmentions_file(
        "medmentions_pmids_dev",
        "full/data/corpus_pubtator_pmids_dev.txt",
        "d03508c74df795000599509b997b7280c0ff5bc53b064547e98b29be8b616abd",
        7902,
    ),
    "test": _medmentions_file(
        "medmentions_pmids_test",
        "full/data/corpus_pubtator_pmids_test.txt",
        "fece5bcb8c61edf8de73884980b80daf274132ef6d69f0d195c0114acbfdd4ab",
        7911,
    ),
}
UMLS_INSTRUCTIONS = """\
UMLS cannot be redistributed; download it yourself (one time, 4.7 GB):
  1. Request a free UMLS license: https://uts.nlm.nih.gov/uts/signup-login
     (approval usually takes a few business days).
  2. Download the "2017AA Full Release" (umls-2017AA-full.zip) from
     https://www.nlm.nih.gov/research/umls/licensedcontent/umlsarchives04.html
     or, with the API key from your UTS profile:
       curl -L -o umls-2017AA-full.zip \\
         "https://uts-ws.nlm.nih.gov/download?url=https://download.nlm.nih.gov/umls/kss/2017AA/umls-2017AA-full.zip&apiKey=$UMLS_API_KEY"
  3. Pass it with --source umls_2017aa=/path/to/umls-2017AA-full.zip (do not unzip it)."""
UMLS = UpstreamFile(
    key="umls_2017aa",
    filename="umls-2017AA-full.zip",
    sha256="857c2d1f6e33cb569b58737855efac7fe287f3ad8a4947cfce539b6175973f81",
    size=4745588045,
    user_supplied=True,
    description="the licensed UMLS 2017AA full release umls-2017AA-full.zip (from NLM, UMLS license required)",
    license=UMLS_LICENSE,
    instructions=UMLS_INSTRUCTIONS,
)

META_ARCHIVE = "2017AA-full/2017aa-1-meta.nlm"
MRCONSO_PARTS = ("2017AA/META/MRCONSO.RRF.aa.gz", "2017AA/META/MRCONSO.RRF.ab.gz")
MRDEF = "2017AA/META/MRDEF.RRF.gz"
# MRCONSO columns: CUI|LAT|TS|LUI|STT|SUI|ISPREF|AUI|SAUI|SCUI|SDUI|SAB|TTY|CODE|STR|SRL|SUPPRESS|CVF
MRCONSO_LAT, MRCONSO_SAB, MRCONSO_TTY, MRCONSO_STR = 1, 11, 12, 14
# MRDEF columns: CUI|AUI|ATUI|SATUI|SAB|DEF|SUPPRESS|CVF
MRDEF_SAB, MRDEF_DEF = 4, 5
DEFINITION_SOURCE_PRIORITY = {"MSH": 0, "NCI": 1}
DEFINITION_WORD_LIMIT = 200
MAX_ALIASES = 5

QUERY_ID = re.compile(
    r"^belb:medmentions_st21pv:(?P<split>train|dev|test):mention:(?P<pmid>\d+):(?P<index>\d+)$"
)
DOC_ID = re.compile(r"^belb:umls:(?P<cui>C\d+)$")


def clean_text(text: str) -> str:
    return text.replace("‎", " ")


# --- MedMentions -------------------------------------------------------------


@dataclass
class Annotation:
    start: int
    end: int
    mention: str
    identifiers: str

    @property
    def cuis(self) -> list[str]:
        cuis = (
            identifier.strip().removeprefix("UMLS:") for identifier in self.identifiers.split(",")
        )
        return [cui for cui in cuis if cui]


@dataclass
class PubtatorDocument:
    pmid: str
    title: str
    abstract: str = ""
    annotations: list[Annotation] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.abstract}"


def iter_pubtator_documents(path: Path) -> Iterator[PubtatorDocument]:
    """PubTator title, abstract and annotation rows; blank lines end a document."""
    document: PubtatorDocument | None = None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                if document is not None:
                    yield document
                document = None
                continue
            if "|t|" in line:
                pmid, title = line.split("|t|", 1)
                document = PubtatorDocument(pmid, clean_text(title))
                continue
            if "|a|" in line:
                pmid, abstract = line.split("|a|", 1)
                if document is None or document.pmid != pmid:
                    raise ValueError(f"abstract row without matching title for PMID {pmid}")
                document.abstract = clean_text(abstract)
                continue
            parts = line.split("\t")
            if document is None or len(parts) < 6 or parts[0] != document.pmid:
                raise ValueError(f"unexpected PubTator annotation row: {line[:120]}")
            document.annotations.append(
                Annotation(int(parts[1]), int(parts[2]), clean_text(parts[3]), parts[5])
            )
    if document is not None:
        yield document


def read_split_documents(
    corpus: Path, split_files: Mapping[str, Path]
) -> dict[str, tuple[str, PubtatorDocument]]:
    """PMID -> (split, document) for the documents named by the split files."""
    split_by_pmid = {}
    for split, path in split_files.items():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                split_by_pmid[line.strip()] = split
    return {
        document.pmid: (split_by_pmid[document.pmid], document)
        for document in iter_pubtator_documents(corpus)
        if document.pmid in split_by_pmid
    }


def mention_query_text(document: PubtatorDocument, annotation: Annotation) -> str | None:
    text = document.text
    start, end = annotation.start, annotation.end
    if text[start:end] != annotation.mention:
        if text[start + 1 : end] != annotation.mention:
            return None
        start += 1
    return f"Context:\n{text[:start]}[MS] {annotation.mention} [ME]{text[end:]}"


# --- UMLS --------------------------------------------------------------------

LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
CHUNK_SIZE = 1 << 20


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError("truncated UMLS archive")
        data += chunk
    return bytes(data)


class _Member:
    def __init__(self, stream: BinaryIO, size: int, method: int):
        self.stream, self.remaining, self.method = stream, size, method

    def chunks(self) -> Iterator[bytes]:
        """Decompressed bytes of a stored or deflated member, read sequentially."""
        decompressor = (
            zlib.decompressobj(-zlib.MAX_WBITS) if self.method == zipfile.ZIP_DEFLATED else None
        )
        while self.remaining:
            chunk = _read_exact(self.stream, min(CHUNK_SIZE, self.remaining))
            self.remaining -= len(chunk)
            yield decompressor.decompress(chunk) if decompressor else chunk
        if decompressor:
            yield decompressor.flush()

    def skip(self) -> None:
        while self.remaining:
            self.remaining -= len(_read_exact(self.stream, min(CHUNK_SIZE, self.remaining)))


def iter_zip_members(stream: BinaryIO, wanted: set[str]) -> Iterator[tuple[str, _Member]]:
    """Walk a zip archive front to back by its local headers, without seeking.

    Yields the ``wanted`` members in archive order and stops once all were seen.
    """
    remaining = set(wanted)
    while remaining:
        header = stream.read(LOCAL_HEADER.size)
        if len(header) < LOCAL_HEADER.size or header[:4] != LOCAL_HEADER_SIGNATURE:
            break
        _, _, flags, method, _, _, _, compressed, _, name_length, extra_length = (
            LOCAL_HEADER.unpack(header)
        )
        name = _read_exact(stream, name_length).decode("utf-8" if flags & 0x800 else "cp437")
        _read_exact(stream, extra_length)
        if (
            flags & 0x08
            or compressed == 0xFFFFFFFF
            or method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
        ):
            raise ValueError(
                f"unsupported zip entry layout for {name!r} (flags {flags:#x}, method {method})"
            )
        member = _Member(stream, compressed, method)
        if name in remaining:
            remaining.discard(name)
            yield name, member
        member.skip()
    if remaining:
        raise ValueError(f"UMLS archive is missing {sorted(remaining)}")


def gunzip(chunks: Iterable[bytes]) -> Iterator[bytes]:
    decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
    for chunk in chunks:
        while chunk:
            yield decompressor.decompress(chunk)
            chunk = b""
            if decompressor.eof:  # concatenated gzip members
                chunk = decompressor.unused_data
                decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
    yield decompressor.flush()


class LineSplitter:
    """Universal-newline text lines (as Python text mode reads them) across chunks and files."""

    def __init__(self) -> None:
        self.rest = b""

    def feed(self, chunks: Iterable[bytes]) -> Iterator[bytes]:
        for chunk in chunks:
            if not chunk:
                continue
            lines = (self.rest + chunk).split(b"\n")
            self.rest = lines.pop()
            for line in lines:
                if line.endswith(b"\r"):
                    line = line[:-1]
                if b"\r" in line:
                    yield from line.split(b"\r")
                else:
                    yield line

    def close(self) -> Iterator[bytes]:
        rest, self.rest = self.rest, b""
        if rest:
            yield from self.feed([rest + b"\n"])


def _row(line: bytes, cuis: set[bytes]) -> list[str] | None:
    if line[: line.find(b"|")] not in cuis:
        return None
    return line.decode("utf-8", "replace").split("|")


def truncate_words(text: str, limit: int) -> str:
    return " ".join(text.split()[:limit])


@dataclass
class Concept:
    names: set[str] = field(default_factory=set)
    pn_name: str | None = None
    definitions: list[tuple[str, str]] = field(default_factory=list)

    def add_name(self, name: str, tty: str) -> None:
        self.names.add(name)
        if tty == "PN" and (self.pn_name is None or len(name) < len(self.pn_name)):
            self.pn_name = name

    def text(self) -> str | None:
        if not self.names:
            return None
        aliases = sorted(self.names)
        preferred = self.pn_name or min(aliases, key=lambda value: (len(value), value))
        parts = [f"Preferred name: {preferred}"]
        if self.definitions:
            definition, _ = min(
                self.definitions,
                key=lambda item: (
                    DEFINITION_SOURCE_PRIORITY.get(item[1], 100),
                    len(item[0].split()),
                    item[0],
                ),
            )
            if definition.strip():
                parts.append(f"Definition: {definition.strip()}")
        selected = select_aliases(preferred, aliases)
        if selected:
            parts.append(f"Aliases: {'; '.join(selected)}")
        return "\n".join(parts)


def select_aliases(preferred: str, aliases: Iterable[str], limit: int = MAX_ALIASES) -> list[str]:
    selected: list[str] = []
    seen = {preferred.casefold()}
    for alias in aliases:
        alias = alias.strip()
        if not alias or alias.casefold() in seen:
            continue
        selected.append(alias)
        seen.add(alias.casefold())
        if len(selected) >= limit:
            break
    return selected


def read_umls_concepts(meta_archive: BinaryIO, cuis: Iterable[str]) -> dict[str, Concept]:
    """English names and definitions for ``cuis`` from a streamed ``*-meta.nlm`` archive."""
    concepts = {cui: Concept() for cui in cuis}
    wanted = {cui.encode() for cui in concepts}
    mrconso = LineSplitter()
    expected_parts = list(MRCONSO_PARTS)
    for name, member in iter_zip_members(meta_archive, {MRDEF, *MRCONSO_PARTS}):
        if name == MRDEF:
            definitions = LineSplitter()
            for line in itertools.chain(
                definitions.feed(gunzip(member.chunks())), definitions.close()
            ):
                row = _row(line, wanted)
                if row is None or len(row) <= MRDEF_DEF:
                    continue
                definition = clean_text(row[MRDEF_DEF]).strip()
                if definition:
                    truncated = truncate_words(definition, DEFINITION_WORD_LIMIT)
                    concepts[row[0]].definitions.append((truncated, row[MRDEF_SAB]))
            continue
        if name != expected_parts.pop(0):
            raise ValueError(f"UMLS archive stores {name} out of order")
        lines = mrconso.feed(gunzip(member.chunks()))
        if not expected_parts:
            lines = itertools.chain(lines, mrconso.close())
        for line in lines:
            row = _row(line, wanted)
            if row is None or len(row) <= MRCONSO_STR or row[MRCONSO_LAT] != "ENG":
                continue
            name_text = clean_text(row[MRCONSO_STR]).strip()
            if name_text:
                concepts[row[0]].add_name(name_text, row[MRCONSO_TTY])
    return concepts


@lru_cache(maxsize=2)
def _concept_texts(
    path: str, size: int, mtime_ns: int, cuis: frozenset[str]
) -> dict[str, str | None]:
    print(
        f"belb: reading UMLS MRCONSO and MRDEF for {len(cuis):,} concepts from {path}",
        file=sys.stderr,
    )
    with zipfile.ZipFile(path) as archive, archive.open(META_ARCHIVE) as meta:
        concepts = read_umls_concepts(meta, cuis)
    return {cui: concept.text() for cui, concept in concepts.items()}


def concept_texts(umls_zip: Path, cuis: Iterable[str]) -> dict[str, str | None]:
    stat = umls_zip.stat()
    return _concept_texts(str(umls_zip.resolve()), stat.st_size, stat.st_mtime_ns, frozenset(cuis))


# --- Adapter -----------------------------------------------------------------


class BelbResolver:
    def __init__(
        self,
        documents: Mapping[str, tuple[str, PubtatorDocument]],
        concepts: Mapping[str, str | None],
    ):
        self.documents = documents
        self.concepts = concepts

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        match = QUERY_ID.match(row.get("query_id") or "")
        if column != "query_text" or not match:
            return None
        split, document = self.documents.get(match["pmid"], (None, None))
        index = int(match["index"])
        if split != match["split"] or index >= len(document.annotations):
            return None
        return mention_query_text(document, document.annotations[index])

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        match = DOC_ID.match(row.get("doc_id") or "")
        if column != "text" or not match:
            return None
        return self.concepts.get(match["cui"])


class BelbAdapter(Adapter):
    name = "belb"
    datasets = ("belb_entity_linking",)
    upstream_files = (CORPUS, *SPLIT_PMIDS.values(), UMLS)

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> BelbResolver:
        documents = read_split_documents(
            files[CORPUS.key],
            {split: files[upstream.key] for split, upstream in SPLIT_PMIDS.items()},
        )
        gold_cuis = {
            cui
            for _, document in documents.values()
            for annotation in document.annotations
            for cui in annotation.cuis
        }
        return BelbResolver(documents, concept_texts(files[UMLS.key], gold_cuis))


register(BelbAdapter())
