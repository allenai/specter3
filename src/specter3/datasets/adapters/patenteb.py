"""PatenTEB: patent retrieval tasks (datalyes, arXiv 2510.22264), eight test sets.

Upstream: each task's ``test/data.parquet`` in its Hugging Face dataset
``datalyes/<task>`` at a pinned revision, checked by SHA-256 and size. The
datasets are gated: the user accepts their terms on huggingface.co and logs in
(``hf auth login`` or ``HF_TOKEN``). They are CC BY-NC-SA 4.0.

Documents are patents. A document id ends with its patent id
(``...:candidate:045-476-845-655-444``, ``...:anchor:<id>``); a cross-anchor
negative names its patent as ``source_candidate=<id>``. Every patent renders
from one raw text field:

- ``retrieval_IN/MIXED/OUT``: ``q_text``, ``pos_text`` or ``neg_text`` of the
  patent's ``q``, ``pos`` or ``neg`` column. Queries are anchor patents
  (query id = patent id) with the anchor's text.
- ``title2full``, ``problem2full``, ``effect2full``: ``full_text`` of ``q``;
  ``problem2solution``: ``solution``; ``effect2substance``: ``substance``.
  The query text is the row's ``title``, ``problem`` or ``effect`` unchanged,
  and its query id is the first 8 hex digits of its MD5.

A raw field splits at ``[SEP]`` into stripped parts. One part renders as
``Abstract: {part}``; two or three as ``Title: ...``, ``Abstract: ...`` and
``Claim: ...``, joined by blank lines (so ``title2full``'s ``abstract [SEP]
claim`` renders as ``Title: {abstract}\\n\\nAbstract: {claim}``).
``section_title`` is empty.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from specter3.datasets.adapters import Adapter, UpstreamFile, register
from specter3.datasets.download import hf_dataset_file
from specter3.datasets.manifest import ArtifactManifest

LICENSE = "PatenTEB: CC BY-NC-SA 4.0"
LABELS = ("Title", "Abstract", "Claim")
SEPARATOR = "[SEP]"

# task: (revision, sha256, size, document column, query column)
TASKS: dict[str, tuple[str, str, int, str | None, str | None]] = {
    "effect2full": (
        "71593825bf543a1ca69da1945fa357f975aa0784",
        "d343e2ae17995bfe57b922f80559e40d687007dcb606211e607474b6fad329a2",
        1915622, "full_text", "effect",
    ),
    "effect2substance": (
        "650d16d6a87864e79a50e4442a4d2691254b868a",
        "1bdd9b8c0cf138be9348fcf0084520cd7d766d70ff631ef43ca7ed8c74a69340",
        954233, "substance", "effect",
    ),
    "problem2full": (
        "8610033e1630469b0a86dee1d68b8c2ca1a6ec3a",
        "1ad16354075f986675ecf185cfe8732351cf20cbb6628ac24a68165ef4d58de7",
        15879082, "full_text", "problem",
    ),
    "problem2solution": (
        "69f7e9a911dca0bad7077e8880723b4cbf17bd5f",
        "e5e657348e2ed940b1b0590da97a8dc9b1acbd56ead476fee673b83ec9a61c19",
        8343959, "solution", "problem",
    ),
    "retrieval_IN": (
        "161c119f15561d9b6adcde2a759cdf76a17b0a62",
        "c4a35ded673c314260ebe7a4784f34f8084124ef6038e6240518df445972d74c",
        36027080, None, None,
    ),
    "retrieval_MIXED": (
        "cabb81aa342a192678062832dad877e82c1b47ed",
        "42e40e0188f7eac32c84423d9bc41222fee19fe2ad0567cb97f0c214103a88b4",
        34914304, None, None,
    ),
    "retrieval_OUT": (
        "d156b1ec2d307af32a366c9c44fedc56808ed49b",
        "28cdcff0a24197ad5c4de025c8615ec66666fac3b13e0cef4685e6fb81dd2f90",
        35236069, None, None,
    ),
    "title2full": (
        "6ce119897ecb72f404ad191c9fba8c974ff1deb0",
        "f7c5e2c2faafd3489f7c294788ced9ba94bb4ca9425327cf5a574abdc8ed69ac",
        15783378, "full_text", "title",
    ),
}
# Release dataset name -> PatenTEB task.
DATASETS = {f"patenteb_{task.lower()}": task for task in TASKS}


def page(task: str) -> str:
    """The task's Hugging Face dataset page, where the user requests access."""
    return f"https://huggingface.co/datasets/datalyes/{task}"


def upstream(task: str) -> UpstreamFile:
    revision, sha256, size, _, _ = TASKS[task]
    return UpstreamFile(
        key=f"patenteb_{task.lower()}",
        filename=f"datalyes/{task}-{revision[:12]}/test/data.parquet",
        sha256=sha256,
        size=size,
        url=hf_dataset_file(f"datalyes/{task}", revision, "test/data.parquet"),
        description=f"PatenTEB {task} test set (gated: accept the terms on huggingface.co)",
        license=LICENSE,
        access_url=page(task),
    )


def render(raw: str) -> str:
    parts = [part.strip() for part in raw.split(SEPARATOR)]
    if len(parts) > len(LABELS):
        raise ValueError(f"PatenTEB text has {len(parts)} [SEP] parts, expected at most 3")
    labels = ("Abstract",) if len(parts) == 1 else LABELS
    return "\n\n".join(f"{label}: {part}" for label, part in zip(labels, parts))


def query_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def patent_id(doc_id: str) -> str:
    if "source_candidate=" in doc_id:
        return doc_id.split("source_candidate=", 1)[1].split("|", 1)[0]
    return doc_id.rsplit(":", 1)[-1]


def _put(index: dict[str, str], key: str, text: str, what: str) -> None:
    if index.setdefault(key, text) != text:
        raise ValueError(f"PatenTEB {what} {key!r} has two different texts upstream")


def load(path: Path, task: str) -> tuple[dict[str, str], dict[str, str]]:
    """Rendered patents by patent id and query text by query id."""
    import pyarrow.parquet as pq

    _, _, _, document_column, query_column = TASKS[task]
    patents: dict[str, str] = {}
    queries: dict[str, str] = {}
    for row in pq.read_table(path).to_pylist():
        if document_column is None:
            for role in ("q", "pos", "neg"):
                _put(patents, row[role], render(row[f"{role}_text"]), "patent")
        else:
            _put(patents, row["q"], render(row[document_column]), "patent")
            _put(queries, query_id(row[query_column]), row[query_column], "query")
    if document_column is None:
        queries = patents
    return patents, queries


class PatentebResolver:
    def __init__(self, patents: Mapping[str, str], queries: Mapping[str, str]):
        self.patents = patents
        self.queries = queries

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        return self.queries.get(str(row.get("query_id"))) if column == "query_text" else None

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        text = self.patents.get(patent_id(str(row.get("doc_id"))))
        if text is None:
            return None
        if column == "section_title":
            return ""
        return text if column == "text" else None


class PatentebAdapter(Adapter):
    name = "patenteb"
    datasets = tuple(DATASETS)
    release_notes = (
        (
            "PatenTEB's Hugging Face datasets are gated: accept each task's terms on "
            "huggingface.co and log in (`hf auth login`) before pulling."
        ),
    )

    def access_pages(self, part: str) -> tuple[str, ...]:
        # Each part needs its own task's dataset; an unknown part name lists all eight.
        task = DATASETS.get(part)
        return (page(task),) if task else tuple(page(name) for name in TASKS)

    def extra_files(
        self,
        manifest: ArtifactManifest,
        query_rows: list[dict[str, Any]],
        document_rows: list[dict[str, Any]],
    ) -> list[UpstreamFile]:
        return [upstream(self._task(manifest))]

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> PatentebResolver:
        task = self._task(manifest)
        return PatentebResolver(*load(files[upstream(task).key], task))

    @staticmethod
    def _task(manifest: ArtifactManifest) -> str:
        task = DATASETS.get(manifest.dataset)
        if task is None:
            raise ValueError(f"PatenTEB adapter: unknown dataset {manifest.dataset!r}")
        return task


register(PatentebAdapter())
