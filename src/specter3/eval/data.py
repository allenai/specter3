"""Evaluation sets (configs/eval/sets.yaml) and readers for the released ranking and retrieval folders."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from specter3.data_io import _apply_entity_marker_mode
from specter3.paths import resolve



def config_file(name: str) -> Path:
    """configs/eval/<name>, from the working directory if it has one, else from the clone this package sits in."""
    local = Path("configs/eval") / name
    return local if local.exists() else Path(__file__).resolve().parents[3] / "configs" / "eval" / name


SETS_FILE = config_file("sets.yaml")
PART_SEP = "\n\n---\n\n"   # separates the papers of a profile in set-to-set tasks
MAX_PARTS = 20


def load_sets(path: str | None = None) -> dict[str, list[dict]]:
    return yaml.safe_load(open(path or SETS_FILE))


def select_sets(which: str, path: str | None = None) -> list[tuple[str, dict]]:
    """'dev', 'test', or a comma-separated list of <split>:<name> -> [(split, set)]."""
    sets = load_sets(path)
    out = []
    for item in which.split(","):
        if item in sets:
            out += [(item, s) for s in sets[item]]
            continue
        split, _, name = item.partition(":")
        match = [s for s in sets.get(split, []) if s["name"] == name]
        if not match:
            raise ValueError(f"unknown set {item!r}: use dev, test or <split>:<name> with a name from {SETS_FILE}")
        out.append((split, match[0]))
    return out


def split_parts(text: str, max_parts: int | None = MAX_PARTS) -> list[str]:
    parts = [p for p in (text.split(PART_SEP) if text else []) if p] or [text or ""]
    return parts[:max_parts] if max_parts else parts


def _documents(folder: str, doc_ids) -> dict[str, dict]:
    with pa.memory_map(os.path.join(folder, "document_store.arrow"), "r") as src:
        table = pa.ipc.open_file(src).read_all()
    table = table.filter(pc.is_in(table.column("doc_id"), value_set=pa.array(sorted(set(doc_ids)))))
    cols = [c for c in ("doc_id", "text", "corpus_id") if c in table.schema.names]
    return {r["doc_id"]: r for r in table.select(cols).to_pylist() if r.get("text")}


def _paper_text(folder: str):
    """doc row -> the whole paper (title, abstract, full text) the passage comes from; the passage if the paper is not shipped."""
    cols = ["corpus_id", "title", "abstract", "full_text"]
    papers = {p["corpus_id"]: p for p in pq.read_table(os.path.join(folder, "paper_store.parquet"), columns=cols).to_pylist()}

    def text(doc: dict) -> tuple[str, str]:
        p = papers.get(doc.get("corpus_id"))
        if p is None:
            return f"doc:{doc['doc_id']}", doc["text"]
        return f"paper:{doc['corpus_id']}", "\n\n".join(x for x in ((p.get(k) or "").strip() for k in cols[1:]) if x)
    return text


def _read(folder: str, table: str, partition: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(folder, table, "**", f"split={partition}", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no {table} files for split={partition} under {folder}")
    return [r for f in files for r in pq.read_table(f).to_pylist()]


def load_ranking(s: dict, split: str) -> list[dict]:
    """Rows of a ranking set: {qid, query, pos: [text], neg: [text]}; rows need a positive and a negative."""
    folder = resolve(f"{s['part']}/{split}")
    rows = [r for p in s.get("partitions", [split]) for r in _read(folder, "query_records", p)]
    for r in rows:
        c = r["candidates"]
        r["candidates"] = json.loads(c) if isinstance(c, str) else c
    needed = {c["doc_id"] for r in rows for c in r["candidates"]} | {r["doc_id"] for r in rows if r.get("doc_id")}
    docs = _documents(folder, needed)
    paper_text = _paper_text(folder) if s.get("whole_papers") else None
    text = lambda d: paper_text(docs[d])[1] if paper_text else docs[d]["text"]
    out = []
    for r in rows:
        query = r.get("query_text") or (docs[r["doc_id"]]["text"] if r.get("doc_id") in docs else None)
        query = _apply_entity_marker_mode(query, s.get("entity_markers"))
        pos = [text(c["doc_id"]) for c in r["candidates"] if c["label"] > 0 and c["doc_id"] in docs]
        neg = [text(c["doc_id"]) for c in r["candidates"] if c["label"] <= 0 and c["doc_id"] in docs]
        if query and pos and neg:
            out.append({"qid": r["query_id"], "query": query, "pos": pos, "neg": neg})
    return out


def load_retrieval(s: dict) -> list[dict]:
    """One dict per partition of a whole-corpus set: queries [{qid, query}], docs {key: text}, relevant / skip / judged
    {qid: set(keys)}. A skipped document is left out of that query's ranking; judged = every document its qrels list."""
    r = s["retrieval"]
    folder = resolve(f"{s['part']}/{r['split']}")
    paper_text = _paper_text(folder) if s.get("whole_papers") else None
    out = []
    for p in r.get("partitions", ["test"]):
        corpus = _read(folder, "corpus", p)
        store = _documents(folder, [c["doc_id"] for c in corpus])
        key, docs = {}, {}
        for c in corpus:
            k, t = paper_text(store[c["doc_id"]]) if paper_text else (c["doc_id"], store[c["doc_id"]]["text"])
            key[c["doc_id"]] = k
            docs.setdefault(k, t)
        relevant, skip, judged = {}, {}, {}
        for q in _read(folder, "qrels", p):
            if q["doc_id"] not in key:
                continue
            judged.setdefault(q["query_id"], set()).add(key[q["doc_id"]])
            if q["skip"]:
                skip.setdefault(q["query_id"], set()).add(key[q["doc_id"]])
            elif q["label"] == 1:
                relevant.setdefault(q["query_id"], set()).add(key[q["doc_id"]])
        for qid in skip:
            skip[qid] -= relevant.get(qid, set())
        queries = [{"qid": q["query_id"], "query": _apply_entity_marker_mode(q["query_text"], s.get("entity_markers"))}
                   for q in _read(folder, "queries", p)]
        out.append({"queries": queries, "docs": docs, "relevant": relevant, "skip": skip, "judged": judged})
    return out
