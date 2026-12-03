"""Materialize a dev_full headroom dataset into a deterministic instance cache.

Every (model, dataset) job reads the SAME cache file, so all seven baselines
rerank an identical candidate set -- that is what makes the reranker-vs-embedder
"headroom" delta meaningful.

Sampling, in this order (seeded with specs.SEED, so it is reproducible):
  1. keep only instances that have >=1 positive AND >=1 negative
  2. cap instances per unique query_id / anchor at MAX_ROWS_PER_QUERY (25)
  3. shuffle, then walk in order resolving texts, keeping the first
     MAX_INSTANCES (2000) that fully resolve
  4. cap negatives per instance at MAX_NEGATIVES (100), seeded subsample
     (positives are never capped)

Cache payload (pickle): {"spec", "stats", "texts": [str], "instances":
[{"q": int, "pos": [int], "neg": [int]}]} -- text indices into the shared,
deduplicated `texts` list so a 2000x100 set costs one copy per unique document.
"""
from __future__ import annotations

import glob
import os
import pickle
import random
import re

from devfull import specs

# pyarrow is imported lazily inside the loaders: reading an existing cache must work
# in the SPECTER2 interpreter (s2env), which ships `adapters` but no pyarrow.

CACHE_DIR = "/weka/aps/specter3/devfull_headroom/cache"

_ENTITY_MENTION_RE = re.compile(r"\[MS\]\s*(.*?)\s*\[ME\]", re.DOTALL)


def _apply_entity_marker_mode(text: str, mode: str | None) -> str:
    """Mirror of specter3.data_io._apply_entity_marker_mode (BELB [MS]/[ME] markers)."""
    if not mode or mode == "wrapped" or not text:
        return text
    m = _ENTITY_MENTION_RE.search(text)
    if not m:
        return text
    mention = m.group(1)
    return f"{_ENTITY_MENTION_RE.sub(mention, text, count=1)} Entity: {mention}"


def _is_pos(label) -> bool:
    if label is None:
        return False
    if isinstance(label, str):
        return label.lower() == "positive"
    return float(label) > 0


def _local(s3_key: str) -> str:
    return os.path.join(specs.LOCAL_CACHE, s3_key)


def _fetch(s3_key: str) -> str:
    """Return a local path for an S3 key, downloading into the shared cache if absent."""
    dest = _local(s3_key)
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    import subprocess
    subprocess.run(["aws", "s3", "cp", f"s3://{s3_key}", dest, "--only-show-errors"], check=True)
    return dest


def _sync_prefix(s3_prefix: str) -> str:
    dest = _local(s3_prefix)
    if glob.glob(f"{dest}/**/*.parquet", recursive=True):
        return dest
    os.makedirs(dest, exist_ok=True)
    import subprocess
    subprocess.run(["aws", "s3", "sync", f"s3://{s3_prefix}", dest, "--only-show-errors"], check=True)
    return dest


# ---------------------------------------------------------------- longform (input/)

_LONGFORM_COLS = ["group_id", "anchor_text", "query", "candidate_text", "label"]


def _wanted(key: str, split: str, version: str) -> bool:
    return f"/split={split}/" in key and f"/{version}/" in key


def _longform_files(root: str, split: str, version: str) -> list[str]:
    """Parquet files for exactly one (split, version), fetched selectively.

    The two published layouts are `<root>/split=<split>/<ver>/data/*.parquet` and
    `<root>/<ver>/data/split=<split>/*.parquet`, so match on both path segments
    rather than assuming an order. Filtering on BOTH is the point: globbing the
    whole task prefix (as the training repo's `_files_for_path` does) pools every
    split and every input version together.

    Only the matching keys are downloaded -- an `aws s3 sync` of the whole task
    prefix would drag down the train splits and every other input version too
    (mesh_v8j input is ~3 GB of which the dev_out/v2 slice is 60 MB).
    """
    local = _local(root)
    out = [f for f in sorted(glob.glob(f"{local}/**/*.parquet", recursive=True))
           if _wanted(f, split, version)]
    if out:
        return out
    import subprocess
    bucket, _, prefix = root.partition("/")
    listing = subprocess.run(["aws", "s3", "ls", "--recursive", f"s3://{bucket}/{prefix}/"],
                             check=True, capture_output=True, text=True).stdout
    # `ls --recursive` prints keys relative to the BUCKET, so re-attach the bucket for
    # both the s3:// URI and the mirrored local path.
    keys = [ln.split(None, 3)[3] for ln in listing.splitlines() if ln.strip()]
    keys = [k for k in keys if k.endswith(".parquet") and _wanted("/" + k, split, version)]
    if not keys:
        raise FileNotFoundError(f"no S3 parquet for {root} split={split} {version}")
    for k in keys:
        dest = os.path.join(specs.LOCAL_CACHE, bucket, k)
        if os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        subprocess.run(["aws", "s3", "cp", f"s3://{bucket}/{k}", dest, "--only-show-errors"],
                       check=True)
    out = [f for f in sorted(glob.glob(f"{local}/**/*.parquet", recursive=True))
           if _wanted(f, split, version)]
    if not out:
        raise FileNotFoundError(f"fetch produced no files for {root} split={split} {version}")
    return out


def _load_longform(spec: dict) -> tuple[dict[str, dict], dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415
    files = _longform_files(spec["root"], spec["split"], spec["version"])
    groups: dict[str, dict] = {}
    order: list[str] = []
    nrows = 0
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in _LONGFORM_COLS if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(columns=cols, batch_size=100_000):
            d = batch.to_pydict()
            n = len(d["group_id"])
            anchors = d.get("anchor_text") or [None] * n
            queries = d.get("query") or [None] * n
            for i in range(n):
                nrows += 1
                gid = d["group_id"][i]
                g = groups.get(gid)
                if g is None:
                    g = groups[gid] = {"q": "", "pos": [], "neg": []}
                    order.append(gid)
                if not g["q"]:
                    g["q"] = (anchors[i] or "") or (queries[i] or "")
                text = d["candidate_text"][i]
                if text:
                    (g["pos"] if _is_pos(d["label"][i]) else g["neg"]).append(text)
    return groups, {"files": len(files), "source_rows": nrows, "source_groups": len(groups)}


# ------------------------------------------------------------ query_records (output/)

def _resolve_docs(root: str, needed: set[str]) -> dict[str, str]:
    """doc_id -> text for JUST the ids we need.

    Memory-mapped + `is_in` filtered: the paper / abstractive_descriptions stores are
    2-6 GB over millions of rows, so building a full doc_id->row dict costs minutes and
    GBs; pushing the id set into pyarrow keeps it seconds. Falls back to title+abstract
    when a row carries no `text` value.
    """
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.compute as pc  # noqa: PLC0415
    path = _fetch(f"{root}/document_store.arrow")
    with pa.memory_map(path, "r") as src:
        table = pa.ipc.open_file(src).read_all()
    id_col = "doc_id" if "doc_id" in table.schema.names else "id"
    sub = table.filter(pc.is_in(table.column(id_col), value_set=pa.array(sorted(needed))))
    cols = set(sub.column_names)
    ids = sub.column(id_col).to_pylist()
    txt = sub.column("text").to_pylist() if "text" in cols else [None] * len(ids)
    title = sub.column("paper_title").to_pylist() if "paper_title" in cols else [None] * len(ids)
    abst = sub.column("paper_abstract").to_pylist() if "paper_abstract" in cols else [None] * len(ids)
    out: dict[str, str] = {}
    for i, d in enumerate(ids):
        t = txt[i]
        if not t:
            ti, ab = (title[i] or ""), (abst[i] or "")
            t = f"Title: {ti}\n\nAbstract: {ab}".strip() if (ti or ab) else ""
        if t:
            out[str(d)] = t
    return out


def _load_query_records(spec: dict) -> tuple[list[dict], dict]:
    """Read every row as {qid, q_text|q_docid, pos:[doc_id], neg:[doc_id]} (texts unresolved)."""
    import json
    import pyarrow.parquet as pq  # noqa: PLC0415
    prefix = f"{spec['root']}/query_records/dataset_setting={spec['setting']}/split={spec['split']}"
    local = _sync_prefix(prefix)
    files = sorted(glob.glob(f"{local}/**/*.parquet", recursive=True))
    if not files:
        raise FileNotFoundError(f"no query_records parquet under {local}")
    rows: list[dict] = []
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        cols = [c for c in ("query_id", "query_text", "doc_id", "candidates") if c in names]
        has_qt, has_did = "query_text" in cols, "doc_id" in cols
        for batch in pf.iter_batches(columns=cols, batch_size=20_000):
            d = batch.to_pydict()
            for i in range(len(d["query_id"])):
                raw = d["candidates"][i]
                cands = json.loads(raw) if isinstance(raw, str) else raw
                if not cands:
                    continue
                pos, neg = [], []
                for c in cands:
                    (pos if _is_pos(c.get("label", 0)) else neg).append(str(c["doc_id"]))
                rows.append({
                    "qid": d["query_id"][i],
                    "q_text": d["query_text"][i] if has_qt else None,
                    "q_docid": str(d["doc_id"][i]) if has_did and d["doc_id"][i] else None,
                    "pos": pos, "neg": neg,
                })
    return rows, {"files": len(files), "source_rows": len(rows),
                  "source_queries": len({r["qid"] for r in rows})}


# ------------------------------------------------------------------------- sampling

def _cap_per_query(keys: list, key_to_qid, rng: random.Random, cap: int) -> list:
    """Keep at most `cap` instances per unique query id (seeded subsample, stable order)."""
    by_q: dict = {}
    for k in keys:
        by_q.setdefault(key_to_qid(k), []).append(k)
    kept = []
    for q in sorted(by_q, key=lambda x: str(x)):
        grp = by_q[q]
        kept.extend(grp if len(grp) <= cap else rng.sample(grp, cap))
    return kept


def build(name: str, *, force: bool = False) -> str:
    spec = specs.spec(name)
    out_path = cache_path(name)
    if os.path.exists(out_path) and not force:
        return out_path
    os.makedirs(CACHE_DIR, exist_ok=True)
    rng = random.Random(specs.SEED)

    texts: list[str] = []
    t_idx: dict[str, int] = {}

    def tid(t: str) -> int:
        i = t_idx.get(t)
        if i is None:
            i = t_idx[t] = len(texts)
            texts.append(t)
        return i

    instances: list[dict] = []

    if spec["fmt"] == "longform":
        groups, stats = _load_longform(spec)
        valid = [g for g, v in groups.items() if v["q"] and v["pos"] and v["neg"]]
        # one longform group == one anchor, so the per-query cap is already satisfied
        kept = _cap_per_query(valid, lambda g: g, rng, specs.MAX_ROWS_PER_QUERY)
        rng.shuffle(kept)
        for gid in kept:
            if len(instances) >= specs.MAX_INSTANCES:
                break
            g = groups[gid]
            neg = g["neg"] if len(g["neg"]) <= specs.MAX_NEGATIVES \
                else rng.sample(g["neg"], specs.MAX_NEGATIVES)
            instances.append({"q": tid(g["q"]),
                              "pos": [tid(t) for t in g["pos"]],
                              "neg": [tid(t) for t in neg]})
        stats["valid_instances"] = len(valid)
    else:
        rows, stats = _load_query_records(spec)
        valid_i = [i for i, r in enumerate(rows) if r["pos"] and r["neg"]]
        kept = _cap_per_query(valid_i, lambda i: rows[i]["qid"], rng, specs.MAX_ROWS_PER_QUERY)
        rng.shuffle(kept)
        # Take 2x the target so unresolvable rows can be skipped without a second
        # docstore pass, and cap negatives BEFORE resolving so only ids we will
        # actually score get pulled out of the store.
        pool = kept[:specs.MAX_INSTANCES * 2]
        capped_neg = [rows[i]["neg"] if len(rows[i]["neg"]) <= specs.MAX_NEGATIVES
                      else rng.sample(rows[i]["neg"], specs.MAX_NEGATIVES) for i in pool]
        needed: set[str] = set()
        for i, negs in zip(pool, capped_neg):
            needed.update(rows[i]["pos"])
            needed.update(negs)
            if rows[i]["q_docid"] and not rows[i]["q_text"]:
                needed.add(rows[i]["q_docid"])
        store = _resolve_docs(spec["root"], needed) if needed else {}

        unresolved = 0
        for i, negs in zip(pool, capped_neg):
            if len(instances) >= specs.MAX_INSTANCES:
                break
            r = rows[i]
            q = r["q_text"] or (store.get(r["q_docid"]) if r["q_docid"] else None)
            q = _apply_entity_marker_mode(q, spec["entity_marker_mode"]) if q else q
            if not q:
                unresolved += 1
                continue
            pos = [t for t in (store.get(d) for d in r["pos"]) if t]
            neg = [t for t in (store.get(d) for d in negs) if t]
            if not pos or not neg:
                unresolved += 1
                continue
            instances.append({"q": tid(q), "pos": [tid(t) for t in pos],
                              "neg": [tid(t) for t in neg]})
        stats["valid_instances"] = len(valid_i)
        stats["after_per_query_cap"] = len(kept)
        stats["resolution_pool"] = len(pool)
        stats["doc_ids_needed"] = len(needed)
        stats["doc_ids_resolved"] = len(store)
        stats["unresolved_skipped"] = unresolved

    if not instances:
        raise RuntimeError(f"{name}: materialized 0 instances")
    npos = [len(x["pos"]) for x in instances]
    nneg = [len(x["neg"]) for x in instances]
    stats.update(n_instances=len(instances), unique_texts=len(texts),
                 pos_per_instance=round(sum(npos) / len(npos), 2),
                 neg_per_instance=round(sum(nneg) / len(nneg), 2),
                 candidate_scorings=sum(npos) + sum(nneg))
    payload = {"spec": spec, "stats": stats, "texts": texts, "instances": instances}
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    os.replace(tmp, out_path)
    return out_path


def cache_path(name: str) -> str:
    """Where this dataset's frozen cache lives (does NOT build it)."""
    return os.path.join(
        CACHE_DIR,
        f"{name}__n{specs.MAX_INSTANCES}_neg{specs.MAX_NEGATIVES}"
        f"_rpq{specs.MAX_ROWS_PER_QUERY}_s{specs.SEED}.pkl")


def is_cached(name: str) -> bool:
    return os.path.exists(cache_path(name))


def load(name: str) -> dict:
    with open(build(name), "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    import json
    import sys
    names = sys.argv[1:] or list(specs.SPECS)
    for n in names:
        p = build(n)
        with open(p, "rb") as f:
            d = pickle.load(f)
        print(f"{n:<32} {json.dumps(d['stats'])}", flush=True)
