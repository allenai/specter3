"""Materialize EVERY instance of a (task, variant): rows with >=1 positive and >=1 negative, no caps.

Reuses devfull.materialize's loaders (query_records reader, docstore resolver, BELB marker mode). The
cache keeps texts deduplicated WITHIN the job; cross-variant reuse happens in the score cache (devfull4.cache),
which is keyed on text content, so identical (query, candidate) pairs are scored once across variants.
Payload: {"spec","stats","texts","instances":[{"q","pos","neg","qid"}]}.
Usage: python -m devfull4.materialize [task variant | --all [--workers N]]"""
from __future__ import annotations

import os, pickle, sys
from devfull import materialize as m1
from devfull4 import specs

CACHE_DIR = f"{specs.OUT_ROOT}/cache"


def _setting(root: str) -> str:
    """The single dataset_setting=<x> partition under <root>/query_records (listed via the local mirror/S3)."""
    import s3fs
    fs = s3fs.S3FileSystem()
    ds = [p.split("dataset_setting=")[1] for p in fs.ls(f"{root}/query_records") if "dataset_setting=" in p]
    if len(ds) != 1:
        raise ValueError(f"{root}: expected one dataset_setting, found {ds}")
    return ds[0]


def cache_path(task: str, variant: str) -> str:
    return os.path.join(CACHE_DIR, f"{task}__{variant}.pkl")


def build(task: str, variant: str, force: bool = False) -> str:
    out = cache_path(task, variant)
    if os.path.exists(out) and not force:
        return out
    os.makedirs(CACHE_DIR, exist_ok=True)
    spec = specs.spec(task, variant)
    spec["setting"] = _setting(spec["root"])
    rows, stats = m1._load_query_records(spec)
    valid = [r for r in rows if r["pos"] and r["neg"]]
    needed = set()
    for r in valid:
        needed.update(r["pos"]); needed.update(r["neg"])
        if r["q_docid"] and not r["q_text"]:
            needed.add(r["q_docid"])
    store = m1._resolve_docs(spec["root"], needed) if needed else {}
    texts, t_idx, instances, unresolved, dropped_cands = [], {}, [], 0, 0

    def tid(t):
        i = t_idx.get(t)
        if i is None:
            i = t_idx[t] = len(texts); texts.append(t)
        return i
    for r in valid:
        q = r["q_text"] or (store.get(r["q_docid"]) if r["q_docid"] else None)
        q = m1._apply_entity_marker_mode(q, spec["entity_marker_mode"]) if q else q
        pos = [store[d] for d in r["pos"] if d in store]; neg = [store[d] for d in r["neg"] if d in store]
        dropped_cands += (len(r["pos"]) - len(pos)) + (len(r["neg"]) - len(neg))
        if not q or not pos or not neg:
            unresolved += 1; continue
        instances.append({"q": tid(q), "pos": [tid(t) for t in pos], "neg": [tid(t) for t in neg], "qid": r["qid"]})
    if not instances:
        raise RuntimeError(f"{task}/{variant}: 0 instances")
    npos = [len(x["pos"]) for x in instances]; nneg = [len(x["neg"]) for x in instances]
    if spec["eval_type"] == "list":
        from devfull.run import _papers
        cand_pairs = sum(len(_papers(texts[x["q"]])) * sum(len(_papers(texts[c])) for c in x["pos"] + x["neg"])
                         for x in instances)
    else:
        cand_pairs = sum(npos) + sum(nneg)
    stats.update(valid_rows=len(valid), n_instances=len(instances), unresolved_skipped=unresolved,
                 dropped_candidates=dropped_cands, unique_texts=len(texts), unique_queries=len({x["q"] for x in instances}),
                 unique_qids=len({x["qid"] for x in instances}),
                 pos_per_instance=round(sum(npos) / len(npos), 2), neg_per_instance=round(sum(nneg) / len(nneg), 2),
                 candidate_scorings=cand_pairs)
    payload = {"spec": spec, "stats": stats, "texts": texts, "instances": instances}
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    os.replace(tmp, out)
    print(f"[{task}/{variant}] {stats['n_instances']} inst | {stats['unique_texts']} texts | "
          f"{cand_pairs} cand-scorings | unresolved {unresolved} | dropped cands {dropped_cands}", flush=True)
    return out


def load(task: str, variant: str) -> dict:
    with open(cache_path(task, variant), "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--all"]:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--workers" else 6
        js = specs.jobs()
        with ProcessPoolExecutor(n) as ex:
            futs = {ex.submit(build, t, v): (t, v) for t, v in js}
            for f in as_completed(futs):
                t, v = futs[f]
                try: f.result()
                except Exception as e: print(f"[{t}/{v}] FAILED: {type(e).__name__}: {e}", flush=True)
    else:
        build(sys.argv[1], sys.argv[2], force="--force" in sys.argv)
