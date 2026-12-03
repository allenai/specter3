"""Shared (task, query_id, cand) -> zerank-2 score cache for the scorers: built from every scored shard of the task (scores/<task>/part_*.parquet) and,
for citations, the earlier 200k-row citation scores (trap_exp/zr/shard*.parquet; row_id -> query_id via annot.parquet). Same model + max_length, and
KEY = hash of the exact (query text, candidate text) the cross-encoder sees (query_id is NOT safe: in statement one query_id covers several query
texts). Only shards with texts (pairs/<task>/*.parquet) feed the cache, so the earlier 200k citation scores are not reused."""
import glob
import pyarrow.parquet as pq
R = "/weka/aps/specter3/zr_all"; _C = {}

import hashlib
_h = lambda q, d: hashlib.blake2b((q + "\x00" + d).encode(), digest_size=16).digest()

def task_cache(task):
    if task not in _C:
        m = {}
        for f in glob.glob(f"{R}/scores/{task}/part_*.parquet"):
            p = f.replace("/scores/", "/pairs/")
            t = pq.read_table(p, columns=["qtext", "dtext"]).to_pydict(); z = pq.read_table(f, columns=["zr"]).column(0).to_pylist()
            m.update(zip(map(_h, t["qtext"], t["dtext"]), z))
        _C[task] = m
    return _C[task]

def score_with_cache(task, t, ce, bs=4000, stop=None):
    """t = pair-shard dict; fills cached pairs, scores each missing unique (query_id, cand) once (length-sorted). Returns (scores, n_scored, n_cached)."""
    import numpy as np
    C = task_cache(task); keys = list(map(_h, t["qtext"], t["dtext"])); sc = np.zeros(len(keys), dtype=np.float32)
    first = {}
    for i, k in enumerate(keys):
        if k not in C and k not in first: first[k] = i
    todo = sorted(first.values(), key=lambda i: len(t["qtext"][i]) + len(t["dtext"][i]))
    for b in range(0, len(todo), bs):
        if stop and stop(): return None, 0, 0
        idx = todo[b:b + bs]; s = ce.score([(t["qtext"][i], t["dtext"][i]) for i in idx])
        for i, v in zip(idx, s): C[keys[i]] = float(v)
    for i, k in enumerate(keys): sc[i] = C[k]
    return sc, len(todo), len(keys) - len(todo)
