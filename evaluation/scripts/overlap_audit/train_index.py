"""Build hash indexes of EXACTLY what the final recipe trained on (one file per training entry).

For each `*_train` entry of the recipe: read its row_selection_path (row_id, query_id, neg_doc_ids), pull those rows from the
query_records split, and rebuild each training row the way specter3.data_train._build_training_dataset_query_records does
(anchor = query_text, else the anchor doc's text; entity_marker_mode applied; positive = FIRST label>0 candidate; negatives =
the selection's neg_doc_ids; rows with no anchor / no positive text / positive == anchor are skipped). Doc texts are streamed
from document_store.arrow batch by batch (only the doc_ids needed), so memory stays at hashes.

Output: train_index/<entry>.pkl = dict(text={hash: rolebits}, pair={(qh, ph): row_id}, paper={key: rolebits},
title_loose={h: rolebits}, title_strict={h: rolebits}, stats=...). rolebits: 1 anchor, 2 positive, 4 negative.
Usage: python train_index.py [entry ...]   (default: all *_train entries, in parallel)
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pad
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROLE_NEG, ROLE_POS, ROLE_Q, paper_keys, text_hash, title_keys  # noqa: E402

REPO = "/root/specterv3_development"
RECIPE = f"{REPO}/components/specter3_training/configs/recipe_ladder_newL7r3t_mrl.yaml"
LOCAL_MIRROR = "/weka/aps/specter3/job_cache"   # verified 2026-11-25: docstore ETags + train-split parquet sizes match S3
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_index")
sys.path.insert(0, f"{REPO}/components/specter3_training/src")
from specter3.data_io import _apply_entity_marker_mode  # noqa: E402


def local(p):
    return f"{LOCAL_MIRROR}/{p.removeprefix('s3://')}" if p.startswith("s3://") else p


def entries():
    cfg = yaml.safe_load(open(RECIPE))
    return [d for d in cfg["data"]["datasets"] if d["name"].endswith("_train")]


def build(spec):
    t0 = time.time()
    name = spec["name"]
    root = local(spec["path"].rstrip("/"))
    qr = f"{root}/query_records/dataset_setting={spec['dataset_setting']}/split={spec['split']}"
    ds_path = f"{root}/document_store.arrow"
    numeric_ns = "s2" if any(k in name for k in ("citations_mix5", "search")) else None   # original_document_id = S2 corpus id there
    emm = spec.get("entity_marker_mode")
    sel = pq.read_table(spec["row_selection_path"], columns=["row_id", "query_id", "neg_doc_ids"]).to_pydict()
    sel_negs = dict(zip(sel["row_id"], sel["neg_doc_ids"]))
    import glob
    files = sorted(glob.glob(f"{qr}/**/*.parquet", recursive=True))
    dset = pad.dataset(files, format="parquet")
    cols = [c for c in ["row_id", "query_id", "query_text", "doc_id", "candidates"] if c in dset.schema.names]
    tab = dset.to_table(columns=cols, filter=pc.field("row_id").isin(pa.array(list(sel_negs))))
    rows = tab.to_pydict()
    n = len(rows["row_id"])
    assert n == len(sel_negs), (name, n, len(sel_negs))
    del tab
    need = set()
    recs = []
    for i in range(n):
        qt = rows["query_text"][i] if "query_text" in rows else None
        adoc = rows["doc_id"][i] if "doc_id" in rows else None
        cands = json.loads(rows["candidates"][i]) if isinstance(rows["candidates"][i], str) else rows["candidates"][i]
        pos = [c["doc_id"] for c in cands if (c.get("label") or 0) > 0]
        negs = list(sel_negs[rows["row_id"][i]])
        recs.append((rows["row_id"][i], rows["query_id"][i], qt, adoc, pos[0] if pos else None, negs))
        if not qt and adoc:
            need.add(adoc)
        if pos:
            need.add(pos[0])
        need.update(negs)
    del rows
    # stream the docstore, keep only the needed docs' hashes / keys
    doc = {}   # doc_id -> (text_hash, paper_keys, title_loose, title_strict, raw text (anchors only, for entity markers))
    anchor_docs = {r[3] for r in recs if not r[2] and r[3]}
    f = pa.ipc.open_file(pa.memory_map(ds_path, "r"))
    id_col = "doc_id" if "doc_id" in f.schema.names else "id"
    need_arr = pa.array(list(need))
    have = set(f.schema.names)
    for bi in range(f.num_record_batches):
        b = f.get_batch(bi)
        m = pc.is_in(b.column(id_col), value_set=need_arr)
        if not pc.any(m).as_py():
            continue
        b = b.filter(m).to_pydict()
        for j, did in enumerate(b[id_col]):
            if did in doc:
                continue
            txt = b["text"][j]
            pk = paper_keys(did, b["corpus_id"][j] if "corpus_id" in have else "", b["original_document_id"][j] if "original_document_id" in have else "",
                            numeric_ns)
            tl, ts = title_keys(txt)
            doc[did] = (text_hash(txt), pk, tl, ts, txt if did in anchor_docs else None)
    out = dict(text={}, pair={}, paper={}, title_loose={}, title_strict={}, examples={})

    def add(d, k, role):
        if k is not None:
            d[k] = d.get(k, 0) | role

    def add_doc(did, role):
        e = doc.get(did)
        if e is None:
            return None
        add(out["text"], e[0], role)
        for k in e[1]:
            add(out["paper"], k, role)
        add(out["title_loose"], e[2], role)
        add(out["title_strict"], e[3], role)
        return e[0]

    st = dict(selected=n, built=0, skip_no_anchor=0, skip_no_pos=0, skip_pos_eq_anchor=0, skip_missing_neg=0, docs_found=len(doc), docs_needed=len(need))
    for row_id, qid, qt, adoc, pos, negs in recs:
        atxt = qt or (doc[adoc][4] if adoc in doc else None)
        if not atxt:
            st["skip_no_anchor"] += 1
            continue
        atxt = _apply_entity_marker_mode(atxt, emm)
        if not pos or pos not in doc:
            st["skip_no_pos"] += 1
            continue
        ah = text_hash(atxt)
        if doc[pos][0] == ah:
            st["skip_pos_eq_anchor"] += 1
            continue
        if any(d not in doc for d in negs):
            st["skip_missing_neg"] += 1
            continue
        st["built"] += 1
        add(out["text"], ah, ROLE_Q)
        akeys = set()
        if adoc and adoc in doc:
            akeys = doc[adoc][1]
            add(out["title_loose"], doc[adoc][2], ROLE_Q)
            add(out["title_strict"], doc[adoc][3], ROLE_Q)
        akeys = akeys | paper_keys(doc_id=str(qid) if "belb" in name else "")
        for k in akeys:
            add(out["paper"], k, ROLE_Q)
        ph = add_doc(pos, ROLE_POS)
        for d in negs:
            add_doc(d, ROLE_NEG)
        out["pair"][(ah, ph)] = row_id
    st["seconds"] = round(time.time() - t0, 1)
    st.update(n_text=len(out["text"]), n_pair=len(out["pair"]), n_paper=len(out["paper"]), n_title_loose=len(out["title_loose"]),
              n_title_strict=len(out["title_strict"]))
    out["stats"] = st
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.pkl", "wb") as fh:
        pickle.dump(out, fh, protocol=5)
    print(name, json.dumps(st), flush=True)
    return name, st


if __name__ == "__main__":
    specs = entries()
    if len(sys.argv) > 1:
        specs = [s for s in specs if s["name"] in sys.argv[1:]]
    with Pool(len(specs)) as p:
        res = p.map(build, specs, chunksize=1)
    json.dump(dict(res), open(f"{OUT}/stats.json", "w"), indent=1)
