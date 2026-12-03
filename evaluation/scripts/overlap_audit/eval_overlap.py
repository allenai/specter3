"""Train/eval overlap audit: for every eval set (51 test 500q sets, 28 dev sets, haystack query sides) measure how much of it
the final recipe (recipe_ladder_newL7r3t_mrl.yaml) trained on. Needs train_index/*.pkl (train_index.py) and evalstores/
(fetch_evalstores.sh). Writes results.json + examples.json. Re-run: python eval_overlap.py

Measures per set (unique items):
  q_seen   % eval queries whose normalized text appears anywhere in training (anchor, positive or negative of any task)
  pos_seen % eval positive docs whose normalized text appears anywhere in training
  pair_seen % eval (query, positive) pairs that are a trained (anchor, positive) pair (pair_rev: reversed direction)
  q_paper / pos_paper: % whose PAPER appears in training (S2 corpus id / arXiv / patent id / PMID, else title+first-20-abstract-words
       key; *_paper_only = paper seen while the text itself is not); *_title_loose = title-only (>= 6 words) upper bound
Each is split into same-task (the eval set's own training entry) and cross-task (any OTHER training entry), with a role
breakdown (anchor / positive / negative only).
"""
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ROLE_NEG, ROLE_POS, ROLE_Q, paper_keys, text_hash, title_keys  # noqa: E402

S = "/root/specterv3_development/scratch"
T500 = "/weka/aps/specter3/devtest_t500/cache"
DF4 = "/weka/aps/specter3/devfull4/cache"
HAY = "/weka/aps/specter3/haystack"
JC = "/weka/aps/specter3/job_cache"
V5 = "gpt_sol_6_1_labels_cached_500q"
VT = "gpt_sol_6_1_labels_cached_test_500q"

# 2026-12-02 (user: every result on the opt-in copies): OVERLAP_OPTIN=1 -> the 7 Asta-derived test / dev sets from their opt-in payloads
# (/weka/aps/specter3/optin/cache, collection v108/v116 *_opt_in v4) and the haystack query sides from the v116 data; out results_optin.json.
OPTIN = os.environ.get("OVERLAP_OPTIN") == "1"; OC = "/weka/aps/specter3/optin/cache"; LQV = "pf_required_criteria_appended_v3_gpt_labels_500q"
OPT_TEST = {"quote": f"{OC}/quote__{VT}_opt_in.pkl", "paper": f"{OC}/paper__{VT}_opt_in.pkl", "statement": f"{OC}/statement__{VT}_opt_in.pkl",
            "abstractive_descriptions": f"{OC}/abstractive_descriptions__{VT}_opt_in.pkl",
            "quote_long_context": f"{OC}/quote_long_context__{VT}_long_context_opt_in.pkl",
            "lq_quote_test": f"{OC}/lq_quote_test__{LQV}_opt_in.pkl", "lq_paper_test": f"{OC}/lq_paper_test__{LQV}_opt_in.pkl"}
OPT_DEV = {"quote": f"{OC}/quote__{V5}_opt_in.pkl", "paper": f"{OC}/paper__{V5}_opt_in.pkl", "statement": f"{OC}/statement__{V5}_opt_in.pkl",
           "abstractive_descriptions": f"{OC}/abstractive_descriptions__{V5}_opt_in.pkl",
           "quote_long_context": f"{OC}/quote_long_context__{V5}_long_context_opt_in.pkl",
           "lq_quote": f"{OC}/lq_quote__{LQV}_opt_in.pkl", "lq_paper": f"{OC}/lq_paper__{LQV}_opt_in.pkl"}
TRAIN = ["abstractive_descriptions_train", "citations_mix5_train", "search_train", "qasper_evidence_reranking_train", "patent_citations_train",
         "patentmatch_train", "quote_train", "belb_entity_linking_train", "paper_train", "statement_train", "s2and_author_disambiguation_train"]
TI = {t: i for i, t in enumerate(TRAIN)}
SHORT = {t: t.replace("_train", "").replace("_evidence_reranking", "").replace("_author_disambiguation", "").replace("_entity_linking", "")
         for t in TRAIN}


def same_task(name: str):
    n = name.lower()
    for keys, t in ((("abstractive",), "abstractive_descriptions_train"),
                    (("patent_citations", "citation_triplets_patents"), "patent_citations_train"),
                    (("citations_mix5", "citation_triplets_mix5"), "citations_mix5_train"),
                    (("qasper",), "qasper_evidence_reranking_train"), (("patentmatch",), "patentmatch_train"),
                    (("belb",), "belb_entity_linking_train"), (("s2and",), "s2and_author_disambiguation_train"),
                    (("statement",), "statement_train")):
        if any(k in n for k in keys):
            return t
    if n.startswith("search") or "filtering_queue_search" in n:
        return "search_train"
    if n in ("quote", "quote_long_context", "lq_quote", "internal_quote", "internal_quote_long_context"):
        return "quote_train"
    if n in ("paper", "lq_paper", "internal_paper"):
        return "paper_train"
    return None


def numeric_ns(root: str):
    """Namespace of a bare numeric original_document_id in this eval source (None = do not use)."""
    if any(k in root for k in ("citation_triplets_mix5", "filtering_queue_search", "mdcr", "litsearch", "mesh_v8j", "scifact")):
        return "s2"
    if "relish" in root:
        return "pmid"
    return None


QUERY_IS_TITLE = {"scidocs", "patenteb_title2full"}   # queries are bare titles

# ---------------------------------------------------------------- training index (merged; bits = 3 * task_idx + role_bit_pos)


def load_train():
    idx = {k: {} for k in ("text", "paper", "title_loose", "title_strict")}
    pair = {}
    stats = {}
    for t in TRAIN:
        d = pickle.load(open(f"{HERE}/train_index/{t}.pkl", "rb"))
        stats[t] = d["stats"]
        sh = 3 * TI[t]
        for k in idx:
            dst = idx[k]
            for h, r in d[k].items():
                dst[h] = dst.get(h, 0) | (r << sh)
        for (a, p), rid in d["pair"].items():
            e = pair.get((a, p))
            if e is None:
                pair[(a, p)] = (1 << TI[t], rid)
            else:
                pair[(a, p)] = (e[0] | (1 << TI[t]), e[1])
        print("loaded", t, {k: len(v) for k, v in idx.items()}, len(pair), flush=True)
    return idx, pair, stats


def task_mask(t):
    return 0b111 << (3 * TI[t])


ALL_MASK = (1 << (3 * len(TRAIN))) - 1
QP_MASK = sum((ROLE_Q | ROLE_POS) << (3 * i) for i in range(len(TRAIN)))   # roles anchor/positive in any task
# entries whose documents are whole papers (title + abstract); in the others (quote, statement, abstractive, qasper, patentmatch,
# BELB) a paper id only means a SNIPPET of that paper (or a KB entry / claim) was seen
FULL_TASKS = ["citations_mix5_train", "search_train", "paper_train", "patent_citations_train", "s2and_author_disambiguation_train"]
FULL_MASK = sum(0b111 << (3 * TRAIN.index(t)) for t in FULL_TASKS)


def decode(bits):
    """bits -> {task_short: 'q'/'p'/'n' roles}"""
    out = {}
    for t, i in TI.items():
        r = (bits >> (3 * i)) & 0b111
        if r:
            out[SHORT[t]] = "".join(c for c, b in (("q", ROLE_Q), ("p", ROLE_POS), ("n", ROLE_NEG)) if r & b)
    return out


# ---------------------------------------------------------------- eval docstores (text hash -> paper keys)
_store_cache = {}


def store_lookup(root: str):
    """normalized-text hash -> set(paper keys) for an eval source's document_store.arrow."""
    if root in _store_cache:
        return _store_cache[root]
    cands = [f"{HERE}/evalstores/{root}/document_store.arrow", f"{JC}/{root}/document_store.arrow"]
    p = next((c for c in cands if os.path.exists(c)), None)
    m = {}
    if p is None:
        print("  !! no docstore for", root, flush=True)
    else:
        ns = numeric_ns(root)
        f = pa.ipc.open_file(pa.memory_map(p, "r"))
        names = set(f.schema.names)
        need = [c for c in ("doc_id", "text", "corpus_id", "original_document_id") if c in names]
        for bi in range(f.num_record_batches):
            b = f.get_batch(bi).select(need).to_pydict()
            for j in range(len(b["doc_id"])):
                h = text_hash(b["text"][j])
                ks = paper_keys(b["doc_id"][j], b.get("corpus_id", [""] * (j + 1))[j], b.get("original_document_id", [""] * (j + 1))[j], ns)
                if ks:
                    m.setdefault(h, set()).update(ks)
    _store_cache[root] = m
    return m


# ---------------------------------------------------------------- per-set measurement


class Acc:
    """Counts for one item type (queries or positives)."""

    def __init__(self):
        self.c = defaultdict(int)

    def add(self, flags: dict):
        self.c["n"] += 1
        for k, v in flags.items():
            if v:
                self.c[k] += 1

    def pct(self):
        n = max(self.c["n"], 1)
        return {"n": self.c["n"], **{k: round(100.0 * v / n, 3) for k, v in self.c.items() if k != "n"}}


def item_flags(raw, h, keys, idx, same, whole_is_title=False):
    tb = idx["text"].get(h, 0) if h is not None else 0
    tl, ts = title_keys(raw, whole_is_title)
    ib = 0
    for k in keys:
        ib |= idx["paper"].get(k, 0)
    sb = idx["title_strict"].get(ts, 0) if ts is not None else 0
    pb = ib | sb
    fb = (ib & FULL_MASK) | sb          # the paper's title/abstract itself was a training document
    lb = pb | (idx["title_loose"].get(tl, 0) if tl is not None else 0)
    sm = task_mask(same) if same else 0
    xm = ALL_MASK & ~sm
    f = dict(seen=bool(tb), seen_same=bool(tb & sm), seen_cross=bool(tb & xm), seen_cross_qp=bool(tb & xm & QP_MASK),
             seen_cross_neg_only=bool(tb & xm) and not (tb & xm & QP_MASK),
             has_paper_id=bool(keys or ts is not None),
             paper=bool(pb), paper_same=bool(pb & sm), paper_cross=bool(pb & xm), paper_cross_qp=bool(pb & xm & QP_MASK),
             paper_only=bool(pb) and not tb, paper_only_cross=bool(pb & xm) and not (tb & xm),
             paper_full=bool(fb), paper_full_same=bool(fb & sm), paper_full_cross=bool(fb & xm), paper_full_cross_qp=bool(fb & xm & QP_MASK),
             paper_full_only=bool(fb) and not tb, paper_by_title_only=bool(sb) and not ib,
             seen_same_qp=bool(tb & sm & QP_MASK),
             title_loose=bool(lb), title_loose_cross=bool(lb & xm))
    return f, tb, pb


def measure(name, group, kind, items, idx, pair, root_of, examples):
    """items: iterable of (query_raw, [pos_raw...], root, qid). Unique by normalized text."""
    same = same_task(name)
    qacc, pacc = Acc(), Acc()
    pairs = defaultdict(int)
    seen_q, seen_p, seen_pair = set(), set(), set()
    wt = name in QUERY_IS_TITLE
    ex = []
    n_inst = 0
    for qraw, poss, root, qid in items:
        n_inst += 1
        lk = store_lookup(root) if root else {}
        qh = text_hash(qraw)
        if qh not in seen_q:
            seen_q.add(qh)
            keys = set(lk.get(qh, ())) | paper_keys(doc_id=str(qid) if "belb" in name else "")
            f, tb, pb = item_flags(qraw, qh, keys, idx, same, wt)
            qacc.add(f)
            if f["seen_cross"] or f["paper_cross"]:
                ex.append(dict(kind="query", text=qraw[:300], text_seen_in=decode(tb), paper_seen_in=decode(pb) if not tb else {}))
        for praw in poss:
            ph = text_hash(praw)
            if ph not in seen_p:
                seen_p.add(ph)
                f, tb, pb = item_flags(praw, ph, lk.get(ph, set()), idx, same)
                pacc.add(f)
                if f["seen_cross"] or f["paper_cross"]:
                    ex.append(dict(kind="positive", text=praw[:300], text_seen_in=decode(tb), paper_seen_in=decode(pb) if not tb else {}))
            if (qh, ph) in seen_pair:
                continue
            seen_pair.add((qh, ph))
            pairs["n"] += 1
            e = pair.get((qh, ph))
            er = pair.get((ph, qh))
            sb = (1 << TI[same]) if same else 0
            if e:
                pairs["seen"] += 1
                pairs["seen_same"] += bool(e[0] & sb)
                pairs["seen_cross"] += bool(e[0] & ~sb)
                ex.append(dict(kind="PAIR", query=qraw[:300], positive=praw[:200], train_tasks=[SHORT[t] for t in TRAIN if e[0] >> TI[t] & 1],
                               train_row_id=e[1]))
            if er:
                pairs["seen_rev"] += 1
                pairs["seen_rev_cross"] += bool(er[0] & ~sb)
                ex.append(dict(kind="PAIR_REVERSED", query=qraw[:300], positive=praw[:200],
                               train_tasks=[SHORT[t] for t in TRAIN if er[0] >> TI[t] & 1], train_row_id=er[1]))
            if e or er:
                pairs["seen_either"] += 1
    np_ = max(pairs["n"], 1)
    res = dict(set=name, group=group, kind=kind, same_task_train=same, n_instances=n_inst, queries=qacc.pct(), positives=pacc.pct(),
               pairs={"n": pairs["n"], **{k: round(100.0 * v / np_, 3) for k, v in pairs.items() if k != "n"},
                      **{f"count_{k}": v for k, v in pairs.items() if k != "n"}})
    examples[f"{kind}:{name}"] = dict(pairs=[e for e in ex if e["kind"].startswith("PAIR")][:100],
                                      items=[e for e in ex if not e["kind"].startswith("PAIR")][:100])
    return res


def pkl_items(paths):
    for p in paths:
        d = pickle.load(open(p, "rb"))
        root = d["spec"]["root"]
        tx = d["texts"]
        for ins in d["instances"]:
            yield tx[ins["q"]], [tx[i] for i in ins["pos"]], root, ins.get("qid")


def hay_items(ddir):
    """Haystack dataset: query side (query_text, else anchor doc) + label-1 qrels positives from its document_store.arrow."""
    f = pa.ipc.open_file(pa.memory_map(f"{ddir}/document_store.arrow", "r"))
    t = f.read_all().select(["doc_id", "text"]).to_pydict()
    txt = dict(zip(t["doc_id"], t["text"]))
    del t
    for qf in sorted(glob.glob(f"{ddir}/queries/**/*.parquet", recursive=True)):
        q = pq.read_table(qf).to_pydict()
        rf = qf.replace("/queries/", "/qrels/")
        r = pq.read_table(rf, columns=["query_id", "doc_id", "label"]).to_pydict() if os.path.exists(rf) else {"query_id": []}
        pos = defaultdict(list)
        for qi, di, lab in zip(r["query_id"], r.get("doc_id", []), r.get("label", [])):
            if str(lab) not in ("0", "", "None") and di in txt:
                pos[qi].append(txt[di])
        for i, qid in enumerate(q["query_id"]):
            qt = (q.get("query_text") or [None] * (i + 1))[i]
            if not qt or qt == "None":
                ad = (q.get("anchor_doc_id") or [None] * (i + 1))[i]
                qt = txt.get(ad)
            if qt:
                yield qt, pos.get(qid, []), None, qid


def hay_store(ddir, ns_root):
    """Paper keys for a haystack docstore (registered under the haystack root key)."""
    p = f"{ddir}/document_store.arrow"
    ns = numeric_ns(ns_root)
    f = pa.ipc.open_file(pa.memory_map(p, "r"))
    names = set(f.schema.names)
    m = {}
    t = f.read_all().select([c for c in ("doc_id", "text", "corpus_id", "original_document_id") if c in names]).to_pydict()
    for j in range(len(t["doc_id"])):
        ks = paper_keys(t["doc_id"][j], (t.get("corpus_id") or [""] * (j + 1))[j], (t.get("original_document_id") or [""] * (j + 1))[j], ns)
        if ks:
            m.setdefault(text_hash(t["text"][j]), set()).update(ks)
    return m


def test_sets():
    ts = json.load(open(f"{S}/finalpage/data.json"))["test_sets"]
    out = []
    for s, v in ts.items():
        if s == "adhteb":
            ps = [f"{T500}/adhteb_{x}__{VT}.pkl" for x in ("adni", "amed", "epad", "nacc")]
        elif s == "quote_long_context":
            ps = [f"{DF4}/quote_long_context__{VT}_long_context.pkl"]
        elif s == "s2and_v2":
            ps = [f"{DF4}/s2and_author_disambiguation_v2__test.pkl"]
        else:
            ps = [f"{T500}/{s}__{VT}.pkl"]
        if OPTIN and s in OPT_TEST: ps = [OPT_TEST[s]]
        out.append((s, v["group"], ps))
    return out


def dev_sets():
    sys.path.insert(0, f"{S}/finalpage")
    src = open(f"{S}/finalpage/build_data.py").read()
    ns = {}
    exec(src[src.index("V5 ="):src.index("def dev_path")], ns)   # OWN / HO / VAR / TASK definitions only
    out = []
    for s in ns["OWN"] + ns["HO"]:
        t, v = ns["TASK"].get(s, s), ns["VAR"].get(s, V5)
        out.append((s, "dev_trained" if s in ns["OWN"] else "dev_heldout", [OPT_DEV[s]] if OPTIN and s in OPT_DEV else [f"{DF4}/{t}__{v}.pkl"]))
    return out


def main():
    idx, pair, tstats = load_train()
    results, examples = [], {}
    for kind, sets in (("test", test_sets()), ("dev", dev_sets())):
        for s, g, ps in sets:
            miss = [p for p in ps if not os.path.exists(p)]
            if miss:
                print("MISSING", s, miss, flush=True)
                results.append(dict(set=s, group=g, kind=kind, missing=miss))
                continue
            r = measure(s, g, kind, pkl_items(ps), idx, pair, None, examples)
            r["payloads"] = ps
            results.append(r)
            print(kind, s, "q", r["queries"].get("seen", 0), "pos", r["positives"].get("seen", 0), "pair", r["pairs"].get("seen", 0),
                  "qpaper", r["queries"].get("paper", 0), "pospaper", r["positives"].get("paper", 0), flush=True)
    for v in (("v116_main", "optin_v116_lc", "optin_v116_lq", "v101") if OPTIN else ("v97", "v98", "v101")):
        for ddir in sorted(glob.glob(f"{HAY}/{v}/*/")):
            ddir = ddir.rstrip("/")
            ds = os.path.basename(ddir)
            root = "haystack::" + ddir
            _store_cache[root] = hay_store(ddir, ds)
            items = ((q, p, root, qid) for q, p, _, qid in hay_items(ddir))
            r = measure(ds, "haystack", f"haystack_{v}", items, idx, pair, None, examples)
            r["path"] = ddir
            results.append(r)
            print("haystack", v, ds, "q", r["queries"].get("seen", 0), "pos", r["positives"].get("seen", 0), "pair", r["pairs"].get("seen", 0),
                  "qpaper", r["queries"].get("paper", 0), flush=True)
    json.dump(dict(recipe="components/specter3_training/configs/recipe_ladder_newL7r3t_mrl.yaml", train_stats=tstats, results=results),
              open(f"{HERE}/results{'_optin' if OPTIN else ''}.json", "w"), indent=1)
    json.dump(examples, open(f"{HERE}/examples{'_optin' if OPTIN else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
