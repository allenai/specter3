"""Teacher-labelled training rows for steps iv-d (guide distillation) and v (training with the chosen teachers).
Per task, the chosen teacher (500q dev): ens = per-row z-score of zerank-2 + per-row z-score of the decider (v0 noul margin true - false),
dec = decider margin, zr = zerank-2 logit; belb: no teacher (not built). Rows:
  selected-row tasks: p85k5's rule-3 selections (zr_all/sel; positive + 10 zerank-filtered negatives, zerank scores) with texts and
                      candidate ids from the zerank scoring pairs (zr_all/pairs);
  quote: every zerank-scored quote pool row (zr_all/pairs/quote), i.e. a rule-3 selection made with the decider.
Rule 3 with the chosen teacher: drop negatives the teacher scores >= the positive; keep a row with >= K negatives left (K random ones).
Scale: teacher scores x c_task, c_task chosen so the mean entropy of softmax(scores / 2) over the task's rows equals zerank-2's at
temperature 2 on the same rows (training keeps gist_distill_teacher_temp = 2); quote (no zerank on its rows... it has them) same rule.
Outputs (OUT/<tag>/): sel/<task>.parquet (row_id, query_id, neg_doc_ids[K], teacher_scores[1+K]: the training loader's selection format)
and rows/<task>.jsonl.gz (row_id, query, cands [pos, negs...], scores) for the guide distillation.
Usage: build_teacher_rows.py <tag> [--subset g25k] [--k 10] [task ...]"""
import argparse, glob, gzip, json, os, random, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "/root/specterv3_development/scratch/jev"); import decider_eval as de
ZR = "/weka/aps/specter3/zr_all"; DEC = "/weka/aps/specter3/jev_decider/train_v0"; OUTR = "/weka/aps/specter3/teacher_rows"
TEACHER = {"abstractive_descriptions": "ens", "citations_mix5": "ens", "patent_citations": "ens", "search": "ens", "statement": "ens",
           "qasper_evidence_reranking": "ens", "paper": "dec", "quote": "dec", "patentmatch": "zr"}
SEL = {"abstractive_descriptions": "abstractive_descriptions_r3_k10", "citations_mix5": "citations_mix5_r3_k10", "search": "search_r3_k10",
       "qasper_evidence_reranking": "qasper_evidence_reranking_r3_k10", "patent_citations": "patent_citations_r3_k10",
       "paper": "paper_r3k5_p85_55", "statement": "statement_r3_k10", "patentmatch": "patentmatch_r3_k10"}


def dec_scores(task):
    out = {}
    for p in glob.glob(f"{DEC}/{task}/v12-fp32/noul_scores_*.jsonl"):
        for l in open(p):
            try:
                r = json.loads(l); out[r["id"]] = r["logits"][1] - r["logits"][0]
            except Exception:
                pass
    return out


def entropy(s, T):
    z = s / T; z = z - z.max(); p = np.exp(z); p /= p.sum(); return float(-(p * np.log(p + 1e-12)).sum())


def calibrate(rows_t, rows_zr):
    """c with mean H(softmax(c*t/2)) == mean H(softmax(zr/2)) (bisection on log c)"""
    target = np.mean([entropy(z, 2.0) for z in rows_zr]); lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2; h = np.mean([entropy(np.exp(mid) * t, 2.0) for t in rows_t])
        lo, hi = (mid, hi) if h > target else (lo, mid)        # entropy falls as c grows
    return float(np.exp((lo + hi) / 2)), float(target)


def zs(v):
    v = np.asarray(v, float); sd = v.std(); return (v - v.mean()) / (sd if sd > 0 else 1.0)


KT = {"paper": 5}                                          # p85k5 trains paper with 5 negatives (paper_r3k5_p85_55), the rest with 10


def quote_subset_rows(subset):
    """quote for the guide set: p85k5's own quote rows that the decider scored (train_v0_<subset>/quote: rows -> pair ids; texts parsed back
    from each request's state "Query:\n{q}\n\nCandidate:\n{d}" and checked against the pair id). No zerank on these rows."""
    req = {}
    for l in open(f"/weka/aps/specter3/jev_decider/train_v0_{subset}/quote/requests_noul.jsonl"):
        r = json.loads(l); st = r["request"]["state"]; q, d = st[len("Query:\n"):].split("\n\nCandidate:\n", 1)
        assert de.pair_id("", q, d) == r["id"]; req[r["id"]] = (q, d)
    rows = {}
    for l in gzip.open(f"/weka/aps/specter3/jev_decider/train_v0_{subset}/quote/rows.jsonl.gz", "rt"):
        r = json.loads(l); ps = r["pairs"]; q = req[ps[0]][0]
        rows[r["row_id"]] = dict(qid=r["row_id"], q=q, pos=(None, req[ps[0]][1], None, None), negs=[(None, req[p][1], None, None) for p in ps[1:]], ids=ps)
    return rows


def quote_zr_target():
    """zerank-2's mean entropy at T=2 over quote pool rows (positive + its negatives): the calibration target for quote's decider scores"""
    by = {}
    for p in sorted(glob.glob(f"{ZR}/scores/quote/part_*.parquet"))[:3]:
        x = pq.read_table(p, columns=["row_id", "label", "zr"]).to_pydict()
        for r, l, z in zip(x["row_id"], x["label"], x["zr"]): by.setdefault(r, [None, []]); (by[r].__setitem__(0, z) if str(l) == "1" else by[r][1].append(z))
    return [np.array([v[0]] + v[1][:10]) for v in by.values() if v[0] is not None and v[1]]


def build(task, tag, subset, K, kmin=None):
    K = KT.get(task, K); kmin = K if kmin is None else kmin; t = TEACHER[task]; D = dec_scores(task) if t != "zr" else {}
    keep_ids = None
    if subset:
        keep_ids = {json.loads(l)["row_id"] for l in gzip.open(f"/weka/aps/specter3/jev_decider/train_v0_{subset}/{task}/rows.jsonl.gz", "rt")} \
            if task != "patentmatch" else None
    # candidates per row with texts / ids / zerank scores, from the zerank scoring pairs
    want = None
    if task in SEL:
        sel = pq.read_table(f"{ZR}/sel/{SEL[task]}.parquet", columns=["row_id", "neg_doc_ids"]).to_pydict()
        want = {r: set(n) for r, n in zip(sel["row_id"], sel["neg_doc_ids"])}
    rows = {}
    for p in ([] if (subset and task == "quote") else sorted(glob.glob(f"{ZR}/scores/{task}/part_*.parquet"))):
        sc = pq.read_table(p).to_pydict()                               # row_id, query_id, cand, label, zr
        tx = pq.read_table(p.replace("/scores/", "/pairs/"), columns=["row_id", "cand", "qtext", "dtext"]).to_pydict()
        txt = {(r, c): (q, d) for r, c, q, d in zip(tx["row_id"], tx["cand"], tx["qtext"], tx["dtext"])}
        for r, qid, c, l, z in zip(sc["row_id"], sc["query_id"], sc["cand"], sc["label"], sc["zr"]):
            if want is not None and r not in want: continue
            if keep_ids is not None and r not in keep_ids: continue
            if want is not None and str(l) != "1" and c not in want[r]: continue
            q, d = txt[(r, c)]; e = rows.setdefault(r, dict(qid=str(qid), q=q, pos=None, negs=[]))
            item = (c, d, float(z), D.get(de.pair_id("", q, d)))
            if str(l) == "1": e["pos"] = item
            else: e["negs"].append(item)
    if subset and task == "quote":
        rows = quote_subset_rows(subset)
        for e in rows.values():
            e["pos"] = (None, e["pos"][1], 0.0, D.get(e["ids"][0])); e["negs"] = [(None, n[1], 0.0, D.get(i)) for n, i in zip(e["negs"], e["ids"][1:])]
    if subset and task == "patentmatch":                                  # zerank-only task: a seeded 25k of its selected rows
        ks = sorted(rows); random.Random(20261024).shuffle(ks); rows = {k: rows[k] for k in ks[:25000]}
    rng = random.Random(59); built, zr_rows, t_rows, stats = [], [], [], dict(rows=len(rows), no_pos=0, missing_dec=0, short=0, kept=0, negs_dropped=0)
    for r, e in rows.items():
        if e["pos"] is None or not e["negs"]: stats["no_pos"] += 1; continue
        cands = [e["pos"]] + e["negs"]
        zr = np.array([c[2] for c in cands])
        if t != "zr":
            if any(c[3] is None for c in cands): stats["missing_dec"] += 1; continue
            dv = np.array([c[3] for c in cands])
        s = zr if t == "zr" else (dv if t == "dec" else zs(zr) + zs(dv))
        keep = [i for i in range(1, len(cands)) if s[i] < s[0]]; stats["negs_dropped"] += len(cands) - 1 - len(keep)
        if len(keep) < kmin: stats["short"] += 1; continue
        pick = rng.sample(keep, min(K, len(keep))); idx = [0] + pick
        built.append((r, e["qid"], e["q"], [cands[i] for i in idx], s[idx])); zr_rows.append(zr[idx]); t_rows.append(s[idx]); stats["kept"] += 1
    if subset and task == "quote":
        zr_rows = quote_zr_target()                                      # no zerank on these rows: target from the quote pool
    c, target = (1.0, None) if t == "zr" else calibrate(t_rows, zr_rows)
    od = f"{OUTR}/{tag}"; os.makedirs(f"{od}/sel", exist_ok=True); os.makedirs(f"{od}/rows", exist_ok=True)
    pq.write_table(pa.table(dict(row_id=[b[0] for b in built], query_id=[b[1] for b in built], neg_doc_ids=[[x[0] for x in b[3][1:]] for b in built],
                                 teacher_scores=[[float(v * c) for v in b[4]] for b in built])), f"{od}/sel/{task}.parquet")
    with gzip.open(f"{od}/rows/{task}.jsonl.gz", "wt") as f:
        for b in built:
            f.write(json.dumps(dict(row_id=b[0], query=b[2], cands=[x[1] for x in b[3]], scores=[float(v * c) for v in b[4]])) + "\n")
    stats.update(teacher=t, scale=c, target_entropy=target, K=K)
    print(f"[{tag}] {task:26s} {json.dumps(stats)}", flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("tasks", nargs="*")
    ap.add_argument("--subset"); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--kmin", type=int, help="keep rows with >= kmin negatives left (default K: the training loader needs exactly K)"); a = ap.parse_args()
    for t in a.tasks or list(TEACHER):
        build(t, a.tag, a.subset, a.k, a.kmin)
