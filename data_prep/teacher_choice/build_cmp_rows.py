"""(2026-11-26) Teacher comparison (plan §4.5): L7-r3t's EXACT training rows (row ids + the same 10 negatives, ladder/sel) with the teacher scores
swapped to each task's best teacher on dev (per task vs L7-r3t, results page dev sets):
  ens (abstractive descriptions, citations, search, QASPER, patent citations, statement) = per-row z(zerank-2) + z(pplx-decider margin),
  dec (paper, quote) = pplx-decider margin (true - false logit), zr (PatentMatch: unchanged selection), none (BELB, S2AND: unchanged).
Only the teacher labels change (no second rule-3 pass, so no row is dropped); quote gains a teacher (L7-r3t gates it off).
Scale: c_task so the mean entropy of softmax(c * s / 2) over the task's rows equals zerank-2's on the same rows (as build_teacher_rows.py),
because training keeps gist_distill_teacher_temp = 2. Decider scores from every /weka/aps/specter3/jev_decider/train_v0*/<task> score dir.
-> /weka/aps/specter3/ladder/sel_teacherbest/<task>.parquet (row_id, query_id, neg_doc_ids, teacher_scores[11]); exits non-zero if any pair lacks
a decider score. Usage: build_cmp_rows.py [task ...]"""
import glob, json, os, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "/root/specterv3_development/scratch/jev"); import decider_eval as de
sys.path.insert(0, "/root/specterv3_development/scratch/teacher"); from build_teacher_rows import calibrate, zs
SEL = "/weka/aps/specter3/ladder/sel"; ZR = "/weka/aps/specter3/zr_all"; J = "/weka/aps/specter3/jev_decider"
OUT = "/weka/aps/specter3/ladder/sel_teacherbest"
TEACHER = {"abstractive_descriptions": "ens", "citations_mix5": "ens", "search": "ens", "qasper_evidence_reranking": "ens",
           "patent_citations": "ens", "statement": "ens", "paper": "dec", "quote": "dec"}
SELF = {t: (f"{t}_n100000_R10.parquet" if t == "quote" else None) for t in TEACHER}


def dec_scores(task):
    out = {}
    for p in glob.glob(f"{J}/train_v0*/{task}/v12-fp32/noul_scores_*.jsonl"):
        for l in open(p):
            try:
                r = json.loads(l); lg = r["logits"]; out[r["id"]] = lg[1] - lg[0] if isinstance(lg, list) else lg
            except Exception:
                pass
    return out


def build(task):
    t = TEACHER[task]; f = SELF[task] or os.path.basename(sorted(glob.glob(f"{SEL}/{task}_n*_R10r3t.parquet"))[0])
    sel = pq.read_table(f"{SEL}/{f}").to_pydict(); has_zr = "teacher_scores" in sel
    want = {r: list(n) for r, n in zip(sel["row_id"], sel["neg_doc_ids"])}
    D = dec_scores(task); pos, txt, zr = {}, {}, {}
    for p in sorted(glob.glob(f"{ZR}/pairs/{task}/*.parquet")):
        x = pq.read_table(p, columns=["row_id", "cand", "label", "qtext", "dtext"]).to_pydict()
        for r, c, l, q, d in zip(x["row_id"], x["cand"], x["label"], x["qtext"], x["dtext"]):
            if r not in want: continue
            if str(l) == "1": pos[r] = de.pair_id("", q, d)
            else: txt[(r, c)] = de.pair_id("", q, d)
    if not has_zr:   # quote: zerank-2 scores of the same rows, for the calibration target only
        for p in sorted(glob.glob(f"{ZR}/scores/{task}/part_*.parquet")):
            x = pq.read_table(p, columns=["row_id", "cand", "label", "zr"]).to_pydict()
            for r, c, l, z in zip(x["row_id"], x["cand"], x["label"], x["zr"]):
                if r in want: zr[(r, "POS" if str(l) == "1" else c)] = float(z)
    rows_s, rows_zr, missing = [], [], 0
    for i, r in enumerate(sel["row_id"]):
        ids = [pos.get(r)] + [txt.get((r, c)) for c in want[r]]
        dv = [D.get(x) if x else None for x in ids]
        z = np.array(sel["teacher_scores"][i]) if has_zr else np.array([zr.get((r, "POS"), np.nan)] + [zr.get((r, c), np.nan) for c in want[r]])
        if any(v is None for v in dv): missing += 1; rows_s.append(None); rows_zr.append(z); continue
        dv = np.array(dv); rows_s.append(dv if t == "dec" else zs(z) + zs(dv)); rows_zr.append(z)
    if missing: sys.exit(f"{task}: {missing} rows lack a decider score -- score them first (missing_bundle.py + decider workers)")
    ok = [i for i, z in enumerate(rows_zr) if not np.isnan(z).any()]
    c, target = calibrate([rows_s[i] for i in ok], [rows_zr[i] for i in ok])
    os.makedirs(OUT, exist_ok=True)
    pq.write_table(pa.table(dict(row_id=sel["row_id"], query_id=sel["query_id"], neg_doc_ids=sel["neg_doc_ids"],
                                 teacher_scores=[[float(v * c) for v in s] for s in rows_s])), f"{OUT}/{task}.parquet")
    inv = float(np.mean([(s[1:] >= s[0]).any() for s in rows_s]))
    print(f"{task:28s} teacher={t} rows={len(rows_s)} scale={c:.3f} target_H={target:.3f} rows_with_a_negative_at_or_above_positive={inv:.3f}", flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:] or list(TEACHER):
        build(t)
