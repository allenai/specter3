"""Is base harrier a worse GIST false-negative filter when the training texts are not in its default format?

Replays the GIST guide's masking decision on random training micro-batches (rank-synced: one dataset per step, 4 ranks x 32
rows gathered = 128 rows, each anchor sees all 128 positives and 128 x k explicit negatives) in each prompt-format run's input
format, with the exact loss rule (loss.gist_margin -0.1, absolute; own positive and own explicit negatives never masked;
same-query in-batch positives masked by sqmask regardless of the guide, so excluded here). The training data is identical in
all five runs, so the same rows are formatted five ways and only the guide's view differs.

Reference: zerank-2 on RAW texts (same as the distillation teacher, max_length 2048). A candidate is a reference false negative
when zerank scores it at least as high as the anchor's own positive. Pool for zerank: for 32 anchors per batch, the union over
formats of each format's top-5 eligible candidates by guide similarity, every candidate any format masks (top 10), and 3 random
eligible candidates.

Stages (OUT=/weka/aps/specter3/guide_mask):
  sample             CPU: build the p85k5 training datasets, draw NB batches per dataset, per-format prefixes  -> sample.pkl
  encode i/N         GPU: guide embeddings of every formatted text (shard by hash)                         -> emb/<i>.npz
  mask               CPU: masks + stats per format, zerank pool                                            -> mask.pkl
  zerank i/N         GPU: zerank-2 scores for the pool (shard by hash)                                     -> zr/<i>.npz
  report             CPU: mask rates, precision/recall vs zerank                                           -> report.json
"""
import hashlib, json, os, pickle, sys
import numpy as np

sys.path.insert(0, "/root/specterv3_development/components/specter3_training/src")
sys.path.insert(0, "/root/specter3-reranker-baseline")
OUT = os.environ.get("GM_OUT", "/weka/aps/specter3/guide_mask")
DEV = os.environ.get("GM_DEVICE", "cuda")
CFG = "/root/specterv3_development/components/specter3_training/configs"
FORMATS = {"std": "recipe_mt_hyb_p85k5_sqmask.yaml", "i": "recipe_mt_p85k5_fmt_noprompt.yaml", "ii": "recipe_mt_p85k5_fmt_bothprompt.yaml",
           "iii": "recipe_mt_p85k5_fmt_symnoprompt.yaml", "iv": "recipe_mt_p85k5_fmt_intent.yaml"}
if os.environ.get("GM_CONFIG"):   # 2026-11-26: one format = the given recipe (e.g. the final recipe, recipe_ladder_newL7r3t.yaml)
    FORMATS = {"std": os.environ["GM_CONFIG"]}
NB, ROWS, POOL_ANCHORS, TOPK, MASK_CAP, NRAND, MARGIN = 16, 128, 32, 5, 10, 3, -0.1
GUIDE, MAXLEN = "microsoft/harrier-oss-v1-0.6b", 4096
h = lambda s: hashlib.sha1(s.encode()).hexdigest()


def stage_sample():
    from specter3.config import load_config
    from specter3.data_train import build_train_datasets
    from specter3.instructions import query_prefix, doc_prefix
    prefixes = {}
    for f, y in FORMATS.items():
        c = load_config(f"{CFG}/{y}")
        for d in c.data.datasets:
            if d.split == "train":
                on = c.training.train_with_prompts and d.prompt
                prefixes.setdefault(d.name, {})[f] = ((query_prefix(d.prompt, d.query_type), doc_prefix(d.prompt, d.candidate_type))
                                                      if on else ("", ""))
    cfg = load_config(f"{CFG}/{FORMATS['std']}")
    train = [d for d in cfg.data.datasets if d.split == "train"]
    for d in train:
        d.query_group_label = True
    dsets = build_train_datasets(train, data_cfg=cfg.data, global_seed=cfg.seed)
    rng = np.random.default_rng(0); batches = {}
    for name, ds in dsets.items():
        negc = sorted([c for c in ds.column_names if c.startswith("negative_")], key=lambda c: int(c.split("_")[1]))
        idx = rng.permutation(len(ds))[:NB * ROWS]
        sub = ds.select(idx.tolist()).to_dict()
        batches[name] = [dict(anchor=sub["anchor"][b * ROWS:(b + 1) * ROWS], positive=sub["positive"][b * ROWS:(b + 1) * ROWS],
                              negs=[sub[c][b * ROWS:(b + 1) * ROWS] for c in negc],
                              gid=[int(l[0]) for l in sub["label"][b * ROWS:(b + 1) * ROWS]]) for b in range(NB)]
        print(f"[sample] {name}: {len(ds)} rows, {len(negc)} neg cols, prefixes " +
              " | ".join(f"{f}={prefixes[name][f]!r}" for f in FORMATS), flush=True)
    pickle.dump(dict(prefixes=prefixes, batches=batches), open(f"{OUT}/sample.pkl.tmp", "wb")); os.replace(f"{OUT}/sample.pkl.tmp", f"{OUT}/sample.pkl")


def _texts(S):
    """every formatted string the guide sees, per format"""
    out = set()
    for name, bs in S["batches"].items():
        for f in FORMATS:
            qp, dp = S["prefixes"][name][f]
            for b in bs:
                out.update(qp + a for a in b["anchor"]); out.update(dp + p for p in b["positive"])
                for col in b["negs"]: out.update(dp + n for n in col if n)
    return sorted(out)


def stage_encode(i, n):
    import torch
    from sentence_transformers import SentenceTransformer
    S = pickle.load(open(f"{OUT}/sample.pkl", "rb"))
    todo = [t for t in _texts(S) if int(h(t)[:8], 16) % n == i]
    kw = {"torch_dtype": torch.bfloat16} if DEV == "cuda" else {}
    try:
        import flash_attn  # noqa: F401
        if DEV == "cuda": kw["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass
    m = SentenceTransformer(GUIDE, device=DEV, model_kwargs=kw); m.max_seq_length = MAXLEN   # = the student's tokens
    print(f"[encode {i}/{n}] {len(todo)} texts, {kw}", flush=True)
    E = m.encode(todo, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    os.makedirs(f"{OUT}/emb", exist_ok=True)
    np.savez(f"{OUT}/emb/{i}.npz.tmp.npz", keys=np.array([h(t) for t in todo]), emb=E.astype(np.float16))
    os.replace(f"{OUT}/emb/{i}.npz.tmp.npz", f"{OUT}/emb/{i}.npz")


def _load(kind):
    import glob
    d = {}
    for p in glob.glob(f"{OUT}/{kind}/*.npz"):
        z = np.load(p)
        d.update(zip(z["keys"].tolist(), z["emb" if kind == "emb" else "score"]))
    return d


def stage_mask():
    S = pickle.load(open(f"{OUT}/sample.pkl", "rb")); E = _load("emb"); rng = np.random.default_rng(1)
    stats, pool = {}, {}            # stats[(f, name)] -> counts; pool[(name, b, i, cid)] -> per-format guide view
    for name, bs in S["batches"].items():
        for b_i, b in enumerate(bs):
            k = len(b["negs"]); R = len(b["anchor"])
            raw = [b["positive"]] + b["negs"]                     # block 0 = positives, 1..k = explicit negatives
            present = np.array([[bool(t) for t in col] for col in raw])          # [1+k, R]
            gid = np.array(b["gid"]); sameq = (gid[:, None] == gid[None, :]) & ~np.eye(R, dtype=bool)
            own_dup = np.array([[raw[c][j] == b["positive"][i] for c in range(1 + k) for j in range(R)] for i in range(R)])
            elig = np.ones((R, 1 + k, R), bool)
            elig[:, 0, :] &= ~sameq                                # sqmask handles same-query positives
            elig[np.arange(R), :, np.arange(R)] = False            # own positive / own explicit negatives never masked
            elig &= present[None]
            elig = elig.reshape(R, -1); own_dup &= elig
            view = {}
            for f in FORMATS:
                qp, dp = S["prefixes"][name][f]
                A = np.stack([E[h(qp + a)] for a in b["anchor"]]).astype(np.float32)
                C = np.stack([E[h(dp + t)] if t else np.zeros(A.shape[1], np.float16) for col in raw for t in col]).astype(np.float32)
                sim = A @ C.T                                      # [R, (1+k)*R]
                pos = sim[np.arange(R), np.arange(R)]              # own positive = block 0, column i
                masked = (sim > (pos[:, None] - MARGIN)) & elig
                st = stats.setdefault((f, name), dict(eligible=0, masked=0, masked_ap=0, eligible_ap=0, anchors=0, anchors_any=0,
                                                       dup_of_pos=0, dup_masked=0, pos_sim=0.0))
                st["eligible"] += int(elig.sum()); st["masked"] += int(masked.sum())
                st["eligible_ap"] += int(elig[:, :R].sum()); st["masked_ap"] += int(masked[:, :R].sum())
                st["anchors"] += R; st["anchors_any"] += int(masked.any(1).sum()); st["pos_sim"] += float(pos.sum())
                st["dup_of_pos"] += int(own_dup.sum()); st["dup_masked"] += int((masked & own_dup).sum())
                view[f] = (sim, pos, masked)
            for i in range(min(POOL_ANCHORS, R)):
                cands = set(np.flatnonzero(elig[i])[rng.permutation(int(elig[i].sum()))[:NRAND]].tolist()) if elig[i].any() else set()
                for f, (sim, pos, masked) in view.items():
                    s = np.where(elig[i], sim[i], -np.inf)
                    cands.update(np.argsort(-s)[:TOPK][np.isfinite(s[np.argsort(-s)[:TOPK]])].tolist())
                    mk = np.flatnonzero(masked[i]); cands.update(mk[np.argsort(-sim[i, mk])][:MASK_CAP].tolist())
                for c in cands:
                    blk, j = divmod(c, R)
                    pool[(name, b_i, i, c)] = dict(anchor=b["anchor"][i], pos=b["positive"][i], cand=raw[blk][j], block=blk,
                                                   dup=bool(own_dup[i, c]),
                                                   g={f: (float(v[0][i, c]), float(v[1][i]), bool(v[2][i, c]),
                                                          int((v[0][i][elig[i]] > v[0][i, c]).sum()) + 1) for f, v in view.items()})
        print(f"[mask] {name}: " + " ".join(f"{f}={stats[(f, name)]['masked'] / max(1, stats[(f, name)]['eligible']):.4%}"
                                            for f in FORMATS), flush=True)
    pairs = sorted({(p["anchor"], p["cand"]) for p in pool.values()} | {(p["anchor"], p["pos"]) for p in pool.values()})
    pickle.dump(dict(stats=stats, pool=pool, pairs=pairs), open(f"{OUT}/mask.pkl.tmp", "wb")); os.replace(f"{OUT}/mask.pkl.tmp", f"{OUT}/mask.pkl")
    print(f"[mask] pool {len(pool)} candidates, {len(pairs)} unique zerank pairs", flush=True)


def stage_zerank(i, n):
    from devfull.models import Zerank2
    M = pickle.load(open(f"{OUT}/mask.pkl", "rb"))
    todo = sorted([p for p in M["pairs"] if int(h(p[0] + "\x00" + p[1])[:8], 16) % n == i], key=lambda p: len(p[0]) + len(p[1]))
    ce = Zerank2(device=DEV, batch_size=32, max_length=2048)          # the distillation teacher's setting
    print(f"[zerank {i}/{n}] {len(todo)} pairs", flush=True)
    sc = []
    for s in range(0, len(todo), 2000):
        sc += ce.score(todo[s:s + 2000]); print(f"    {len(sc)}/{len(todo)}", flush=True)
    os.makedirs(f"{OUT}/zr", exist_ok=True)
    np.savez(f"{OUT}/zr/{i}.npz.tmp.npz", keys=np.array([h(a + "\x00" + c) for a, c in todo]), score=np.array(sc, np.float32))
    os.replace(f"{OUT}/zr/{i}.npz.tmp.npz", f"{OUT}/zr/{i}.npz")


def stage_report():
    M = pickle.load(open(f"{OUT}/mask.pkl", "rb")); Z = _load("zr")
    z = lambda a, c: float(Z[h(a + "\x00" + c)])
    rep = {"rates": {}, "quality": {}}
    names = sorted({n for _, n in M["stats"]})
    for f in FORMATS:
        tot = {k: sum(M["stats"][(f, n)][k] for n in names) for k in M["stats"][(f, names[0])]}
        rep["rates"][f] = {n: {**M["stats"][(f, n)], "rate": M["stats"][(f, n)]["masked"] / max(1, M["stats"][(f, n)]["eligible"])} for n in names}
        rep["rates"][f]["ALL"] = {**tot, "rate": tot["masked"] / max(1, tot["eligible"])}
    for strict, tag in ((0.0, "z>=pos"), (1.0, "z>=pos-1")):
        q = rep["quality"][tag] = {}
        for f in FORMATS:
            for n in names + ["ALL"]:
                ps = [p for (nm, *_), p in M["pool"].items() if n in ("ALL", nm)]
                fn = [z(p["anchor"], p["cand"]) >= z(p["anchor"], p["pos"]) - strict for p in ps]
                mk = [p["g"][f][2] for p in ps]
                tp = sum(a and b for a, b in zip(fn, mk))
                q.setdefault(n, {})[f] = dict(pool=len(ps), ref_fn=sum(fn), masked=sum(mk), tp=tp,
                                              precision=tp / max(1, sum(mk)), recall=tp / max(1, sum(fn)))
    # 2026-11-26: per-anchor rates (masked per anchor over ALL anchors; teacher FNs per pooled anchor = lower bound, pool only)
    for f in FORMATS:
        for n in names + ["ALL"]:
            st = rep["rates"][f][n]; st["masked_per_anchor"] = st["masked"] / max(1, st["anchors"])
            st["eligible_per_anchor"] = st["eligible"] / max(1, st["anchors"])
    pa = {}
    for (nm, b_, i_, c_), p in M["pool"].items():
        pa.setdefault(nm, {}).setdefault((b_, i_), 0)
        pa[nm][(b_, i_)] += int(z(p["anchor"], p["cand"]) >= z(p["anchor"], p["pos"]))
    rep["teacher_fn_per_pooled_anchor"] = {nm: float(np.mean(list(v.values()))) for nm, v in pa.items()}
    rep["teacher_fn_per_pooled_anchor"]["ALL"] = float(np.mean([x for v in pa.values() for x in v.values()]))
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps({f: round(rep["rates"][f]["ALL"]["rate"], 5) for f in FORMATS}))
    for tag, q in rep["quality"].items():
        print(tag, {f: (q["ALL"][f]["precision"], q["ALL"][f]["recall"]) for f in FORMATS})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    st = sys.argv[1]
    if st in ("encode", "zerank"):
        a, b = map(int, sys.argv[2].split("/"))
        (stage_encode if st == "encode" else stage_zerank)(a, b)
    else:
        {"sample": stage_sample, "mask": stage_mask, "report": stage_report}[st]()
