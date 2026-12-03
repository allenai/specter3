"""pplx-decider (decision model) as a reranking baseline on the devfull4 headroom GPT sets.

Two request modes, following the pplx-decider-v1.2 card's reranking guidance:
  noul   : one request per unique (task prompt, query, candidate); score = raw logit margin true - false
           (the card: rank by the margin, probabilities saturate into ties).
  choice : one request per instance (query + all its candidates as options of ONE choice question, in a seeded
           random order so the positive's slot is uniform); score = the option's raw logit.
Phases (prep/eval run in the shared training env; score runs in /local_models/venv):
  prep  --out DIR                         -> DIR/requests_{mode}.jsonl (+ choice permutations)
  score --out DIR --mode M --model PATH --shard i/N [--tag T]  -> DIR/{tag}/{mode}_scores_{i}.jsonl (resumable)
  eval  --out DIR --mode M --tag T        -> DIR/{tag}/results/{name}__{task}__{variant}.json, devfull4 metrics
"""
from __future__ import annotations

import argparse, glob, hashlib, json, os, random, socket, sys, time

sys.path.insert(0, "/root/specter3-reranker-baseline")

# The page's GPT variant per task (mdcr / healthver / mesh use GPT-5.6). gsrm: the page shows the v67 r2 set
# (registered in-process exactly as scratch/v67/gsrm_r2.py does); r1 is kept too, it was scored first.
GPT56 = {"mdcr", "healthver", "mesh_filtered_dev_in", "mesh_filtered_dev_out"}
GSRM_R2 = "gpt_sol_6_1_high_filtered_r2"


def page_jobs():
    from devfull4 import specs
    specs.TASKS["gsrm"]["roots"][GSRM_R2] = \
        "ai2-s2-analytics/danyh/data_share/gpt_sol_6_1_high_filtered_formatted_task_datasets/gsrm/v2/r2"
    out = []
    for task, variant in specs.jobs():
        want = "gpt_sol_5_6_filtered" if task in GPT56 else "gpt_sol_6_1_high_filtered"
        if variant == want and task != "claim_evidence":
            out.append((task, variant))
    return out + [("gsrm", GSRM_R2)]


def anchor_text(data, inst) -> str:
    """The query side. gsrm (list mode) keeps the whole reviewer profile in one state: the decider reads it jointly
    instead of the embedders' <=20-paper split + top-3 aggregation."""
    return data["texts"][inst["q"]]


# Framing v2: the question is the NL task prompt's own relation, asked directly, and the state names each side the
# way the prompt does. Keyed by the NL prompt (several sets share one).
# prompt -> (query label, candidate label, noul question, choice question)
FRAMES_V2 = {
    "Given a query that uses an abstractive description or high level group term, find passages from scientific "
    "papers that answer the query and match any concrete entity of the group.":
        ("Query (an abstractive description or high level group term)", "Candidate passage",
         "Does the candidate passage answer the query and match a concrete entity of the group it describes?",
         "Which candidate passage answers the query and matches a concrete entity of the group it describes?"),
    "Given a scientific paper title and abstract, find other scientific papers using their title and abstract which "
    "have a citation relationship with it.":
        ("Query paper", "Candidate paper",
         "Does the candidate paper have a citation relationship with the query paper?",
         "Which candidate paper has a citation relationship with the query paper?"),
    "Given a patent title and abstract, find patents and scientific papers using their title and abstract which have "
    "citation relationships to it.":
        ("Query patent", "Candidate patent or paper",
         "Does the candidate patent or paper have a citation relationship to the query patent?",
         "Which candidate patent or paper has a citation relationship to the query patent?"),
    "Given a query, find relevant scientific papers using their title and abstract.":
        ("Query", "Candidate paper", "Is the candidate paper relevant to the query?",
         "Which candidate paper is relevant to the query?"),
    "Given a query, find relevant passages from scientific papers.":
        ("Query", "Candidate passage", "Is the candidate passage relevant to the query?",
         "Which candidate passage is relevant to the query?"),
    "Given a passage from a scientific paper, find related passages from scientific papers.":
        ("Query passage", "Candidate passage", "Is the candidate passage related to the query passage?",
         "Which candidate passage is related to the query passage?"),
    "Given a clinical question, find relevant passages from scientific papers.":
        ("Clinical question", "Candidate passage", "Is the candidate passage relevant to the clinical question?",
         "Which candidate passage is relevant to the clinical question?"),
    "Given a health-related claim, find passages from scientific papers that support or refute it.":
        ("Health-related claim", "Candidate passage", "Does the candidate passage support or refute the claim?",
         "Which candidate passage supports or refutes the claim?"),
    "Given a biomedical question, find relevant scientific papers using their title and abstract.":
        ("Biomedical question", "Candidate paper", "Is the candidate paper relevant to the biomedical question?",
         "Which candidate paper is relevant to the biomedical question?"),
    "Given a biomedical question, find relevant answer texts.":
        ("Biomedical question", "Candidate answer text",
         "Is the candidate a relevant answer text for the biomedical question?",
         "Which candidate is a relevant answer text for the biomedical question?"),
    "Given a biomedical question, find relevant passages from scientific papers.":
        ("Biomedical question", "Candidate passage", "Is the candidate passage relevant to the biomedical question?",
         "Which candidate passage is relevant to the biomedical question?"),
    "Given a scientific paper title and abstract, find other scientific papers using their title and abstract that "
    "share the same Medical Subject Headings (MeSH) with it.":
        ("Query paper", "Candidate paper",
         "Does the candidate paper share the same Medical Subject Headings (MeSH) with the query paper?",
         "Which candidate paper shares the same Medical Subject Headings (MeSH) with the query paper?"),
    "Given the title and abstract of a scientific paper written by a reviewer, find other scientific papers using "
    "their title and abstract that they would be suitable to review.":
        ("Paper(s) written by the reviewer", "Candidate paper",
         "Would the reviewer who wrote these papers be suitable to review the candidate paper?",
         "Which candidate paper would the reviewer who wrote these papers be suitable to review?"),
    "Given a claim from a patent application, find passages from other patents that support or refute it.":
        ("Patent application claim", "Candidate passage from another patent",
         "Does the candidate passage support or refute the patent claim?",
         "Which candidate passage supports or refutes the patent claim?"),
    "Given a research proposal, find abstracts of scientific papers with a methodological citation relationship to "
    "it.":
        ("Research proposal", "Candidate paper",
         "Does the candidate paper have a methodological citation relationship to the research proposal?",
         "Which candidate paper has a methodological citation relationship to the research proposal?"),
    "Given a question about a scientific paper, find passages from the paper that provide evidence for its answer.":
        ("Question about a scientific paper", "Candidate passage from the paper",
         "Does the candidate passage provide evidence for the answer to the question?",
         "Which candidate passage provides evidence for the answer to the question?"),
    "Given a biomedical text passage with a marked entity mention, find the corresponding knowledge base (KB) entity.":
        ("Biomedical text passage with a marked entity mention", "Candidate knowledge base (KB) entity",
         "Is the candidate the knowledge base (KB) entity that the marked mention refers to?",
         "Which candidate is the knowledge base (KB) entity that the marked mention refers to?"),
    "Given a scientific claim, find scientific papers using their title and abstract that support or refute it.":
        ("Scientific claim", "Candidate paper", "Does the candidate paper support or refute the claim?",
         "Which candidate paper supports or refutes the claim?"),
}
FRAME = "v1"   # set by --frame


def noul_request(prompt: str, q: str, d: str) -> dict:
    if FRAME == "v0":   # no task prompt: the decider sees what zerank-2 sees (query, candidate) plus a relevance question
        return {"state": f"Query:\n{q}\n\nCandidate:\n{d}",
                "questions": {"relevant": {
                    "type": "noul", "instructions": "Should a search for the query return the candidate?",
                    "criteria": {"true": "Yes: the candidate is a relevant result for the query.",
                                 "false": "No: the candidate is not a relevant result for the query."}}}}
    if FRAME == "v2":
        ql, cl, question, _ = FRAMES_V2[prompt]
        return {"state": f"{ql}:\n{q}\n\n{cl}:\n{d}",
                "questions": {"relevant": {"type": "noul", "instructions": question,
                                           "criteria": {"true": "Yes", "false": "No"}}}}
    return {"state": f"Query:\n{q}\n\nCandidate:\n{d}",
            "questions": {"relevant": {
                "type": "noul",
                "instructions": f"Search task: {prompt}\nShould this search return the candidate for the query?",
                "criteria": {"true": "Yes: the candidate is a result this search task asks for, given the query.",
                             "false": "No: the candidate is not a result this search task asks for."}}}}


def choice_request(prompt: str, q: str, docs: list[str]) -> dict:
    if FRAME == "v0":
        return {"state": f"Query:\n{q}",
                "questions": {"best": {
                    "type": "choice", "instructions": "Which candidate is the best result a search for the query should return?",
                    "criteria": {f"Candidate {k + 1}": d for k, d in enumerate(docs)}}}}
    if FRAME == "v2":
        ql, cl, _, question = FRAMES_V2[prompt]
        return {"state": f"{ql}:\n{q}",
                "questions": {"best": {"type": "choice", "instructions": question,
                                       "criteria": {f"{cl} {k + 1}": d for k, d in enumerate(docs)}}}}
    return {"state": f"Query:\n{q}",
            "questions": {"best": {
                "type": "choice",
                "instructions": f"Search task: {prompt}\nWhich candidate is the best result this search should "
                                f"return for the query?",
                "criteria": {f"Candidate {k + 1}": d for k, d in enumerate(docs)}}}}


def pair_id(prompt: str, q: str, d: str) -> str:
    return hashlib.sha1(f"{prompt}\x1e{q}\x1e{d}".encode()).hexdigest()


def prep(out: str, seed: int = 20261019, only: list | None = None) -> None:
    """Write the request bundles. With `only` (task:variant list), APPEND just those jobs' requests that are not
    already in the bundles (each file gets one write, so running workers never read a partial new block)."""
    import io
    from devfull4 import materialize
    os.makedirs(out, exist_ok=True)
    seen, have_choice, n_noul, n_choice = set(), set(), 0, 0
    if only:
        seen = {json.loads(l)["id"] for l in open(f"{out}/requests_noul.jsonl")}
        have_choice = {json.loads(l)["id"] for l in open(f"{out}/requests_choice.jsonl")}
    fn, fc = io.StringIO(), io.StringIO()
    if True:
        for task, variant in (only or page_jobs()):
            if only:
                page_jobs()   # registers the gsrm r2 root
                materialize.build(task, variant)
            data = materialize.load(task, variant); prompt = data["spec"]["prompt"]; T = data["texts"]
            for i, inst in enumerate(data["instances"]):
                q = anchor_text(data, inst); cand = inst["pos"] + inst["neg"]
                for t in cand:
                    pid = pair_id(prompt, q, T[t])
                    if pid not in seen:
                        seen.add(pid); n_noul += 1
                        fn.write(json.dumps({"id": pid, "task": task, "request": noul_request(prompt, q, T[t])}) + "\n")
                if f"{task}|{variant}|{i}" in have_choice:
                    continue
                perm = list(range(len(cand)))
                random.Random(f"{seed}|{task}|{variant}|{i}").shuffle(perm)   # shown slot k holds candidate perm[k]
                fc.write(json.dumps({"id": f"{task}|{variant}|{i}", "task": task, "perm": perm,
                                     "request": choice_request(prompt, q, [T[cand[p]] for p in perm])}) + "\n")
                n_choice += 1
            print(f"[prep] {task}/{variant}: {len(data['instances'])} instances; noul so far {n_noul}", flush=True)
    mode = "a" if only else "w"
    with open(f"{out}/requests_noul.jsonl", mode) as f:
        f.write(fn.getvalue())
    with open(f"{out}/requests_choice.jsonl", mode) as f:
        f.write(fc.getvalue())
    print(f"[prep] {'appended ' if only else ''}noul requests {n_noul}, choice requests {n_choice}", flush=True)


def fp32_readout(dec) -> None:
    """Apply the decision head in float32. The stock head is a bf16 Linear, so its logits come back rounded to bf16
    (steps of 0.0625 at |logit| 8-16), which ties noul margins and choice logits; the hidden state and weights are
    unchanged, only the 5120-d dot product stops rounding. Both the reference and the fast path call
    `decider.readout` eagerly, outside compiled/graph code, so swapping the module is enough."""
    import torch

    class Readout(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.register_buffer("weight", weight.detach().float())

        def forward(self, x):
            return torch.nn.functional.linear(x.float(), self.weight)

    dec.readout = Readout(dec.readout.weight)


def score(out: str, mode: str, model: str, shard: tuple[int, int], tag: str, chunk: int, max_length: int) -> None:
    sys.path.insert(0, f"{model}/source/src")
    from pplx_decider import Decider
    tag = f"{tag}-fp32"   # every score since 2026-10-19 15:00 uses the float32 readout; bf16-readout scores stay in <tag>/
    rows = [json.loads(l) for l in open(f"{out}/requests_{mode}.jsonl")]
    rows = [r for r in rows if int(hashlib.sha1(r["id"].encode()).hexdigest()[:8], 16) % shard[1] == shard[0]]
    # Each writer walks its shard in its own random order: writers with overlapping shards in file order converge (the one behind
    # skips done ids and catches up) and then score the same in-flight chunks (23-49% duplicate labels on 2026-10-24).
    random.Random(f"{socket.gethostname()}|{shard}|{os.getpid()}").shuffle(rows)
    os.makedirs(f"{out}/{tag}", exist_ok=True)
    # One file per writer (local GPUs and Beaker jobs may use different shard counts); every writer skips ids that
    # ANY writer has finished, re-checked per chunk, so overlapping shard schemes only duplicate in-flight chunks.
    path = f"{out}/{tag}/{mode}_scores_{shard[0]}of{shard[1]}_{socket.gethostname()}.jsonl"

    def done_ids() -> set:
        ids = set()
        for p in glob.glob(f"{out}/{tag}/{mode}_scores_*.jsonl"):
            for l in open(p):
                try:
                    ids.add(json.loads(l)["id"])
                except json.JSONDecodeError:   # another writer's partial last line
                    pass
        return ids

    done = done_ids()
    rows = [r for r in rows if r["id"] not in done]
    print(f"[score {tag}/{mode} {shard[0]}/{shard[1]}] {len(rows)} to score ({len(done)} done overall)", flush=True)
    if not rows:
        return
    dec = Decider.from_pretrained(model, device="cuda", fast=True, max_length=max_length)
    fp32_readout(dec)
    t0, n = time.time(), 0
    with open(path, "a") as f:
        for s in range(0, len(rows), chunk):
            done = done_ids()
            batch = [r for r in rows[s:s + chunk] if r["id"] not in done]
            if not batch:
                continue
            logits = dec.logits([r["request"] for r in batch])
            for r, lg in zip(batch, logits):
                f.write(json.dumps({"id": r["id"], "logits": next(iter(lg.values()))}) + "\n")
            f.flush(); n += len(batch)
            print(f"  {n}/{len(rows)}  {n / (time.time() - t0):.1f} req/s", flush=True)


def fill_cache(out: str, tag: str, model: str) -> None:
    """Write scored noul pairs into the devfull4 content-addressed score cache (stores `<ckpt>-noul` = margin and
    `<ckpt>-noul-prob` = P(true)), keyed exactly as devfull4.run keys a prompted cross scorer, so devfull4 eval reads
    them and any later decider run (filtered sets, new variants) computes only the pairs not cached yet."""
    import numpy as np
    from devfull import models
    from devfull4 import cache, materialize
    name = os.path.basename(model.rstrip("/"))
    temperature = json.load(open(f"{model}/decision_config.json"))["temperature"]
    sc = {}
    for p in glob.glob(f"{out}/{tag}/noul_scores_*.jsonl"):
        for l in open(p):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            sc[r["id"]] = r["logits"]
    frame = "" if FRAME == "v1" else f"-q{FRAME}"   # v1 = the generic framing; v2 caches get their own names
    stores = {s: cache.Store(f"{name}{frame}-noul{s}") for s in ("", "-prob")}
    for task, variant in page_jobs():
        if task == "gsrm":
            continue
        data = materialize.load(task, variant); prompt = data["spec"]["prompt"]; T = data["texts"]
        qpre = models.query_prefix(prompt)
        keys, lg = {}, []
        for inst in data["instances"]:
            q = anchor_text(data, inst)
            for t in inst["pos"] + inst["neg"]:
                k = cache.pair_key(qpre + q, T[t])
                x = sc.get(pair_id(prompt, q, T[t]))
                if x is not None and k not in keys:
                    keys[k] = len(lg); lg.append(x)
        if not keys:
            continue
        S = scorings("noul", lg, temperature)
        for suffix, rule in (("", "margin"), ("-prob", "prob")):
            st = stores[suffix]; st.refresh()
            new = set(st.missing(list(keys)))
            ks = [k for k in keys if k in new]
            if ks:
                st.add(ks, np.asarray([S[rule][keys[k]] for k in ks], dtype=np.float32))
        print(f"[cache {name}] {task}/{variant}: {len(keys)} pairs, {len(new)} new", flush=True)


def _ranked(scores, n_pos: int) -> list[float]:
    """Gains in ranked order with ties broken AGAINST the positives (devfull's score_instance puts positives first
    on ties, which would reward saturated probabilities)."""
    gains = [1.0] * n_pos + [0.0] * (len(scores) - n_pos)
    idx = list(range(n_pos, len(scores))) + list(range(n_pos))       # negatives first, then a stable sort
    return [gains[i] for i in sorted(idx, key=lambda i: scores[i], reverse=True)], gains


def scorings(mode: str, logits: list[list[float]], temperature: float) -> dict[str, list[float]]:
    """Per-candidate scores under each scoring rule, from the raw readout logits (pre-temperature).
    noul   : margin = true - false (the card's ranking recommendation); prob = P(true), float32 after the saved
             temperature, as `decide` returns it (monotone in the margin; differs only through saturation ties).
    choice : logit = the option's raw logit; prob = float32 softmax over the instance's options / temperature."""
    import numpy as np
    if mode == "noul":
        m = np.asarray([x[1] - x[0] for x in logits], dtype=np.float64)
        return {"margin": m.tolist(),
                "prob": (1.0 / (1.0 + np.exp(-(m / temperature).astype(np.float32)))).astype(np.float32).tolist()}
    z = np.asarray(logits[0], dtype=np.float32) / np.float32(temperature)
    e = np.exp(z - z.max())
    return {"logit": list(logits[0]), "prob": (e / e.sum()).astype(np.float32).tolist()}


def evaluate(out: str, mode: str, tag: str, name: str, model: str) -> None:
    import numpy as np
    from devfull import metrics
    from devfull4 import materialize
    temperature = json.load(open(f"{model}/decision_config.json"))["temperature"]
    sc = {}
    for p in glob.glob(f"{out}/{tag}/{mode}_scores_*.jsonl"):
        for l in open(p):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:   # a writer's partial last line
                continue
            sc[r["id"]] = r["logits"]
    perms = {}
    if mode == "choice":
        for l in open(f"{out}/requests_choice.jsonl"):
            r = json.loads(l); perms[r["id"]] = r["perm"]
    os.makedirs(f"{out}/{tag}/results", exist_ok=True)
    rules = ("margin", "prob") if mode == "noul" else ("logit", "prob")
    for task, variant in page_jobs():
        data = materialize.load(task, variant); prompt = data["spec"]["prompt"]; T = data["texts"]
        per = {r: [] for r in rules}; missing, slot_hits = 0, []
        flat = {r: [] for r in rules}; offs = [0]; ties = {r: 0 for r in rules}
        for i, inst in enumerate(data["instances"]):
            q = anchor_text(data, inst); cand = inst["pos"] + inst["neg"]
            if mode == "noul":
                lg = [sc.get(pair_id(prompt, q, T[t])) for t in cand]   # each [false, true]
                if any(x is None for x in lg):
                    missing += 1; continue
                S = scorings(mode, lg, temperature)
            else:
                key = f"{task}|{variant}|{i}"
                if key not in sc:
                    missing += 1; continue
                shown = scorings(mode, [sc[key]], temperature)           # in shown (permuted) order
                S = {r: [0.0] * len(cand) for r in rules}
                for k, p in enumerate(perms[key]):
                    for r in rules:
                        S[r][p] = shown[r][k]
                slot_hits.append((perms[key].index(0), int(np.argmax(sc[key]))))
            for r in rules:
                ranked, gains = _ranked(S[r], len(inst["pos"]))
                m = metrics.instance_metrics(ranked, all_gains=gains); m["qid"] = inst["qid"]; per[r].append(m)
                ties[r] += int(any(S[r][j] == S[r][0] for j in range(1, len(cand))))
                flat[r].extend(S[r])
            offs.append(len(flat[rules[0]]))
        if not per[rules[0]]:
            print(f"[eval {name}] {task}/{variant}: nothing scored", flush=True); continue
        for r in rules:
            strip = [{k: v for k, v in x.items() if k != "qid"} for x in per[r]]
            res = dict(config=f"{name}-{r}", task=task, variant=variant, mode=mode, scoring=r,
                       temperature=temperature, n_instances=len(per[r]), missing=missing,
                       instances_with_positive_tied=ties[r], metrics=metrics.aggregate(strip), per_instance=per[r])
            if slot_hits:   # position bias: P(argmax == slot k) vs the positive's slot
                res["argmax_slot_hist"] = np.bincount([a for _, a in slot_hits]).tolist()
                res["pos_slot_hist"] = np.bincount([p for p, _ in slot_hits]).tolist()
            json.dump(res, open(f"{out}/{tag}/results/{name}-{r}__{task}__{variant}.json", "w"))
            print(f"[eval {name}-{r}] {task}/{variant} n={len(per[r])} missing={missing} ties={ties[r]} "
                  f"ndcg@10={res['metrics']['ndcg@10']:.4f}", flush=True)
        # per-candidate scores in materialized order (positive first), devfull4 offsets layout
        np.savez(f"{out}/{tag}/results/{name}__{task}__{variant}_scores.npz",
                 offsets=np.asarray(offs, dtype=np.int64), **{r: np.asarray(flat[r]) for r in rules})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["prep", "score", "eval", "cache"])
    ap.add_argument("--out", default="/weka/aps/specter3/jev_decider/page_gpt_v1")
    ap.add_argument("--mode", choices=["noul", "choice"])
    ap.add_argument("--model"); ap.add_argument("--tag"); ap.add_argument("--name")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--jobs", help="prep: task:variant,... to APPEND to existing bundles")
    ap.add_argument("--frame", default="v1", choices=["v0", "v1", "v2"],
                    help="prep/cache: question framing (v0 no task prompt, v1 task prompt + generic question, v2 FRAMES_V2)")
    a = ap.parse_args()
    FRAME = a.frame
    if a.phase == "prep":
        prep(a.out, only=[tuple(j.split(":")) for j in a.jobs.split(",")] if a.jobs else None)
    elif a.phase == "score":
        score(a.out, a.mode, a.model, tuple(map(int, a.shard.split("/"))), a.tag, a.chunk, a.max_length)
    elif a.phase == "cache":
        fill_cache(a.out, a.tag, a.model)
    else:
        evaluate(a.out, a.mode, a.tag, a.name or f"{a.tag}-{a.mode}", a.model)
