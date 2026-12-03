"""Profile scoring mode on s2and v2 dev and gsrm 500q (user, 2026-11-12): how much does it matter whether an author/reviewer profile is
scored PER PAPER (list mode: every profile paper embedded on its own, candidate score = top-3 weighted s1 + s2/2 + s3/3; the headroom and
in-training definition) or as ONE TEXT (the profile embedded once, as s2and trains)?
s2and: the profile is the query; gsrm: the profiles are the candidates (reviewers). Same evaluator code as training (scripts/train.py
build_eval_data / build_evaluator; both conditions in list mode, see below), full sets (no anchor cap), each model in its prompted format as in the headroom harness. Paired deltas
(one-text minus per-paper) with a 1,000-draw bootstrap clustered by query_id. Out: /weka/aps/specter3/ladder/profile_modes/results.json.
Usage: eval_profile_modes.py  (1 GPU)"""
import copy, json, os, sys
import numpy as np
C = "/root/specterv3_development/components/specter3_training"; sys.path.insert(0, f"{C}/src"); sys.path.insert(0, f"{C}/scripts"); os.chdir(C)
from specter3.config import load_config
import train as T
OUT = "/weka/aps/specter3/ladder/profile_modes"; os.makedirs(OUT, exist_ok=True)
MODELS = {"harrier-0.6b": "microsoft/harrier-oss-v1-0.6b", "citmix-s1606": "/weka/aps/specter3/multitask_runs/mt_hyb_p85k5_citmix/checkpoint-1606"}
if os.environ.get("MODELS_JSON"): MODELS = json.loads(os.environ["MODELS_JSON"])   # 2026-11-14: trained configs (s2and A/B, ladder) too
NOPROMPT = os.environ.get("NOPROMPT") == "1"   # ladder protocol: no prompt on these symmetric sets (as trained); default = headroom prompts
S2AND_PROMPT = "Given a scientific paper title and abstract, find other papers written by the same author."   # = headroom s2and set
cfg = load_config("configs/recipe_ladder_L5.yaml")
gsrm = next(d for d in cfg.data.datasets if d.name == "gsrm_500q"); s2 = next(d for d in cfg.data.datasets if d.name == "s2and_author_disambiguation_dev")
gsrm_prompt = "Given the title and abstract of a scientific paper written by a reviewer, find papers the reviewer is qualified to review."
import yaml
for d in yaml.safe_load(open("configs/recipe_mt_octen4b_citmix_mrl.yaml"))["data"]["datasets"]:
    if d["name"] == "gsrm_500q": gsrm_prompt = d["prompt"]
# Both conditions use the SAME list-mode evaluator, samples and graded gains (gsrm's reviewer labels); "one text" only removes the paper
# separator, so the evaluator sees each profile as a single paper (s1 = cosine with the profile embedded once).
from specter3.per_query_eval import REVIEWER_PAPER_SEP as SEP
specs = []
for base, prompt in ((s2, S2AND_PROMPT), (gsrm, gsrm_prompt)):
    x = copy.deepcopy(base); x.name = f"{base.name}__per_paper"; x.eval_mode = "list"; x.max_anchors = None; x.prompt = None if NOPROMPT else prompt; specs.append(x)
data = T.build_eval_data(specs, cfg.data)
join = lambda t: t.replace(SEP, "\n\n") if isinstance(t, str) else t
for n in list(data):
    mode, smp, prompt, qt, dt, sub = data[n]
    one = [{**s, "query": join(s["query"]), "candidates": [(join(c[0]), *c[1:]) for c in s["candidates"]]} for s in smp]
    print(n, "profiles with >1 paper (query / any candidate):", sum(SEP in s["query"] for s in smp), "/", sum(any(SEP in c[0] for c in s["candidates"]) for s in smp), flush=True)
    data[n.replace("__per_paper", "__one_text")] = (mode, one, prompt, qt, dt, sub)
for n, v in data.items(): print(n, "samples", len(v[1]), flush=True)


def boot(a, b, qids, n=1000, seed=13):
    a, b = np.asarray(a), np.asarray(b); u = sorted(set(qids)); idx = {q: [i for i, x in enumerate(qids) if x == q] for q in u}
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        pick = np.concatenate([idx[u[j]] for j in rng.integers(0, len(u), len(u))]); d.append((b[pick] - a[pick]).mean())
    return float((b - a).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


res = {}
for mname, path in MODELS.items():
    mc = copy.deepcopy(cfg.model); mc.name = path; model, _ = T.build_model(mc); model.eval()
    ev = T.build_evaluator(data, eval_batch_size=16, use_prompts=True)
    per = {}
    for e in ev.evaluators:
        out = e._compute_per_query_scores(model); per[e.name] = out["ndcg"][10]
        print(f"[{mname}] {e.name}: nDCG@10 {np.mean(out['ndcg'][10]):.4f}", flush=True)
    for task in ("s2and_author_disambiguation_dev", "gsrm_500q"):
        a, b = per[f"{task}__per_paper"], per[f"{task}__one_text"]; q = [s.get("query_id") or i for i, s in enumerate(data[f"{task}__per_paper"][1])]
        d, lo, hi = boot(a, b, q)
        res[f"{mname}|{task}"] = dict(per_paper=float(np.mean(a)), one_text=float(np.mean(b)), delta=d, ci=[lo, hi], n=len(a), clusters=len(set(q)))
        print(f"[{mname}] {task}: per-paper {np.mean(a):.4f} | one-text {np.mean(b):.4f} | delta {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    del model
    json.dump(res, open(f"{OUT}/{os.environ.get('OUT_NAME', 'results.json')}", "w"), indent=1)
print("done", flush=True)
