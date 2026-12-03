"""(2026-11-24, user) List-wise (profile) evaluation with several aggregations, for the long-context section:
  sets: S2AND v2 test, LR-Bench PC / RC test, GSRM (dev: no test split)
  modes: top3 (s1 + s2/2 + s3/3, the harness default), max, mean, p75mean (mean of the paper-pair similarities >= their 75th percentile),
         onetext (the whole profile embedded as ONE text: the set scored per_query, no paper split)
Everything else = the headroom harness (devfull4 fill / evaluate, every row). Own cache /weka/aps/specter3/listwise/scorecache; results
scratch/listwise/results/<mode>/. Our checkpoints in the ladder format (these sets are symmetric: no prompt), baselines as on the page.
Usage: listwise_eval.py <model | name=ckpt> <test_lr|test_s2|dev|dev_s2>"""
import json, os, sys
import numpy as np
M, SPLIT = sys.argv[1], sys.argv[2]
for p in ("/root/specterv3_development/scratch/testlabels", "/root/specterv3_development/scratch/cached500q",
          "/root/specterv3_development/scratch/newsets", "/root/specterv3_development/scratch/mxbai"):
    sys.path.insert(0, p)
if SPLIT == "test_lr":                               # the test modules and run_new (c500) cannot share a process
    import run_t500v81, t500v81  # noqa: F401  (lrbench test sets)
    JOBS = [("lrbench_pc", t500v81.ct500.V), ("lrbench_rc", t500v81.ct500.V)]
    CONF = lambda m: run_t500v81.config(m)
elif SPLIT == "dev_s2":                             # 2026-11-26 (user): S2AND v2 DEV joins GSRM dev for the aggregation decision
    sys.argv = [sys.argv[0]]; import run_new  # noqa: F401
    from run500 import config as CONF
    JOBS = [("s2and_author_disambiguation_v2", "dev")]
elif SPLIT == "test_s2":
    sys.argv = [sys.argv[0]]; import run_new  # noqa: F401  (s2and v2 test)
    from run500 import config as CONF
    JOBS = [("s2and_author_disambiguation_v2", "test")]
else:
    sys.argv = [sys.argv[0]]; import c500, octen  # noqa: F401
    from run500 import config as CONF
    JOBS = [("gsrm", c500.V)]
import mxbai_reg  # noqa: F401
from devfull import models
import devfull4.run as run
from devfull4 import cache, specs
cache.ROOT = "/weka/aps/specter3/listwise/scorecache"
SYM = {"lrbench_pc", "lrbench_rc", "s2and_author_disambiguation_v2", "gsrm"}
_prefixes, _resolve, _build = run._prefixes, run.resolve, models.build
run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM else _prefixes(spec, mspec)
def _res(c):
    if c.startswith("st-symnone:"):
        short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
    return _resolve(c)
run.resolve = _res
models.build = lambda c, **kw: _build(c.replace("st-symnone:", "st:", 1), **kw)
if "=" in M:
    cfg = "st-symnone:" + M
elif M == "mxbai-large":
    cfg = M
else:
    q5 = f"/root/specterv3_development/scratch/cached500q/results/{M}__quote__gpt_sol_6_1_labels_cached_500q.json"
    cfg = json.load(open(q5))["config_arg"] if os.path.exists(q5) else CONF(M)

AGG = {"top3": run._agg_top3,
       "max": lambda s: float(np.max(s)),
       "mean": lambda s: float(np.mean(s)),
       "p75mean": lambda s: float(np.mean((a := np.asarray(s).ravel())[a >= np.percentile(a, 75)]))}
OUT = "/root/specterv3_development/scratch/listwise/results"
run.fill(cfg, JOBS)                                  # paper-level embeddings (list mode)
for mode, fn in AGG.items():
    run._agg_top3 = fn; run.RESULTS = f"{OUT}/{mode}"; run.SCORES = f"{OUT}/scores_{mode}"
    for t, v in JOBS:
        run.evaluate(cfg, t, v)
run._agg_top3 = AGG["top3"]
_spec = specs.spec                                   # onetext: same sets scored per_query (the whole profile = one input)
specs.spec = lambda t, v: {**_spec(t, v), "eval_type": "per_query"}
from devfull4 import materialize
_load = materialize.load
materialize.load = lambda t, v, **k: (lambda d: {**d, "spec": {**d["spec"], "eval_type": "per_query"}})(_load(t, v, **k))
run.RESULTS = f"{OUT}/onetext"; run.SCORES = f"{OUT}/scores_onetext"
run.fill(cfg, JOBS)
for t, v in JOBS:
    run.evaluate(cfg, t, v)
print(f"[listwise {M}] {SPLIT} done", flush=True)
