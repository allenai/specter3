"""uncached keys per baseline on the 24 cached_500q sets (no GPU)"""
import json, sys, c500
from devfull4 import run, cache, materialize as mat
R = "/weka/aps/specter3/devfull4/results"
for m in sys.argv[1:]:
    cfg = json.load(open(f"{R}/{m}__mdcr__filtered.json"))["config_arg"]
    short, ms = run.resolve(cfg); st = cache.Store(short); tot = miss = 0
    for t, v in c500.JOBS:
        d = mat.load(t, v); items, _ = run._inputs(d, ms, d["spec"]["eval_type"] == "list", ms["kind"] == "cross")
        tot += len(items); miss += len(st.missing(items))
    print(f"{m:20s} cfg={cfg:30s} keys {tot:8d} missing {miss:8d} ({miss/tot:.0%})", flush=True)
