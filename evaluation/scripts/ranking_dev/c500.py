"""gpt_sol_6_1_labels_cached_500q (collection v71): register the variant in-process for every headroom task that has it (shared devfull4
pins untouched; content-hash score cache shared), results/scores to scratch/cached500q. Import this module before using devfull4."""
import sys, yaml
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull4 import specs, run
V = "gpt_sol_6_1_labels_cached_500q"; OUT = "/root/specterv3_development/scratch/cached500q"
LATEST = f"{OUT}/latest.yaml"                         # collection v71, fetched 2026-10-23 from GitHub
by = {d["name"]: d for d in yaml.safe_load(open(LATEST))["datasets"]}
TASKS500 = []
for t, d in specs.TASKS.items():
    vs = {v["name"]: v["uri"] for v in (by[d["entry"]].get("variants") or [])}
    if V in vs:
        d["roots"][V] = vs[V].replace("s3://", ""); TASKS500.append(t)
run.RESULTS, run.SCORES = f"{OUT}/results", f"{OUT}/scores"
JOBS = [(t, V) for t in TASKS500]
