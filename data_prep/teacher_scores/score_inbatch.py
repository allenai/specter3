"""zerank-2 scores for the guide-distillation in-batch pairs (teacher/make_inbatch.py): /weka/aps/specter3/zr_inbatch/pairs/<task>/part_*.parquet
-> zr_inbatch/scores/<task>/part_*.parquet (zr_all/scores schema). Same model, max_length and (query text, candidate text) cache as the
zr_all scorers. Processes claim shards with mkdir under zr_inbatch/claims_<run> (run = Beaker job id or "local"), so a resubmitted job
does not inherit a preempted job's claims; finished shards are skipped by output existence.
Usage: CUDA_VISIBLE_DEVICES=g score_inbatch.py"""
import glob, os, sys, time
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull.models import Zerank2
sys.path.insert(0, "/root/specterv3_development/scratch/zr_all")
from zr_cache import score_with_cache
R = "/weka/aps/specter3/zr_inbatch"; CL = f"{R}/claims_{os.environ.get('BEAKER_JOB_ID', 'local')}"; os.makedirs(CL, exist_ok=True)
pairs = sorted(glob.glob(f"{R}/pairs/*/part_*.parquet")); ce = None; t0 = time.time(); done = 0
for p in pairs:
    task = p.split("/")[-2]; out = f"{R}/scores/{task}/{os.path.basename(p)}"
    if os.path.exists(out): continue
    try: os.mkdir(f"{CL}/{task}__{os.path.basename(p)}")
    except FileExistsError: continue
    if ce is None: ce = Zerank2(batch_size=32, max_length=2048)
    t = pq.read_table(p).to_pydict()
    sc, n_new, n_hit = score_with_cache(task, t, ce)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(pa.table(dict(row_id=t["row_id"], query_id=t["query_id"], cand=t["cand"], label=t["label"], zr=sc.tolist())), out + ".tmp"); os.replace(out + ".tmp", out)
    done += n_new; print(f"[inbatch {os.environ.get('CUDA_VISIBLE_DEVICES')}] {task}/{os.path.basename(p)} {len(t['row_id'])} pairs ({n_new} scored, {n_hit} cached) | {done / (time.time() - t0):.0f} pairs/s", flush=True)
print("[inbatch] nothing left", flush=True)
