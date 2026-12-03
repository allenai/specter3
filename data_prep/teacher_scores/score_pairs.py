"""Beaker 1-GPU worker: zerank-2 scores for the prepared pair shards (/weka/aps/specter3/zr_all/pairs/<task>/part_*.parquet). Job j of J takes
shards j, j+J, ... (over all tasks, sorted); skips shards already scored (restart/preemption safe); writes /weka/aps/specter3/zr_all/scores/<task>/
part_*.parquet with (row_id, query_id, cand, label, zr). Usage: score_pairs.py <j> <J>"""
import glob, os, sys, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull.models import Zerank2
sys.path.insert(0, "/root/specterv3_development/scratch/zr_all")
from zr_cache import score_with_cache
j, J = int(sys.argv[1]), int(sys.argv[2]); R = "/weka/aps/specter3/zr_all"
shards = sorted(glob.glob(f"{R}/pairs/*/{os.environ.get('ZR_GLOB', 'part_*')}.parquet"))[j::J]; ce = None; t0 = time.time(); done = 0
for sh in shards:
    task = sh.split("/")[-2]; out = f"{R}/scores/{task}/{os.path.basename(sh)}"
    if os.path.exists(out): continue
    if ce is None: ce = Zerank2(batch_size=32, max_length=2048)
    t = pq.read_table(sh).to_pydict(); n = len(t["row_id"])
    sc, n_new, n_hit = score_with_cache(task, t, ce)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(pa.table(dict(row_id=t["row_id"], query_id=t["query_id"], cand=t["cand"], label=t["label"], zr=sc.tolist())), out + ".tmp")
    os.replace(out + ".tmp", out); done += n_new
    print(f"[job {j}/{J}] {task}/{os.path.basename(sh)} {n} pairs ({n_new} scored, {n_hit} from cache) | {done / (time.time() - t0):.0f} pairs/s overall", flush=True)
print(f"[job {j}/{J}] finished: {done} pairs in {time.time() - t0:.0f}s", flush=True)
