"""Local helper worker for the zerank scoring (session GPU): takes unscored shards starting from the END of each Beaker job's list (Beaker jobs go
front to back, so overlap is rare and harmless: outputs are written atomically and existing ones skipped). Local workers lock shards with mkdir claims.
Usage: CUDA_VISIBLE_DEVICES=g local_score.py"""
import glob, os, sys, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull.models import Zerank2
sys.path.insert(0, "/root/specterv3_development/scratch/zr_all")
from zr_cache import score_with_cache
R = "/weka/aps/specter3/zr_all"; J = int(os.environ.get("ZR_J", 48)); pairs = sorted(glob.glob(f"{R}/pairs/*/{os.environ.get('ZR_GLOB', 'part_*')}.parquet"))
order = sorted(range(len(pairs)), key=lambda i: (-(i // J), i % J))      # last position in every job's list first
out_of = lambda p: f"{R}/scores/{p.split('/')[-2]}/{os.path.basename(p)}"; ce = None; t0 = time.time(); done = 0
os.makedirs(f"{R}/{os.environ.get("ZR_CLAIMS", "local_claims")}", exist_ok=True)
for i in order:
    p = pairs[i]; out = out_of(p); claim = f"{R}/{os.environ.get("ZR_CLAIMS", "local_claims")}/{p.split('/')[-2]}__{os.path.basename(p)}"
    if os.path.exists(out): continue
    try: os.mkdir(claim)
    except FileExistsError: continue
    if ce is None: ce = Zerank2(batch_size=int(os.environ.get("ZR_BS", 32)), max_length=int(os.environ.get("ZR_MAXLEN", 2048)))   # long-context quote: ZR_MAXLEN=32768 ZR_BS=1 ZR_GLOB=lc_*
    t = pq.read_table(p).to_pydict(); n = len(t["row_id"]); task = p.split("/")[-2]
    sc, n_new, n_hit = score_with_cache(task, t, ce, stop=lambda: os.path.exists(out))
    if sc is None: print(f"[local] {p} done elsewhere, skipped", flush=True); continue
    if os.path.exists(out): print(f"[local] {p} done elsewhere, skipped", flush=True); continue
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(pa.table(dict(row_id=t["row_id"], query_id=t["query_id"], cand=t["cand"], label=t["label"], zr=sc.tolist())), out + ".local.tmp"); os.replace(out + ".local.tmp", out)
    done += n_new; print(f"[local {os.environ.get('CUDA_VISIBLE_DEVICES')}] {p.split('/')[-2]}/{os.path.basename(p)} {n} pairs ({n_new} scored, {n_hit} from cache) | {done / (time.time() - t0):.0f} pairs/s", flush=True)
print("[local] nothing left", flush=True)
