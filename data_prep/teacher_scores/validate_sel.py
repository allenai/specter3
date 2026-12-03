"""Load a task's rule-3 selection through the real training loader (neg10 recipe spec + row_selection_path) and check: every selected row is
emitted, exactly K negatives, and the label column carries the teacher scores. Usage: validate_sel.py <K> task ..."""
import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, "/root/specterv3_development/components/specter3_training/src")
from specter3.config import load_config
from specter3.data_train import make_dataset
K = int(sys.argv[1]); REPO = "/root/specterv3_development/components/specter3_training"
cfg = load_config(f"{REPO}/configs/recipe_mt_all10_gist_synced_neg10.yaml")
for t in sys.argv[2:]:
    spec = next(d for d in cfg.data.datasets if d.split == "train" and d.name == f"{t}_train")
    sel = f"/weka/aps/specter3/zr_all/sel/{t}_r3_k{K}.parquet"; spec.row_selection_path = sel; spec.num_negatives = K; spec.negative_source_priority = None; spec.max_rows = None
    ds = make_dataset(spec, seed=42, effective_cache_dir="/root/specterv3_development/scratch/zr_all/loader_cache"); s = pq.read_table(sel).to_pydict(); n = len(s["row_id"])
    lab = np.array(ds["label"]); ts = np.array(s["teacher_scores"])
    ok = len(ds) == n and lab.shape == (n, K + 1) and np.allclose(np.sort(lab[:, 0]), np.sort(ts[:, 0])) and (lab[:, :1] > lab[:, 1:]).all()
    print(f"{t:28} selection {n:,} rows -> loader {len(ds):,} rows | columns {ds.column_names[:3]}..{ds.column_names[-1]} | label shape {lab.shape} | "
          f"positive above every negative in teacher scores: {(lab[:, :1] > lab[:, 1:]).all()} | {'OK' if ok else 'MISMATCH'}", flush=True)
