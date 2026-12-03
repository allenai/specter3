#!/usr/bin/env python3
"""Build the seeded training rows of ONE task of a recipe config and save_to_disk() them under STAGED/<task>
(what train_colbert.py --staged-dir loads). Per-task seeds are independent (build_train_datasets uses the global
seed per spec), so tasks can be staged in parallel processes. Label = [query-group id, teacher scores...].
Usage: stage_data.py CONFIG STAGED_DIR TASK_NAME [LOCAL_CACHE_DIR]"""
import os, sys, time, logging
COMPONENT = os.environ.get("SPECTER3_COMPONENT", "/weka/shriya/specter3/colbert_ft/repo_snapshot/specter3_training")
sys.path.insert(0, f"{COMPONENT}/src")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
from specter3.config import load_config
from specter3.data_train import build_train_datasets
cfg_path, staged, task = sys.argv[1:4]
cache = sys.argv[4] if len(sys.argv) > 4 else "/weka/shriya/specter3/data"
out = os.path.join(staged, task)
if os.path.exists(os.path.join(out, "dataset_info.json")):
    print(f"STAGED {task}: already there"); sys.exit(0)
cfg = load_config([f"{COMPONENT}/configs/base.yaml", cfg_path], overrides=[f"data.local_cache_dir={cache}"])
specs = [d for d in cfg.data.datasets if d.split == "train" and d.name == task]
assert len(specs) == 1, task
specs[0].query_group_label = True
t = time.time()
ds = build_train_datasets(specs, data_cfg=cfg.data, global_seed=cfg.seed)[task]
ds.save_to_disk(out + ".tmp"); os.rename(out + ".tmp", out)
print(f"STAGED {task}: {len(ds)} rows, columns {ds.column_names[:4]}..., label len {len(ds[0]['label'])}, {time.time()-t:.0f}s")
