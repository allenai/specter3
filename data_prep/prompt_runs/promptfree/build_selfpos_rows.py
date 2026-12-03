"""Self-positive variant (user 2026-11-21): L7-r3t + symmetric prompts, where for every query of the three prompted symmetric training tasks
(citations, patent citations, statement) ONE of its rows (seeded random) has the query's own text as the positive: the prompted query must rank
its own (raw) document first among the row's 10 hard negatives and the in-batch candidates.
Rows: exactly the rows recipe_ladder_newL7r3tp.yaml trains (built here with the trainer's own make_dataset, same selection files, same seed), saved
as ready-made rows (DatasetConfig.rows_path: anchor, positive, negative_1..10, label = teacher scores, qgroup). In the self row the positive is
replaced by the anchor text and its teacher scores are NaN (no distillation term for that row; zerank never scored a paper against itself).
The loader's own rule drops rows whose positive equals the anchor, which is why these rows bypass the loader (rows_path).
Out: /weka/aps/specter3/promptfree/selfpos/<task>.parquet (+ stats.json). Usage: build_selfpos_rows.py  (CPU)"""
import json, math, os, random, sys
sys.path.insert(0, "/root/specterv3_development/components/specter3_training/src")
from specter3.config import load_config
from specter3.data_train import make_dataset
CFG = "/root/specterv3_development/components/specter3_training/configs/recipe_ladder_newL7r3tp.yaml"
OUT = "/weka/aps/specter3/promptfree/selfpos"; os.makedirs(OUT, exist_ok=True)
TASKS = ["citations_mix5_train", "patent_citations_train", "statement_train"]
cfg = load_config(CFG); stats = {}
for spec in [d for d in cfg.data.datasets if d.name in TASKS]:
    spec.query_group_label = True                                   # as train.py sets it (gist_mask_same_query): label = [gid, teacher scores...]
    seed = spec.seed if spec.seed is not None else cfg.seed
    ds = make_dataset(spec, seed=seed, effective_cache_dir=spec.local_cache_dir or cfg.data.local_cache_dir)
    K = spec.num_negatives; lab = ds["label"]; gid = [int(l[0]) for l in lab]
    rows = {}
    for i, g in enumerate(gid): rows.setdefault(g, []).append(i)
    rng = random.Random(20261121); pick = {rng.choice(v) for v in rows.values()}
    anchors, positives = ds["anchor"], ds["positive"]
    newpos = [anchors[i] if i in pick else positives[i] for i in range(len(ds))]
    newlab = [[float("nan")] * (K + 1) if i in pick else [float(x) for x in lab[i][1:]] for i in range(len(ds))]
    assert all(len(l) == K + 1 for l in newlab)
    out = ds.remove_columns(["label", "positive"]).add_column("positive", newpos).add_column("label", newlab).add_column("qgroup", [str(g) for g in gid])
    out = out.select_columns(["anchor", "positive"] + [f"negative_{j}" for j in range(1, K + 1)] + ["label", "qgroup"])
    out.to_parquet(f"{OUT}/{spec.name}.parquet")
    stats[spec.name] = dict(rows=len(ds), queries=len(rows), self_rows=len(pick), share=round(len(pick) / len(ds), 4),
                            teacher_rows=sum(1 for l in newlab if not math.isnan(l[0])), seed=20261121, source_selection=spec.row_selection_path)
    print(spec.name, json.dumps(stats[spec.name]), flush=True)
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
