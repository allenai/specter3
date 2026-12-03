"""s2and anchor-format A/B (user 2026-11-13; decides the s2and format before L9-V). Two single-task runs on the ladder L4 recipe (GIST +
harrier-0.6b guide margin -0.1, same-query mask, 5 pinned negatives from s2and_n100000_L4 = 78,951 rows, no teacher, no prompt), 1 epoch
= 154 steps at effective batch 512 (32 x 16 accumulation x 1 GPU). Only the anchor differs:
  profile  : the author profile as one text (current s2and v2)
  onepaper : one profile paper drawn at random per row (/weka/aps/specter3/derived/s2and_v2_onepaper, build_onepaper.py)
Eval (every 25 steps, all rows): s2and v2 dev (list mode, per-paper top-3 as in the ladder) + gsrm 500q.
Usage: make_s2and_fmt.py  -> configs/recipe_s2andfmt_{profile,onepaper}.yaml"""
import copy, yaml
C = "/root/specterv3_development/components/specter3_training/configs"; W = "/weka/aps/specter3/ladder"
L4 = yaml.safe_load(open(f"{C}/recipe_ladder_L4.yaml"))
tr0 = next(d for d in L4["data"]["datasets"] if d["name"] == "s2and_author_disambiguation_train")
ev = [copy.deepcopy(d) for d in L4["data"]["datasets"] if d["name"] in ("s2and_author_disambiguation_dev", "gsrm_500q")]
for d in ev: d["max_anchors"] = None
assert len(ev) == 2
for arm, path in (("profile", tr0["path"]), ("onepaper", "/weka/aps/specter3/derived/s2and_v2_onepaper")):
    name = f"s2andfmt_{arm}"
    cfg = dict(model=L4["model"], loss=L4["loss"], data={**{k: v for k, v in L4["data"].items() if k != "datasets"}, "datasets": [{**tr0, "path": path}] + ev},
               training={**L4["training"], "output_dir": f"{W}/runs/{name}", "eval_steps": 25, "save_steps": 50, "gradient_accumulation_steps": 16},
               seed=42, wandb={**L4["wandb"], "run_group": "ladder_v1_s2andfmt", "run_name": name})
    open(f"{C}/recipe_{name}.yaml", "w").write(f"# {name}: s2and anchor-format A/B (scratch/ladder/s2and_fmt/make_s2and_fmt.py)\n" + yaml.safe_dump(cfg, sort_keys=False, width=150))
    print("wrote", name, path)
