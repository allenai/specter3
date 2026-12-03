"""Ladder redo configs (plan §1.2c): recipe_ladder_new<L3..L7>.yaml = recipe_ladder_L4.yaml (filtered rows, no-variant layout,
11 tasks, same eval sets / training settings / seed) with the step's loss and the redo row selections (build_redo_n10.py):
  newL3  GIST without a guide (as L2: gist_guide null, margin -10) + same-query mask, 5 negatives: <task>_R5 (new L4's rows, 5 of their 10 negatives)
  newL4  newL3 with 10 negatives: <task>_R10
  newL5  newL4 + harrier-0.6B guide (margin -0.1, as old L3)
  newL6  + zerank KL distillation on every task (<task>_R10t carries teacher_scores), on newL5's loss, or newL4's with --noguide
  newL7  newL6 + per-task gating: tasks named in --gate a,b,c train without teacher scores (<task>_R10)
  newL7r3  newL7 on the rule-3 selections (<task>_R10r3t / _R10r3, build_redo_r3.py)
           --r3-teacher-only (Amanpreet 2026-11-18): rule-3 rows only on the teacher tasks; the --gate tasks keep new L7's <task>_R10 rows
           (as citmix: no rule-3 on quote / belb, no s2and). Run name ladder_newL7r3t.
           --sym-prompts (Amanpreet 2026-11-19): hyb-gate's instructions on the symmetric tasks it prompts (citations, patent citations,
           statement: train entries and their dev sets, plus mdcr / mesh / gsrm dev, wording copied from recipe_mt_hyb_gate.yaml); s2and stays
           unprompted (hyb-gate has no s2and). Run name suffix "p" (ladder_newL7r3tp).
Usage: make_redo_config.py <newL3..newL7|newL7r3> [--smoke] [--noguide] [--gate task,task] [--r3-teacher-only] [--sym-prompts]"""
import glob, sys, yaml
STEP = sys.argv[1]; assert STEP in ("newL3", "newL4", "newL5", "newL6", "newL7", "newL7r3"); R3 = STEP.endswith("r3"); n = int(STEP[4])
R3T = "--r3-teacher-only" in sys.argv; assert R3 or not R3T
SYMP = "--sym-prompts" in sys.argv
SMOKE = "--smoke" in sys.argv; NOGUIDE = "--noguide" in sys.argv or n <= 4
GATE = set(sys.argv[sys.argv.index("--gate") + 1].split(",")) if "--gate" in sys.argv else set(); assert (n == 7) == bool(GATE)
C = "/root/specterv3_development/components/specter3_training/configs"; SEL = "/weka/aps/specter3/ladder/sel"
cfg = yaml.safe_load(open(f"{C}/recipe_ladder_L4.yaml")); K = 5 if n == 3 else 10; seen = set()
for d in cfg["data"]["datasets"]:
    if d.get("split") != "train": continue
    t = d["name"].removesuffix("_train"); seen.add(t)
    tag = "R5" if n == 3 else "R10t" if (n >= 6 and t not in GATE) else "R10"
    if R3 and not (R3T and t in GATE): tag = tag.replace("R10", "R10r3")
    f = glob.glob(f"{SEL}/{t}_n*_{tag}.parquet"); assert len(f) == 1, (t, f)
    assert d["num_negatives"] == 5 and d["row_selection_path"].endswith("_L4.parquet")
    d["num_negatives"] = K; d["row_selection_path"] = f[0]
assert len(seen) == 11 and GATE <= seen
if SYMP:   # hyb-gate wording: train prompts by name, eval prompts mapped from hyb-gate's *_dev_gpt entries
    H = {d["name"]: d.get("prompt") for d in yaml.safe_load(open(f"{C}/recipe_mt_hyb_gate.yaml"))["data"]["datasets"]}
    EV = {"citations_mix5_dev_in_500q": "citations_mix5_dev_in_gpt", "citations_mix5_dev_out_500q": "citations_mix5_dev_out_gpt",
          "patent_citations_mix5_dev_in_500q": "patent_citations_mix5_dev_in_gpt", "patent_citations_mix5_dev_out_500q": "patent_citations_mix5_dev_out_gpt",
          "statement_500q": "statement_dev_gpt", "mdcr_500q": "mdcr_dev_gpt", "mesh_filtered_dev_in_500q": "mesh_dev_in_gpt",
          "mesh_filtered_dev_out_500q": "mesh_dev_out_gpt", "gsrm_500q": "gsrm_test_gpt"}
    added = []
    for d in cfg["data"]["datasets"]:
        src = d["name"] if d["name"] in ("citations_mix5_train", "patent_citations_train", "statement_train") else EV.get(d["name"])
        if src:
            assert not d.get("prompt") and H.get(src), (d["name"], src); d["prompt"] = H[src]; added.append(d["name"])
    assert len(added) == 12, added
cfg["data"]["default_num_negatives"] = K
L = cfg["loss"]; assert L["gist_guide"] == "microsoft/harrier-oss-v1-0.6b" and L["gist_margin"] == -0.1 and "gist_distill_weight" not in L
if NOGUIDE: L.update(gist_guide=None, gist_margin=-10.0)
if n >= 6: L.update(gist_distill_weight=1.0, gist_distill_teacher_temp=2.0, gist_distill_student_temp=0.05)
name = f"ladder_{STEP}" + ("t" if R3T else "") + ("p" if SYMP else "") + ("_smoke" if SMOKE else "")
cfg["training"]["output_dir"] = f"/weka/aps/specter3/ladder/runs/{name}"; cfg["wandb"]["run_name"] = name
if SMOKE:
    cfg["data"]["datasets"] = [d for d in cfg["data"]["datasets"] if d.get("split") == "train"]
    cfg["training"].update(max_steps=30, eval_on_start=False, eval_steps=100000, save_steps=100000, save_strategy="no",
                           output_dir=f"/root/specterv3_development/scratch/ladder/smoke/{name}")
    cfg["wandb"]["enabled"] = False
what = {3: "L2's loss (GIST, no guide, same-query mask) on ModernBERT-filtered rows, 5 negatives; the rows are new L4's, with 5 of their 10 negatives",
        4: "new L3 + 10 negatives per row (same rows)", 5: "new L4 + harrier-0.6B guide masking",
        6: "+ zerank KL distillation on every task" + (" (no guide)" if NOGUIDE else " (with the guide)"),
        7: "new L6 + per-task teacher gating: no teacher on " + ", ".join(sorted(GATE)) + (" (no guide)" if NOGUIDE else " (with the guide)")}[n]
if R3: what += ("; rule-3 row selection at 10 negatives on the teacher tasks only (build_redo_r3.py); the gated tasks keep new L7's rows" if R3T else
                "; rule-3 row selection at 10 negatives (build_redo_r3.py: no negative zerank scores at or above the positive; rows differ from new L7)")
what += "; hyb-gate instructions on the symmetric tasks (citations, patent citations, statement + their dev sets, mdcr / mesh / gsrm dev; s2and unprompted)" if SYMP else ""
hdr = (f"# {name}: SPECTER3 ladder redo step {STEP} (plan §1.2c): {what}.\n"
       "# = recipe_ladder_L4.yaml with the loss and row selections changed. Generated by scratch/ladder/make_redo_config.py; selections by build_redo_n10.py.\n")
out = f"{C}/recipe_{name}.yaml"; open(out, "w").write(hdr + yaml.safe_dump(cfg, sort_keys=False, width=150)); print("wrote", out)
