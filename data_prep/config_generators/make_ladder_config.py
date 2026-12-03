"""Ladder recipe configs L1-L6 (plan §1.2, 5-negative design 2026-11-11). Writes components/specter3_training/configs/recipe_ladder_<step>.yaml
(or recipe_ladder_<step>_smoke.yaml with --smoke: 30 steps, no eval, no wandb, scratch output dir).
Train entries: the neg10 recipe's 10 task entries (release paths the zerank-scored rows came from) + s2and, each with num_negatives 5 and the
step's row_selection_path (/weka/aps/specter3/ladder/sel/<task>_n100000_<arm>.parquet); L1-L3 point at the unfiltered releases (s2and has one).
Qi / Pi sources are separate entries (2026-11-11), each with its own row count by share of usable (>= 5-negative) rows (SELN):
quote passages 241,143 / long-context groups 208,313 / long-query quote ~5,555 -> 52,997 / 45,782 / 1,221; paper v6 372,504 / long-query paper
~30,254 -> 92,488 / 7,512 (long-query counts provisional: v6-only rows, until the fixed release; the long-query entries are still TODO).
Long-context quote (build_lc_pools.py): local releases /weka/aps/specter3/ladder/lc_rel/{filtered,unfiltered} whose document store holds the
whole paper (cut at 4096 tokens), quote's prompt; in-training eval adds the whole-paper long-context 500q dev set (lc_rel/dev500q).
Losses: L1 hard_neg_infonce; L2 GIST with nothing masked by a guide (guide = student, gist_margin -10: masks only guide sim > positive + 10,
i.e. never) + same-query mask; L3 harrier guide, margin -0.1; L4 filtered releases; L5 + zerank KL (KDd1/citmix settings); L6 rule-3 rows.
Eval: the 24 in-training 500q dev sets of recipe_mt_octen4b_citmix_mrl.yaml (200 queries each) + whole-paper long-context quote 500q dev.
L7 = L6 with the teacher gated off per task (GATED below). L8 = L7 + citations 50/50 (rule-3 + KL / plain BM25-first). L9 = L8 + paper 85/15.
Usage: make_ladder_config.py <L1..L9> [--smoke]"""
import glob, copy, os, sys, yaml
STEP = sys.argv[1]; SMOKE = "--smoke" in sys.argv; n = int(STEP[1:])
NOVAR = "--novar" in sys.argv   # user 2026-11-12: L1-L6 on quote / paper v6 only (100k each); long context / long queries enter as a data-row step after L9 (eval sets stay)
C = "/root/specterv3_development/components/specter3_training/configs"; SEL = "/weka/aps/specter3/ladder/sel"
base = yaml.safe_load(open(f"{C}/recipe_mt_hyb_p85k5_citmix.yaml"))
neg10 = yaml.safe_load(open(f"{C}/recipe_mt_all10_gist_synced_neg10.yaml"))
ev = [d for d in yaml.safe_load(open(f"{C}/recipe_mt_octen4b_citmix_mrl.yaml"))["data"]["datasets"] if d.get("split") != "train"]
_q = next(d for d in ev if d["name"] == "quote_500q")
ev.append({**_q, "name": "quote_long_context_500q", "path": "/weka/aps/specter3/ladder/lc_rel/dev500q"})
_p = next(d for d in ev if d["name"] == "paper_500q")
_g = next(d for d in ev if d["name"] == "gsrm_500q")   # s2and v2 dev: anchors are author profiles (papers joined like gsrm's) -> gsrm's list mode (top-3 over profile x candidate papers), the headroom definition
ev.append({**{k: v for k, v in _g.items() if k != "prompt"}, "name": "s2and_author_disambiguation_dev", "path": "s3://ai2-s2-analytics/danyh/data_share/specter_task_datasets/internal/s2and_author_disambiguation/v2", "split": "dev", "dataset_setting": "author_disambiguation"})
ev += [{**_q, "name": "lq_quote_500q", "path": "s3://ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v3_gpt_labels_500q/quote"},
       {**_p, "name": "lq_paper_500q", "path": "s3://ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v3_gpt_labels_500q/paper"}]
prompts = {d["name"]: d["prompt"] for d in base["data"]["datasets"] if d.get("prompt")}
UNF = "s3://ai2-s2-analytics/danyh/data_share/"
UNFILTERED = {"quote": "prefiltered_formatted_task_datasets/internal_quote/v6/r1", "paper": "prefiltered_formatted_task_datasets/internal_paper/v6/r1",
              "statement": "prefiltered_formatted_task_datasets/internal_statement/v5/r1",
              "belb_entity_linking": "prefiltered_formatted_task_datasets/belb_entity_linking/v7/r1",
              "qasper_evidence_reranking": "prefiltered_formatted_task_datasets/qasper_evidence_reranking/v2/r1",
              "abstractive_descriptions": "postaug_prefilter_formatted_task_datasets/abstractive_descriptions/v5/r1",
              "patentmatch": "postaug_prefilter_formatted_task_datasets/patentmatch/v2/r1", "search": "postaug_prefilter_formatted_task_datasets/search/v3/r1",
              "citations_mix5": "postaug_prefilter_formatted_task_datasets/citation_triplets_mix5_no_threshold/v6/r1",
              "patent_citations": "postaug_prefilter_formatted_task_datasets/citation_triplets_patents_mix5_no_threshold/v6/r1"}
ARM = {1: "L13", 2: "L13", 3: "L13", 4: "L4", 5: "L5", 6: "L6", 7: "L6", 8: "L6", 9: "L6"}[n]
# L7 (from the L4/L5/L6 full-dev results + zerank zero-shot): teacher OFF on quote, belb and s2and = their plain L4 rows
# (no rule-3 selection, no teacher_scores column -> no KL; as mt_hyb_gate did for quote / belb); every other task keeps L6 (rule-3 rows + KL).
GATED = {"quote", "belb_entity_linking", "s2and_author_disambiguation"} if n >= 7 else set()
SELN = {"quote": 52091, "paper": 78881, "quote_lc": 44999, "lq_quote": 2910, "lq_paper": 21119}   # v92 shares   # rows per source; every other task 100,000
LCREL = "/weka/aps/specter3/ladder/lc_rel"
if NOVAR: SELN.update(quote=100000, paper=100000)
PFQ = "s3://ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries"; MISSING = []
# Prompt strategy (plan B10, final recipe): task prompts on asymmetric queries, NO prompt on symmetric (doc<->doc) tasks, in training and in the
# in-training eval (as recipe_mt_p85k5_fmt_symnoprompt.yaml, Oct 20) + s2and (paper<->paper). A dataset without `prompt` gets none (no registry).
SYM_TRAIN = {"citations_mix5", "patent_citations", "statement", "s2and_author_disambiguation"}
SYM_EVAL = {"citations_mix5_dev_in_500q", "citations_mix5_dev_out_500q", "patent_citations_mix5_dev_in_500q", "patent_citations_mix5_dev_out_500q",
            "statement_500q", "mdcr_500q", "mesh_filtered_dev_in_500q", "mesh_filtered_dev_out_500q", "gsrm_500q", "s2and_author_disambiguation_dev"}
S2AND = dict(name="s2and_author_disambiguation_train", path="s3://ai2-s2-analytics/danyh/data_share/specter_task_datasets/internal/s2and_author_disambiguation/v2",
             split="train", longform=False, num_positives="all", dataset_setting="author_disambiguation",
             prompt="Given a scientific paper title and abstract, find other papers written by the same author.")   # = the s2and v2 dev eval set's prompt (newsets/build_sets.py)
train = []
for d in [x for x in neg10["data"]["datasets"] if x.get("split") == "train"] + [S2AND]:
    d = copy.deepcopy(d); t = d["name"].removesuffix("_train")
    for k in ("max_rows", "max_anchors", "hard_negatives_first", "negative_source_priority"): d.pop(k, None)
    d["prompt"] = d.get("prompt") or prompts[d["name"]]
    if t == "belb_entity_linking": d["dataset_setting"] = "belb_entity_linking"
    if n <= 3 and t in UNFILTERED: d["path"] = UNF + UNFILTERED[t]
    if t in SYM_TRAIN: d.pop("prompt", None)
    d["num_negatives"] = 5; d["row_selection_path"] = f"{SEL}/{t}_n{SELN.get(t, 100000)}_{'L4' if t in GATED else ARM}.parquet"
    # L8 (citmix, plan decision 8): citations 50/50 = 50k of the L6 rule-3 rows with KL + 50k plain BM25-first rows, no teacher (build_l8_l9.py L8)
    if n >= 8 and t == "citations_mix5": d["row_selection_path"] = f"{SEL}/citations_mix5_n50000_L8.parquet"
    # L9 (p85k5, plan decision 7): paper 85/15 by positive zerank logit <= 5.5 / > 5.5 inside the ladder pool (69,951 rows; build_l8_l9.py L9)
    if n >= 9 and t == "paper": d["row_selection_path"] = f"{SEL}/paper_n100000_L9.parquet"
    assert os.path.exists(d["row_selection_path"]), d["row_selection_path"]
    train.append(d)
    if n >= 8 and t == "citations_mix5":   # plain half, as recipe_mt_hyb_p85k5_citmix.yaml with 5 negatives: no selection file, the loader draws the rows
        pl = {k: v for k, v in copy.deepcopy(d).items() if k != "row_selection_path"}; assert "prompt" not in pl
        pl.update(name="citations_mix5_plain_train", max_rows=50000, hard_negatives_first=True, negative_source_priority=["synthetic_neg,hard_neg"]); train.append(pl)
    if t == "quote" and not NOVAR:   # long-context quote: same task and prompt, whole-paper candidates, its own entry and row count
        lc = copy.deepcopy(d); lc["name"] = "quote_long_context_train"; lc["path"] = f"{LCREL}/{'unfiltered' if n <= 3 else 'filtered'}"
        lc["row_selection_path"] = f"{SEL}/quote_lc_n{SELN['quote_lc']}_{ARM}.parquet"; assert os.path.exists(lc["row_selection_path"]); train.append(lc)
    if t in ("quote", "paper") and not NOVAR:   # long-query source (pf_required_criteria_appended v3, collection v92): same task and prompt, its own entry and row count
        lq = copy.deepcopy(d); lt = f"lq_{t}"; lq["name"] = f"{lt}_train"; lq["dataset_setting"] = t
        lq["path"] = f"{PFQ}/pf_required_criteria_appended_v4{'_postaug' if n <= 3 else ''}/{t}"   # v4 (collection v94, 2026-11-14): v3 minus Feb queries of cross-split users
        _v4 = sorted(glob.glob(f"{SEL}/{lt}_n*_{ARM}_v4.parquet")); lq["row_selection_path"] = _v4[0] if len(_v4) == 1 else f"{SEL}/{lt}_n{SELN[lt]}_{ARM}_v4.parquet"   # v3 selection filtered to v4 row_ids (lq_v4_rebuild.json)
        if os.path.exists(lq["row_selection_path"]): train.append(lq)
        else: MISSING.append(lt); print(f"!!! {lt}: no selection file yet ({lq['row_selection_path']}) -> entry NOT in this config", file=sys.stderr)
ev = [{k: v for k, v in e.items() if not (k == "prompt" and e["name"] in SYM_EVAL)} for e in ev]
assert sum(e["name"] in SYM_EVAL for e in ev) == len(SYM_EVAL), "symmetric eval set names changed"
loss = {1: dict(name="hard_neg_infonce", gist_temperature=0.05, log_loss_diagnostics=True)}.get(n) or dict(
    name="gist", gist_temperature=0.05, gist_mini_batch_size=32, gist_contrast_anchors=False, gist_contrast_positives=False,
    gist_margin_strategy="absolute", gist_mask_explicit_negs=False, gist_mask_same_query=True, log_loss_diagnostics=True,
    **(dict(gist_guide=None, gist_margin=-10.0) if n == 2 else dict(gist_guide="microsoft/harrier-oss-v1-0.6b", gist_margin=-0.1)))
if n >= 5: loss.update(gist_distill_weight=1.0, gist_distill_teacher_temp=2.0, gist_distill_student_temp=0.05)
name = f"ladder_{STEP}" + ("_smoke" if SMOKE else "")
cfg = dict(model=base["model"], loss=loss, data={**{k: v for k, v in base["data"].items() if k != "datasets"}, "default_num_negatives": 5,
                                                  "datasets": train + ([] if SMOKE else ev)},
           training={**base["training"], "output_dir": f"/weka/aps/specter3/ladder/runs/{name}"}, seed=42,
           wandb={**base["wandb"], "run_group": "ladder_v1", "run_name": name})
if SMOKE:
    cfg["training"].update(max_steps=30, eval_on_start=False, eval_steps=100000, save_steps=100000, save_strategy="no",
                           output_dir=f"/root/specterv3_development/scratch/ladder/smoke/{name}")
    cfg["wandb"]["enabled"] = False
hdr = (f"# {name}: SPECTER3 ladder step {STEP} (plan §1.2, 5 negatives, user design 2026-11-11). Generated by scratch/ladder/make_ladder_config.py.\n"
       + ("# no-variant layout (--novar): quote / paper v6 only at 100k; long context / long queries are eval-only here\n" if NOVAR else "")
       + ("# TODO before launch: long-query entries missing (no selection file yet): " + ", ".join(MISSING) + "\n" if MISSING and not NOVAR else ""))
out = f"{C}/recipe_{name}.yaml"; open(out, "w").write(hdr + yaml.safe_dump(cfg, sort_keys=False, width=150)); print("wrote", out, "| train entries", len(train), "| eval", 0 if SMOKE else len(ev))
