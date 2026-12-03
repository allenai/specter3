"""recipe_mt_p85k5_fmt_intent.yaml = recipe_mt_hyb_p85k5_sqmask.yaml with every task's NL prompt replaced by its INTENT-registry
format (configs/dataset_registry_intent): prompt = intent token (q2d / d2d), query_type / candidate_type = TEXT-TYPE prefixes, so
  query = "Instruct: {q2d|d2d}\n{query_type}: {text}"   doc = "{candidate_type}: {text}"   (specter3.instructions)
Gaps in the intent registry (Oct 21): belb set by the user (e2d, Passage_Paper -> Definition); eval-only scifact and claim_evidence chosen
from their instances (user: "use your best judgement"): scifact = one-sentence claim -> title+abstract papers that support/refute it,
claim_evidence = report sentence/bullet -> evidence passages; both claim -> evidence like healthver (q2d Query), so q2d Query ->
Title_Abs_Paper / Passage_Paper. Data, loss, schedule unchanged (every non-prompt field comes from the p85k5 recipe)."""
import yaml
C = "/root/specterv3_development/components/specter3_training/configs"
reg = {}
for f in ("train", "dev", "test"):
    reg.update(yaml.safe_load(open(f"{C}/dataset_registry_intent/{f}.yaml")))
# recipe dataset name -> intent registry key (same keys the headroom harness's st-intent mode uses; qasper_evidence_reranking
# has no intent entry -> its sibling qasper_answer_reranking, q2d Query/Passage_Paper)
KEY = {"citations_mix5_train": "citations_train", "qasper_evidence_reranking_train": "qasper_answer_reranking_train",
       "qasper_evidence_reranking_dev_gpt": "qasper_answer_reranking_dev", "citations_mix5_dev_in_gpt": "citations_dev_in",
       "citations_mix5_dev_out_gpt": "citations_dev_out", "patent_citations_mix5_dev_in_gpt": "patent_citations_dev_in",
       "patent_citations_mix5_dev_out_gpt": "patent_citations_dev_out", "gsrm_test_gpt": "gsrm_test",
       "scifact_dev_gpt": "scifact_paper_relevance_dev", "claim_evidence_dev": "claim_evidence_lexical_overlap_difficulty_dev"}
BELB = {"prompt": "e2d", "query_type": "Passage_Paper", "candidate_type": "Definition"}   # user, Oct 21
for k in ("belb_entity_linking_train", "belb_entity_linking_dev"):
    reg[k] = {**reg[k], **BELB}
reg["scifact_paper_relevance_dev"] = {**reg["scifact_paper_relevance_dev"], "prompt": "q2d", "query_type": "Query",
                                      "candidate_type": "Title_Abs_Paper"}
reg["claim_evidence_lexical_overlap_difficulty_dev"] = {**reg["claim_evidence_lexical_overlap_difficulty_dev"], "prompt": "q2d",
                                                        "query_type": "Query", "candidate_type": "Passage_Paper"}
r = yaml.safe_load(open(f"{C}/recipe_mt_hyb_p85k5_sqmask.yaml"))
rows = []
for d in r["data"]["datasets"]:
    k = KEY.get(d["name"], d["name"].removesuffix("_gpt"))
    e = reg[k]
    for f in ("prompt", "query_type", "candidate_type"):
        d.pop(f, None)
        if e.get("prompt") and e.get(f):
            d[f] = e[f]
    rows.append((d["name"], k, d.get("prompt"), d.get("query_type"), d.get("candidate_type")))
r["training"]["output_dir"] = "/weka/aps/specter3/multitask_runs/mt_p85k5_fmt_intent"
r["wandb"]["run_name"] = "mt_p85k5_fmt_intent"
head = ("# mt_p85k5_fmt_intent: the mt_hyb_p85k5_sqmask recipe (unchanged data, loss, schedule: 1 epoch ~1606 steps, eval/save every 250,\n"
        "# 4 GPUs x 32 x accum 4 = 512) with one prompt-format change: INTENT tokens + TEXT-TYPE prefixes instead of NL prompts\n"
        "# (configs/dataset_registry_intent): query 'Instruct: {q2d|d2d}\\n{query_type}: ', doc '{candidate_type}: ', train and in-training eval.\n"
        "# Not in the intent registry: belb e2d Passage_Paper -> Definition (user); scifact q2d Query -> Title_Abs_Paper, claim_evidence\n"
        "# q2d Query -> Passage_Paper (eval only, chosen from instances).\n"
        "# Generated 2026-10-21 by scratch/intent_run/make_recipe.py.\n")
open(f"{C}/recipe_mt_p85k5_fmt_intent.yaml", "w").write(head + yaml.safe_dump(r, sort_keys=True, width=1000))
for x in rows: print(*x, sep=" | ")
