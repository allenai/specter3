"""Write the training config of an ablation that changes individual datasets, and the matching evaluation entry.

Settings of the whole run are changed on the command line of scripts/train.py (configs/train/README.md). The ablations
below change single entries of the dataset list instead, which `key=value` overrides cannot reach, so this script
writes the complete config:

    python scripts/make_config.py group_prompts                      # -> configs/train/ablations/group_prompts.yaml
    python scripts/train.py configs/train/ablations/group_prompts.yaml
    python scripts/evaluate.py --models configs/train/ablations/group_prompts.models.yaml --model group_prompts --sets dev

Prompt ablations (each from L6, configs/train/ladder/L6_reranker_distillation.yaml):
  one_prompt             one instruction for every prompted task
  group_prompts          three instructions: papers, passages, entities
  intent_tokens          q2d / d2d / e2d in place of the instruction
  symmetric_prompts      the paper-to-paper and passage-to-passage tasks get an instruction too. Two evaluation entries:
                         <name> (one stored vector per paper: no instruction on those sets) and <name>_two_vectors
  doc_prompt             "Document: " before every document; the unprompted tasks train with it on both sides
  self_align_cos         symmetric_prompts + a loss pulling a paper's unprompted embedding to its prompted one (cosine)
  self_align_nce         the same with InfoNCE
  doc_prompt_self_align  doc_prompt + symmetric_prompts + self_align_cos
  half_prompted          symmetric_prompts on a seeded half of the rows of those tasks, no instruction on the other half
Teacher choice:
  teacher_choice --rows DIR   the training rows written by scripts/score_teacher.py build (other teacher scores, same rows)

--base starts from another config, --name names the run (default: the ablation), --out-dir the folder written to.
To edit a config by hand instead, copy the dataset list of configs/train/specter3-base.yaml into a file that starts
with `base: ../specter3-base.yaml`; the instructions are the `prompt:` lines, also listed in src/specter3/prompts.py.
"""
from __future__ import annotations

import argparse
import copy
import os

import yaml
from omegaconf import OmegaConf

from specter3.config import _load_yaml_chain
from specter3.prompts import SYMMETRIC_TASK_PROMPTS

ONE = "Given a query, find relevant documents."
GROUPS = {
    "Given a query, find relevant scientific papers or patents.":
        ["search", "paper", "paper_pf_required_criteria", "bioasq_task_b_synergy_paper_relevance", "scifact_paper_relevance", "mir"],
    "Given a query, find relevant passages from scientific papers or patents.":
        ["quote", "quote_pf_required_criteria", "quote_long_context", "abstractive_descriptions", "qasper_evidence_reranking", "patentmatch",
         "healthver_snippet_relevance", "bioasq_task_b_synergy_snippet_reranking", "bioasq_task_b_answer_reranking", "cure_snippet_relevance"],
    "Given a text with a marked entity mention, find the matching knowledge base entity.": ["belb_entity_linking"],
}
GROUP_OF = {part: prompt for prompt, parts in GROUPS.items() for part in parts}
INTENT = {"belb_entity_linking": "e2d", "patentmatch": "d2d"}   # every other prompted task: q2d
ALIGNED = ("citations_mix5", "patent_citations", "statement")   # symmetric tasks that train with an instruction
DOC_PROMPT = "Document: "
PROMPT_VARIANTS = ("one_prompt", "group_prompts", "intent_tokens", "symmetric_prompts", "doc_prompt", "self_align_cos", "self_align_nce",
                   "doc_prompt_self_align", "half_prompted")


def part(d: dict) -> str:
    return d["path"].split("/")[0]


def symmetric_prompts(datasets: list[dict]) -> None:
    for d in datasets:
        if not d.get("prompt") and part(d) in SYMMETRIC_TASK_PROMPTS:
            d["prompt"] = SYMMETRIC_TASK_PROMPTS[part(d)]


def build(variant: str, cfg: dict, rows: str | None) -> tuple[dict, dict]:
    """-> (config, {evaluation entry suffix: settings})"""
    datasets = cfg["data"]["datasets"]
    train = [d for d in datasets if d.get("split", "train") == "train"]
    one_vector = {"prompts": "asymmetric"}
    if variant == "one_prompt":
        for d in datasets:
            if d.get("prompt"):
                d["prompt"] = ONE
        return cfg, {"": {**one_vector, "default_prompt": ONE}}
    if variant == "group_prompts":
        for d in datasets:
            if d.get("prompt"):
                d["prompt"] = GROUP_OF[part(d)]
        return cfg, {"": {**one_vector, "part_prompts": GROUP_OF}}
    if variant == "intent_tokens":
        for d in datasets:
            if d.get("prompt"):
                d["prompt"] = INTENT.get(part(d), "q2d")
                d.pop("query_type", None), d.pop("candidate_type", None)
        return cfg, {"": {**one_vector, "default_prompt": "q2d", "part_prompts": INTENT}}
    if variant == "teacher_choice":
        for d in train:
            file = os.path.join(os.path.abspath(rows), f"{part(d)}.parquet")
            if os.path.exists(file):
                d["row_selection_path"] = file
        return cfg, {"": one_vector}
    document = variant in ("doc_prompt", "doc_prompt_self_align")
    if variant != "doc_prompt":
        symmetric_prompts(datasets)
    if document:
        cfg.setdefault("model", {})["doc_prompt"] = DOC_PROMPT
        for d in train:
            if not d.get("prompt"):
                d["anchor_as_doc"] = True
    if "self_align" in variant:
        cfg["loss"].update(self_align_weight=1.0, self_align_mode="nce" if variant.endswith("nce") else "cos", self_align_stopgrad=True)
        for d in train:
            if part(d) in ALIGNED:
                d["self_align"] = True
    if variant == "half_prompted":
        for d in [d for d in train if part(d) in ALIGNED]:
            twin = copy.deepcopy(d)
            d["sample_half"], twin["sample_half"] = "first", "second"
            twin["name"] = d["name"].replace("_train", "_noprompt_train")
            del twin["prompt"]
            datasets.insert(datasets.index(d) + 1, twin)
    if document:
        return cfg, {"": {**one_vector, "doc_prefix": DOC_PROMPT, "symmetric_query_prefix": DOC_PROMPT}}
    return cfg, ({"": one_vector, "_two_vectors": {"prompts": "all"}} if variant == "symmetric_prompts" else {"": one_vector})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", choices=PROMPT_VARIANTS + ("teacher_choice",))
    ap.add_argument("--base", default="configs/train/ladder/L6_reranker_distillation.yaml")
    ap.add_argument("--name")
    ap.add_argument("--out-dir", default="configs/train/ablations")
    ap.add_argument("--rows", help="teacher_choice: folder of <part>.parquet training rows")
    a = ap.parse_args()
    if a.variant == "teacher_choice" and not a.rows:
        ap.error("teacher_choice needs --rows")
    name = a.name or a.variant
    cfg, entries = build(a.variant, OmegaConf.to_container(_load_yaml_chain(a.base), resolve=True), a.rows)
    cfg.setdefault("training", {})["output_dir"] = f"runs/{name}"
    cfg.setdefault("wandb", {}).update(run_name=name, run_group=name)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{name}.yaml")
    with open(path, "w") as f:
        f.write(f"# Written by: python scripts/make_config.py {a.variant} --base {a.base}" + (f" --rows {a.rows}" if a.rows else "") + "\n")
        yaml.safe_dump(cfg, f, sort_keys=False, width=1000, allow_unicode=True)
    with open(path.replace(".yaml", ".models.yaml"), "w") as f:
        f.write("# Evaluation settings of this run, for scripts/evaluate.py --models <this file>. `id` is the run folder: point it\n"
                "# at a checkpoint (runs/<name>/checkpoint-<step>) to score that one.\n")
        yaml.safe_dump({name + suffix: {"id": f"runs/{name}", **spec} for suffix, spec in entries.items()}, f, sort_keys=False, width=1000)
    print(f"wrote {path} and {path.replace('.yaml', '.models.yaml')}")


if __name__ == "__main__":
    main()
