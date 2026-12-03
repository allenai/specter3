"""devfull4: headroom round over EVERY instance of the dev_full tasks, per data VARIANT (2026-09-25).

Differences from devfull (2026-09 round):
  - pins follow shared/task-dataset-collections/latest.yaml v54 (checked by verify_against_latest()).
  - variants per task = `filtered` (the collection default) + `prefilter` and/or `gpt_sol_5_6_filtered`
    wherever latest.yaml lists them (user: latest.yaml variants ONLY; no filter-queue input/, no
    less_aggressive_filter). gsrm and mesh list a `prefilter` whose URI == the default, so it is the
    same data and is NOT scored twice (recorded in SAME_PATH_PREFILTER).
  - NO instance / negative / per-query caps: every row with >=1 positive and >=1 negative.
  - quote additionally reports the `no_abstraction_span_in_any_positive` tag subset.
Prompts are read from the training dev registry through devfull.specs (never hand-copied).
"""
from __future__ import annotations

from devfull import specs as v1

S3 = "ai2-s2-analytics/danyh"
FQ_OUT = f"{S3}/specter_v3_filter_queue/output"
INTERNAL = f"{S3}/data_share/specter_task_datasets/internal"
EXTERNAL = f"{S3}/data_share/external_formatted_task_datasets"
PREFILT = f"{S3}/data_share/prefiltered_formatted_task_datasets"
GPT = f"{S3}/data_share/gpt_sol_5_6_filtered_formatted_task_datasets"
LATEST = "/root/specterv3_development/shared/task-dataset-collections/latest.yaml"
COLLECTION = "v54"
OUT_ROOT = "/weka/aps/specter3/devfull4"

QUOTE_TAG = dict(name="no_abstraction_span_in_any_positive", column="tag_value",
                 uri=f"{S3}/data_share/specter_task_dataset_tags/internal_quote/no_abstraction_span_in_any_positive/v3")

# task -> (latest.yaml collection entry, split, {variant: root}, extra)
TASKS: dict[str, dict] = {
    "abstractive_descriptions": dict(entry="filtering_queue_abstractive_descriptions_v1", split="dev",
        roots={"filtered": f"{FQ_OUT}/abstractive_descriptions/v4"}),
    "citations_mix5_dev_in": dict(entry="filtering_queue_citation_triplets_mix5_no_threshold_v3", split="dev_in",
        roots={"filtered": f"{FQ_OUT}/citation_triplets_mix5_no_threshold/v3/r2"}),
    "citations_mix5_dev_out": dict(entry="filtering_queue_citation_triplets_mix5_no_threshold_v3", split="dev_out",
        roots={"filtered": f"{FQ_OUT}/citation_triplets_mix5_no_threshold/v3/r2"}),
    "patent_citations_mix5_dev_in": dict(entry="filtering_queue_citation_triplets_patents_mix5_no_threshold_v1", split="dev_in",
        roots={"filtered": f"{FQ_OUT}/citation_triplets_patents_mix5_no_threshold/v1"}),
    "patent_citations_mix5_dev_out": dict(entry="filtering_queue_citation_triplets_patents_mix5_no_threshold_v1", split="dev_out",
        roots={"filtered": f"{FQ_OUT}/citation_triplets_patents_mix5_no_threshold/v1"}),
    "paper": dict(entry="internal_paper", split="dev", roots={"filtered": f"{INTERNAL}/paper/v6"}),
    "quote": dict(entry="internal_quote", split="dev", roots={"filtered": f"{INTERNAL}/quote/v6"}, tag=QUOTE_TAG),
    "statement": dict(entry="internal_statement", split="dev", roots={"filtered": f"{INTERNAL}/statement/v5"}),
    "claim_evidence": dict(entry="internal_claim_evidence", split="dev", roots={"filtered": f"{INTERNAL}/claim_evidence/v2"}),
    "search_dev_in": dict(entry="filtering_queue_search_v2", split="dev_in", roots={"filtered": f"{FQ_OUT}/search/v2/r3"}),
    "search_dev_out": dict(entry="filtering_queue_search_v2", split="dev_out", roots={"filtered": f"{FQ_OUT}/search/v2/r3"}),
    "mdcr": dict(entry="filtering_queue_mdcr_v1", split="dev", roots={
        "filtered": f"{FQ_OUT}/mdcr/v1/r4", "prefilter": f"{PREFILT}/mdcr/v1/r1", "gpt_sol_5_6_filtered": f"{GPT}/mdcr/v1/r2"}),
    "cure": dict(entry="cure_snippet_relevance", split="dev", roots={
        "filtered": f"{EXTERNAL}/cure_snippet_relevance/v4", "prefilter": f"{PREFILT}/cure_snippet_relevance/v4/r1"}),
    "healthver": dict(entry="healthver_snippet_relevance", split="dev", roots={
        "filtered": f"{EXTERNAL}/healthver_snippet_relevance/v4", "prefilter": f"{PREFILT}/healthver_snippet_relevance/v4/r1",
        "gpt_sol_5_6_filtered": f"{GPT}/healthver_snippet_relevance/v4/r1"}),
    "bioasq_synergy_paper": dict(entry="bioasq_task_b_synergy_paper_relevance", split="dev", roots={
        "filtered": f"{EXTERNAL}/bioasq_task_b_synergy_paper_relevance/v6",
        "prefilter": f"{PREFILT}/bioasq_task_b_synergy_paper_relevance/v6/r1"}),
    "mesh_filtered_dev_in": dict(entry="filtering_queue_mesh_v8j_v2", split="dev_in", roots={
        "filtered": f"{FQ_OUT}/mesh_v8j/v2/r4", "gpt_sol_5_6_filtered": f"{GPT}/mesh_v8j/v2/r1"}),
    "mesh_filtered_dev_out": dict(entry="filtering_queue_mesh_v8j_v2", split="dev_out", roots={
        "filtered": f"{FQ_OUT}/mesh_v8j/v2/r4", "gpt_sol_5_6_filtered": f"{GPT}/mesh_v8j/v2/r1"}),
    "gsrm": dict(entry="filtering_queue_gsrm_v1", split="test", eval_type="list", roots={"filtered": f"{FQ_OUT}/gsrm/v1/r4"}),
    "patentmatch": dict(entry="filtering_queue_patentmatch_v1", split="dev", roots={"filtered": f"{FQ_OUT}/patentmatch/v1/r5"}),
    "mir": dict(entry="filtering_queue_mir_v2", split="dev", roots={
        "filtered": f"{FQ_OUT}/mir/v2", "prefilter": f"{PREFILT}/mir/v2/r1"}),
    "qasper_evidence_reranking": dict(entry="qasper_evidence_reranking", split="dev",
        roots={"filtered": f"{EXTERNAL}/qasper_evidence_reranking/v2"}),
    "belb_entity_linking": dict(entry="belb_entity_linking", split="dev", entity_marker_mode="repeated_span",
        roots={"filtered": f"{EXTERNAL}/belb_entity_linking/v7"}),
    "bioasq_task_b_answer": dict(entry="bioasq_task_b_answer_reranking", split="dev", roots={
        "filtered": f"{EXTERNAL}/bioasq_task_b_answer_reranking/v4", "prefilter": f"{PREFILT}/bioasq_task_b_answer_reranking/v4/r1"}),
    "bioasq_synergy_snippet": dict(entry="bioasq_task_b_synergy_snippet_reranking", split="dev", roots={
        "filtered": f"{EXTERNAL}/bioasq_task_b_synergy_snippet_reranking/v4",
        "prefilter": f"{PREFILT}/bioasq_task_b_synergy_snippet_reranking/v4/r1"}),
}
SAME_PATH_PREFILTER = {"gsrm": "filtering_queue_gsrm_v1", "mesh_filtered_dev_in": "filtering_queue_mesh_v8j_v2",
                       "mesh_filtered_dev_out": "filtering_queue_mesh_v8j_v2"}


def jobs() -> list[tuple[str, str]]:
    """Every (task, variant) to materialize + score."""
    return [(t, v) for t, d in TASKS.items() for v in d["roots"]]


def spec(task: str, variant: str) -> dict:
    """A devfull-compatible spec dict (so devfull.materialize/run helpers can be reused)."""
    d = TASKS[task]
    return dict(task=task, variant=variant, fmt="query_records", root=d["roots"][variant],
                setting=None, split=d["split"], eval_type=d.get("eval_type", "per_query"),
                entity_marker_mode=d.get("entity_marker_mode"), prompt=v1.prompts()[task],
                prompt_from=v1.SPECS[task]["prompt_from"], tag=d.get("tag"))


def verify_against_latest() -> None:
    """Every root must equal latest.yaml's default / named variant URI for its entry."""
    import yaml
    y = yaml.safe_load(open(LATEST))
    assert y["collection_version"] == COLLECTION, (y["collection_version"], COLLECTION)
    by = {d["name"]: d for d in y["datasets"]}
    for t, d in TASKS.items():
        e = by[d["entry"]]
        want = {"filtered": e["uri"], **{v["name"]: v["uri"] for v in e.get("variants") or []}}
        for var, root in d["roots"].items():
            assert want.get(var, "").replace("s3://", "") == root, (t, var, root, want.get(var))
        extra = set(want) - set(d["roots"]) - {"less_aggressive_filter"}
        if t in SAME_PATH_PREFILTER:
            assert want["prefilter"] == want["filtered"], t
            extra -= {"prefilter"}
        assert not extra, (t, "latest.yaml has variants not scored:", extra)


if __name__ == "__main__":
    verify_against_latest()
    js = jobs()
    print(f"collection {COLLECTION} verified: {len(TASKS)} tasks, {len(js)} (task, variant) jobs")
    for t, v in js: print(f"  {t:32} {v:22} {TASKS[t]['roots'][v]}")


# ---------------------------------------------------------------------------------------------------------------
# devfull4 (2026-10-03): the SAME headroom analysis re-pinned to collection v59 (allenai/specterv3_development
# shared/task-dataset-collections/v59.yaml, published 2026-10-03). Every task keeps its entry/split/prompt/tag; its
# roots are rebuilt from v59 with the same variant rule as devfull2: the default (`filtered`) + `prefilter` and
# `gpt_sol_5_6_filtered` wherever v59 lists them (never `less_aggressive_filter`), skipping a prefilter whose URI equals
# the default. Results/scores/materialized sets live under devfull4; the content-addressed score cache is SHARED with
# devfull2 (keys hash the exact model input, so unchanged texts are never re-scored).
LATEST = "/weka/aps/specter3/devfull4/v59.yaml"
COLLECTION = "v59"
OUT_ROOT = "/weka/aps/specter3/devfull4"
CACHE_ROOT = "/weka/aps/specter3/devfull2/scorecache"


def _repin(path=LATEST):
    import yaml
    by = {d["name"]: d for d in yaml.safe_load(open(path))["datasets"]}
    for t, d in TASKS.items():
        e = by[d["entry"]]; roots = {"filtered": e["uri"].replace("s3://", "")}
        for v in e.get("variants") or []:
            if v["name"] in ("prefilter", "gpt_sol_5_6_filtered") and v["uri"] != e["uri"]:
                roots[v["name"]] = v["uri"].replace("s3://", "")
        d["roots"] = roots
    return TASKS


_repin()


# ---------------------------------------------------------------------------------------------------------------
# v60 (2026-10-05): collection v60 = v59 + `gpt_sol_5_6_filtered_1k_instances` variants (bioasq x3, cure, healthver, mdcr,
# mir, scifact); no other URI changed, so every v59 result stays valid. Adds scifact_paper_relevance (dev_full in the dev
# registry) so its 1k variant has filtered/prefilter rows to compare against. Same variant rule plus the 1k variant.
LATEST = "/weka/aps/specter3/devfull4/v60.yaml"
COLLECTION = "v60"
VARIANTS = ("prefilter", "gpt_sol_5_6_filtered", "gpt_sol_5_6_filtered_1k_instances")
EXTRA_PROMPT_FROM = {"scifact": "scifact_paper_relevance_dev"}
TASKS["scifact"] = dict(entry="filtering_queue_scifact_paper_relevance_v2", split="dev", roots={})


def _repin60(path=LATEST):
    import yaml
    by = {d["name"]: d for d in yaml.safe_load(open(path))["datasets"]}
    for t, d in TASKS.items():
        e = by[d["entry"]]; roots = {"filtered": e["uri"].replace("s3://", "")}
        for v in e.get("variants") or []:
            if v["name"] in VARIANTS and v["uri"] != e["uri"]:
                roots[v["name"]] = v["uri"].replace("s3://", "")
        d["roots"] = roots
    return TASKS


_spec_v59 = spec


def spec(task: str, variant: str) -> dict:
    if task not in EXTRA_PROMPT_FROM: return _spec_v59(task, variant)
    import yaml
    reg = yaml.safe_load(open(v1.DEV_REGISTRY)); key = EXTRA_PROMPT_FROM[task]; d = TASKS[task]
    return dict(task=task, variant=variant, fmt="query_records", root=d["roots"][variant], setting=None, split=d["split"],
                eval_type=d.get("eval_type", "per_query"), entity_marker_mode=None, prompt=reg[key]["prompt"],
                prompt_from=key, tag=None)


_repin60()


# ---------------------------------------------------------------------------------------------------------------
# devfull4 (2026-10-05): the v60 analysis re-pinned to collection v62 (= latest.yaml). v61 moved paper + patent citations
# mix5 to v6 (adds bm25_jaccard_p20 negatives); v62 moved mir to v3 (filtered / prefilter / gpt 1k; twin-proposal false
# negatives removed; entry renamed filtering_queue_mir_v3). Every other root equals v60. Same shared score cache.
LATEST = "/weka/aps/specter3/devfull4/v62.yaml"
COLLECTION = "v62"
TASKS["mir"]["entry"] = "filtering_queue_mir_v3"
_repin60(LATEST)


# ---------------------------------------------------------------------------------------------------------------
# v65 (2026-10-07 = latest.yaml): v63 re-released bioasq answer (filtered v6 "ideal-only answers"; prefilter + 1k -> v4/r2);
# v64 added gpt_sol_5_6_filtered_1k_instances for gsrm and mesh (v8j here; mesh_v8b is not a headroom task); v65 added
# gpt_sol_6_1_high_filtered (query-complete: many candidates per query -> scored with the usual ranking metrics) for bioasq x3,
# cure, gsrm, mir, scifact. Every other root equals v62.
LATEST = "/weka/aps/specter3/devfull4/v65.yaml"
COLLECTION = "v65"
VARIANTS = ("prefilter", "gpt_sol_5_6_filtered", "gpt_sol_5_6_filtered_1k_instances", "gpt_sol_6_1_high_filtered")
_repin60(LATEST)


# ---------------------------------------------------------------------------------------------------------------
# v66 (2026-10-08 = latest.yaml): adds gpt_sol_6_1_high_filtered for the training tasks (abstractive, citations + patent citations
# mix5, paper, quote, statement, search, patentmatch, qasper, belb). No other URI changed.
LATEST = "/weka/aps/specter3/devfull4/v66.yaml"
COLLECTION = "v66"
_repin60(LATEST)
