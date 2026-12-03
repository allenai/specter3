"""Dataset specs for the dev_full headroom round (2026-09).

One entry per dev_full TASK. `variant` records the user's filtered/unfiltered
assignment; `prompt_from` names the key in the specter3_training dev registry
(`configs/dataset_registry/dev.yaml`) whose `prompt` we use, so prompt text is
never transcribed by hand and always matches the training/eval registry.

Two source formats:
  - "longform"      : filter-queue INPUT (unfiltered). One parquet row per
                      (group_id, candidate); candidate_text inline, no docstore.
                      Path layout varies: `<root>/split=<split>/<ver>/data/*.parquet`
                      OR `<root>/<ver>/data/split=<split>/*.parquet`, so the loader
                      globs and filters on BOTH the split= and version segments —
                      the training repo's `_files_for_path` globs the whole prefix
                      and would silently pool every split and every version.
  - "query_records" : filter-queue OUTPUT / task-dataset layout (filtered). One row
                      per instance with a JSON `candidates` list of {doc_id,label};
                      texts resolved from `<root>/document_store.arrow`.
"""
from __future__ import annotations

S3 = "ai2-s2-analytics/danyh"
FQ_IN = f"{S3}/specter_v3_filter_queue/input"
FQ_OUT = f"{S3}/specter_v3_filter_queue/output"
INTERNAL = f"{S3}/data_share/specter_task_datasets/internal"
EXTERNAL = f"{S3}/data_share/external_formatted_task_datasets"

# Local mirror of the S3 keys (same dir the training runs use as data.local_cache_dir).
LOCAL_CACHE = "/root/specter3/filtered_data"

# fallback_reason is set where the user asked for "unfiltered" but NO unfiltered variant
# is published anywhere, so the filtered dev set is the only source. Checked 2026-09-02:
#   - filter queue `input/` covers only filter-queue tasks (no qasper/belb/bioasq/claim_evidence)
#   - every `external_formatted_task_datasets/*` version is ModernBERT-filtered
#     (`filtering.required: true`, thr 0.557341, single `release_profiles: ["train"]`)
#   - `data_share/unfiltered_asta_datasets/v1` is the only pre-ModernBERT artifact and it
#     carries ONLY paper / quote / statement, all of which run filtered here by request
SPECS: dict[str, dict] = {
    # ---------- FILTERED (user's explicit list) ----------
    "abstractive_descriptions": dict(task="abstractive_descriptions",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/abstractive_descriptions/v2/r5", setting="abstractive_descriptions",
        split="dev", prompt_from="abstractive_descriptions_dev"),
    "citations_mix5_dev_in": dict(task="citations",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/citation_triplets_mix5_no_threshold/v3",
        setting="citation_triplets_mix5_no_threshold", split="dev_in",
        prompt_from="citations_dev_in"),
    "citations_mix5_dev_out": dict(task="citations",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/citation_triplets_mix5_no_threshold/v3",
        setting="citation_triplets_mix5_no_threshold", split="dev_out",
        prompt_from="citations_dev_out"),
    "patent_citations_mix5_dev_in": dict(task="patent_citations",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/citation_triplets_patents_mix5_no_threshold/v1",
        setting="citation_triplets_patents_mix5_no_threshold", split="dev_in",
        prompt_from="patent_citations_dev_in"),
    "patent_citations_mix5_dev_out": dict(task="patent_citations",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/citation_triplets_patents_mix5_no_threshold/v1",
        setting="citation_triplets_patents_mix5_no_threshold", split="dev_out",
        prompt_from="patent_citations_dev_out"),
    "paper": dict(task="paper",
        variant="filtered", fmt="query_records",
        root=f"{INTERNAL}/paper/v3", setting="paper", split="dev", prompt_from="paper_dev"),
    "quote": dict(task="quote",
        variant="filtered", fmt="query_records",
        root=f"{INTERNAL}/quote/v3", setting="quote", split="dev", prompt_from="quote_dev"),
    "statement": dict(task="statement",
        variant="filtered", fmt="query_records",
        root=f"{INTERNAL}/statement/v4", setting="statement", split="dev",
        prompt_from="statement_dev"),
    "search_dev_in": dict(task="search",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/search/v2/r3", setting="search", split="dev_in",
        prompt_from="search_dev_in"),
    "search_dev_out": dict(task="search",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/search/v2/r3", setting="search", split="dev_out",
        prompt_from="search_dev_out"),
    "mdcr": dict(task="mdcr",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/mdcr/v1/r4", setting="mdcr", split="dev", prompt_from="mdcr_dev"),
    "cure": dict(task="cure",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/cure_snippet_relevance/v4", setting="cure_snippet_relevance",
        split="dev", prompt_from="cure_dev"),
    "healthver": dict(task="healthver",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/healthver_snippet_relevance/v4", setting="healthver_snippet_relevance",
        split="dev", prompt_from="healthver_dev"),
    "bioasq_synergy_paper": dict(task="bioasq_synergy_paper",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/bioasq_task_b_synergy_paper_relevance/v6",
        setting="bioasq_task_b_synergy_paper_relevance", split="dev",
        prompt_from="bioasq_synergy_paper_dev"),
    # mesh: user asked for BOTH variants -- filtered (latest.yaml
    # output/mesh_v8j/v2/r4) and unfiltered (input/mesh_v8j v2) -- so the
    # filter's effect on this task is directly readable off the table.
    "mesh_filtered_dev_in": dict(task="mesh",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/mesh_v8j/v2/r4", setting="mesh_v8j", split="dev_in",
        prompt_from="mesh_dev_in"),
    "mesh_filtered_dev_out": dict(task="mesh",
        variant="filtered", fmt="query_records",
        root=f"{FQ_OUT}/mesh_v8j/v2/r4", setting="mesh_v8j", split="dev_out",
        prompt_from="mesh_dev_out"),
    # gsrm: registry sets eval_mode: list -- anchor is a reviewer profile of N papers
    # joined by REVIEWER_PAPER_SEP; every model scores anchor_paper x candidate pairwise
    # and aggregates s1 + s2/2 + s3/3 (see metrics/eval_list).
    "gsrm": dict(task="gsrm",
        variant="filtered", fmt="query_records", eval_type="list",
        root=f"{FQ_OUT}/gsrm/v1/r4", setting="gsrm", split="test", prompt_from="gsrm_test"),

    # ---------- UNFILTERED (filter-queue input/) ----------
    # mesh runs FILTERED ONLY (user, 2026-09-02): the unfiltered mesh_v8j specs were
    # dropped because filtered/unfiltered differ in instance SHAPE, not just candidate
    # sets -- filtered explodes to one row per positive (49970 rows, 1 pos / 10 neg)
    # while the input/ groups are multi-positive (4996 groups, 10 pos / 10 neg) -- so
    # the pair was not a clean filter A/B.
    "patentmatch": dict(task="patentmatch",
        variant="unfiltered", fmt="longform",
        root=f"{FQ_IN}/patentmatch", split="dev", version="v1", prompt_from="patentmatch_dev"),
    "mir": dict(task="mir",
        variant="unfiltered", fmt="longform",
        root=f"{FQ_IN}/mir", split="dev", version="v2", prompt_from="mir_dev"),

    # ---------- UNFILTERED REQUESTED, NONE PUBLISHED -> filtered fallback ----------
    "qasper_evidence_reranking": dict(task="qasper_evidence_reranking",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/qasper_evidence_reranking/v2", setting="qasper_evidence_reranking",
        split="dev", prompt_from="qasper_evidence_reranking_dev",
        fallback_reason="no input/qasper_evidence_reranking prefix in the filter queue"),
    "belb_entity_linking": dict(task="belb_entity_linking",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/belb_entity_linking/v7", setting="belb_entity_linking",
        split="dev", prompt_from="belb_entity_linking_dev",
        entity_marker_mode="repeated_span",
        fallback_reason="no input/belb_entity_linking prefix in the filter queue"),
    "bioasq_task_b_answer": dict(task="bioasq_task_b_answer",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/bioasq_task_b_answer_reranking/v4",
        setting="bioasq_task_b_answer_reranking", split="dev",
        prompt_from="bioasq_task_b_answer_dev",
        fallback_reason="no input/bioasq_task_b_answer_reranking prefix in the filter queue"),
    "bioasq_synergy_snippet": dict(task="bioasq_synergy_snippet",
        variant="filtered", fmt="query_records",
        root=f"{EXTERNAL}/bioasq_task_b_synergy_snippet_reranking/v4",
        setting="bioasq_task_b_synergy_snippet_reranking", split="dev",
        prompt_from="bioasq_synergy_snippet_dev",
        fallback_reason="no input/bioasq_task_b_synergy_snippet_reranking prefix in the filter queue"),
    "claim_evidence": dict(task="claim_evidence",
        variant="filtered", fmt="query_records",
        root=f"{INTERNAL}/claim_evidence/v1", setting="claim_evidence", split="dev",
        prompt_from="claim_evidence_dev",
        fallback_reason="no input/claim_evidence prefix in the filter queue"),
}

# Sampling budget (user-set, 2026-09).
MAX_INSTANCES = 2000        # instances scored per (model, dataset)
MAX_NEGATIVES = 100         # negatives per instance, seeded subsample
MAX_ROWS_PER_QUERY = 25     # instances per unique query_id / anchor, seeded subsample
SEED = 13

DEV_REGISTRY = ("/root/specterv3_development/components/specter3_training/configs"
                "/dataset_registry/dev.yaml")


def prompts() -> dict[str, str]:
    """task-name -> prompt string, read from the dev registry (never hand-copied)."""
    import yaml
    with open(DEV_REGISTRY) as f:
        reg = yaml.safe_load(f)
    out = {}
    for name, spec in SPECS.items():
        key = spec["prompt_from"]
        if key not in reg:
            raise KeyError(f"{name}: prompt_from={key!r} not in {DEV_REGISTRY}")
        out[name] = reg[key]["prompt"]
    return out


TRAIN_REGISTRY = ("/root/specterv3_development/components/specter3_training/configs"
                  "/dataset_registry/train.yaml")

# Tasks whose TRAINING data mix differs from the dev mix evaluated here, so "trained"
# means the task and its prompt were trained on, not this exact data.
TRAIN_MIX_NOTE = {
    "citations": "trained on mix2_no_specter2, evaluated on mix5",
    "patent_citations": "trained on patents mix2_no_patembed, evaluated on patents mix5",
    "quote": "quote and unfiltered_quote are both training sets",
}


def trained_tasks() -> set[str]:
    """Task names present in the training registry (its keys are `<task>_train`)."""
    import yaml
    with open(TRAIN_REGISTRY) as f:
        reg = yaml.safe_load(f)
    return {k.removesuffix("_train") for k in reg}


def train_status(name: str) -> str:
    """'trained' if this dev task is in train.yaml, else 'held_out'."""
    task = SPECS[name]["task"]
    tr = trained_tasks()
    # unfiltered_quote_train covers the quote task too
    return "trained" if (task in tr or f"unfiltered_{task}" in tr) else "held_out"


LATEST_COLLECTION = ("/root/specterv3_development/shared/task-dataset-collections/latest.yaml")


def verify_against_latest() -> list[str]:
    """Assert every filtered spec points at a URI published in latest.yaml.

    The filtered sets must track the current collection; unfiltered specs come from
    the filter-queue `input/` prefix, which latest.yaml does not enumerate, so they
    are checked only for prefix sanity. Returns a list of human-readable problems.
    """
    import yaml
    with open(LATEST_COLLECTION) as f:
        coll = yaml.safe_load(f)
    published = {d["uri"].removeprefix("s3://").rstrip("/") for d in coll["datasets"]}
    problems = []
    for name, sp in SPECS.items():
        root = sp["root"].rstrip("/")
        if sp["variant"] == "filtered":
            if root not in published:
                problems.append(f"{name}: {root} not in latest.yaml "
                                f"({coll['collection_version']})")
        elif "/specter_v3_filter_queue/input/" not in root:
            problems.append(f"{name}: unfiltered spec not under the filter-queue input/ prefix")
    return problems


def spec(name: str) -> dict:
    s = dict(SPECS[name])
    s.setdefault("eval_type", "per_query")
    s.setdefault("entity_marker_mode", None)
    s["name"] = name
    s["prompt"] = prompts()[name]
    s["train_status"] = train_status(name)
    s["train_mix_note"] = TRAIN_MIX_NOTE.get(s["task"])
    return s


if __name__ == "__main__":
    P = prompts()
    tr = trained_tasks()
    for n, sp in SPECS.items():
        st = train_status(n)
        print(f"{n:<32} {sp['variant']:<10} {st:<9} {sp['fmt']:<14} "
              f"{'LIST' if sp.get('eval_type') == 'list' else '':<5} {P[n][:52]}")
    n_tr = sum(1 for n in SPECS if train_status(n) == "trained")
    print(f"\ntrained tasks {n_tr}  held out {len(SPECS) - n_tr}   "
          f"(train.yaml has {len(tr)} tasks)")
    probs = verify_against_latest()
    print("\nlatest.yaml check:", "OK" if not probs else "\n  " + "\n  ".join(probs))
    print(f"\n{len(SPECS)} datasets  |  n<={MAX_INSTANCES}  neg<={MAX_NEGATIVES}  "
          f"rows/query<={MAX_ROWS_PER_QUERY}  seed={SEED}")
