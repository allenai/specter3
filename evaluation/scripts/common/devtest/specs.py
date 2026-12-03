"""devtest (2026-10-19): the headroom harness (devfull4) on TEST splits, filtered (collection default) variants only.

Two groups, every root pinned to collection v70 (allenai/specterv3_development master, shared/task-dataset-collections/
latest.yaml; its filtered defaults equal v67's, v68-v70 only add GPT label variants):
  mirror    : every devfull4 headroom task on the same collection entry, dev split -> test split (dev -> test,
              dev_in/dev_out -> test_in/test_out). scifact has no test split (dropped). gsrm only has `test`, which the
              dev page already uses, so its mirror row is the same data. Task prompt/marker/list mode as on the dev page.
  test_only : the test_full sets of configs/dataset_registry/test.yaml that the headroom page does not have, on their
              collection entry (prompt and list mode from test.yaml).
Importing this module re-points devfull4.specs (and the results/scores/materialized-set dirs of devfull4.run and
devfull4.materialize) at /weka/aps/specter3/devtest. The content-addressed score cache stays SHARED with devfull2/4, so a
(query, candidate) text pair already scored for the dev page is never scored again.
"""
from __future__ import annotations

import yaml
from devfull4 import specs as s4

LATEST = "/weka/aps/specter3/devtest/v70.yaml"
COLLECTION = "v70"
OUT_ROOT = "/weka/aps/specter3/devtest"
TEST_REGISTRY = "/root/specterv3_development/components/specter3_training/configs/dataset_registry/test.yaml"
SPLIT = {"dev": "test", "dev_in": "test_in", "dev_out": "test_out", "test": "test"}
EXTRA = {   # test registry key -> collection entry
    "scidocs": ("scidocs_test", "scidocs_title_abstract_relatedness"),
    "trec_biogen": ("trec_biogen_test", "trec_biogen_paper_relevance"),
    "nfcorpus": ("nfcorpus_test", "filtering_queue_nfcorpus_v1"),
    "trec_covid": ("trec_covid_test", "trec_covid"),
    "relish": ("relish_test", "filtering_queue_relish_v1"),
    "patenteb_retrieval_mixed": ("patenteb_retrieval_mixed_test", "filtering_queue_patenteb_retrieval_MIXED_v1"),
    "patenteb_retrieval_out": ("patenteb_retrieval_out_test", "filtering_queue_patenteb_retrieval_OUT_v1"),
    # drsm_test is classification-shaped (one positive class label per paper, no listed negatives: the other labels are
    # implicit), which this harness cannot score -> not included.
    "lrbench_pc": ("lrbench_pc_test", "filtering_queue_lrbench_pc_v1"),
    "lrbench_rc": ("lrbench_rc_test", "filtering_queue_lrbench_rc_v1"),
    "patenteb_effect2full": ("patenteb_effect2full_test", "filtering_queue_patenteb_effect2full_v1"),
    "patenteb_effect2substance": ("patenteb_effect2substance_test", "filtering_queue_patenteb_effect2substance_v1"),
}


def _build() -> dict[str, dict]:
    col = {d["name"]: d for d in yaml.safe_load(open(LATEST))["datasets"]}
    reg = yaml.safe_load(open(TEST_REGISTRY))
    tasks = {}
    for t, d in s4.TASKS.items():
        if t == "scifact":
            continue
        dev = s4.spec(t, "filtered")
        name = t.replace("_dev_in", "_test_in").replace("_dev_out", "_test_out")
        tasks[name] = dict(group="mirror", dev_task=t, entry=d["entry"], split=SPLIT[d["split"]],
                           root=col[d["entry"]]["uri"].replace("s3://", ""), eval_type=d.get("eval_type", "per_query"),
                           entity_marker_mode=d.get("entity_marker_mode"), prompt=dev["prompt"], prompt_from=dev["prompt_from"])
    for t, (key, entry) in EXTRA.items():
        r = reg[key]
        tasks[t] = dict(group="test_only", dev_task=None, entry=entry, split=r["split"],
                        root=col[entry]["uri"].replace("s3://", ""),
                        eval_type="list" if r.get("eval_mode") == "list" else "per_query",
                        entity_marker_mode=r.get("entity_marker_mode"), prompt=r["prompt"], prompt_from=key)
    return tasks


TASKS = _build()


def jobs() -> list[tuple[str, str]]:
    return [(t, "filtered") for t in TASKS]


def spec(task: str, variant: str) -> dict:
    d = TASKS[task]
    assert variant == "filtered", variant
    return dict(task=task, variant=variant, fmt="query_records", root=d["root"], setting=None, split=d["split"],
                eval_type=d["eval_type"], entity_marker_mode=d["entity_marker_mode"], prompt=d["prompt"],
                prompt_from=d["prompt_from"], tag=None)


# re-point the devfull4 harness (modules read these at call time, except the dirs fixed at import, patched below)
s4.TASKS, s4.jobs, s4.spec, s4.LATEST, s4.COLLECTION, s4.OUT_ROOT = TASKS, jobs, spec, LATEST, COLLECTION, OUT_ROOT
from devfull4 import materialize as _m, run as _r   # noqa: E402
_m.CACHE_DIR = f"{OUT_ROOT}/cache"
_r.RESULTS, _r.SCORES = f"{OUT_ROOT}/results", f"{OUT_ROOT}/scores"
