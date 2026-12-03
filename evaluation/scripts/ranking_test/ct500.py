"""gpt_sol_6_1_labels_cached_test_500q (collection v74, 2026-10-27): the GPT-6.1 cached-label TEST sets, 500 queries each (17 collection
entries), scored with the headroom harness (devfull4 via devtest's re-pointing) for the headroom baselines. Import before devfull4 use.
  tasks: the 11 devtest test_only sets (same prompt / list mode as the filtered test page) + 6 new ones:
    litsearch (registry litsearch_test prompt), patenteb retrieval_IN (= the retrieval MIXED/OUT prompt), and 4 sets whose registry prompt is
    empty, given prompts written here in the style of their siblings (problem2full / problem2solution like effect2full / effect2substance,
    title2full, adhteb). adhteb's query_records are split by cohort (ADNI/AMED/EPAD/NACC): one task per cohort, pooled on the page.
  out: /weka/aps/specter3/devtest_t500/{cache,results,scores}; the content-addressed score cache stays shared with devfull2/4 + devtest."""
import sys, yaml
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devtest import specs as dt
from devfull4 import specs as s4, materialize as _m, run as _r
V = "gpt_sol_6_1_labels_cached_test_500q"; OUT_ROOT = "/weka/aps/specter3/devtest_t500"
LATEST = "/root/specterv3_development/scratch/testlabels/v74.yaml"
REG = yaml.safe_load(open("/root/specterv3_development/scratch/testlabels/test_registry_master.yaml"))
col = {d["name"]: d for d in yaml.safe_load(open(LATEST))["datasets"]}
PATENT = "Given a patent title and abstract, find related patents using their title and abstract."
NEW = {   # task -> (collection entry, registry key or None, prompt override or None, split)
    "litsearch": ("filtering_queue_litsearch_v2", "litsearch_test", None, "test"),
    "patenteb_retrieval_in": ("filtering_queue_patenteb_retrieval_IN_v1", "patenteb_retrieval_IN_test", PATENT, "test"),
    "patenteb_problem2full": ("filtering_queue_patenteb_problem2full_v1", "patenteb_problem2full_test",
                              "Given a description of a technical problem, find patents using their title and abstract that solve it.", "test"),
    "patenteb_problem2solution": ("filtering_queue_patenteb_problem2solution_v1", "patenteb_problem2solution_test",
                                  "Given a description of a technical problem, find patent abstracts describing the solution to it.", "test"),
    "patenteb_title2full": ("filtering_queue_patenteb_title2full_v1", "patenteb_title2full_test",
                            "Given a patent title, find the full patent text it belongs to.", "test"),
}
ADHTEB = "Given a variable name or description from an Alzheimer's disease cohort study, find the definition of the standardized concept it maps to."
for cohort in ("ADNI", "AMED", "EPAD", "NACC"):
    NEW[f"adhteb_{cohort.lower()}"] = ("adhteb_public_benchmark", None, ADHTEB, cohort)
TASKS = {}
for t, d in dt.TASKS.items():
    if d["group"] != "test_only": continue
    vs = {v["name"]: v["uri"] for v in col[d["entry"]].get("variants") or []}
    TASKS[t] = dict(d, root=vs[V].replace("s3://", ""))
for t, (entry, key, prompt, split) in NEW.items():
    r = REG.get(key, {}) if key else {}
    vs = {v["name"]: v["uri"] for v in col[entry].get("variants") or []}
    TASKS[t] = dict(group="test_only", dev_task=None, entry=entry, split=split, root=vs[V].replace("s3://", ""),
                    eval_type="list" if r.get("eval_mode") == "list" else "per_query", entity_marker_mode=r.get("entity_marker_mode"),
                    prompt=prompt or r["prompt"], prompt_from=key or f"adhteb ({split})")


def jobs():
    return [(t, V) for t in TASKS]


def spec(task, variant):
    d = TASKS[task]; assert variant == V, variant
    return dict(task=task, variant=variant, fmt="query_records", root=d["root"], setting=None, split=d["split"], eval_type=d["eval_type"],
                entity_marker_mode=d["entity_marker_mode"], prompt=d["prompt"], prompt_from=d["prompt_from"], tag=None)


s4.TASKS, s4.jobs, s4.spec, s4.OUT_ROOT = TASKS, jobs, spec, OUT_ROOT
_m.CACHE_DIR = f"{OUT_ROOT}/cache"; _r.RESULTS, _r.SCORES = f"{OUT_ROOT}/results", f"{OUT_ROOT}/scores"
JOBS = jobs()
