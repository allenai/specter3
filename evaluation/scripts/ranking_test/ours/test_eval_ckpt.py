"""TEST evaluation of our FINAL checkpoints (user 2026-11-24: final MRL models only; full dimension). Ladder prompt format, as hr_eval.py
does on dev: query prompt (page wording) on asymmetric sets, NO prompt on symmetric (document <-> document) sets; documents raw.
SYM_TEST (user OK 2026-11-24): the test splits of the dev symmetric tasks + the test-only paper<->paper / patent<->patent sets.
Groups (each = fill + eval, resumable through the content-keyed caches; results land beside the baselines'):
  v81   : 39 cached_test_500q sets  -> devtest_t500/results     (cache devtest_t500/scorecache_v81)
  prx   : 6 PatRepEval sets          -> devtest_t500/results     (cache scorecache_v95)
  extra : s2and v2 test + long-context quote test (32,768-token limit, as hr_eval's long-context dev set) -> scratch/newsets/results
  hay   : the 47 haystack splits (scratch/haystack/hay_eval.py; reuses the v81 / v95 embeddings just computed)
Usage: test_eval_ckpt.py <column name> <checkpoint dir> <v81|prx|extra|hay>"""
import sys
NAME, CKPT, GROUP = sys.argv[1:4]
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
sys.path.insert(0, "/root/specterv3_development/scratch/newsets"); sys.path.insert(0, "/root/specterv3_development/scratch/haystack")
if GROUP == "v81":
    import run_t500v81, t500v81  # noqa: F401
    JOBS = t500v81.JOBS
elif GROUP == "prx":
    import run_t500v95, t500v95  # noqa: F401
    JOBS = t500v95.JOBS_PRX
elif GROUP == "extra":
    import run_new  # noqa: F401
    JOBS = run_new.JOBS["s2and2test"] + run_new.JOBS["lctest"]
else:
    sys.argv = [sys.argv[0]]
    import hay_eval  # noqa: F401
from devfull import models
from devfull4 import run
import os as _os
if _os.environ.get("TEST_TASKS") and GROUP != "hay":   # 2026-11-26: restrict to some test tasks (e.g. the abstractions ablation on test)
    _keep = set(_os.environ["TEST_TASKS"].split(",")); JOBS = [j for j in JOBS if j[0] in _keep]

SYM_TEST = {"citations_mix5_test_in", "citations_mix5_test_out", "patent_citations_mix5_test_in", "patent_citations_mix5_test_out", "statement",
            "s2and_author_disambiguation_v2", "mdcr", "mesh_filtered_test_in", "mesh_filtered_test_out",
            "scidocs", "relish", "lrbench_pc", "lrbench_rc", "patenteb_retrieval_in", "patenteb_retrieval_out", "patenteb_retrieval_mixed",
            "patrepeval_patent_cite", "patrepeval_patent_paper_citation", "patrepeval_paper_patent_retrieval", "patrepeval_ppp_paper_patent",
            "patrepeval_pqr_patent_paper", "patrepeval_pqr_paper_patent",
            # 2026-11-25: collection v101 PatRepEval structural sets (patent<->patent, paper<->paper)
            "patrepeval_same_inventor", "patrepeval_same_initial_assignee", "patrepeval_patent_cocite", "patrepeval_papers_cocite",
            # 2026-12-01: collection v110 Assignee Patent Match 500q (profile <-> patent, list-scored)
            "patrepeval_assignee_patent_match"}
_prefixes, _resolve, _build = run._prefixes, run.resolve, models.build
run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM_TEST else _prefixes(spec, mspec)


def _res(c):
    if c.startswith("st-symnone:"):
        short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
    return _resolve(c)


run.resolve = _res
models.build = lambda c, **kw: _build(c.replace("st-symnone:", "st:", 1), **kw)
CFG = f"st-symnone:{NAME}={CKPT}"

if GROUP == "hay":
    hay_eval.config_of = lambda m: CFG
    hay_eval.fill(NAME); hay_eval.evaluate(NAME)
else:
    if GROUP == "extra":
        run_new.long_context(CFG.replace("st-symnone:", "st:", 1))   # whole-paper set: 32k tokens, small batch (as hr_eval)
        models.build = (lambda b: (lambda c, **kw: b(c.replace("st-symnone:", "st:", 1), **kw)))(models.build)
    run.fill(CFG, JOBS)
    for t, v in JOBS:
        run.evaluate(CFG, t, v)
print(f"[test {NAME}] {GROUP} done", flush=True)
