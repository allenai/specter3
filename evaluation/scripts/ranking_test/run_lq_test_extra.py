"""(2026-12-01, user: add long-query quote / paper to the main test table, 53 sets) The 4 test-only embedders (PaECTER, patembed-large with
and without prompts, DenseOn) on the two long-query TEST sets, exactly as run_lq_test.py (same payloads, cache scorecache_lq500, result
locations), with the in-process registrations their other test runs used (testlabels/patent_models.py, denseon/small_reg.py).
Usage: run_lq_test_extra.py <paecter|patembed-large-allprompt|patembed-large-noprompt|denseon>"""
import sys
m = sys.argv[1]
for p in ("/root/specterv3_development/scratch/cached500q", "/root/specterv3_development/scratch/newsets", "/root/specterv3_development/scratch/mxbai",
          "/root/specterv3_development/scratch/testlabels", "/root/specterv3_development/scratch/denseon"):
    sys.path.insert(0, p)
sys.argv = [sys.argv[0]]
import c500, octen  # noqa: F401
import build_sets_lq_test
from devfull4 import cache, run
build_sets_lq_test.register()
cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_lq500"
OUT = "/root/specterv3_development/scratch/newsets"; run.RESULTS, run.SCORES = f"{OUT}/results", f"{OUT}/scores"
import patent_models, small_reg  # noqa: F401,E402
V = build_sets_lq_test.V; JOBS = [("lq_quote_test", V), ("lq_paper_test", V)]
run.fill(m, JOBS)
for t, v in JOBS:
    run.evaluate(m, t, v)
