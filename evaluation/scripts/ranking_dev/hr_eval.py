"""Headroom-harness dev eval of OUR checkpoints (user 2026-11-14: re-score every ladder run exactly as the headroom / test artifacts
score models): devfull4 instances and metrics, EVERY labelled row, list-mode gsrm / s2and, on
  * the 24 gpt_sol_6_1_labels_cached_500q sets (cached500q/c500.JOBS; results -> scratch/cached500q/results, as the page's columns),
  * long-query quote / paper 500q (newsets/run_lq.py jobs; results -> scratch/newsets/results),
  * quote long-context 500q (whole papers, 32,768-token limit) and s2and v2 dev (newsets/run_new.py jobs; -> scratch/newsets/results).
Prompt format = how the ladder trains: query prompt (page wording) on asymmetric sets, NO prompt on the symmetric sets (st-symnone,
as sym_eval/fmt_eval.py 'symnone'); documents raw. Baselines stay as scored on the page.
Usage: [HR_SETS=task,task] hr_eval.py <column name> <checkpoint dir>   (one GPU; fill + eval for every set, resumable through the content-keyed caches)"""
import os, sys
NAME, CKPT = sys.argv[1], sys.argv[2]
sys.path.insert(0, "/root/specter3-reranker-baseline"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
sys.path.insert(0, "/root/specterv3_development/scratch/newsets")
import c500, octen  # noqa: F401  (500q variant registered; results/scores -> cached500q)
from devfull import models
from devfull4 import cache, run
SYM = {"citations_mix5_dev_in", "citations_mix5_dev_out", "patent_citations_mix5_dev_in", "patent_citations_mix5_dev_out", "statement",
       "mdcr", "mesh_filtered_dev_in", "mesh_filtered_dev_out", "gsrm", "s2and_author_disambiguation_v2"}   # = make_ladder_config SYM_EVAL
_prefixes, _resolve, _build = run._prefixes, run.resolve, models.build
run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM else _prefixes(spec, mspec)
PMAP = os.environ.get("HR_PROMPT_MAP")   # 2026-11-22 (prompt invariance): json {task: query prompt} replacing the per-set prompt on asymmetric sets
if PMAP:
    import json as _json
    _pm = _json.load(open(PMAP)); _p0 = run._prefixes
    def _pmap(spec, mspec):
        q, d = _p0(spec, mspec)
        if spec["task"] in _pm and not (mspec.get("symnone") and spec["task"] in SYM): return models.query_prefix(_pm[spec["task"]]), d
        return q, d
    run._prefixes = _pmap
    print(f"[{NAME}] HR_PROMPT_MAP {PMAP}: {len(_pm)} task prompts replaced", flush=True)
DP = os.environ.get("HR_DOC_PROMPT")   # 2026-11-20 (prompt-free index): document prompt on EVERY document; with st-symnone the symmetric anchors are
if DP:                                 # encoded as documents too (one stored vector per document = index mode)
    _p1 = run._prefixes
    def _dp(spec, mspec):
        q, d = _p1(spec, mspec)
        if mspec.get("symnone") and spec["task"] in SYM: return DP, DP
        return q, DP + d
    run._prefixes = _dp
    print(f"[{NAME}] HR_DOC_PROMPT {DP!r} on every document" + (" and on the symmetric anchors" if os.environ.get("HR_FMT") != "st" else ""), flush=True)
LCP = os.environ.get("HR_LC_PROMPT")   # (lcchk_prompt): this query prompt on quote_long_context only, for a run trained with its own long-context prompt
if LCP:
    _p2 = run._prefixes
    run._prefixes = lambda spec, mspec: (models.query_prefix(LCP), "") if spec["task"] == "quote_long_context" else _p2(spec, mspec)
    print(f"[{NAME}] HR_LC_PROMPT on quote_long_context: {LCP!r}", flush=True)
def _res(c):
    if c.startswith("st-symnone:"):
        short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
    return _resolve(c)
run.resolve = _res
models.build = lambda c, **kw: _build(c.replace("st-symnone:", "st:", 1), **kw)
CFG = (f"st:{NAME}={CKPT}" if os.environ.get("HR_FMT") == "st" else f"st-symnone:{NAME}={CKPT}")   # HR_FMT=st (2026-11-19): prompt on EVERY set incl. symmetric, as citmix / hyb-gate were scored; default = ladder format
SETS = set(os.environ["HR_SETS"].split(",")) if os.environ.get("HR_SETS") else None   # optional subset of task names (e.g. quote,patentmatch)
def go(jobs, label):
    jobs = [j for j in jobs if SETS is None or j[0] in SETS]
    if not jobs: print(f"[{NAME}] {label}: skipped (HR_SETS)", flush=True); return
    print(f"[{NAME}] {label}: fill {len(jobs)} sets", flush=True); run.fill(CFG, jobs, (0, 1))
    for t, v in jobs: run.evaluate(CFG, t, v)
    print(f"[{NAME}] {label}: done", flush=True)
ONLY = os.environ.get("HR_ONLY")                                        # "lc": long-context set only (token-limit study runs)
if ONLY != "lc": go(c500.JOBS, "500q")                                  # default cache, results -> cached500q
import run_lq, run_new                                                  # their module-level settings: newsets results/scores
if ONLY != "lc":
    cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_lq500"; go(run_lq.JOBS["lq"], "long queries")
    cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_v78new"; go(run_new.JOBS["s2and2"], "s2and v2")
cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_v78new"
if SETS is not None and "quote_long_context" not in SETS: print(f"[{NAME}] ALL DONE", flush=True); sys.exit(0)
run_new.long_context(CFG.replace("st-symnone:", "st:", 1)); models.build = (lambda b: (lambda c, **kw: b(c.replace("st-symnone:", "st:", 1), **kw)))(models.build)
go(run_new.JOBS["lc"], "long context (32k)")
print(f"[{NAME}] ALL DONE", flush=True)
