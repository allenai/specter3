"""(2026-12-01) Compression results (float truncated / binary / rescoring) on the opt-in copies of the Asta-derived sets, TEST
(finalpage/compress_test.py) and DEV (finalpage/compress_dev.py). Runs the original script's own code unchanged (exec of its source) with
three changes injected right before its scoring loop: JOBS restricted to the Asta sets of the group, materialize.load returning the opt-in
payload (/weka/aps/specter3/optin/cache/<task>__<variant>_opt_in.pkl, built by optin_rank*.py / optin_dev.py / optin_lc_build*.py), and OUT
moved to an opt-in directory. An embedder's candidate score depends only on the query and candidate texts, so scoring the opt-in rows
directly from the cached embeddings equals restricting the full-set scores (check: full-size float = the opt-in ranking number).
CPU only (no encoding; every opt-in text is in the full set).
Out: finalpage/results/compress_optin/<name>__<variant>__<task>.json (test) | finalpage/results/compress_dev_optin/... (dev); same layout as
the originals. Usage: optin_compress.py <test|dev> <group> <name> <dims csv> [<ckpt dir>]   (group as the original script's)"""
import os, sys
MODE = sys.argv[1]
F = "/root/specterv3_development/scratch/finalpage"
SRC = {"test": f"{F}/compress_test.py", "dev": f"{F}/compress_dev.py"}[MODE]
OUTD = {"test": f"{F}/results/compress_optin", "dev": f"{F}/results/compress_dev_optin"}[MODE]
ASTA = {"quote", "paper", "statement", "abstractive_descriptions", "quote_long_context", "lq_quote", "lq_paper", "lq_quote_test", "lq_paper_test"}
HOOK = '''
JOBS = [j for j in JOBS if j[0] in _ASTA]
OUT = _OUTD; os.makedirs(OUT, exist_ok=True)
def _optload(t, v):
    import pickle as _pk
    return _pk.load(open(f"/weka/aps/specter3/optin/cache/{t}__{v}_opt_in.pkl", "rb"))
materialize.load = _optload
print(f"[opt-in compress] jobs {JOBS} -> {OUT}", flush=True)
'''
ANCHOR = "acc = {}\nfor t, v in JOBS:"
src = open(SRC).read()
assert src.count(ANCHOR) == 1, "anchor not found"
src = src.replace(ANCHOR, HOOK + ANCHOR)
sys.argv = [SRC] + sys.argv[2:]
exec(compile(src, SRC, "exec"), {"__name__": "__main__", "__file__": SRC, "_ASTA": ASTA, "_OUTD": OUTD})
