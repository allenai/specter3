"""(2026-12-01) Haystack compression (float truncated / binary / rescoring) on the opt-in haystack copies (collection v108 `*_pool50_opt_in`
v4, the same copies haystack/results_optin was scored on): quote, paper, statement, abstractive descriptions via hay_compress.py, long-context
quote via hay_compress_extra.lc. Runs the original scripts' code (exec of their source) with HAY_DIR / HAY_LC_DIR pointing at the opt-in
copies and OUT moved to haystack/results_compress_optin. The corpus shrinks in an opt-in copy, so this is a re-score (not a restriction),
from the embeddings hay_eval cached (CPU only; HAY_NO_ENCODE: every opt-in text is in the full haystack). Check: full-size float = the
model's haystack/results_optin numbers.
Usage: optin_hay_compress.py <model | name=ckpt> <dims csv>"""
import os, sys
H = "/root/specterv3_development/scratch/haystack"
OUTD = os.environ.get("OPTIN_HAY_OUTC", f"{H}/results_compress_optin")   # 2026-12-02: dedup run -> results_compress_optin_dedup
os.environ["HAY_OUTC"] = OUTD   # hay_compress*.py read OUT from HAY_OUTC since 2026-12-01
os.environ["HAY_DIR"] = "/weka/aps/specter3/haystack/optin"
os.environ["HAY_LC_DIR"] = "/weka/aps/specter3/haystack/optin_lc/internal_quote_long_context"
os.environ["HAY_NO_ENCODE"] = "1"; os.environ["HAY_OUT"] = f"{H}/results_optin_unused"
M, DIMS = sys.argv[1], sys.argv[2]
sys.path.insert(0, H)
OLD = 'OUT = "/root/specterv3_development/scratch/haystack/results_compress"'
# 1) the four pool50 sets: hay_compress.py as is
src = open(f"{H}/hay_compress.py").read()
sys.argv = [f"{H}/hay_compress.py", M, DIMS]
exec(compile(src, f"{H}/hay_compress.py", "exec"), {"__name__": "__main__", "__file__": f"{H}/hay_compress.py"})
# 2) long-context quote: hay_compress_extra.lc only (S2AND is not an Asta set)
src = open(f"{H}/hay_compress_extra.py").read()
name = M.split("=", 1)[0]; ck = M.split("=", 1)[1] if "=" in M else None
sys.argv = [f"{H}/hay_compress_extra.py", name, DIMS] + ([ck] if ck else [])
g = {"__name__": "optin_hay_compress_extra", "__file__": f"{H}/hay_compress_extra.py"}
exec(compile(src, f"{H}/hay_compress_extra.py", "exec"), g)
g["lc"](name, [int(x) for x in DIMS.split(",")], ck)
print(f"[opt-in hay compress {name}] done", flush=True)
