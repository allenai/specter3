"""(2026-12-01, user: long-query quote / paper join the main test table) decider_lq.py on the two long-query TEST sets
(build_sets_lq_test.py payloads, as run_lq_test.py: lq_quote_test / lq_paper_test). Otherwise identical to decider_lq.py (dev): Same recipe as decider_new.py / decider_v81.py: one request bundle shared by both deciders, noul only, margin rule,
32k limit (candidate cut to fit if ever needed; counted). Usage: decider_lq.py prep | eval27 | evalflash"""
import os, shutil, sys
sys.path.insert(0, "/root/specterv3_development/scratch/newsets")
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
import build_sets_lq_test                       # registers the lq TEST payloads exactly as run_lq_test.py reads them
build_sets_lq_test.register()
sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import decider_eval as de
J = "/weka/aps/specter3/jev_decider"; M = f"{J}/models"
OUT = f"{J}/lq500test_v0"; OUTF = f"{J}/lq500test_flash_v0"
de.FRAME = "v0"
de.page_jobs = lambda: [("lq_quote_test", build_sets_lq_test.V), ("lq_paper_test", build_sets_lq_test.V)]
de.choice_request = lambda *a, **k: None   # noul only
LIMIT, SLACK = 32768, 1024
_tok = None
_orig = de.noul_request


def _noul_truncated(prompt, q, d):      # ids hash the original texts (prep's pair_id), so scores still join to the payloads
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(f"{M}/pplx-decider-flash-v1.2")
    budget = LIMIT - len(_tok(q, add_special_tokens=False)["input_ids"]) - SLACK
    ids = _tok(d, add_special_tokens=False)["input_ids"]
    if len(ids) > budget:
        de.N_TRUNCATED = getattr(de, "N_TRUNCATED", 0) + 1
        d = _tok.decode(ids[:budget])
    return _orig(prompt, q, d)


de.noul_request = _noul_truncated
if __name__ == "__main__":
    if sys.argv[1] == "prep":
        de.prep(OUT); os.makedirs(OUTF, exist_ok=True); shutil.copy(f"{OUT}/requests_noul.jsonl", f"{OUTF}/requests_noul.jsonl")
        print(f"[prep lq] candidates truncated to fit {LIMIT} tokens: {getattr(de, 'N_TRUNCATED', 0)}", flush=True)
    elif sys.argv[1] == "eval27":
        de.evaluate(OUT, "noul", "v12-fp32", "pplx-decider-27b-v0", f"{M}/pplx-decider-v1.2")
    else:
        de.evaluate(OUTF, "noul", "flash12-fp32", "pplx-decider-flash-v0", f"{M}/pplx-decider-flash-v1.2")
