"""pplx-decider-v1.2 27B and flash-v1.2, v0 framing (the headroom columns pplx-decider-27b-v0 / pplx-decider-flash-v0), on the two v78
dev sets: prep the request bundle once (both deciders share it), score in /local_models/venv (decider_eval.py score, 32k max length),
eval with the margin rule -> <OUT>/<tag>/results/<name>-<rule>__<task>__<variant>.json. Usage: decider_new.py prep | eval27 | evalflash"""
import os, shutil, sys
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import decider_eval as de
from run_new import JOBS
OUT = "/weka/aps/specter3/jev_decider/newsets_v0"; OUTF = "/weka/aps/specter3/jev_decider/newsets_flash_v0"
M = "/weka/aps/specter3/jev_decider/models"
de.FRAME = "v0"
de.page_jobs = lambda: JOBS["lc"]   # long-context quote only (s2and dropped: triplet format)
de.choice_request = lambda *a, **k: None   # noul only: the choice bundle would repeat every whole paper per instance (GBs)
# The decider raises on requests over its 32,768-token limit instead of truncating (first run, Nov 5): cut the candidate (paper) text so
# the request fits, as the other models' 32k truncation does. Request ids hash the ORIGINAL texts (prep calls pair_id on them), so scores
# still join to the payload. Counted with the decider's Qwen3.5 tokenizer, keeping LIMIT - query - SLACK tokens for the paper.
LIMIT, SLACK = 32768, 1024
_tok = None
_orig_noul = de.noul_request


def _noul_truncated(prompt, q, d):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(f"{M}/pplx-decider-flash-v1.2")
    budget = LIMIT - len(_tok(q, add_special_tokens=False)["input_ids"]) - SLACK
    ids = _tok(d, add_special_tokens=False)["input_ids"]
    if len(ids) > budget:
        de.N_TRUNCATED = getattr(de, "N_TRUNCATED", 0) + 1
        d = _tok.decode(ids[:budget])
    return _orig_noul(prompt, q, d)


de.noul_request = _noul_truncated
if __name__ == "__main__":
    if sys.argv[1] == "prep":
        de.prep(OUT); os.makedirs(OUTF, exist_ok=True); shutil.copy(f"{OUT}/requests_noul.jsonl", f"{OUTF}/requests_noul.jsonl")
        print(f"[prep] papers truncated to fit {LIMIT} tokens: {getattr(de, 'N_TRUNCATED', 0)}", flush=True)
    elif sys.argv[1] == "eval27":
        de.evaluate(OUT, "noul", "v12-fp32", "pplx-decider-27b-v0", f"{M}/pplx-decider-v1.2")
    else:
        de.evaluate(OUTF, "noul", "flash12-fp32", "pplx-decider-flash-v0", f"{M}/pplx-decider-flash-v1.2")
