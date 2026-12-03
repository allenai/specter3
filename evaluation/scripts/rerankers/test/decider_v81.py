"""pplx-decider-v1.2 27B and flash-v1.2 (v0 framing, noul, margin rule: the pages' decider columns) on collection v81's new sets (user,
2026-11-07). Two request bundles (their payloads live in different harness cache dirs):
  t : the 22 new test 500q sets (scratch/testlabels/t500v81.JOBS_NEW)            -> /weka/aps/specter3/jev_decider/t500v81_v0 (+ _flash)
  n : s2and v2 dev + test (whole author profile per request, as gsrm) and the long-context quote TEST set (whole papers, cut to fit the
      decider's 32,768-token limit as in decider_new.py)                           -> /weka/aps/specter3/jev_decider/newsets_v81_v0 (+ _flash)
Usage: decider_v81.py prep_t | prep_n | eval27_t | evalflash_t | eval27_n | evalflash_n"""
import os, shutil, sys
mode = sys.argv[1]; bundle = mode.rsplit("_", 1)[1]
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q"); sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
if bundle == "t":
    import t500v81                       # registers the test tasks and points devfull4 at the t500 payload cache
    JOBS = t500v81.JOBS_NEW
else:
    import c500  # noqa: F401
    JOBS = [("s2and_author_disambiguation_v2", "dev"), ("s2and_author_disambiguation_v2", "test"),
            ("quote_long_context", "gpt_sol_6_1_labels_cached_test_500q_long_context")]
sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import decider_eval as de
J = "/weka/aps/specter3/jev_decider"; M = f"{J}/models"
OUT = f"{J}/t500v81_v0" if bundle == "t" else f"{J}/newsets_v81_v0"; OUTF = OUT.replace("_v0", "_flash_v0")
de.FRAME = "v0"
de.page_jobs = lambda: JOBS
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
    if mode.startswith("prep"):
        de.prep(OUT); os.makedirs(OUTF, exist_ok=True); shutil.copy(f"{OUT}/requests_noul.jsonl", f"{OUTF}/requests_noul.jsonl")
        print(f"[prep {bundle}] candidates truncated to fit {LIMIT} tokens: {getattr(de, 'N_TRUNCATED', 0)}", flush=True)
    elif mode.startswith("eval27"):
        de.evaluate(OUT, "noul", "v12-fp32", "pplx-decider-27b-v0", f"{M}/pplx-decider-v1.2")
    else:
        de.evaluate(OUTF, "noul", "flash12-fp32", "pplx-decider-flash-v0", f"{M}/pplx-decider-flash-v1.2")
