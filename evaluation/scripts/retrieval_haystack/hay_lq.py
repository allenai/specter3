"""(2026-12-01, user: haystack table to 54 sets) The two long-query haystacks of collection v112
(pf_required_criteria_appended_gpt_sol_6_1_labels_cached_pool50, internal_quote / internal_paper v1, contract haystack_task_dataset/v1),
scored exactly as hay_eval.py scores the other haystack sets (same per-model configs, prefixes, embedding cache, metrics, per_query).
Task names = the main test table's long-query sets, so nothing collides with the v97 quote / paper haystacks:
  lq_quote_test  <- v112 internal_quote / test   (426 queries, 9,599 documents)
  lq_paper_test  <- v112 internal_paper / test   (240 queries, 7,393 documents)
Their spec (prompt, prompt_from, eval_type) is the quote / paper test task's, exactly as newsets/build_sets_lq_test.py registers the long-query
500q test sets; every haystack query text IS a long-query 500q test query, so each model gets the prefixes it got there.
Embedding reuse: hay_eval's stores + devfull4/scorecache_lq500 (the long-query 500q test embeddings; same content keys; Gemma-3 stores there
were rebuilt with the eager-attention fix on 2026-12-01).
Results: haystack/results/<model>__lq_{quote,paper}_test.json (variant/collection fields set to v112's); compression: results_compress/.
Importing this module sets HAY_DIR=v112 and patches hay_eval (splits, TASKS, REUSE_ALL, evaluate) for the whole process.
Usage: hay_lq.py fill <model> | eval <model>            (baselines, = hay_eval.py fill / eval; specter2-* fill under s2env)
       hay_lq.py ckpt <name> <ckpt dir>                  (our checkpoints: finalpage/test_eval_ckpt.py ... hay)
       hay_lq.py mxbai                                   (scratch/mxbai/mxbai_eval.py hay)
       hay_lq.py compress <model | name=ckpt> <dims csv>  (haystack/hay_compress.py)"""
import json, os, runpy, sys
# 2026-12-02 (user: score the v116 long-query opt-in copies): HAY_LQ_DIR / HAY_LQ_COLLECTION / HAY_LQ_VARIANT override the data dir and the
# collection / variant fields written into the results (defaults = v112, unchanged output); pair with HAY_OUT.
os.environ["HAY_DIR"] = os.environ.get("HAY_LQ_DIR", "/weka/aps/specter3/haystack/v112")        # read by hay_eval at import
HERE = "/root/specterv3_development/scratch/haystack"; sys.path.insert(0, HERE)
ARGV = sys.argv[1:]; sys.argv = [sys.argv[0]]
import hay_eval as H  # noqa: E402

VARIANT = os.environ.get("HAY_LQ_VARIANT", "pf_required_criteria_appended_gpt_sol_6_1_labels_cached_pool50/v1")
COLLECTION = os.environ.get("HAY_LQ_COLLECTION", "v112")
LQ = {"internal_quote": ("lq_quote_test", "quote"), "internal_paper": ("lq_paper_test", "paper")}
for _name, (_t, _base) in LQ.items():
    H.TASKS[_t] = {**H.TASKS[_base], "group": "lq_haystack", "entry": f"v112/{_name}", "split": "test", "root": f"{H.HAY}/{_name}"}


def splits():
    out = []
    for name, (t, _) in LQ.items():
        d = f"{H.HAY}/{name}"; m = json.load(open(f"{d}/manifest.json"))
        assert (m.get("eval") or {}).get("scoring") == "single_vector", (name, m.get("eval"))
        out.append((t, d, "test", False))
    return out


H.splits = splits
H.REUSE_ALL = H.REUSE_ALL + ["/weka/aps/specter3/devfull4/scorecache_lq500"]
_evaluate = H.evaluate


def evaluate(model):
    _evaluate(model)
    short = H.run.resolve(H.config_of(model))[0]
    for t, *_ in splits():
        p = f"{H.OUT}/{short}__{t}.json"; r = json.load(open(p)); r["variant"] = VARIANT; r["collection"] = COLLECTION
        json.dump(r, open(p, "w"))


H.evaluate = evaluate

if __name__ == "__main__":
    mode = ARGV[0]
    if mode == "fill":
        H.fill(ARGV[1])
    elif mode == "eval":
        H.evaluate(ARGV[1])
    elif mode == "ckpt":
        te = "/root/specterv3_development/scratch/finalpage/test_eval_ckpt.py"; sys.argv = [te, ARGV[1], ARGV[2], "hay"]
        runpy.run_path(te, run_name="__main__")
    elif mode == "mxbai":
        mx = "/root/specterv3_development/scratch/mxbai/mxbai_eval.py"; sys.argv = [mx, "hay"]
        runpy.run_path(mx, run_name="__main__")
    elif mode == "compress":
        hc = f"{HERE}/hay_compress.py"; sys.argv = [hc, ARGV[1], ARGV[2]]
        runpy.run_path(hc, run_name="__main__")
    else:
        sys.exit(__doc__)
