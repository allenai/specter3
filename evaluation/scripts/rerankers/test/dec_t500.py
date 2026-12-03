"""pplx-decider-v1.2 27B, v0 framing (the headroom 'pplx-decider-27b-v0' column) on the cached_test_500q sets (ct500).
  prep : request bundle -> /weka/aps/specter3/jev_decider/t500_v0, then seed already-scored pair ids (same pair_id = same prompt, query,
         candidate) from the devtest filtered-test run and the dev 500q run, so workers skip them.
  eval : results -> OUT/v12-fp32/results (same scoring as the page column: noul margin).
Scoring: teacher/split_score.py score --out OUT --mode noul (27B split over 2 A6000s). Usage: dec_t500.py prep|eval|evalflash"""
import glob, json, os, sys
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import ct500
import decider_eval as de
OUT = "/weka/aps/specter3/jev_decider/t500_v0"; TAG = "v12-fp32"
de.FRAME = "v0"; de.page_jobs = lambda: list(ct500.JOBS)
if __name__ == "__main__":
    if sys.argv[1] == "prep":
        de.prep(OUT)
        need = {json.loads(l)["id"] for l in open(f"{OUT}/requests_noul.jsonl")}
        os.makedirs(f"{OUT}/{TAG}", exist_ok=True); n = 0
        with open(f"{OUT}/{TAG}/noul_scores_reused.jsonl", "w") as f:
            for p in glob.glob("/weka/aps/specter3/jev_decider/devtest_v0/scores/*.jsonl") + \
                     glob.glob(f"/weka/aps/specter3/jev_decider/c500_v0/{TAG}/noul_scores_*.jsonl"):
                for l in open(p):
                    try: r = json.loads(l)
                    except json.JSONDecodeError: continue
                    if r["id"] in need:
                        need.discard(r["id"]); f.write(json.dumps({"id": r["id"], "logits": r["logits"]}) + "\n"); n += 1
        print(f"[prep] reused {n} scored pairs; {len(need)} left to score", flush=True)
    elif sys.argv[1] == "evalflash":   # pplx-decider-flash-v1.2 4B on the same bundle, tag flash12 (the page's pplx-decider-flash-v0 column)
        de.evaluate(OUT, "noul", "flash12-fp32", "pplx-decider-flash-v0", "/weka/aps/specter3/jev_decider/models/pplx-decider-flash-v1.2")
    else:
        de.evaluate(OUT, "noul", TAG, "pplx-decider-27b-v0", "/weka/aps/specter3/jev_decider/models/pplx-decider-v1.2")
