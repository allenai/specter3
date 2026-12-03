"""pplx-decider-v1.2 27B, v0 framing (the page's 'pplx-decider-27b-v0' column) on the six v95 PatRepEval test 500q sets (t500v95.JOBS_PRX).
prep: request bundle -> /weka/aps/specter3/jev_decider/t500v95_v0 and seed any already-scored pair ids from the earlier decider bundles.
eval: results -> OUT/v12-fp32/results. Scoring as dec_t500.py (teacher/split_score.py score --out OUT --mode noul). Usage: dec_t500v95.py prep|eval"""
import glob, json, os, sys
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import t500v95
import decider_eval as de
OUT = "/weka/aps/specter3/jev_decider/t500v95_v0"; TAG = "v12-fp32"
de.FRAME = "v0"; de.page_jobs = lambda: list(t500v95.JOBS_PRX)
if __name__ == "__main__":
    if sys.argv[1] == "prep":
        de.prep(OUT)
        need = {json.loads(l)["id"] for l in open(f"{OUT}/requests_noul.jsonl")}; total = len(need)
        os.makedirs(f"{OUT}/{TAG}", exist_ok=True); n = 0
        with open(f"{OUT}/{TAG}/noul_scores_reused.jsonl", "w") as f:
            for p in glob.glob("/weka/aps/specter3/jev_decider/*/scores/*.jsonl") + glob.glob(f"/weka/aps/specter3/jev_decider/*/{TAG}/noul_scores_*.jsonl"):
                if p.startswith(OUT): continue
                for l in open(p):
                    try: r = json.loads(l)
                    except json.JSONDecodeError: continue
                    if r["id"] in need:
                        need.discard(r["id"]); f.write(json.dumps({"id": r["id"], "logits": r["logits"]}) + "\n"); n += 1
        print(f"[prep] {total} pairs requested; reused {n} scored pairs; {len(need)} left to score", flush=True)
    else:
        de.evaluate(OUT, "noul", TAG, "pplx-decider-27b-v0", "/weka/aps/specter3/jev_decider/models/pplx-decider-v1.2")
