"""(2026-11-24) pplx-decider-flash-v1.2 4B, v0 framing (the page's 'pplx-decider-flash-v0' column) on the six v95 PatRepEval test 500q sets,
so that PatRepEval can join the test-only / All averages. Same request bundle as dec_t500v95.py (copied from t500v95_v0); scores reused from
earlier FLASH bundles only. Scoring: v95_flash_worker.sh (decider_eval.py score --tag flash12). Usage: dec_t500v95_flash.py prep|eval"""
import glob, json, os, shutil, sys
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import t500v95
import decider_eval as de
SRC = "/weka/aps/specter3/jev_decider/t500v95_v0"; OUT = "/weka/aps/specter3/jev_decider/t500v95_flash_v0"; TAG = "flash12-fp32"
de.FRAME = "v0"; de.page_jobs = lambda: list(t500v95.JOBS_PRX)
if __name__ == "__main__":
    if sys.argv[1] == "prep":
        os.makedirs(f"{OUT}/{TAG}", exist_ok=True); shutil.copy(f"{SRC}/requests_noul.jsonl", f"{OUT}/requests_noul.jsonl")
        need = {json.loads(l)["id"] for l in open(f"{OUT}/requests_noul.jsonl")}; total = len(need); n = 0
        with open(f"{OUT}/{TAG}/noul_scores_reused.jsonl", "w") as f:
            for p in glob.glob(f"/weka/aps/specter3/jev_decider/*flash*/{TAG}/noul_scores_*.jsonl"):
                if p.startswith(OUT): continue
                for l in open(p):
                    try: r = json.loads(l)
                    except json.JSONDecodeError: continue
                    if r["id"] in need:
                        need.discard(r["id"]); f.write(json.dumps({"id": r["id"], "logits": r["logits"]}) + "\n"); n += 1
        print(f"[prep] {total} pairs requested; reused {n} flash-scored pairs; {len(need)} left to score", flush=True)
    else:
        de.evaluate(OUT, "noul", TAG, "pplx-decider-flash-v0", "/weka/aps/specter3/jev_decider/models/pplx-decider-flash-v1.2")
