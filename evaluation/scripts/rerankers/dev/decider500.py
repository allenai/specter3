"""pplx-decider-v1.2 27B, v0 framing (no task prompt; the headroom page's 'pplx-decider-27b-v0' column) on the 24 cached_500q sets.
Reuses scratch/jev/decider_eval.py with its job list pointed at the 500q sets (gsrm: the whole reviewer profile in one request, as
for the decider's existing page cell). prep / eval run in the training env; scoring runs decider_eval.py score in
/local_models/venv (see beaker_run.sh). Usage: decider500.py prep|eval"""
import sys
import c500
sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import decider_eval as de
OUT = "/weka/aps/specter3/jev_decider/c500_v0"
de.FRAME = "v0"
de.page_jobs = lambda: list(c500.JOBS)
if __name__ == "__main__":
    if sys.argv[1] == "prep":
        de.prep(OUT)
    else:   # same name/scoring as the page column (v0 noul, margin rule)
        de.evaluate(OUT, "noul", "v12-fp32", "pplx-decider-27b-v0", "/weka/aps/specter3/jev_decider/models/pplx-decider-v1.2")
