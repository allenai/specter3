import sys; sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
import t500v95
from devfull4 import materialize
for t, v in t500v95.JOBS_PRX:
    try: print("OK", t, materialize.build(t, v), flush=True)
    except Exception as e: print("FAILED", t, type(e).__name__, e, flush=True)
