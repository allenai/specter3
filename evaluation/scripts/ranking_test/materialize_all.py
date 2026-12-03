import sys; sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
import ct500
from devfull4 import materialize
from concurrent.futures import ProcessPoolExecutor, as_completed
def one(t): return t, materialize.build(t, ct500.V)
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(one, t) for t in ct500.TASKS]):
            try: print("OK", f.result()[0], flush=True)
            except Exception as e: print("FAILED", type(e).__name__, e, flush=True)
