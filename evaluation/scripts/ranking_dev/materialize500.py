import c500
from concurrent.futures import ProcessPoolExecutor, as_completed
from devfull4 import materialize as mat
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        fs = {ex.submit(mat.build, t, v): t for t, v in c500.JOBS}
        for f in as_completed(fs):
            try: f.result()
            except Exception as e: print(f"[{fs[f]}] FAILED: {type(e).__name__}: {e}", flush=True)
