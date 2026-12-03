"""(2026-12-01) Point finalpage/build_data.py at the opt-in DEV copies of the seven Asta-derived sets (optin_dev.py outputs), leaving every
other set on its full-set file. Usage (integration): import build_data as B, optin_paths; optin_paths.patch(B)  -> B.load / B.means /
B.paired / B.decisions / the ladder and dev tables then read the opt-in rows for quote, paper, statement, abstractive descriptions,
long-context quote, long-query quote and long-query paper. File names = dev_path's (<model>__<task>__<variant>.json; deciders without '-margin')."""
import os
D = "/root/specterv3_development/scratch/optin/results_dev"
ASTA = {"quote", "paper", "statement", "abstractive_descriptions", "quote_long_context", "lq_quote", "lq_paper"}


def patch(B):
    full = B.dev_path
    def dev_path(m, s):
        if s not in ASTA: return full(m, s)
        p = f"{D}/{m}__{B.TASK.get(s, s)}__{B.VAR.get(s, B.V5)}.json"
        return p if os.path.exists(p) or not os.path.exists(full(m, s)) else p   # missing opt-in file -> missing (never silently full)
    B.dev_path = dev_path; B.DEV_PATH_FULL = full
    return B
