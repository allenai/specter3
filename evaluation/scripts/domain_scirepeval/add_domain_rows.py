"""(2026-11-24) Add the per-domain science rows to results/extension_table.json WITHOUT touching existing rows:
SciRepEval only (sci; pat = None). Metric per column as make_tables.sci_val (HIC, SAD, SciDocs x4 = MAP; NFC, RELISH,
Search, TREC = nDCG). Rows: specter2_prx (cos), specter2_qry (= specter2_prx emb, qry_cos), scincl (cos),
mrl270_final ladder, mrl06_final ladder."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, SCI_ORDER
from make_tables import sci_val
ROWS = [("specter2_prx", "cos", "specter2_prx"), ("specter2_prx", "qry_cos", "specter2_qry"), ("scincl", "cos", "scincl"),
        ("mrl270_final", "ladder", "mrl270_final ladder"), ("mrl06_final", "ladder", "mrl06_final ladder"),
        ("mrl4b_final", "ladder", "mrl4b_final ladder")]   # 2026-11-26: SPECTER3-large
fn = f"{ROOT}/results/extension_table.json"; ext = json.load(open(fn))
for m, var, lab in ROWS:
    p = f"{ROOT}/results/{m}.json"
    if not os.path.exists(p):
        print("missing", p); continue
    r = json.load(open(p))
    sv = [sci_val(r, t, var) for t in SCI_ORDER]
    ext[lab] = dict(sci=dict(zip(SCI_ORDER, sv)), pat=None, sci_mean=sum(sv) / 10, pat_mean=None,
                    note=f"added 2026-11-24, variant {var}, SciRepEval only")
    print(f"{lab:22s} " + " ".join(f"{v:5.1f}" for v in sv) + f" | mean {sum(sv) / 10:.2f}")
json.dump(ext, open(fn, "w"), indent=1)
