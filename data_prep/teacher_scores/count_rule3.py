"""Rule 3 (KDd1 rule): every row; drop negatives zerank-2 scores at or above the positive; keep weak positives; a row qualifies with >= K negatives left.
Per task: rows scored, qualifying rows at K=10, keep rate, extra rows to score to reach TARGET qualifying rows (x1.1 margin), train rows available."""
import glob, json, os, math, pandas as pd, pyarrow.parquet as pq
R = "/weka/aps/specter3/zr_all"; K = 10; TARGET = 100000
print(f"{'task':28}{'scored':>9}{'qualify':>9}{'rate':>7}{'extra':>9}{'available':>11}")
plan = {}
for t in sorted(os.listdir(f"{R}/pairs")):
    d = pd.concat([pq.read_table(f, columns=["row_id", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{R}/scores/{t}/part_*.parquet"))]); d["label"] = d["label"].astype(int)
    P = d[d.label == 1].groupby("row_id").zr.first(); N = d[d.label == 0].join(P.rename("pz"), on="row_id")
    below = (N.zr < N.pz).groupby(N.row_id).sum(); q = int((below >= K).sum()); n = len(P); rate = q / n
    avail = json.load(open(f"{R}/pairs/{t}/info.json"))["train_rows"]
    extra = 0 if q >= TARGET else min(avail - n, math.ceil((TARGET - q) / max(rate, 1e-9) * 1.1))
    plan[t] = dict(scored=n, qualify=q, rate=round(rate, 3), extra=max(0, extra), available=avail)
    print(f"{t:28}{n:9,}{q:9,}{rate:7.0%}{max(0, extra):9,}{avail:11,}", flush=True)
json.dump(plan, open(f"{R}/rule3_plan.json", "w"), indent=1)
