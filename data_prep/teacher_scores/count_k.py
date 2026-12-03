"""Rows kept per task under the KDunion5 rule for each negative count K = 3..10 (clean rows need K negatives, weak-positive rows K negatives after
dropping conflicts; relevant-positive rows with a conflicting negative are always left out)."""
import glob, os, numpy as np, pandas as pd, pyarrow.parquet as pq
R = "/weka/aps/specter3/zr_all"; Ks = range(3, 11)
print(f"{'task':28}" + "".join(f"{'K=' + str(k):>9}" for k in Ks))
for t in sorted(os.listdir(f"{R}/pairs")):
    d = pd.concat([pq.read_table(f, columns=["row_id", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{R}/scores/{t}/part_*.parquet"))]); d["label"] = d["label"].astype(int)
    P = d[d.label == 1].groupby("row_id").zr.first(); N = d[d.label == 0].join(P.rename("pz"), on="row_id")
    nmax = N.groupby("row_id").zr.max(); below = (N.zr < N.pz).groupby(N.row_id).sum(); tot = N.groupby("row_id").size()
    rows = pd.DataFrame(dict(pz=P, nmax=nmax, below=below, tot=tot)).dropna()
    clean = rows[(rows.pz > 0) & (rows.nmax < rows.pz)]; weak = rows[rows.pz <= 0]
    print(f"{t:28}" + "".join(f"{int((clean.tot >= k).sum() + (weak.below >= k).sum()):9,}" for k in Ks), flush=True)
