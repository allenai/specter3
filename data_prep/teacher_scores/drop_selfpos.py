"""Drop selected rows whose positive text equals the anchor text (the training loader always skips them, so they would never be trained on and
would break the exact selection == loader row check). Rewrites /weka/aps/specter3/zr_all/sel/<task>_r3_k<K>.parquet in place. Usage: drop_selfpos.py <K> [task ...]"""
import glob, os, sys, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
K = int(sys.argv[1]); R = "/weka/aps/specter3/zr_all"
for t in sys.argv[2:] or sorted(os.listdir(f"{R}/pairs")):
    f = f"{R}/sel/{t}_r3_k{K}.parquet"; sel = pq.read_table(f)
    P = pd.concat([pq.read_table(p, columns=["row_id", "label", "qtext", "dtext"], filters=[("label", "=", 1)]).to_pandas() for p in glob.glob(f"{R}/pairs/{t}/part_*.parquet")])
    bad = set(P.row_id[P.qtext == P.dtext]); keep = pa.array([r not in bad for r in sel.column("row_id").to_pylist()])
    out = sel.filter(keep); pq.write_table(out, f)
    print(f"{t:28} {sel.num_rows:7,} -> {out.num_rows:7,} rows (dropped {sel.num_rows - out.num_rows:,} with positive text == anchor text)", flush=True)
