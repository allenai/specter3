"""Negatives per train row in the filtered release (what the recipe trains on) and the unfiltered postaug_prefilter release, per task.
Out: scratch/ladder/negcounts/<task>.parquet (row_id, n_f, n_u; n_f = -1 when the filter dropped the row). Usage: count_negs.py <task>"""
import glob, json, os, sys
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from pyarrow import fs
T = sys.argv[1]; Z = "/root/specterv3_development/scratch/zr_all/data"; OUT = "/root/specterv3_development/scratch/ladder/negcounts"
U = {"quote": "internal_quote/v6/r1", "paper": "internal_paper/v6/r1", "statement": "internal_statement/v5/r1",
     "belb_entity_linking": "belb_entity_linking/v7/r1", "qasper_evidence_reranking": "qasper_evidence_reranking/v2/r1"}
UP = "ai2-s2-analytics/danyh/data_share/prefiltered_formatted_task_datasets/"
UQ = {"abstractive_descriptions": "abstractive_descriptions/v5/r1", "patentmatch": "patentmatch/v2/r1", "search": "search/v3/r1",
      "citations_mix5": "citation_triplets_mix5_no_threshold/v6/r1", "patent_citations": "citation_triplets_patents_mix5_no_threshold/v6/r1"}
UPQ = "ai2-s2-analytics/danyh/data_share/postaug_prefilter_formatted_task_datasets/"
# long queries (pf_required_criteria_appended v3, collection v92): unfiltered = v3_postaug (full S3 key, no prefix)
ULQ = {t: "ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v3_postaug/" + t[3:] for t in ("lq_quote", "lq_paper")}
s3 = fs.S3FileSystem(region="us-west-2"); loc = fs.LocalFileSystem()


def negcount(col):
    if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
        return pc.count_substring(col, pattern='"label":0').to_pylist()
    return [sum(1 for c in r if not ((c.get("label") or 0) > 0)) for r in col.to_pylist()]


def count(fsys, root):
    files = [f.path for f in fsys.get_file_info(fs.FileSelector(root, recursive=True)) if f.path.endswith(".parquet") and "split=train" in f.path]
    out = {}
    for f in sorted(files):
        t = pq.read_table(f, columns=["row_id", "candidates"], filesystem=fsys)
        out.update(zip(t.column("row_id").to_pylist(), negcount(t.column("candidates"))))
    return out, len(files)


fr = "/weka/aps/specter3/derived/citation_triplets_mix5_no_threshold_v6_src" if T == "citations_mix5" else f"{Z}/{T}/query_records"
F, nf = count(loc, fr)
ur = ULQ[T] if T in ULQ else (UP + U[T] if T in U else UPQ + UQ[T])
Uc, nu = count(s3, ur + "/query_records")
miss = [r for r in F if r not in Uc]
assert len(miss) <= 0.001 * len(F), f"{T}: {len(miss)} filtered rows not in the unfiltered release"
ids = list(Uc)
pq.write_table(pa.table(dict(row_id=ids, n_f=[F.get(r, -1) for r in ids], n_u=[Uc[r] for r in ids])), f"{OUT}/{T}.parquet")
print(json.dumps(dict(task=T, filtered_rows=len(F), unfiltered_rows=len(Uc), files=[nf, nu], filtered_not_in_unfiltered=len(miss),
                      neg_shrunk=sum(1 for r in F if r in Uc and F[r] < Uc[r]), neg_grew=sum(1 for r in F if r in Uc and F[r] > Uc[r]))), flush=True)
