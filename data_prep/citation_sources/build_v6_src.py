"""mix5 v6 train query_records with each candidate's TRUE source attached (from v6 filter_records `source`), because the doc_id prefix
reflects where a paper was first registered, not its role: e.g. 31% of the synthetic_neg|bm25_jaccard_p20 negatives carry an
easy_neg|random prefix and get demoted by the loader's prefix-based hard-first rule. Candidates become {"doc_id","label","source"};
positives get source "positive"; candidates without a filter record fall back to their doc_id prefix. Rows and candidate order are
unchanged (no filtering). Document store = symlink to the weka mirror. Output on weka so Beaker nodes can read it.
Usage: PYTHONPATH=<duckdb_pkg> python build_v6_src.py"""
import json, os, time
import duckdb
SET = "citation_triplets_mix5_no_threshold"
V6 = f"/tmp/specter3_local_cache/ai2-s2-analytics/danyh/specter_v3_filter_queue/output/{SET}/v6"
MIRROR = f"/root/specter3/filtered_data/ai2-s2-analytics/danyh/specter_v3_filter_queue/output/{SET}/v6"
FR = "/tmp/specter3_local_cache/fr_v6/train.parquet"
OUT = "/weka/aps/specter3/derived/citation_triplets_mix5_no_threshold_v6_src"
dst = f"{OUT}/query_records/dataset_setting={SET}/split=train"; os.makedirs(dst, exist_ok=True)
for f in ("document_store.arrow", "document_store.meta.json"):
    if not os.path.exists(f"{OUT}/{f}"): os.symlink(f"{MIRROR}/{f}", f"{OUT}/{f}")
con = duckdb.connect(); con.execute("SET threads TO 32; SET memory_limit = '300GB'; SET preserve_insertion_order = true; SET temp_directory = '/tmp/duckdb_tmp'")
t0 = time.time()
con.execute(f"""
  CREATE OR REPLACE TEMP TABLE ex AS
  WITH q AS (SELECT row_id, query_id, doc_id, from_json(candidates, '[{{"doc_id":"VARCHAR","label":"INTEGER"}}]') AS cs
             FROM read_parquet('{V6}/query_records/dataset_setting={SET}/split=train/*.parquet')),
       e AS (SELECT row_id, query_id, doc_id, UNNEST(cs) AS c, UNNEST(range(len(cs))) AS idx FROM q)
  SELECT row_id, query_id, doc_id, idx, c.doc_id AS cid, c.label AS label FROM e""")
con.execute("CREATE OR REPLACE TEMP TABLE pos AS SELECT row_id, regexp_extract(cid, ':candidate:([0-9]+):', 1) AS pid FROM ex WHERE label > 0")
con.execute(f"""CREATE OR REPLACE TEMP TABLE fr AS SELECT DISTINCT CAST(query_id AS VARCHAR) AS query_id, CAST(input_positive_id AS VARCHAR) AS pid,
                candidate_doc_id AS cid, source FROM read_parquet('{FR}') WHERE CAST(label AS INTEGER) = 0""")
con.execute("""CREATE OR REPLACE TEMP TABLE j AS SELECT ex.*, CASE WHEN ex.label > 0 THEN 'positive' ELSE coalesce(fr.source, split_part(ex.cid, ':', 2)) END AS src,
               fr.source IS NULL AND ex.label = 0 AS unmatched
               FROM ex JOIN pos USING (row_id) LEFT JOIN fr ON fr.query_id = ex.query_id AND fr.pid = pos.pid AND fr.cid = ex.cid""")
stats = dict(rows=con.execute("SELECT count(DISTINCT row_id) FROM j").fetchone()[0],
             negatives=con.execute("SELECT count(*) FROM j WHERE label = 0").fetchone()[0],
             unmatched=con.execute("SELECT count(*) FROM j WHERE unmatched").fetchone()[0],
             by_source=dict(con.execute("SELECT src, count(*) FROM j WHERE label = 0 GROUP BY src ORDER BY 2 DESC").fetchall()),
             bm25_per_row=dict(con.execute("""SELECT n, count(*) FROM (SELECT row_id, count(*) FILTER (WHERE src LIKE 'synthetic_neg%') AS n FROM j GROUP BY row_id)
                                              GROUP BY n ORDER BY n""").fetchall()),
             bm25_prefix_easy=con.execute("SELECT count(*) FROM j WHERE src LIKE 'synthetic_neg%' AND cid LIKE '%easy_neg%'").fetchone()[0])
con.execute(f"""COPY (SELECT row_id, any_value(query_id) AS query_id, any_value(doc_id) AS doc_id,
                      to_json(list({{'doc_id': cid, 'label': label, 'source': src}} ORDER BY idx))::VARCHAR AS candidates
                    FROM j GROUP BY row_id ORDER BY row_id) TO '{dst}/part-00000.parquet' (FORMAT PARQUET)""")
stats["seconds"] = round(time.time() - t0)
json.dump(dict(source=V6, filter_records=FR, rule="candidate source from v6 filter_records.source; positives 'positive'; unmatched -> doc_id prefix", train=stats),
          open(f"{OUT}/source_info.json", "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
