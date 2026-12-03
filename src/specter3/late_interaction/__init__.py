"""Late-interaction (ColBERT-style) evaluation on the per-query rerank datasets.

Runs in `.venv-colbert` (sentence-transformers 6.x, `MultiVectorEncoder`; built by
scripts/setup_colbert_venv.sh). Samples come from the same builders and config loading as
train.py's eval_only path, and metrics from the same helpers as `PerQueryRerankingEvaluator`,
so the CSVs line up with the dense `PerQueryReranking_*` ones (`maxsim_` instead of `cosine_`).

  - datasets : which registry entries run, grouped by query-length policy (triplet/asymmetric).
  - scoring  : MaxSim (MultiVectorEncoder) and cosine (dense SentenceTransformer) scorers, and
               the per-query ranking loop.
  - report   : per-dataset CSV + stats JSON (resume markers) and the run summary.
"""
