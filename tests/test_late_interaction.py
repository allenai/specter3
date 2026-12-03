"""Late-interaction eval: dataset grouping, ranking loop and output layout (no model, no S3)."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specter3.late_interaction import report
from specter3.late_interaction.datasets import (load_eval_config, load_groups_config,
                                                 resolve_eval_datasets, tag_specs)
from specter3.late_interaction.scoring import MAP_AT_K, NDCG_AT_K, RECALL_AT_K, score_samples
from specter3.per_query_eval import PerQueryRerankingEvaluator, _means


@pytest.fixture(scope="module")
def dev_full():
    return load_eval_config(selected=["dev_full"]), load_groups_config()


def test_dev_full_grouping(dev_full):
    cfg, gcfg = dev_full
    assert len(cfg.data.datasets) == 58
    ds = resolve_eval_datasets(cfg, gcfg)
    names = [d.spec.name for d in ds]
    assert len(names) == len(set(names)) == 55
    assert not any(n.startswith("gsrm") for n in names)
    assert "quote_unfiltered_dev" not in names  # exclude_datasets
    assert Counter(d.group for d in ds) == {"triplet": 26, "asymmetric": 29}
    by = {d.spec.name: d for d in ds}
    assert by["belb_entity_linking_dev"].group == "triplet"  # Q-D "table512"
    assert by["mesh_dev_in"].query_length == 512
    assert by["bioasq_task_b_answer_dev"].query_length == "native"
    assert by["qasper_evidence_reranking_dev"].group == "triplet"
    assert by["qasper_evidence_reranking_dev"].query_length == 512
    # registry task_shape wins where present, unless the family has an explicit override
    for d in ds:
        if d.spec.task_shape and not d.spec.name.startswith("qasper"):
            assert d.group == gcfg.task_shape_to_group[d.spec.task_shape]


def test_source_groups_match_devfull4():
    gcfg = load_groups_config()
    cfg = load_eval_config(selected=list(gcfg.source_groups), overrides=list(gcfg.data_overrides))
    ds = resolve_eval_datasets(cfg, gcfg)
    one_k = [d for d in ds if d.spec.name.endswith("_1k_instances")]
    assert len(ds) == 65 and len(one_k) == 10
    assert Counter(d.group for d in one_k) == {"triplet": 4, "asymmetric": 6}  # mdcr, mesh x2, mir
    # devfull4 scores every row: no per-anchor positive cap
    assert all(d.spec.num_positives is None for d in ds)


def test_quote_tag_specs():
    gcfg = load_groups_config()
    cfg = load_eval_config(selected=list(gcfg.source_groups))
    by = {d.spec.name: d.spec for d in resolve_eval_datasets(cfg, gcfg)}
    tags = tag_specs(by["quote_dev"], gcfg)
    assert [t.tag_name for t in tags] == ["abstract_query", "no_abstraction_span_in_any_positive"]
    assert tags[1].tag_include == "no_abstraction_span_in_any_positive"
    assert by["quote_dev"].tag_name == "abstract_query"  # the source spec is not mutated
    assert [t.tag_name for t in tag_specs(by["quote_dev_gpt_sol_6_1_high_filtered"], gcfg)] == \
        ["no_abstraction_span_in_any_positive"]
    assert tag_specs(by["mir_dev"], gcfg) == []


def test_explicit_datasets_must_match_group(dev_full):
    cfg, gcfg = dev_full
    with pytest.raises(ValueError, match="not 'asymmetric'"):
        resolve_eval_datasets(cfg, gcfg, group="asymmetric", names=["mir_dev"])
    with pytest.raises(ValueError, match="out of scope"):
        resolve_eval_datasets(cfg, gcfg, names=["gsrm_test"])


class _FakeScorer:
    """Scores a candidate by a fixed per-text value (lookup by encoded doc text)."""
    score_function_name = "maxsim"
    query_cap = 4

    def __init__(self, doc_scores):
        self.doc_scores = doc_scores

    def query_token_counts(self, texts):
        return [len(t.split()) for t in texts]

    def encode_queries(self, texts):
        self._q = texts

    def encode_documents(self, texts):
        self._d = torch.tensor([self.doc_scores[t] for t in texts])

    def score(self, qi, cand):
        return self._d[cand]


def test_score_samples_ranks_and_counts():
    samples = [
        {"query": "short q", "positive": ["p1"], "negative": ["n1", "n2"]},       # pos ranked 1st
        {"query": "a much longer query here", "positive": ["p2"], "negative": ["n1", "n2"]},  # 3rd
        {"query": "short q", "positive": ["p1", "p2"], "negative": ["n2"]},       # dup query
    ]
    scorer = _FakeScorer({"p1": 0.9, "p2": 0.1, "n1": 0.5, "n2": 0.3})
    out, stats = score_samples(samples, scorer)
    m = _means(out, "maxsim", NDCG_AT_K, MAP_AT_K, RECALL_AT_K)
    assert out["mean_rank"] == [1.0, 3.0, 1.0]
    assert m["maxsim_mrr"] == pytest.approx((1 + 1 / 3 + 1) / 3)
    assert out["recall"][1] == [1.0, 0.0, 0.5]
    assert stats["n_unique_queries"] == 2 and stats["n_unique_documents"] == 4
    assert stats["n_queries_truncated"] == 1 and stats["query_truncated_frac"] == 0.5


def test_csv_matches_dense_evaluator_layout(tmp_path):
    keys = report.metric_keys("maxsim", NDCG_AT_K, MAP_AT_K, RECALL_AT_K)
    dense = PerQueryRerankingEvaluator([{"query": "q", "positive": ["p"], "negative": ["n"]}],
                                       name="ds", ndcg_at_k=[1, 10, 100], map_at_k=[10, 100])
    assert ["epoch", "steps"] + keys == [h.replace("cosine_", "maxsim_") for h in dense.csv_headers]
    assert report.csv_name("ds") == dense.csv_file

    metrics = {k: 0.5 for k in keys}
    assert not report.is_done(tmp_path, "ds")
    report.write_dataset_result(tmp_path, "ds", metrics, keys, {"query_truncated_frac": 0.25})
    assert report.is_done(tmp_path, "ds")
    with open(tmp_path / report.csv_name("ds"), newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["epoch", "steps"] + keys and rows[1][:2] == ["-1", "-1"]
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("tmp")] == []

    path = report.write_summary(tmp_path, "run", {"model": "m"}, ["ds", "other"])
    summary = json.loads(path.read_text())
    assert summary["n_done"] == 1 and summary["pending"] == ["other"]
    assert summary["datasets"]["ds"]["metrics"]["maxsim_ndcg@10"] == 0.5
    assert summary["datasets"]["ds"]["stats"]["query_truncated_frac"] == 0.25


def test_model_slug():
    assert report.model_slug("lightonai/GTE-ModernColBERT-v1") == "lightonai__GTE-ModernColBERT-v1"


def test_flat_token_store_matches_bruteforce_maxsim():
    from specter3.late_interaction.scoring import FlatTokenStore
    g = torch.Generator().manual_seed(0)
    docs = [torch.randn(n, 8, generator=g).half() for n in (3, 7, 1, 5, 4)]
    q = torch.randn(6, 8, generator=g)
    store = FlatTokenStore.build(docs, "cpu")
    cand = [4, 0, 2, 4]
    want = torch.stack([(q @ docs[i].float().T).max(1).values.sum() for i in cand])
    assert torch.allclose(store.maxsim(q, cand), want, atol=1e-4)


def test_query_length_flag():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_late_interaction as cli
    base = ["--model", "m", "--group", "asymmetric"]
    assert cli.parse_args(base).query_length is None
    assert cli.parse_args(base + ["--query-length", "512"]).query_length == 512
    assert cli.parse_args(base + ["--query-length", "native"]).query_length == "native"
    with pytest.raises(SystemExit):
        cli.parse_args(base + ["--query-length", "long"])
