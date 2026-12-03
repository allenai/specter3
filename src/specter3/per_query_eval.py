"""Eval evaluators with a shared, full-depth metric surface.

All three evaluators emit the SAME metrics and CSV layout so the WandB callback,
collation script and report code treat them identically. Metrics:

  - mrr        : mean reciprocal rank of the first relevant doc over ALL
                 candidates (no top-k cutoff).
  - mean_rank  : mean rank (1-indexed) of the first relevant doc over ALL
                 candidates (lower is better).
  - ndcg@k     : graded nDCG — gains are the candidate labels (binary labels
                 reduce to standard nDCG; graded scores >1, e.g. reviewer 1-5,
                 are used as-is).
  - map@k      : standard cutoff MAP.

`PerQueryRerankingEvaluator` ranks each query only against its own candidates
(scirepeval IREvaluator semantics — mesh/citation/etc.). `CorpusRetrievalEvaluator`
pools every distinct candidate across the split into one corpus and ranks each
query against the whole corpus (patenteb/statement/semcse). `ReviewerMatchEvaluator`
(list mode) scores each reviewer-profile candidate by a top-3 aggregate over
anchor x candidate paper pairwise sims and uses the graded labels for nDCG.
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Callable, Iterable

import numpy as np
import torch
from sentence_transformers.sentence_transformer.evaluation import RerankingEvaluator
from sentence_transformers.util import cos_sim

from specter3.instructions import format_query, format_doc

logger = logging.getLogger(__name__)

REVIEWER_PAPER_SEP = "\n\n---\n\n"  # reviewer profiles join their papers with this
REVIEWER_MAX_PAPERS = 20            # list mode: cap papers per anchor/candidate profile


def _encode_dedup(embed_inputs, model, texts, encode_fn_name, show_progress_bar):
    """Encode only the UNIQUE texts (per-query reranking repeats candidates across
    queries — e.g. citation), returning (embeddings_of_unique, {text: row}) so
    callers gather embeddings by text instead of re-encoding duplicates."""
    uniq = list(dict.fromkeys(texts))
    emb = embed_inputs(model, uniq, encode_fn_name=encode_fn_name, show_progress_bar=show_progress_bar)
    return emb, {t: i for i, t in enumerate(uniq)}


def _ordered_metric_keys(sf, ndcg_at_k, map_at_k, recall_at_k=()):
    keys = [f"{sf}_mrr", f"{sf}_mean_rank"]
    keys += [f"{sf}_ndcg@{k}" for k in ndcg_at_k]
    keys += [f"{sf}_map@{k}" for k in map_at_k]
    keys += [f"{sf}_recall@{k}" for k in recall_at_k]
    return keys


def _empty_out(ndcg_at_k, map_at_k, recall_at_k=()):
    return {
        "mrr": [],
        "mean_rank": [],
        "ndcg": {k: [] for k in ndcg_at_k},
        "map": {k: [] for k in map_at_k},
        "recall": {k: [] for k in recall_at_k},
    }


def _means(out, sf, ndcg_at_k, map_at_k, recall_at_k=(), idx=None):
    """Metric means over all queries, or over `idx` only (a tag subset).

    Every list in `out` is in sample order, so a subset is a plain index selection —
    no re-encoding and no second scoring pass."""
    pick = (lambda v: [v[i] for i in idx]) if idx is not None else (lambda v: v)
    m = {f"{sf}_mrr": float(np.mean(pick(out["mrr"]))),
         f"{sf}_mean_rank": float(np.mean(pick(out["mean_rank"])))}
    for k in ndcg_at_k:
        m[f"{sf}_ndcg@{k}"] = float(np.mean(pick(out["ndcg"][k])))
    for k in map_at_k:
        m[f"{sf}_map@{k}"] = float(np.mean(pick(out["map"][k])))
    for k in recall_at_k:
        m[f"{sf}_recall@{k}"] = float(np.mean(pick(out["recall"][k])))
    return m


def _first_relevant_rank(ranked):
    """1-indexed rank of the first relevant item in a full ranked relevance list,
    or len+1 if none are relevant (shouldn't happen — the positive is present)."""
    for r, rel in enumerate(ranked):
        if rel:
            return r + 1
    return len(ranked) + 1


def _graded_ndcg(ranked_gains, all_gains, k):
    """nDCG@k with graded (linear) gains. `ranked_gains` = candidate gains in the
    model's ranked order; `all_gains` = all candidate gains (for the ideal DCG).
    Reduces to binary nDCG when gains are 0/1."""
    dcg = sum(ranked_gains[i] / np.log2(i + 2) for i in range(min(k, len(ranked_gains))))
    ideal = sorted(all_gains, reverse=True)
    idcg = sum(ideal[i] / np.log2(i + 2) for i in range(min(k, len(ideal))))
    return dcg / idcg if idcg else 0.0


def _accumulate_map(out, ranked, n_rel, map_at_k):
    rl = len(ranked)
    for k in map_at_k:
        num_correct = 0
        sum_p = 0.0
        for i in range(min(k, rl)):
            if ranked[i]:
                num_correct += 1
                sum_p += num_correct / (i + 1)
        out["map"][k].append(sum_p / min(k, n_rel) if n_rel else 0.0)


def _accumulate_ranked_metrics(out, ranked, n_rel, ndcg_at_k, map_at_k, first_rank=None, recall_at_k=()):
    """Append one query's mrr / mean_rank / ndcg@k / map@k / recall@k into `out` from a
    binary relevance list `ranked` (descending score order). `first_rank`, if
    given, is the precomputed full-depth rank of the first relevant (the corpus
    evaluator passes a top-k `ranked` for ndcg/map but the true full rank here)."""
    fr = first_rank if first_rank is not None else _first_relevant_rank(ranked)
    out["mrr"].append(1.0 / fr)
    out["mean_rank"].append(float(fr))
    rl = len(ranked)
    for k in ndcg_at_k:
        dcg = sum(ranked[i] / np.log2(i + 2) for i in range(min(k, rl)))
        ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, n_rel)))
        out["ndcg"][k].append(dcg / ideal if ideal else 0.0)
    _accumulate_map(out, ranked, n_rel, map_at_k)
    for k in recall_at_k:
        out["recall"][k].append(sum(ranked[:k]) / n_rel if n_rel else 0.0)


def _write_uniform_csv(output_path, csv_file, headers, metric_keys, metrics, epoch, steps):
    os.makedirs(output_path, exist_ok=True)
    csv_path = os.path.join(output_path, csv_file)
    exists = os.path.isfile(csv_path)
    with open(csv_path, "a" if exists else "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(headers)
        w.writerow([epoch, steps] + [metrics[k] for k in metric_keys])


class PerQueryRerankingEvaluator(RerankingEvaluator):
    """Each query ranked only against its own positives + negatives."""

    csv_prefix = "PerQueryReranking"

    def __init__(
        self,
        samples: list[dict],
        *,
        name: str = "",
        ndcg_at_k: Iterable[int] = (1, 10, 100),
        map_at_k: Iterable[int] = (10, 100),
        recall_at_k: Iterable[int] = (1,),
        score_function_name: str = "cosine",
        write_csv: bool = True,
        similarity_fct: Callable = cos_sim,
        batch_size: int = 64,
        show_progress_bar: bool = False,
        use_batched_encoding: bool = True,
        truncate_dim: int | None = None,
        query_prompt: str | None = None,
        query_type: str | None = None,
        candidate_type: str | None = None,
        subset_name: str | None = None,
        subset_idx: list[int] | None = None,
    ):
        super().__init__(
            samples=samples,
            at_k=max(ndcg_at_k),
            name=name,
            write_csv=False,
            similarity_fct=similarity_fct,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            use_batched_encoding=use_batched_encoding,
            truncate_dim=truncate_dim,
        )
        self.ndcg_at_k = list(ndcg_at_k)
        self.map_at_k = list(map_at_k)
        self.recall_at_k = list(recall_at_k)
        self.score_function_name = score_function_name
        self.write_csv = write_csv
        self.query_prompt = query_prompt
        self.query_type = query_type
        self.candidate_type = candidate_type
        # Optional dataset-TAG subset: sample indices whose queries carry the tag. Its
        # metrics are emitted alongside the full set's under a `{subset_name}_` prefix,
        # aggregated from the same per-query scores. Never the primary metric, so it
        # stays out of checkpoint selection.
        self.subset_name = subset_name
        self.subset_idx = list(subset_idx) if subset_idx else None
        self.primary_metric = f"{score_function_name}_ndcg@{max(self.ndcg_at_k)}"
        self.csv_file = self.csv_prefix + (f"_{name}" if name else "") + "_results.csv"
        self.csv_headers = ["epoch", "steps"] + self._metric_keys()

    def _metric_keys(self) -> list[str]:
        keys = _ordered_metric_keys(self.score_function_name, self.ndcg_at_k, self.map_at_k,
                                    self.recall_at_k)
        if self.subset_idx:
            keys += [f"{self.subset_name}_{k}" for k in keys]
        return keys

    def __call__(self, model, output_path: str | None = None, epoch: int = -1, steps: int = -1) -> dict:
        out = self._compute_per_query_scores(model)
        sf = self.score_function_name
        metrics = _means(out, sf, self.ndcg_at_k, self.map_at_k, self.recall_at_k)
        ndcg_max = max(self.ndcg_at_k)
        logger.info("PerQueryRerankingEvaluator(%s): queries=%d  mrr=%.4f  mean_rank=%.2f  ndcg@%d=%.4f",
                    self.name, len(self.samples), metrics[f"{sf}_mrr"], metrics[f"{sf}_mean_rank"],
                    ndcg_max, metrics[f"{sf}_ndcg@{ndcg_max}"])
        if self.subset_idx:
            sub = _means(out, sf, self.ndcg_at_k, self.map_at_k, self.recall_at_k,
                         idx=self.subset_idx)
            metrics.update({f"{self.subset_name}_{k}": v for k, v in sub.items()})
            logger.info("  subset %s: queries=%d/%d  ndcg@%d=%.4f",
                        self.subset_name, len(self.subset_idx), len(self.samples),
                        ndcg_max, sub[f"{sf}_ndcg@{ndcg_max}"])
        if output_path and self.write_csv:
            _write_uniform_csv(output_path, self.csv_file, self.csv_headers,
                               self._metric_keys(), metrics, epoch, steps)
        metrics = self.prefix_name_to_metrics(metrics, self.name)
        self.store_metrics_in_model_card_data(model, metrics, epoch, steps)
        return metrics

    def _compute_per_query_scores(self, model) -> dict:
        q_texts = [format_query(self.query_prompt, self.query_type, s["query"]) for s in self.samples]
        q_emb, q_idx = _encode_dedup(self.embed_inputs, model, q_texts, "query", self.show_progress_bar)
        cand_texts = [format_doc(self.query_prompt, self.candidate_type, t)
                      for s in self.samples for t in (s["positive"] + s["negative"])]
        d_emb, d_idx = _encode_dedup(self.embed_inputs, model, cand_texts, "document", self.show_progress_bar)
        out = _empty_out(self.ndcg_at_k, self.map_at_k, self.recall_at_k)
        for qi, s in enumerate(self.samples):
            n_pos, n_neg = len(s["positive"]), len(s["negative"])
            qv = q_emb[q_idx[q_texts[qi]]]
            cand_emb = d_emb[[d_idx[format_doc(self.query_prompt, self.candidate_type, t)]
                              for t in (s["positive"] + s["negative"])]]
            sims = self.similarity_fct(qv, cand_emb)
            if sims.dim() > 1:
                sims = sims[0]
            order = torch.argsort(-sims).cpu().tolist()
            is_rel = [1] * n_pos + [0] * n_neg
            ranked = [is_rel[i] for i in order]  # full ranking over this query's candidates
            _accumulate_ranked_metrics(out, ranked, n_pos, self.ndcg_at_k, self.map_at_k, recall_at_k=self.recall_at_k)
        return out


class CorpusRetrievalEvaluator(RerankingEvaluator):
    """Each query ranked against the whole pooled split corpus (relevant = its positives)."""

    csv_prefix = "CorpusRetrieval"

    def __init__(self, queries: dict, corpus: dict, relevant_docs: dict, *,
                 name: str = "", ndcg_at_k: Iterable[int] = (1, 10, 100),
                 map_at_k: Iterable[int] = (10, 100), score_function_name: str = "cosine",
                 write_csv: bool = True, similarity_fct: Callable = cos_sim,
                 batch_size: int = 64, show_progress_bar: bool = False, query_batch: int = 256,
                 query_prompt: str | None = None, query_type: str | None = None,
                 candidate_type: str | None = None):
        super().__init__(
            samples=[{"query": "_", "positive": ["_"], "negative": ["_"]}],
            at_k=max(ndcg_at_k), name=name, write_csv=False, similarity_fct=similarity_fct,
            batch_size=batch_size, show_progress_bar=show_progress_bar,
        )
        self.query_prompt = query_prompt
        self.query_type = query_type
        self.candidate_type = candidate_type
        self.qids = list(queries.keys())
        self.query_texts = [queries[q] for q in self.qids]
        self.cids = list(corpus.keys())
        self.corpus_texts = [corpus[c] for c in self.cids]
        self._cid_to_idx = {c: i for i, c in enumerate(self.cids)}
        self.relevant_docs = relevant_docs
        self.ndcg_at_k = list(ndcg_at_k)
        self.map_at_k = list(map_at_k)
        self.score_function_name = score_function_name
        self.write_csv = write_csv
        self.query_batch = query_batch
        self.primary_metric = f"{score_function_name}_ndcg@{max(self.ndcg_at_k)}"
        self.csv_file = self.csv_prefix + (f"_{name}" if name else "") + "_results.csv"
        self.csv_headers = ["epoch", "steps"] + self._metric_keys()

    def _metric_keys(self) -> list[str]:
        return _ordered_metric_keys(self.score_function_name, self.ndcg_at_k, self.map_at_k)

    def __call__(self, model, output_path: str | None = None, epoch: int = -1, steps: int = -1) -> dict:
        q_emb = self.embed_inputs(model, [format_query(self.query_prompt, self.query_type, t) for t in self.query_texts],
                                  encode_fn_name="query", show_progress_bar=self.show_progress_bar)
        d_emb = self.embed_inputs(model, [format_doc(self.query_prompt, self.candidate_type, t) for t in self.corpus_texts],
                                  encode_fn_name="document", show_progress_bar=self.show_progress_bar)
        out = _empty_out(self.ndcg_at_k, self.map_at_k)
        C = d_emb.shape[0]
        topk = min(max(self.ndcg_at_k + self.map_at_k + [1]), C)
        for s in range(0, len(self.qids), self.query_batch):
            sims = self.similarity_fct(q_emb[s:s + self.query_batch], d_emb)  # [b, C]
            top_idx = torch.topk(sims, k=topk, dim=1).indices.cpu().tolist()
            for j in range(sims.shape[0]):
                qid = self.qids[s + j]
                rel = {self._cid_to_idx[d] for d in self.relevant_docs[qid] if d in self._cid_to_idx}
                if not rel:
                    continue
                best = sims[j, list(rel)].max()
                first_rank = int((sims[j] > best).sum().item()) + 1  # full-depth rank of best relevant
                ranked = [1 if idx in rel else 0 for idx in top_idx[j]]  # top-k relevance for ndcg/map
                _accumulate_ranked_metrics(out, ranked, len(rel), self.ndcg_at_k, self.map_at_k,
                                           first_rank=first_rank)
        sf = self.score_function_name
        metrics = _means(out, sf, self.ndcg_at_k, self.map_at_k)
        ndcg_max = max(self.ndcg_at_k)
        logger.info("CorpusRetrievalEvaluator(%s): queries=%d corpus=%d  mrr=%.4f  mean_rank=%.2f  ndcg@%d=%.4f",
                    self.name, len(self.qids), C, metrics[f"{sf}_mrr"], metrics[f"{sf}_mean_rank"],
                    ndcg_max, metrics[f"{sf}_ndcg@{ndcg_max}"])
        if output_path and self.write_csv:
            _write_uniform_csv(output_path, self.csv_file, self.csv_headers,
                               self._metric_keys(), metrics, epoch, steps)
        metrics = self.prefix_name_to_metrics(metrics, self.name)
        self.store_metrics_in_model_card_data(model, metrics, epoch, steps)
        return metrics


class ReviewerMatchEvaluator(PerQueryRerankingEvaluator):
    """List-mode (reviewer matching). Each candidate is a list of papers joined
    by `REVIEWER_PAPER_SEP`; its score vs the anchor (also possibly a list) is the
    top-3 weighted aggregate `s1 + s2/2 + s3/3` over ALL anchor-paper x
    candidate-paper pairwise sims (single<->single reduces to `s1`).

    nDCG uses the candidates' GRADED labels as gains (binary labels reduce to
    standard nDCG); mrr / mean_rank / map treat the top-labeled candidate(s) as
    the relevant one(s). Samples: [{query, candidates: [(text, label), ...]}].
    """

    csv_prefix = "ReviewerMatch"

    def __init__(self, samples, **kwargs):
        # parent (RerankingEvaluator) wants a positive/negative dummy; our real
        # samples carry graded labels, so set them after init.
        super().__init__([{"query": "_", "positive": ["_"], "negative": ["_"]}], **kwargs)
        self.samples = samples  # [{query, candidates: [(text, label)]}]

    @staticmethod
    def _papers(text):
        papers = [p for p in (text.split(REVIEWER_PAPER_SEP) if text else []) if p] or [text or ""]
        return papers[:REVIEWER_MAX_PAPERS]  # cap profile size

    def _compute_per_query_scores(self, model) -> dict:
        # per-sample formatted anchor papers (query side), and per-candidate (papers, label)
        sample_anchors = [[format_query(self.query_prompt, self.query_type, p) for p in self._papers(s["query"])]
                          for s in self.samples]
        sample_cands = [[([format_doc(self.query_prompt, self.candidate_type, p) for p in self._papers(t)],
                          float(lab) if lab is not None else 0.0)
                          for t, lab in s["candidates"]] for s in self.samples]
        # dedup-encode all anchor papers and all candidate papers once
        a_emb, a_idx = _encode_dedup(self.embed_inputs, model,
                                     [p for ap in sample_anchors for p in ap],
                                     "query", self.show_progress_bar)
        c_emb, c_idx = _encode_dedup(self.embed_inputs, model,
                                     [p for sc in sample_cands for papers, _ in sc for p in papers],
                                     "document", self.show_progress_bar)

        out = _empty_out(self.ndcg_at_k, self.map_at_k, self.recall_at_k)
        for qi in range(len(self.samples)):
            aemb = a_emb[[a_idx[p] for p in sample_anchors[qi]]]   # [n_anchor_papers, d]
            scores, gains = [], []
            for papers, label in sample_cands[qi]:
                cemb = c_emb[[c_idx[p] for p in papers]]
                sims = self.similarity_fct(aemb, cemb).flatten()  # all pairwise
                top = torch.sort(sims, descending=True).values[:3]
                agg = float(sum(top[k].item() / (k + 1) for k in range(top.shape[0])))  # s1 + s2/2 + s3/3
                scores.append(agg)
                gains.append(label)
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            ranked_gains = [gains[i] for i in order]
            for k in self.ndcg_at_k:
                out["ndcg"][k].append(_graded_ndcg(ranked_gains, gains, k))  # graded nDCG
            # binary relevance for mrr / mean_rank / map: the top-labeled candidate(s)
            top_lab = max(gains) if gains else 0.0
            ranked_rel = [1 if g == top_lab else 0 for g in ranked_gains]
            n_rel = sum(1 for g in gains if g == top_lab)
            out["mrr"].append(1.0 / _first_relevant_rank(ranked_rel))
            out["mean_rank"].append(float(_first_relevant_rank(ranked_rel)))
            _accumulate_map(out, ranked_rel, n_rel, self.map_at_k)
            for k in self.recall_at_k:
                out["recall"][k].append(sum(ranked_rel[:k]) / n_rel if n_rel else 0.0)
        return out
