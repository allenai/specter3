"""In-training evaluation: load each dev set's samples and build the evaluator the trainer runs at eval steps."""
from __future__ import annotations

import logging
import os

from sentence_transformers.sentence_transformer.evaluation import SequentialEvaluator

from specter3.paths import resolve
from specter3.data_eval import eval_samples_list_level, eval_samples_rerank
from specter3.per_query_eval import PerQueryRerankingEvaluator, ReviewerMatchEvaluator
from specter3.preemption import PreemptibleSequentialEvaluator, PreemptionHatch

logger = logging.getLogger(__name__)


def build_eval_data(specs: list) -> dict:
    """{name: (eval_mode, samples, prompt, query_type, candidate_type)} for the in-training evaluators.

    eval_mode "per_query" ranks each query against its own candidates; "list" is set-to-set matching
    (reviewer matching, author disambiguation).
    """
    results: dict = {}
    for spec in specs:
        if not os.path.exists(resolve(spec.path)):
            logger.warning("[%s] skipped: %s is not in the data folder", spec.name, spec.path)
            continue
        mode = getattr(spec, "eval_mode", "per_query")
        prompt = spec.prompt
        qtype = getattr(spec, "query_type", None)
        dtype = getattr(spec, "candidate_type", None)
        if mode == "list":
            data = eval_samples_list_level(spec, max_groups=spec.max_anchors)
        else:
            data = eval_samples_rerank(spec, max_groups=spec.max_anchors)
        results[spec.name] = (mode, data, prompt, qtype, dtype)
    return results


def build_evaluator(eval_data: dict, eval_batch_size: int = 32,
                    use_prompts: bool = False, metric_for_best_model = "cosine_ndcg@10",
                    hatch: PreemptionHatch | None = None) -> SequentialEvaluator | None:
    if not eval_data:
        return None
    evaluators = []
    for name, (mode, data, prompt, qtype, dtype) in eval_data.items():
        # Canonical metric set across all datasets: mrr (full-depth), mean_rank
        # (full-depth, first relevant), ndcg@{1,10,100} (graded), map@{10,100}.
        # Setting-2: format the query/doc sides via specter3.instructions (same
        # single source of truth as training). `prompt` gates both sides.
        common = dict(
            name=name,
            batch_size=eval_batch_size,
            show_progress_bar=False,
            ndcg_at_k=[1, 10, 100],
            map_at_k=[10, 100],
            write_csv=True,
            query_prompt=prompt if use_prompts else None,
            query_type=qtype if use_prompts else None,
            candidate_type=dtype if use_prompts else None,
        )
        if mode == "list":
            ev = ReviewerMatchEvaluator(samples=data, **common)
        else:
            ev = PerQueryRerankingEvaluator(samples=data, **common)
        # Select/report on ndcg@10, not the evaluators' max-k default (ndcg@100).
        ev.primary_metric = metric_for_best_model
        evaluators.append(ev)
    # sequential_score = simple mean of each dataset's ndcg@10 (not the default
    # last-evaluator score), so checkpoint selection reflects all dev sets. Always
    # wrapped, even for one dataset, where the mean degenerates to its ndcg@10.
    if hatch is not None:  # stops between dev sets on preemption (a full pass is ~5 min, the whole grace period)
        return PreemptibleSequentialEvaluator(evaluators, hatch, main_score_function=lambda s: sum(s) / len(s))
    return SequentialEvaluator(evaluators, main_score_function=lambda s: sum(s) / len(s))
