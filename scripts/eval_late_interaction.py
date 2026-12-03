#!/usr/bin/env python3
"""Late-interaction (ColBERT-style) per-query rerank eval over the devfull4 dataset set.

Runs in .venv-colbert (scripts/setup_colbert_venv.sh). Samples are built as train.py's eval_only
path builds them (load_config + build_eval_data), plus the `data_overrides` in
dataset_groups.yaml (no per-anchor positive cap, so every row is scored as in devfull4); metrics
and CSV layout match PerQueryRerankingEvaluator with a `maxsim_` prefix.
Plan: plans/colbert-late-interaction-eval.plan.md.

Usage:
    .venv-colbert/bin/python scripts/eval_late_interaction.py --list-datasets
    .venv-colbert/bin/python scripts/eval_late_interaction.py \\
        --model lightonai/LateOn --group triplet [--max-anchors 50] [--wandb]
    .venv-colbert/bin/python scripts/eval_late_interaction.py \\
        --model lightonai/LateOn --group asymmetric --query-length 512   # -> ...__asymmetric__q512__<tag>
    .venv-colbert/bin/python scripts/eval_late_interaction.py \\
        --model answerdotai/answerai-colbert-small-v1 --datasets qasper_evidence_reranking_dev

Re-running with the same --output-dir/--run-tag resumes: datasets whose CSV exists are skipped.
"""
from __future__ import annotations

import argparse
import datetime
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import torch

from specter3.data_eval import build_eval_data, load_tag_query_ids
from specter3.late_interaction import report
from specter3.late_interaction.datasets import (
    COMPONENT_DIR, DEFAULT_GROUPS_CONFIG, DEFAULT_REGISTRY, DEFAULT_TRAIN_CONFIG, GROUPS,
    load_eval_config, load_groups_config, resolve_eval_datasets, tag_specs,
)
from specter3.late_interaction.scoring import (
    MAP_AT_K, NDCG_AT_K, RECALL_AT_K, CosineScorer, MaxSimScorer, resolve_device, score_samples,
)
from specter3.per_query_eval import _means

logger = logging.getLogger("specter3.late_interaction")


def _query_length(value: str) -> int | str:
    if value == "native":
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an int or 'native', got {value!r}") from None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", help="HF id or path (MultiVectorEncoder; a dense model with --score-fn cosine)")
    p.add_argument("--group", choices=GROUPS, help="dataset group (query length: triplet=512, asymmetric=native)")
    p.add_argument("--datasets", nargs="+", help="explicit registry names (each keeps its group's query length)")
    p.add_argument("--query-length", type=_query_length, default=None,
                   help="override every selected dataset's query length: an int or 'native' "
                        "(default: each group's length from the groups config). The run directory "
                        "gets a __q<length> suffix so both settings of a group can coexist")
    p.add_argument("--max-anchors", type=int, default=None,
                   help="cap anchors per dataset (sets data.default_eval_max_anchors, as train.py would)")
    p.add_argument("--batch-size", type=int, default=32, help="encode batch size")
    p.add_argument("--encode-chunk", type=int, default=2048,
                   help="texts per encode call before moving token embeddings to CPU (maxsim)")
    p.add_argument("--doc-max-length", type=int, default=4096, help="document token cap (model max, capped here)")
    p.add_argument("--prompts", action="store_true",
                   help="format queries/documents with the dataset's task instruction (specter3.instructions: "
                        "'Instruct: {prompt}\\nQuery: ' + query), on top of the model's own query/document prompts")
    p.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="run the checkpoint's own modeling code from the Hub (maxsim; needed by "
                        "jinaai/jina-colbert-v2)")
    p.add_argument("--score-fn", choices=("maxsim", "cosine"), default="maxsim",
                   help="cosine = dense SentenceTransformer, for cross-checking against the training evaluator")
    p.add_argument("--output-dir", default=str(COMPONENT_DIR / "outputs" / "late_interaction"))
    p.add_argument("--run-tag", default=datetime.date.today().strftime("%Y%m%d"),
                   help="suffix of the run directory; reuse it to resume a run on another day")
    p.add_argument("--config", default=str(DEFAULT_TRAIN_CONFIG), help="training config for data defaults")
    p.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="dataset registry file/dir")
    p.add_argument("--groups-config", default=str(DEFAULT_GROUPS_CONFIG))
    p.add_argument("--local-cache-dir", default=None, help="S3 cache dir (overrides data.local_cache_dir)")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="extra training-config overrides, e.g. data.default_eval_num_positives=25")
    p.add_argument("--wandb", action="store_true", help="log summary scalars to wandb (off by default)")
    p.add_argument("--list-datasets", action="store_true", help="print the resolved dataset groups and exit")
    args = p.parse_args(argv)
    if not args.list_datasets and not args.model:
        p.error("--model is required")
    if not args.list_datasets and not (args.group or args.datasets):
        p.error("pass --group and/or --datasets")
    return args


def _list_datasets(cfg, gcfg) -> None:
    for g in GROUPS:
        ds = resolve_eval_datasets(cfg, gcfg, group=g)
        logger.info("group %s (query_length=%s): %d datasets", g, gcfg.query_length[g], len(ds))
        for d in ds:
            logger.info("  %-60s task_shape=%s", d.spec.name, d.spec.task_shape)


def _init_wandb(cfg, run_name: str, meta: dict):
    import wandb
    return wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity or None, name=run_name,
                      group=f"late_interaction_eval_{datetime.date.today():%Y%m%d}",
                      tags=["late_interaction", meta["score_fn"]], config=meta)


def _wandb_metrics(dataset: str, metrics: dict, stats: dict) -> dict:
    # Same key shape as train.py eval_only: final_eval/<dataset>_<score_fn>_<metric>.
    out = {f"final_eval/{dataset}_{k}": v for k, v in metrics.items()}
    out[f"final_eval/{dataset}_query_truncated_frac"] = stats.get("query_truncated_frac")
    return out


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARN, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("specter3").setLevel(logging.INFO)

    gcfg = load_groups_config(args.groups_config)
    overrides = list(gcfg.get("data_overrides") or []) + list(args.override)
    if args.max_anchors is not None:
        overrides.append(f"data.default_eval_max_anchors={args.max_anchors}")
    if args.local_cache_dir:
        overrides.append(f"data.local_cache_dir={Path(args.local_cache_dir).resolve()}")
    selected = args.datasets or list(gcfg.source_groups)
    cfg = load_eval_config(args.config, registry=args.registry, selected=selected, overrides=overrides)

    if args.list_datasets:
        _list_datasets(cfg, gcfg)
        return

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    datasets = resolve_eval_datasets(cfg, gcfg, group=args.group, names=args.datasets)
    if args.query_length is not None:
        for d in datasets:
            d.query_length = args.query_length
    names = [d.spec.name for d in datasets]
    group_tag = args.group or "custom"
    if args.query_length is not None:
        group_tag += f"__q{args.query_length}"
    if args.prompts:
        group_tag += "__prompted"
    run_name = f"{report.model_slug(args.model)}__{args.score_fn}__{group_tag}__{args.run_tag}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    todo = [d for d in datasets if not report.is_done(run_dir, d.spec.name)]
    logger.info("run %s: %d datasets, %d already done, output %s", run_name, len(datasets),
                len(datasets) - len(todo), run_dir)

    device = resolve_device(args.device)
    t0 = time.time()
    if args.score_fn == "maxsim":
        scorer = MaxSimScorer(args.model, device, batch_size=args.batch_size,
                              doc_max_length=args.doc_max_length, encode_chunk=args.encode_chunk,
                              trust_remote_code=args.trust_remote_code)
    else:
        scorer = CosineScorer(args.model, device, batch_size=args.batch_size,
                              max_seq_length=args.doc_max_length)
    logger.info("loaded %s on %s in %.1fs", args.model, device, time.time() - t0)

    meta = {"model": args.model, "score_fn": args.score_fn, "group": group_tag, "run_name": run_name,
            "device": device, "batch_size": args.batch_size, "config": args.config,
            "registry": args.registry, "overrides": overrides, "prompts": bool(args.prompts), "seed": cfg.seed,
            "scorer": scorer.info(),
            "datasets_planned": {d.spec.name: {"group": d.group, "query_length": d.query_length}
                                 for d in datasets}}
    wb = _init_wandb(cfg, run_name, meta) if args.wandb else None
    if wb is not None:
        for d in datasets:  # a resumed run's new wandb run still carries the finished datasets
            if report.is_done(run_dir, d.spec.name):
                wb.summary.update(_wandb_metrics(d.spec.name,
                                                 report.read_dataset_metrics(run_dir, d.spec.name),
                                                 report.read_dataset_stats(run_dir, d.spec.name)))

    sf = scorer.score_function_name
    keys = report.metric_keys(sf, NDCG_AT_K, MAP_AT_K, RECALL_AT_K)
    for n, d in enumerate(todo, 1):
        name = d.spec.name
        logger.info("[%d/%d] %s (group=%s, query_length=%s)", n, len(todo), name, d.group, d.query_length)
        t_ds = time.time()
        _mode, samples, *_rest = build_eval_data([d.spec], data_cfg=cfg.data)[name]
        if not samples:
            logger.warning("[%s] no eval samples; skipping", name)
            continue
        # Tag subsets (registry tag + extra_tags), joined on query_id like the dense evaluator.
        subsets = {}
        for ts in tag_specs(d.spec, gcfg):
            keep = load_tag_query_ids(ts, effective_cache_dir=cfg.data.local_cache_dir)
            idx = [i for i, s in enumerate(samples) if s.get("query_id") in keep]
            if idx:
                subsets[ts.tag_name] = idx
            else:
                logger.warning("[%s] tag %s matched 0 of %d samples; not reported",
                               name, ts.tag_name, len(samples))
        t_load = time.time() - t_ds
        if args.prompts and d.spec.prompt:
            from specter3.instructions import format_doc, format_query
            sp = d.spec
            samples = [{**smp, "query": format_query(sp.prompt, sp.query_type, smp["query"]),
                        "positive": [format_doc(sp.prompt, sp.candidate_type, t) for t in smp["positive"]],
                        "negative": [format_doc(sp.prompt, sp.candidate_type, t) for t in smp["negative"]]}
                       for smp in samples]
            logger.info("[%s] --prompts: query = %r", name, samples[0]["query"][:160])
        elif args.prompts:
            logger.warning("[%s] --prompts given but the dataset has no prompt", name)
        cap = scorer.set_query_length(d.query_length)
        out, stats = score_samples(samples, scorer)
        metrics = _means(out, sf, NDCG_AT_K, MAP_AT_K, RECALL_AT_K)
        ds_keys = list(keys)
        for tag, idx in subsets.items():
            sub = _means(out, sf, NDCG_AT_K, MAP_AT_K, RECALL_AT_K, idx=idx)
            metrics.update({f"{tag}_{k}": v for k, v in sub.items()})
            ds_keys += [f"{tag}_{k}" for k in keys]
            stats[f"{tag}_n_samples"] = len(idx)
            logger.info("[%s] subset %s: %d/%d samples  %s_ndcg@10=%.4f", name, tag, len(idx),
                        len(samples), sf, sub[f"{sf}_ndcg@10"])
        stats.update({"group": d.group, "query_length": d.query_length, "query_cap_tokens": cap,
                      "seconds_load_samples": t_load, "seconds_total": time.time() - t_ds})
        report.write_dataset_result(run_dir, name, metrics, ds_keys, stats)
        report.write_summary(run_dir, run_name, meta, names)
        logger.info("[%s] queries=%d  %s_ndcg@10=%.4f  mrr=%.4f  truncated=%.1f%% (cap %d)  %.0fs",
                    name, stats["n_samples"], sf, metrics[f"{sf}_ndcg@10"], metrics[f"{sf}_mrr"],
                    100 * stats["query_truncated_frac"], cap, stats["seconds_total"])
        if wb is not None:
            wb.summary.update(_wandb_metrics(name, metrics, stats))
    path = report.write_summary(run_dir, run_name, meta, names)
    logger.info("done: summary %s (%.1f min)", path, (time.time() - t0) / 60)
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
