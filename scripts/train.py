#!/usr/bin/env python3
"""Contrastive training entrypoint.

Usage:
    python scripts/train.py configs/train/specter3-base.yaml [key=value ...]

Datasets are read from the folder the data release was downloaded to: set SPECTER3_DATA, or data.root=<folder>.
"""
from __future__ import annotations
import datetime
import json
import logging
import sys
import os
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

if "LOCAL_RANK" not in os.environ:   # not under torchrun: use one GPU (the trainer would otherwise wrap the model in DataParallel)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from accelerate import PartialState
from sentence_transformers.sentence_transformer import SentenceTransformer
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.training_args import (
    SentenceTransformerTrainingArguments,
    MultiDatasetBatchSamplers,
)
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer

from specter3.config import Config, LossConfig, ModelConfig, load_config
from specter3.data_train import build_train_datasets
from specter3.evaluators import build_eval_data, build_evaluator
from specter3.hooks import Specter3WandbCallback
from specter3.losses import HardNegInfoNCELoss
from specter3.preemption import PREEMPTED_EXIT_CODE, PreemptionHatch


def build_model(mc: ModelConfig) -> tuple[SentenceTransformer, dict]:
    attn_impl = "eager"
    if mc.use_flash_attention and torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except ImportError:
            pass
    model_kwargs = {}
    if attn_impl == "flash_attention_2":
        model_kwargs["attn_implementation"] = "flash_attention_2"
        model_kwargs["torch_dtype"] = torch.bfloat16
    config_kwargs = {"attention_dropout": mc.dropout} if mc.dropout is not None else {}
    model = SentenceTransformer(mc.name, model_kwargs=model_kwargs, config_kwargs=config_kwargs)
    model.max_seq_length = mc.max_seq_length
    # Clear any built-in default prompts (e.g. Qwen3-Embedding ships a default
    # query instruction) so prompting is fully explicit: setting-1 evals are
    # truly raw, and setting-2 applies only our per-dataset prompt (no nesting).
    model.prompts = {"query": "", "document": ""}
    model.default_prompt_name = None
    if mc.use_lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=mc.lora_r,
            lora_alpha=mc.lora_alpha,
            lora_dropout=mc.lora_dropout,
            bias=mc.lora_bias,
            target_modules=mc.lora_target_modules,
            modules_to_save=mc.lora_modules_to_save,
            use_rslora=mc.use_rslora,
            task_type="FEATURE_EXTRACTION",
        )
        # add_adapter injects LoRA in-place and (via peft) freezes all base params,
        # leaving only adapter weights trainable; it also activates the adapter.
        model.add_adapter(peft_config)
        # Frozen base embeddings would emit non-grad activations, breaking gradient
        # checkpointing's backward; this hook re-enables grad flow through them.
        model.transformers_model.enable_input_require_grads()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logging.getLogger("specter3").info(
            "[lora] use_rslora=%s r=%d alpha=%d targets=%s | trainable %d / %d params (%.3f%%)",
            mc.use_rslora, mc.lora_r, mc.lora_alpha, mc.lora_target_modules,
            trainable, total, 100 * trainable / max(total, 1),
        )
    return model, model_kwargs


def _uncached_gist_cls():
    """CachedGISTEmbedLoss without the gradient cache (gist_cached: false): ONE forward with gradients per text and a normal
    backward, through the SAME (specter3-patched) calculate_loss, so same-query masking / distillation / explicit-neg masking
    all apply. Holds the whole per-device batch's activations at once. Used to benchmark the cost of caching."""
    class UncachedGISTEmbedLoss(losses.CachedGISTEmbedLoss):
        def forward(self, sentence_features, labels=None):
            self._distill_labels = labels   # what the specter3 forward patch stashes for the distillation term
            sentence_features = list(sentence_features)
            self._sf_cols = {id(sf): i for i, sf in enumerate(sentence_features)}   # as the forward patch: column id of each feature dict
            from specter3.st_patches import quarto_weight
            self._quarto_wbar = quarto_weight(self, sentence_features[0]) if getattr(self, "spread_weight", 0.0) else 1.0
            self._t_reps, self._t_collect = {}, getattr(self, "emb_cfg", None) is not None   # as the forward patch: emb-distill teacher reps
            try:
                reps, reps_guided = [], []
                for sf in sentence_features:
                    mbs, gmbs = [], []
                    for reps_mb, reps_guided_mb, _ in self.embed_minibatch_iter(sentence_feature=sf, with_grad=True,
                                                                               copy_random_state=False):
                        mbs.append(reps_mb); gmbs.append(reps_guided_mb.detach())
                    reps.append(mbs); reps_guided.append(gmbs)
                return self.calculate_loss(reps, reps_guided, with_backward=False)
            finally:
                self._distill_labels = None
    return UncachedGISTEmbedLoss


def _build_gist_loss(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict):
    guide = SentenceTransformer(lc.gist_guide, model_kwargs=model_kwargs) if lc.gist_guide else model
    if guide is not model:
        # A separate guide is only ever run without gradients, but the sentence-transformers trainer puts EVERY requires_grad parameter
        # of the loss module into the optimizer. Plain AdamW skips them (no .grad ever), so no run changed; DeepSpeed ZeRO cannot map
        # them to the engine's model (KeyError in _create_param_mapping). Freeze it.
        guide.requires_grad_(False)
    cls = losses.CachedGISTEmbedLoss if getattr(lc, "gist_cached", True) else _uncached_gist_cls()
    loss = cls(
        model,
        guide=guide,
        temperature=lc.gist_temperature,
        mini_batch_size=lc.gist_mini_batch_size,
        margin=lc.gist_margin,
        margin_strategy=lc.gist_margin_strategy,
        contrast_anchors=lc.gist_contrast_anchors,
        contrast_positives=lc.gist_contrast_positives,
        gather_across_devices=True,
    )
    loss.mask_explicit_negs = lc.gist_mask_explicit_negs
    loss.distill_weight = lc.gist_distill_weight
    loss.distill_teacher_temp = lc.gist_distill_teacher_temp
    loss.distill_student_temp = lc.gist_distill_student_temp
    loss.mask_same_query = lc.gist_mask_same_query
    loss.spread_weight = lc.gist_spread_weight      # spread-out (GOR) regularizer weight; 0 = off
    loss.quarto_ref = lc.gist_quarto_ref            # QUARTO reference length r (None = fixed weight)
    loss.mrl_dims = lc.gist_mrl_dims                # Matryoshka dims (None = full only)
    loss.mrl_binary = lc.gist_mrl_binary            # binary QAT (straight-through sign) at every MRL dim
    if lc.emb_distill_teacher:
        _install_emb_distill(lc, loss, model, model_kwargs)
    return loss


_EMB_TEACHER = {}


def _install_emb_distill(lc: LossConfig, loss, model: SentenceTransformer, model_kwargs: dict):
    """Embedding distillation (loss.emb_distill_*): a frozen teacher embedder run online on the batch texts (st_patches.embed_minibatch,
    first, no-grad pass only) and the distillation term in calculate_loss. One teacher (and one projection) shared by every loss instance."""
    from specter3.instructions import DOC_EXTRA
    if lc.emb_distill_teacher not in _EMB_TEACHER:
        t = SentenceTransformer(lc.emb_distill_teacher, model_kwargs=model_kwargs)
        t.max_seq_length = model.max_seq_length
        t.prompts = {"query": "", "document": ""}; t.default_prompt_name = None
        t.requires_grad_(False); t.eval()
        proj = None
        if lc.emb_distill_mode == "cos_proj":
            d_s, d_t = model.get_embedding_dimension(), lc.emb_distill_teacher_dims or t.get_embedding_dimension()
            proj = torch.nn.Linear(d_s, d_t)        # jina-v5: student projection, random init, trained (unfrozen)
        _EMB_TEACHER[lc.emb_distill_teacher] = (t, proj)
    t, proj = _EMB_TEACHER[lc.emb_distill_teacher]
    assert lc.emb_distill_mode in ("mse", "cos_proj") and lc.emb_distill_columns in ("all", "query_pos")
    if lc.emb_distill_mode == "mse":
        assert model.get_embedding_dimension() == (lc.emb_distill_teacher_dims or t.get_embedding_dimension()), "mse distillation needs equal dims"
    loss.emb_teacher = t                            # submodules: moved to the device with the loss; the frozen teacher is not optimised
    loss.emb_proj = proj                            # trainable: in the optimizer via the loss module (grads averaged across ranks by EmbProjSync)
    loss.emb_cfg = dict(mode=lc.emb_distill_mode, weight=lc.emb_distill_weight, only=lc.emb_distill_only, columns=lc.emb_distill_columns,
                        dims=lc.emb_distill_teacher_dims, doc=(DOC_EXTRA, lc.emb_distill_teacher_doc_prompt), xnce=lc.emb_distill_xnce_weight)
    assert not lc.emb_distill_xnce_weight or (lc.emb_distill_columns == "all" and lc.emb_distill_mode == "mse"), "xnce: columns all, mse mode"
    assert not (lc.emb_distill_xnce_weight and lc.emb_distill_only), "xnce is an added term: emb_distill_only must be false"
    loss.tokenizer = model.tokenizer                # decode the student's tokens for the teacher


def _emb_proj_sync_callback():
    """Averages the jina-v5 projection's gradients across ranks before each optimizer step (it lives in the loss, outside the DDP-wrapped
    model, so DDP does not reduce it), and broadcasts rank 0's initial weights at train begin."""
    from transformers import TrainerCallback

    class EmbProjSync(TrainerCallback):
        def _params(self):
            return [p for _, proj in _EMB_TEACHER.values() if proj is not None for p in proj.parameters()]

        def on_train_begin(self, args, state, control, **kw):
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                for p in self._params():
                    torch.distributed.broadcast(p.data, 0)

        def on_pre_optimizer_step(self, args, state, control, **kw):
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                for p in self._params():
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)
    return EmbProjSync()


def build_loss(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict):
    """One loss instance shared by the training datasets."""
    if lc.name == "gist":
        from specter3.st_patches import patch_cached_gist_to_device, patch_cached_gist_mask_control
        patch_cached_gist_to_device()
        patch_cached_gist_mask_control()
        return _build_gist_loss(lc, model, model_kwargs)
    if lc.name == "hard_neg_infonce":
        return HardNegInfoNCELoss(model, scale=1.0 / lc.gist_temperature, loss_cfg=lc)
    raise ValueError(f"Unknown loss {lc.name!r}. Choose 'gist' or 'hard_neg_infonce'.")


def build_loss_dict(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict,
                    dataset_names: set[str], specs_by_name: dict) -> dict:
    """Build the {dataset_name: loss} mapping used by the trainer.

    Training datasets share one loss instance. With the GIST loss, in-batch negatives are a training-only device:
    each EVAL dataset is keyed to HardNegInfoNCELoss (each anchor against its own hard negatives, no guide, no
    in-batch negatives), so the dev loss is comparable across runs.
    """
    loss_fn = build_loss(lc, model, model_kwargs)
    if lc.name != "gist":
        return {name: loss_fn for name in dataset_names}
    eval_loss = HardNegInfoNCELoss(model, scale=1.0 / lc.gist_temperature, loss_cfg=lc)
    is_eval = lambda n: (getattr(specs_by_name.get(n), "split", "") or "").startswith(("dev", "test"))
    out = {name: (eval_loss if is_eval(name) else loss_fn) for name in dataset_names}
    align = [n for n in dataset_names if not is_eval(n) and getattr(specs_by_name.get(n), "self_align", False)]
    if align:
        # self_align datasets carry an extra anchor_doc column: their own loss instance (same model, same settings) adds the alignment term
        assert lc.self_align_weight > 0, "dataset self_align needs loss.self_align_weight > 0"
        al = build_loss(lc, model, model_kwargs)
        al.align_cfg = dict(weight=lc.self_align_weight, mode=lc.self_align_mode, stopgrad=lc.self_align_stopgrad)
        for n in align:
            out[n] = al
        logging.getLogger("specter3").info("self_align (w %.3g, %s, stopgrad %s) on: %s", lc.self_align_weight, lc.self_align_mode,
                                           lc.self_align_stopgrad, ", ".join(sorted(align)))
    return out


def build_training_args(cfg: Config, prompts, has_eval: bool = False, best_metric: str | None = None,
                        load_best: bool = False) -> SentenceTransformerTrainingArguments:
    tc, dc, wc = cfg.training, cfg.data, cfg.wandb
    if dc.multi_dataset_sampler == "proportional_rank_synced":
        # every rank on the same dataset each micro-step (per-task column counts with cross-device GIST gathers)
        from specter3.samplers import RankSyncedProportionalBatchSampler
        sampler = RankSyncedProportionalBatchSampler
    else:
        sampler = (
            MultiDatasetBatchSamplers.ROUND_ROBIN
            if dc.multi_dataset_sampler == "round_robin"
            else MultiDatasetBatchSamplers.PROPORTIONAL
        )
    return SentenceTransformerTrainingArguments(
        output_dir=tc.output_dir,
        max_steps=tc.max_steps,
        num_train_epochs=tc.num_epochs,
        per_device_train_batch_size=tc.batch_size,
        per_device_eval_batch_size=tc.eval_batch_size,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        gradient_checkpointing=tc.gradient_checkpointing,
        weight_decay=tc.weight_decay,
        max_grad_norm=tc.max_grad_norm,
        lr_scheduler_type=tc.lr_scheduler_type,
        learning_rate=tc.learning_rate,
        warmup_steps=tc.warmup_steps,
        fp16=tc.fp16 and torch.cuda.is_available(),
        bf16=tc.bf16 and torch.cuda.is_available(),
        logging_steps=tc.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=tc.eval_steps if has_eval else None,
        eval_on_start=tc.eval_on_start and has_eval,
        save_strategy=tc.save_strategy,
        save_steps=tc.save_steps,
        metric_for_best_model=best_metric if load_best else None,
        load_best_model_at_end=load_best,
        deepspeed=tc.deepspeed_config,
        seed=cfg.seed,
        # Always "none": Specter3WandbCallback (a WandbCallback subclass) is added
        # explicitly via callbacks= and does all wandb logging itself. Setting
        # report_to="wandb" would add a SECOND, stock WandbCallback, double-logging
        # every train/eval metric (each optimizer step commits twice, so wandb's
        # _step axis advances ~2x per global_step). report_to only registers that
        # callback class — it gates nothing our callback relies on — so "none" here
        # is a pure dedupe with no loss of logging.
        report_to="none",
        run_name=wc.run_name or None,
        multi_dataset_batch_sampler=sampler,
        prompts=prompts,
        dataloader_drop_last=True,
        dataloader_num_workers=tc.dataloader_num_workers,
        ddp_find_unused_parameters=False
    )


def run_interleaved_eval(model, eval_specs, dc, tc, wc, metric_prefix: str = "",
                         wandb_to_summary: bool = False) -> dict:
    """Load and evaluate one dataset at a time to avoid holding all eval samples
    in memory simultaneously. Prints/logs metrics on the main process.

    metric_prefix: if set, metric keys are namespaced as "{prefix}/{key}" and CSVs
      are written to output_dir/{prefix}/ so a second eval pass (e.g. final eval)
      doesn't clobber the in-training eval CSVs or collide on wandb keys.
    wandb_to_summary: log to wandb.run.summary (single scalars, off the step
      timeline) instead of wandb.log — avoids fighting the trainer's step counter
      when evaluating after training has finished.
    """
    eval_subdir = metric_prefix or "eval"
    all_metrics: dict = {}
    for spec in eval_specs:
        # Rank 0 first, then the other ranks; every rank builds its own in-memory copy for the collective encode below.
        with PartialState(timeout=datetime.timedelta(hours=float(os.environ.get("SPECTER3_INIT_TIMEOUT_H", "1")))).main_process_first():
            eval_data_ir = build_eval_data([spec])
        evaluator = build_evaluator(eval_data_ir, eval_batch_size=tc.eval_batch_size,
                                    use_prompts=tc.eval_with_prompts, metric_for_best_model=tc.metric_for_best_model)
        if evaluator is None:
            continue
        metrics = evaluator(model, output_path=os.path.join(tc.output_dir, eval_subdir))
        if metric_prefix:
            metrics = {f"{metric_prefix}/{k}": v for k, v in metrics.items()}
        all_metrics.update(metrics)
        if PartialState().is_main_process:
            print(json.dumps(metrics, indent=2, default=str))
            if wc.enabled:
                import wandb
                if wandb_to_summary:
                    if wandb.run is not None:
                        wandb.run.summary.update(metrics)
                else:
                    wandb.log(metrics)
    return all_metrics


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: train.py <config.yaml> [extra_config.yaml ...] [key=value ...]")
        sys.exit(1)
    logging.basicConfig(level=logging.WARN, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("specter3").setLevel(logging.INFO)

    # Leading .yaml args (no '=') are config files merged in order; rest are overrides.
    yaml_paths, overrides = [], []
    for a in sys.argv[1:]:
        if not overrides and a.endswith(".yaml") and "=" not in a:
            yaml_paths.append(a)
        else:
            overrides.append(a)

    cfg = load_config(yaml_paths if len(yaml_paths) > 1 else yaml_paths[0], overrides=overrides or None)
    tc = cfg.training
    import specter3.instructions as _instr
    _instr.DOC_EXTRA = getattr(cfg.model, "doc_prompt", "") or ""   # model-specific document prompt (e.g. Octen's " "), set before any formatting
    if _instr.DOC_EXTRA: logging.getLogger("specter3").info("document prompt %r prepended to every document", _instr.DOC_EXTRA)
    dc = cfg.data
    wc = cfg.wandb
    from specter3.paths import set_data_root
    set_data_root(dc.root)

    import random
    import numpy as np
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if wc.enabled:
        os.environ["WANDB_PROJECT"] = wc.project
        if wc.entity:
            os.environ["WANDB_ENTITY"] = wc.entity
        if wc.run_group:
            os.environ["WANDB_RUN_GROUP"] = wc.run_group
        os.environ["WANDB_LOG_MODEL"] = "false"

        if tc.eval_only:
            # Must open wandb before any GPU work so the stats poller captures
            # memory and utilization during the encode loop. The callback's
            # setup() sees run is not None and skips re-init.
            import wandb
            wandb.init(
                project=wc.project,
                entity=wc.entity or None,
                name=wc.run_name or None,
                group=wc.run_group or None,
                tags=list(wc.run_tags) or None,
            )
            # The Trainer (and thus the callback's setup()) never runs in
            # eval_only, so log the config here to keep it filterable.
            wandb.config.update({"cfg": asdict(cfg)}, allow_val_change=True)

    callbacks = [Specter3WandbCallback(cfg)] if wc.enabled else []
    hatch = PreemptionHatch()  # SIGTERM: checkpoint at the next step boundary and exit 143 (see specter3.preemption)
    callbacks.append(hatch)

    model, model_kwargs = build_model(cfg.model)

    eval_specs = [d for d in dc.datasets if d.split.startswith("dev") or d.split.startswith("test")]

    if tc.eval_only:
        # Always write metrics as summary scalars (no step timeline for a one-off
        # eval). 
        run_interleaved_eval(model, eval_specs, dc, tc, wc,
                             metric_prefix="final_eval",
                             wandb_to_summary=True)
        return

    eval_data_ir = build_eval_data(eval_specs)
    evaluator = build_evaluator(eval_data_ir, eval_batch_size=tc.eval_batch_size,
                                use_prompts=tc.eval_with_prompts, hatch=hatch)

    if cfg.loss.gist_mask_same_query:
        # same-query in-batch masking needs every training row to carry its query-group id (prepended to `label`)
        for d in dc.datasets:
            if d.split == "train":
                d.query_group_label = True
    with PartialState(timeout=datetime.timedelta(hours=float(os.environ.get("SPECTER3_INIT_TIMEOUT_H", "1")))).main_process_first():
        train_dataset_dict = build_train_datasets(
            [d for d in dc.datasets if d.split == "train"],
            data_cfg=dc,
            global_seed=cfg.seed,
        )
        eval_dataset_dict = build_train_datasets(eval_specs, data_cfg=dc, global_seed=cfg.seed, is_eval=True)

    # Instruction/prompt formatting is expressed as Sentence-Transformers per-column
    # prompt strings (ST does `prompt + text`), so training reproduces exactly what
    # the eval path formats via specter3.instructions (single source of truth).
    # anchor -> query prefix; positive/negative_* -> doc prefix.
    prompts = None
    if tc.train_with_prompts:
        from specter3.instructions import query_prefix, doc_prefix
        per_dataset = {}
        from specter3.instructions import DOC_EXTRA
        for spec in dc.datasets:
            if not spec.prompt:
                if spec.anchor_as_doc and DOC_EXTRA:   # symmetric task in document format: every column a document
                    per_dataset[spec.name] = {c: DOC_EXTRA for c in ["anchor", "positive"] + [f"negative_{i}" for i in range(1, spec.num_negatives + 1)]
                                              + (["anchor_doc"] if spec.self_align else [])}
                continue
            cols = {"anchor": query_prefix(spec.prompt, spec.query_type)}
            dp = doc_prefix(spec.prompt, spec.candidate_type)
            if dp:  # only prompt doc columns when the task defines a candidate TYPE
                cols["positive"] = dp
                for i in range(1, spec.num_negatives + 1):
                    cols[f"negative_{i}"] = dp
            if spec.self_align and DOC_EXTRA:   # the anchor as a document (no task prefix: one format for every stored document)
                cols["anchor_doc"] = DOC_EXTRA
            per_dataset[spec.name] = cols
        if per_dataset:
            prompts = per_dataset

    specs_by_name = {spec.name: spec for spec in dc.datasets}
    loss_dict = build_loss_dict(cfg.loss, model, model_kwargs,
                               set(train_dataset_dict) | set(eval_dataset_dict), specs_by_name)
    logging.getLogger("specter3").info("loss per dataset: " + ", ".join(
        f"{n}={type(l).__name__}" for n, l in sorted(loss_dict.items())))

    has_eval = bool(eval_specs)
    # With save_strategy="best" the trainer keeps the best checkpoint; restore it
    # in-memory at end of training so the model exported to output_dir
    # (save_pretrained below) is the best, not the last, step.
    load_best = tc.save_strategy == "best"
    # Always select on the mean-of-ndcg@10 (sequential_score); for a single dev
    # set the mean degenerates to that dataset's own ndcg@10.
    best_metric = "sequential_score" if eval_specs else None
    args_train = build_training_args(cfg, prompts, has_eval=has_eval,
                                     best_metric=best_metric,
                                     load_best=load_best)

    if cfg.loss.emb_distill_teacher and cfg.loss.emb_distill_mode == "cos_proj":
        callbacks = callbacks + [_emb_proj_sync_callback()]
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args_train,
        train_dataset=train_dataset_dict,
        eval_dataset=eval_dataset_dict if eval_dataset_dict else None,
        loss=loss_dict,
        evaluator=evaluator,
        callbacks=callbacks,
    )

    resume = tc.resume_from_checkpoint or False
    trainer.train(resume_from_checkpoint=resume)
    if hatch.preempted:  # mid-run model: leave output_dir to the resumed run's final save
        logging.getLogger("specter3").warning("[preemption] checkpointed; exiting %d", PREEMPTED_EXIT_CODE)
        sys.exit(PREEMPTED_EXIT_CODE)
    if tc.save_strategy != "no":
        model.save_pretrained(args_train.output_dir)


if __name__ == "__main__":
    main()
