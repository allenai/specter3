#!/usr/bin/env python3
"""Contrastive training entrypoint.

Usage:
    python scripts/train.py configs/base.yaml [key=value ...]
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

from dotenv import load_dotenv
load_dotenv()

import torch
from accelerate import PartialState
from sentence_transformers.sentence_transformer import SentenceTransformer
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.training_args import (
    SentenceTransformerTrainingArguments,
    MultiDatasetBatchSamplers,
)
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.evaluation import (
    InformationRetrievalEvaluator,
    SequentialEvaluator,
)

from specter3.config import Config, LossConfig, ModelConfig, load_config
from specter3.data_train import build_train_datasets
from specter3.hooks import Specter3WandbCallback
from specter3.losses import HardNegInfoNCELoss
from specter3.preemption import PREEMPTED_EXIT_CODE, PreemptibleSequentialEvaluator, PreemptionHatch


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
            self._sf_cols = {id(sf): i for i, sf in enumerate(sentence_features)}   # as the forward patch: column ids for the guide-format swap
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
                loss = self.calculate_loss(reps, reps_guided, with_backward=False)
                if getattr(self, "joint", None) is not None:          # loss.joint_model: joint training with a second embedder
                    from specter3.st_patches import joint_terms
                    loss = loss + joint_terms(self, sentence_features, reps, reps_guided)
                return loss
            finally:
                self._distill_labels = None
    return UncachedGISTEmbedLoss


def _build_gist_loss(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict, guide=None):
    if guide is None:
        guide = SentenceTransformer(lc.gist_guide, model_kwargs=model_kwargs) if lc.gist_guide else model
    if guide is not model:
        # A separate guide is only ever run without gradients, but the sentence-transformers trainer puts EVERY requires_grad parameter
        # of the loss module into the optimizer. Plain AdamW skips them (no .grad ever), so no run changed; DeepSpeed ZeRO cannot map
        # them to the engine's model (KeyError in _create_param_mapping). Freeze it (2026-10-27, Octen-4B ZeRO-2 runs).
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
        gather_across_devices=not bool(lc.gist_filter_guide_dir)  # filter guide = single-GPU, texts local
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
    if lc.joint_model:
        _install_joint(lc, loss, model, model_kwargs)
    return loss


_JOINT = {}


def _patch_st_module_save():
    """Sentence-Transformers modules with their own weights (Dense, ...) save via safetensors' save_model, which refuses tensors that are views
    into a larger buffer: under DeepSpeed ZeRO parameters are such views, so the step-250 checkpoint of the joint run crashed on the 0.6B's
    rotation Dense (2026-11-03). Save a cloned, contiguous copy instead (what transformers' own save_pretrained effectively does)."""
    from sentence_transformers.base.modules import module as _stm
    if getattr(_stm.Module.save_torch_weights, "_specter3_clone", False):
        return
    from safetensors.torch import save_file

    def save_torch_weights(self, output_path, safe_serialization=True):
        sd = {k: v.detach().clone().contiguous().cpu() for k, v in self.state_dict().items()}
        if safe_serialization:
            save_file(sd, os.path.join(output_path, "model.safetensors"), metadata={"format": "pt"})
        else:
            torch.save(sd, os.path.join(output_path, "pytorch_model.bin"))
    save_torch_weights._specter3_clone = True
    _stm.Module.save_torch_weights = save_torch_weights


_patch_st_module_save()


def _install_joint(lc: LossConfig, loss, model: SentenceTransformer, model_kwargs: dict):
    """loss.joint_model (2026-11-03): load the second embedder (trainable, gradient checkpointing) and register it as a submodule of the main
    model's first module, so the trainer / DeepSpeed engine optimises it together with the main model (the main model's saved checkpoint
    still holds only its own weights: Transformer.save writes its auto_model). The loss gets a plain (non-module) reference."""
    from specter3.instructions import DOC_EXTRA
    assert not getattr(lc, "gist_cached", True), "joint training needs loss.gist_cached: false"
    if lc.joint_model not in _JOINT:
        jm = SentenceTransformer(lc.joint_model, model_kwargs=model_kwargs)
        jm.max_seq_length = model.max_seq_length
        jm.prompts = {"query": "", "document": ""}; jm.default_prompt_name = None
        jm.requires_grad_(True)
        jm[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model[0].joint_model = jm
        assert jm.get_embedding_dimension() >= lc.joint_dims == model.get_embedding_dimension(), "joint_dims must equal the main model's dim"
        _JOINT[lc.joint_model] = jm
        logging.getLogger("specter3").info("[joint] %s attached: %.2fB params, shared space = first %d dims", lc.joint_model,
                                           sum(p.numel() for p in jm.parameters()) / 1e9, lc.joint_dims)
    loss.__dict__["joint"] = dict(model=_JOINT[lc.joint_model], dims=lc.joint_dims, mrl_dims=lc.joint_mrl_dims, doc=(DOC_EXTRA, lc.joint_doc_prompt),
                                  w_rank=lc.joint_rank_weight, w_x=lc.joint_xnce_weight, w_mse=lc.joint_mse_weight, tokenizer=model.tokenizer)


def _joint_save_callback():
    """Saves the jointly trained model (rank 0) to <checkpoint>/joint_model at every checkpoint."""
    from transformers import TrainerCallback

    class JointSave(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            if (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0) and _JOINT:
                out = os.path.join(args.output_dir, f"checkpoint-{state.global_step}", "joint_model")
                next(iter(_JOINT.values())).save(out)
                logging.getLogger("specter3").info("[joint] saved the joint model to %s", out)
    return JointSave()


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
    if lc.emb_distill_xnce_weight and lc.emb_distill_only:
        assert lc.emb_distill_weight > 0, "xnce alone (no mse) is untested" 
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


def _filter_install_params(lc: LossConfig, spec, train_with_prompts: bool):
    """Per-dataset filter setting/threshold/shape + the anchor/candidate prompt strips, shared by
    the gist and lsepair filter installers. The filter is fed RAW query/pos/candidate, so the strips
    (derived from THIS dataset's prompt/TYPE via the same formatter that builds the training prompts,
    single source of truth) remove whatever instruction prefixes training prepends. Falls back to the
    legacy explicit gist_filter_prompt_strip when not training with prompts."""
    from specter3.instructions import query_prefix, doc_prefix
    setting = (spec.dataset_setting if spec else None) or lc.gist_filter_setting
    threshold = (spec.filter_threshold if spec else None)
    if threshold is None:
        threshold = lc.gist_filter_threshold
    task_shape = (spec.task_shape if spec else None) or lc.gist_filter_task_shape
    candidate_strip = None
    if train_with_prompts and spec:
        prompt_strip = query_prefix(spec.prompt, spec.query_type) or None
        candidate_strip = doc_prefix(spec.prompt, spec.candidate_type) or None
    else:
        prompt_strip = (spec.prompt if spec else None) or lc.gist_filter_prompt_strip
    return setting, threshold, task_shape, prompt_strip, candidate_strip


def build_loss(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict,
               train_specs: list | None = None, train_with_prompts: bool = False):
    """Single shared loss for objectives that don't carry per-dataset filter config. Filter-guide
    GIST and LSEPair are built PER-DATASET in build_loss_dict (each with its own dataset_setting/
    prompt/threshold/shape), so they never come through here."""
    if lc.name == "mnrl":
        return losses.MultipleNegativesRankingLoss(model, scale=1/lc.gist_temperature, gather_across_devices=True)
    if lc.name == "triplet":
        return losses.TripletLoss(model, triplet_margin=lc.triplet_margin)
    if lc.name == "gist":
        from specter3.st_patches import patch_cached_gist_to_device, patch_cached_gist_mask_control
        from specter3.hooks import enable_scores_sniffing
        patch_cached_gist_to_device()
        patch_cached_gist_mask_control()
        if lc.log_loss_diagnostics:
            enable_scores_sniffing()
        return _build_gist_loss(lc, model, model_kwargs)
    if lc.name == "hard_neg_infonce":
        return HardNegInfoNCELoss(model, scale=1.0 / lc.gist_temperature, loss_cfg=lc)
    raise ValueError(f"Unknown loss for shared build: {lc.name!r}. Choose 'mnrl', 'triplet', "
                     f"'gist' (no filter), or 'hard_neg_infonce'. Filter-guide gist and lsepair "
                     f"are built per-dataset in build_loss_dict.")


def _guide_format_loss_dict(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict, dataset_names: set[str],
                            specs_by_name: dict, train_with_prompts: bool) -> dict:
    """Plain GIST whose GUIDE sees each training dataset in the reference recipe's prompt format (loss.gist_guide_prompts_from),
    while the student trains on its own: one GIST loss per training dataset (sharing the model and one guide), each holding
    (student prefix, guide prefix) for its query and doc columns, exactly as the training prompts are built (anchor ->
    query_prefix, positive/negatives -> doc_prefix, only when the dataset has a prompt). Eval datasets: HardNegInfoNCE, as
    for plain gist. Same frozen guide + same batches + same guide input => the reference run's masks."""
    from specter3.instructions import query_prefix, doc_prefix
    from specter3.st_patches import patch_cached_gist_to_device, patch_cached_gist_mask_control
    from specter3.hooks import enable_scores_sniffing
    patch_cached_gist_to_device()
    patch_cached_gist_mask_control()
    if lc.log_loss_diagnostics:
        enable_scores_sniffing()
    ref_cfg = ref = None
    if lc.gist_guide_prompts_from:
        ref_path = Path(lc.gist_guide_prompts_from)
        if not ref_path.is_absolute():
            ref_path = Path(__file__).parent.parent / "configs" / ref_path
        ref_cfg = load_config(str(ref_path))
        ref = {d.name: d for d in ref_cfg.data.datasets}

    def prefixes(spec, prompted):
        if not (prompted and spec.prompt):
            return "", ""
        return query_prefix(spec.prompt, spec.query_type), doc_prefix(spec.prompt, spec.candidate_type)

    cache = None
    if lc.gist_guide_cache:                   # precomputed guide embeddings: no guide model is loaded
        from specter3.guide_cache import GuideCache
        cache = GuideCache(lc.gist_guide_cache)
        assert ref is None, "gist_guide_cache and gist_guide_prompts_from are exclusive"
    guide = SentenceTransformer(lc.gist_guide, model_kwargs=model_kwargs) if (lc.gist_guide and cache is None) else model
    if ref is not None:
        guide.max_seq_length = model.max_seq_length   # the guide saw the student's tokens (truncated at this length) in the reference run
    eval_loss = HardNegInfoNCELoss(model, scale=1.0 / lc.gist_temperature, loss_cfg=lc)
    log = logging.getLogger("specter3")
    loss_dict = {}
    for name in sorted(dataset_names):
        spec = specs_by_name.get(name)
        if (getattr(spec, "split", "") or "").startswith(("dev", "test")):
            loss_dict[name] = eval_loss
            continue
        loss = _build_gist_loss(lc, model, model_kwargs, guide=guide)
        if getattr(spec, "gist_margin", None) is not None:
            loss.margin = float(spec.gist_margin)       # per-dataset false-negative margin (DatasetConfig.gist_margin)
        log.info("[gist] %s: margin %+.3f", name, loss.margin)
        if cache is not None:
            loss._guide_cache = cache; loss.tokenizer = model.tokenizer
        if ref is not None:
            if name not in ref:
                raise ValueError(f"gist_guide_prompts_from: training dataset {name!r} is not in {lc.gist_guide_prompts_from}")
            (sq, sd), (gq, gd) = prefixes(spec, train_with_prompts), prefixes(ref[name], ref_cfg.training.train_with_prompts)
            loss.tokenizer = model.tokenizer              # decode the student's tokens (upstream sets it only when must_retokenize)
            loss._guide_fmt = {"name": name, "query": (sq, gq), "doc": (sd, gd), "logged": {}}
            log.info("[guide-format] %s: query %s, doc %s", name, "same" if sq == gq else f"{sq[:40]!r} -> {gq[:40]!r}",
                     "same" if sd == gd else f"{sd[:40]!r} -> {gd[:40]!r}")
        loss_dict[name] = loss
    return loss_dict


def build_loss_dict(lc: LossConfig, model: SentenceTransformer, model_kwargs: dict,
                    dataset_names: set[str], specs_by_name: dict,
                    train_with_prompts: bool = False) -> dict:
    """Build the {dataset_name: loss} mapping used by the trainer.

    For objectives that carry a per-dataset ModernBERT filter (gist WITH a filter guide, or
    LSEPair), each TRAIN dataset gets its OWN loss instance (sharing the underlying model/guide/
    filter model), installed with THAT dataset's own dataset_setting, prompt (prompt_strip),
    filter_threshold, and task_shape from the registry — so one run can mix datasets from
    different filter `setting`s (paper/quote/statement), each with its own threshold/prompt/shape.
    Each EVAL dataset is keyed to HardNegInfoNCELoss (own-hard-neg InfoNCE, no filter, no
    cross-query in-batch): the filter/in-batch cost belongs in training, and this gives InfoNCE
    and LSEPair one comparable dev-loss without either training loss needing an eval branch.

    Objectives without per-dataset filter config (mnrl/triplet/plain gist/hard_neg_infonce) keep a
    single shared instance across datasets, as before.
    """
    uses_filter = bool(lc.gist_filter_guide_dir)
    per_margin = any(getattr(specs_by_name.get(n), "gist_margin", None) is not None for n in dataset_names)
    if lc.name == "gist" and not uses_filter and (lc.gist_guide_prompts_from or per_margin or lc.gist_guide_cache):
        return _guide_format_loss_dict(lc, model, model_kwargs, dataset_names, specs_by_name, train_with_prompts)
    per_dataset = (lc.name == "gist" and uses_filter) or lc.name == "lsepair"
    if not per_dataset:
        loss_fn = build_loss(lc, model, model_kwargs,
                             train_specs=list(specs_by_name.values()), train_with_prompts=train_with_prompts)
        if lc.name != "gist":
            return {name: loss_fn for name in dataset_names}
        # Plain gist: in-batch negatives are a training-only device. Eval datasets get the own-hard-neg
        # InfoNCE (no guide, no in-batch), same as the filter-guide/LSEPair branch below, so the dev loss
        # is over each anchor's assigned hard negatives only and comparable to hard_neg_infonce runs.
        eval_loss = HardNegInfoNCELoss(model, scale=1.0 / lc.gist_temperature, loss_cfg=lc)
        is_eval = lambda n: (getattr(specs_by_name.get(n), "split", "") or "").startswith(("dev", "test"))
        out = {name: (eval_loss if is_eval(name) else loss_fn) for name in dataset_names}
        align = [n for n in dataset_names if not is_eval(n) and getattr(specs_by_name.get(n), "self_align", False)]
        if align:
            # self_align datasets carry an extra anchor_doc column: their own loss instance (same model, same settings) adds the alignment term
            assert lc.self_align_weight > 0, "dataset self_align needs loss.self_align_weight > 0"
            al = build_loss(lc, model, model_kwargs, train_specs=list(specs_by_name.values()), train_with_prompts=train_with_prompts)
            al.align_cfg = dict(weight=lc.self_align_weight, mode=lc.self_align_mode, stopgrad=lc.self_align_stopgrad)
            for n in align: out[n] = al
            logging.getLogger("specter3").info("self_align (w %.3g, %s, stopgrad %s) on: %s", lc.self_align_weight, lc.self_align_mode,
                                               lc.self_align_stopgrad, ", ".join(sorted(align)))
        return out

    ftok = fmdl = guide = None
    if lc.name == "gist":
        from specter3.st_patches import patch_cached_gist_to_device, patch_cached_gist_mask_control
        from specter3.hooks import enable_scores_sniffing
        patch_cached_gist_to_device()
        patch_cached_gist_mask_control()
        if lc.log_loss_diagnostics:
            enable_scores_sniffing()
        guide = SentenceTransformer(lc.gist_guide, model_kwargs=model_kwargs) if lc.gist_guide else model
    if uses_filter:
        from specter3.filter_guide import load_filter
        ftok, fmdl = load_filter(lc.gist_filter_guide_dir, maxlen=lc.gist_filter_maxlen)

    loss_dict = {}
    for name in dataset_names:
        spec = specs_by_name.get(name)
        split = getattr(spec, "split", "") or ""
        if split.startswith("dev") or split.startswith("test"):
            # Eval dataset: reuse the existing own-hard-neg InfoNCE loss (no filter / no in-batch),
            # scaled by 1/temperature to match the training objectives' logit scale.
            loss_dict[name] = HardNegInfoNCELoss(model, scale=1.0 / lc.gist_temperature, loss_cfg=lc)
            continue

        setting, threshold, task_shape, prompt_strip, candidate_strip = \
            _filter_install_params(lc, spec, train_with_prompts)
        if lc.name == "lsepair":
            from specter3.lsepair import LSEPairLoss, install_lsepair_filter
            loss = LSEPairLoss(model, temperature=lc.gist_temperature)
            if uses_filter:
                install_lsepair_filter(loss, ftok, fmdl, threshold=threshold, setting=setting,
                                       prompt_strip=prompt_strip, candidate_strip=candidate_strip,
                                       task_shape=task_shape, maxlen=lc.gist_filter_maxlen)
        else:  # gist + filter guide
            from specter3.filter_guide import install_filter_guide
            loss = _build_gist_loss(lc, model, model_kwargs, guide=guide)
            install_filter_guide(loss, ftok, fmdl, threshold=threshold, setting=setting,
                                 prompt_strip=prompt_strip, candidate_strip=candidate_strip,
                                 task_shape=task_shape, maxlen=lc.gist_filter_maxlen)
        loss_dict[name] = loss
    return loss_dict


def build_eval_data(specs: list, data_cfg=None) -> dict:
    """Eval data per dataset, dispatching on data format.

    Returns {name: (eval_mode, data, prompt, query_type, candidate_type, subset)} where
    `subset` is None or (tag_name, [sample indices carrying the tag]) — see
    DatasetConfig.tag_uri; the subset is scored from the same per-query results.
    eval_mode is:
      - "per_query": data = list of {query, positive[], negative[]} (each query
        ranked only against its own candidates).
      - "list":      data = list of {query, positive[], negative[]} for reviewer matching.

    `prompt` (the {prompt} slot) and query_type/candidate_type are the task's flat
    registry fields; the eval evaluators format via specter3.instructions.

    For per_query mode, loading is format-aware:
      - longform (longform=True): rows are one-per-candidate; grouped by group_id.
      - query_records (longform=False): each row already has the full candidates list;
        no grouping is performed.
    """
    from specter3.data_eval import (eval_samples_list_level, eval_samples_rerank,
                                    eval_corpus_ir, load_tag_query_ids)

    results: dict = {}
    for spec in specs:
        cache = spec.local_cache_dir or (data_cfg.local_cache_dir if data_cfg else None)
        mode = getattr(spec, "eval_mode", "per_query")
        prompt = spec.prompt
        qtype = getattr(spec, "query_type", None)
        dtype = getattr(spec, "candidate_type", None)
        if mode == "list":
            data = eval_samples_list_level(spec, max_groups=spec.max_anchors, effective_cache_dir=cache)
        elif mode == "corpus":
            data = eval_corpus_ir(spec, max_groups=spec.max_anchors, effective_cache_dir=cache)
        else:
            data = eval_samples_rerank(spec, max_groups=spec.max_anchors, effective_cache_dir=cache)
        subset = None
        if spec.tag_uri and mode in ("per_query", "list"):
            keep = load_tag_query_ids(spec, effective_cache_dir=cache)
            idx = [i for i, smp in enumerate(data) if smp.get("query_id") in keep]
            if not idx:
                raise ValueError(f"[{spec.name}] tag {spec.tag_name!r} matched 0 of "
                                 f"{len(data)} eval samples — check the join keys")
            subset = (spec.tag_name, idx)
            logging.getLogger("specter3").info(
                "[%s] tag subset %s: %d/%d eval samples",
                spec.name, spec.tag_name, len(idx), len(data))
        results[spec.name] = (mode, data, prompt, qtype, dtype, subset)
    return results


def build_evaluator(eval_data: dict, eval_batch_size: int = 32,
                    use_prompts: bool = False, metric_for_best_model = "cosine_ndcg@10",
                    hatch: PreemptionHatch | None = None) -> SequentialEvaluator | None:
    if not eval_data:
        return None
    from specter3.per_query_eval import (
        PerQueryRerankingEvaluator, CorpusRetrievalEvaluator, ReviewerMatchEvaluator,
    )
    evaluators = []
    for name, (mode, data, prompt, qtype, dtype, subset) in eval_data.items():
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
        if subset:
            common.update(subset_name=subset[0], subset_idx=subset[1])
        if mode == "corpus":
            ev = CorpusRetrievalEvaluator(
                queries=data["queries"], corpus=data["corpus"],
                relevant_docs=data["relevant_docs"],
                **{k: v for k, v in common.items()
                   if k not in ("subset_name", "subset_idx", "recall_at_k")})
        elif mode == "list":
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
        # Rank-0-first so the S3 download/parse populates local_cache_dir once
        # without concurrent writers; other ranks then read the warm cache. Every
        # rank still builds its own in-memory copy for the collective encode below.
        with PartialState(timeout=datetime.timedelta(hours=float(os.environ.get("SPECTER3_INIT_TIMEOUT_H", "1")))).main_process_first():
            eval_data_ir = build_eval_data([spec], data_cfg=dc)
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

    eval_data_ir = build_eval_data(eval_specs, data_cfg=dc)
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
                if getattr(spec, "anchor_as_doc", False) and DOC_EXTRA:   # symmetric task in document format: every column a document
                    per_dataset[spec.name] = {c: DOC_EXTRA for c in ["anchor", "positive"] + [f"negative_{i}" for i in range(1, spec.num_negatives + 1)]
                                              + (["anchor_doc"] if spec.self_align else [])}
                continue
            cols = {"anchor": query_prefix(spec.prompt, spec.query_type)}
            dp = doc_prefix(spec.prompt, spec.candidate_type)
            if dp:  # only prompt doc columns when the task defines a candidate TYPE
                cols["positive"] = dp
                for i in range(1, spec.num_negatives + 1):
                    cols[f"negative_{i}"] = dp
            if getattr(spec, "self_align", False) and DOC_EXTRA:   # the anchor as a document (no task prefix: one format for every stored document)
                cols["anchor_doc"] = DOC_EXTRA
            per_dataset[spec.name] = cols
        if per_dataset:
            prompts = per_dataset

    specs_by_name = {spec.name: spec for spec in dc.datasets}
    loss_dict = build_loss_dict(cfg.loss, model, model_kwargs,
                               set(train_dataset_dict) | set(eval_dataset_dict),
                               specs_by_name, train_with_prompts=tc.train_with_prompts)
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
    if cfg.loss.joint_model:
        callbacks = callbacks + [_joint_save_callback()]
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args_train,
        train_dataset=train_dataset_dict,
        eval_dataset=eval_dataset_dict if eval_dataset_dict else None,
        loss=loss_dict,
        evaluator=evaluator,
        callbacks=callbacks,
    )

    # LSEPair needs a query's positive rows in ONE batch. get_batch_sampler is invoked as
    # self.get_batch_sampler(...), so binding our implementation on the trainer INSTANCE (an
    # instance attribute shadows the class method) is enough — no Trainer subclass needed.
    # Datasets with a `label` column get the group-preserving sampler; eval sets (no label)
    # delegate to the original sampler.
    if any(getattr(d, "group_by_query", False) for d in dc.datasets):
        from specter3.lsepair import GroupPreservingBatchSampler
        _orig_get_batch_sampler = trainer.get_batch_sampler
        def _grouped_batch_sampler(dataset, batch_size, drop_last, valid_label_columns=None,
                                   generator=None, seed=0):
            cols = getattr(dataset, "column_names", []) or []
            if "label" in cols:
                return GroupPreservingBatchSampler(dataset["label"], batch_size, drop_last, seed)
            return _orig_get_batch_sampler(dataset, batch_size, drop_last,
                                           valid_label_columns, generator, seed)
        trainer.get_batch_sampler = _grouped_batch_sampler
        logging.getLogger("specter3").info("[lsepair] using group-preserving batch sampler (group_by_query)")

    resume = tc.resume_from_checkpoint or False
    trainer.train(resume_from_checkpoint=resume)
    if hatch.preempted:  # mid-run model: leave output_dir to the resumed run's final save
        logging.getLogger("specter3").warning("[preemption] checkpointed; exiting %d", PREEMPTED_EXIT_CODE)
        sys.exit(PREEMPTED_EXIT_CODE)
    if tc.save_strategy != "no":
        model.save_pretrained(args_train.output_dir)


if __name__ == "__main__":
    main()
