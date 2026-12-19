#!/usr/bin/env python3
"""Fine-tune a late-interaction (multi-vector) model on the SPECTER3 training data.

Builds a sentence-transformers MultiVectorEncoder (from a released multi-vector model with --init-mv, or from a dense
checkpoint: its Transformer weights, a fresh 128-d token projection, a punctuation skiplist mask on documents and
token-level L2 normalisation) and trains it with ColbertGistKLLoss (colbert_loss.py) on the training datasets of a
training config: the same rows, prompts, negatives and teacher scores as the dense models.

Runs in the late environment (scripts/setup_env.sh late; sentence-transformers 6.2 and flash-linear-attention).
SPECTER3-late (4 GPUs; 512 rows per optimizer step):

    SPECTER3_DATA=<data folder> .venvs/late/bin/torchrun --nproc_per_node 4 late_interaction/train_colbert.py \
        --config configs/train/specter3-base.yaml --out runs/specter3-late \
        --init perplexity-ai/pplx-embed-v2-late-0.6b --init-mv --guide none --ddp-find-unused \
        --lr 2e-5 --temperature 0.02 --kd-student-temp 0.02 --query-length 4096 --document-length 4096 \
        --batch-size 32 --grad-accum 4 --mini-batch-size 32 --score-mini-batch-size 8 --mini-batch-pad-tokens 16384 \
        --no-grad-ckpt --max-steps 1682 --stop-step 1682 --warmup-steps 168 --save-steps 20 --save-total-limit 2 \
        --eval-save-steps 1682 --resume

The two larger backbones of the report use the same command with another --init and --out:
    late-24L: --init runs/pplx-v2-late-grow24          (built by late_interaction/grow_layers.py)
    late-v1:  --init perplexity-ai/pplx-embed-v1-late-0.6b --trust-remote-code

The final weights are written to <out>/eval_ckpt/step-1682. Exit code 85 means SIGTERM was received: relaunch to resume.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import signal

import torch
from accelerate import PartialState
from sentence_transformers import MultiVectorEncoder, MultiVectorEncoderTrainer, MultiVectorEncoderTrainingArguments
from sentence_transformers.base.modules import Normalize, Transformer
from sentence_transformers.base.modules.dense import Dense
from sentence_transformers.multi_vector_encoder.modules import MultiVectorMask

from specter3.config import load_config
from specter3.data_train import build_train_datasets
from specter3.instructions import doc_prefix, query_prefix
from specter3.samplers import RankSyncedProportionalBatchSampler

from transformers import TrainerCallback

from colbert_loss import ColbertGistKLLoss
from colbert_modules import InstructionMask

EXIT_PREEMPTED = 85   # SIGTERM seen: stopped (checkpointed if a step boundary was reached); relaunch with --resume

log = logging.getLogger("late_interaction")


def make_bidirectional(auto_model) -> None:
    """Disable the causal mask: transformers' create_causal_mask falls back to a bidirectional mask when
    config.is_causal is False, and the per-layer flag must follow or SDPA re-applies causality whenever
    the mask is skipped (no padding)."""
    auto_model.config.is_causal = False
    n = 0
    for mod in auto_model.modules():
        if hasattr(mod, "is_causal"):
            mod.is_causal = False
            n += 1
    log.info("[bidir] config.is_causal=False; is_causal=False on %d modules", n)


@torch.no_grad()
def check_direction(tr: Transformer) -> float:
    """Max change of token 0's hidden state when text is appended: 0 => causal, > 0 => bidirectional."""
    tok, am = tr.tokenizer, tr.auto_model
    dev = next(am.parameters()).device
    a = tok(["alpha beta gamma"], return_tensors="pt").input_ids.to(dev)
    b = tok(["alpha beta gamma delta epsilon"], return_tensors="pt").input_ids.to(dev)
    h1 = am(input_ids=a).last_hidden_state[0, 0].float()
    h2 = am(input_ids=b).last_hidden_state[0, 0].float()
    return float((h1 - h2).abs().max())


def set_attention_dropout(auto_model, p: float) -> int:
    """Set attention dropout on the config(s) and on every module that cached it (works for nested text_config)."""
    n = 0
    for cfg in (auto_model.config, getattr(auto_model.config, "text_config", None)):
        if cfg is not None and hasattr(cfg, "attention_dropout"):
            cfg.attention_dropout = p
    for mod in auto_model.modules():
        if isinstance(getattr(mod, "attention_dropout", None), float):
            mod.attention_dropout = p
            n += 1
    log.info("[dropout] attention_dropout=%s on %d modules", p, n)
    return n


def _install_padded_budget(budget: int) -> None:
    """Replace the GradCache chunker of the multi-vector loss: greedy chunks of at most mini_batch_size rows whose
    padded size (rows x width after the trailing padding is trimmed) stays <= budget. A single over-budget row
    is its own chunk. Deterministic, so the no-grad pass and the with-grad replay see the same ranges."""
    import sentence_transformers.multi_vector_encoder.losses.cached_multiple_negatives_ranking as mod

    def ranges(sentence_feature, mini_batch_size, mini_batch_num_tokens=None):
        am = sentence_feature["attention_mask"]
        width = am.size(1)
        # extent = 1 + index of the row's last real token (= its length when right-padded, = width when left-padded)
        extent = (width - am.flip(1).to(torch.int8).argmax(dim=1)).tolist()
        out, begin, n = [], 0, len(extent)
        while begin < n:
            end, w = begin + 1, extent[begin]
            while end < n and end - begin < mini_batch_size and (end - begin + 1) * max(w, extent[end]) <= budget:
                w = max(w, extent[end])
                end += 1
            out.append((begin, end))
            begin = end
        return out

    mod._minibatch_ranges = ranges
    log.info("[gradcache] padded-token budget %d per embedding chunk", budget)


def build_model(init: str, *, bidirectional: bool, proj_dim: int, query_length: int, document_length: int,
                attention_dropout: float | None, device: str, init_mv: bool = False,
                mask_instruction: bool = True, proj_init: str | None = None,
                trust_remote_code: bool = False) -> MultiVectorEncoder:
    model_args = {"attn_implementation": "sdpa", "torch_dtype": torch.bfloat16}
    config_args = {"attention_dropout": attention_dropout} if attention_dropout is not None else {}
    if init_mv:
        # An existing multi-vector checkpoint (its own projection, mask, prompts); only the lengths are overridden.
        model = MultiVectorEncoder(init, device=device, model_kwargs=model_args, config_kwargs=config_args or None,
                                   trust_remote_code=trust_remote_code)
        tr = model[0]
        tr.max_seq_length = document_length
        for attr, val in (("query_length", query_length), ("document_length", document_length)):
            if hasattr(tr, attr):
                setattr(tr, attr, val)
        # PyLate checkpoints (pplx-embed-v1-late-0.6b) ship a "fixed" 32-token query expansion, which is also the query
        # ceiling: every query would be cut to 32 tokens, instruction included. Keep the shipped length as the floor and
        # let --query-length be the ceiling (strategy "min"), as the evaluation does (scoring.set_query_length).
        qe = getattr(tr, "query_expansion", None)
        if qe and qe.get("strategy") == "fixed":
            tr.query_expansion = {**qe, "strategy": "min", "length": min(qe["length"], query_length)}
        log.info("[init-mv] query_length=%s document_length=%s query_expansion=%s", getattr(tr, "query_length", None),
                 getattr(tr, "document_length", None), getattr(tr, "query_expansion", None))
        if getattr(tr.auto_model.config, "is_causal", True) is False:
            make_bidirectional(tr.auto_model)  # config says bidirectional: make every layer agree (sdpa)
        after = check_direction(tr)
        log.info("[direction] init-mv token-0 change on appended text: %.4g (0 = causal); prompts=%s",
                 after, model.prompts)
        if not after > 0:
            raise RuntimeError("--init-mv model is expected to be bidirectional as released, but token 0 did not change")
        if attention_dropout is not None:
            set_attention_dropout(tr.auto_model, attention_dropout)
        mods = list(model)
        if mask_instruction and not any(isinstance(m, InstructionMask) for m in mods):
            # after the scoring mask (MultiVectorMask), before Normalize; the released projection/mask are untouched
            at = max(i for i, m in enumerate(mods) if isinstance(m, MultiVectorMask)) + 1
            mods.insert(at, InstructionMask())
            native, sim = dict(model.prompts or {}), model.similarity_fn_name
            model = MultiVectorEncoder(modules=mods, similarity_fn_name=sim, device=device)
            model.prompts = native
            model.default_prompt_name = None
        log.info("[init-mv] modules: %s", [type(m).__name__ for m in model])
        return model
    tr = Transformer(init, max_seq_length=document_length, model_args=model_args, config_args=config_args,
                     query_length=query_length, document_length=document_length)
    tr.auto_model.to(device)
    before = check_direction(tr)
    if bidirectional:
        make_bidirectional(tr.auto_model)
    after = check_direction(tr)
    log.info("[direction] token-0 change on appended text: before=%.4g after=%.4g (0 = causal)", before, after)
    if bidirectional and not after > 0:
        raise RuntimeError("bidirectional patch had no effect")
    if not bidirectional and after > 1e-3:
        raise RuntimeError("model is not causal although --bidirectional was not given")
    hidden = tr.get_word_embedding_dimension()
    modules = [tr]
    if proj_dim > 0:  # 0 = no projection: raw hidden-size token vectors (zero-shot MaxSim structure kept at init)
        modules.append(Dense(hidden, proj_dim, bias=False, activation_function=torch.nn.Identity(),
                             module_input_name="token_embeddings", module_output_name="token_embeddings"))
        if proj_init:
            blob = torch.load(proj_init, map_location="cpu", weights_only=True)
            w = blob["components"].float()
            if tuple(w.shape) != (proj_dim, hidden):
                raise ValueError(f"{proj_init}: components {tuple(w.shape)} != ({proj_dim}, {hidden})")
            if bool(blob.get("bidirectional", bidirectional)) != bidirectional:
                raise ValueError(f"{proj_init} was computed with bidirectional={blob.get('bidirectional')}")
            with torch.no_grad():
                modules[-1].linear.weight.copy_(w.to(modules[-1].linear.weight))
            log.info("[proj] PCA init from %s (%s; %d tokens, explained variance %.3f)", proj_init,
                     blob.get("variant"), int(blob.get("n_tokens", 0)), float(blob.get("explained", float("nan"))))
        else:
            log.info("[proj] RANDOM init (no --proj-init)")
    modules.append(MultiVectorMask(skiplist_words=list(string.punctuation), skiplist_tasks="document"))
    if mask_instruction:
        modules.append(InstructionMask())
    modules.append(Normalize(module_input_name="token_embeddings"))
    model = MultiVectorEncoder(modules=modules, similarity_fn_name="maxsim", device=device)
    model.prompts = {"query": "", "document": ""}  # per-dataset prompts come from the trainer
    model.default_prompt_name = None
    return model


def build_prompts(specs, style: str = "instruct", native: dict | None = None) -> dict | None:
    per_dataset = {}
    for spec in specs:
        nq, nd = (native or {}).get("query", "") or "", (native or {}).get("document", "") or ""
        if style == "native":
            qp, dp = nq, nd
        else:  # instruct: [native marker] + the dense models' formatting ("Instruct: {task}\nQuery: " on anchors, raw documents)
            qp = nq + query_prefix(spec.prompt, spec.query_type)
            dp = nd + doc_prefix(spec.prompt, spec.candidate_type)
            if not qp and not dp:
                continue
        cols = {"anchor": qp}
        if dp:
            cols["positive"] = dp
            for i in range(1, spec.num_negatives + 1):
                cols[f"negative_{i}"] = dp
        per_dataset[spec.name] = cols
    return per_dataset or None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True, help="recipe yaml (datasets); merged on top of base.yaml")
    p.add_argument("--init", required=True, help="dense SentenceTransformer checkpoint dir (or a multi-vector one with --init-mv)")
    p.add_argument("--init-mv", action="store_true", help="--init is an existing MultiVectorEncoder (e.g. pplx-embed-v2-late)")
    p.add_argument("--trust-remote-code", action="store_true", help="--init-mv model with its own modeling code (pplx-embed-v1-late-0.6b)")
    p.add_argument("--prompt-style", choices=["instruct", "native"], default="instruct",
                   help="instruct = harrier task instruction on queries; native = the checkpoint's own query/document prefixes")
    p.add_argument("--out", required=True)
    p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--proj-dim", type=int, default=128, help="0 = no projection (token dim = hidden size)")
    p.add_argument("--query-length", type=int, default=512)
    p.add_argument("--document-length", type=int, default=1000)
    p.add_argument("--attention-dropout", type=float, default=0.1, help="the dense models train with 0.1; negative = keep the checkpoint's own")
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32, help="per device")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=5.0)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--kd-student-temp", type=float, default=0.05)
    p.add_argument("--kd-teacher-temp", type=float, default=2.0)
    p.add_argument("--no-same-query-mask", action="store_true")
    p.add_argument("--mini-batch-size", type=int, default=8, help="GradCache embedding chunk")
    p.add_argument("--score-mini-batch-size", type=int, default=4)
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="disable gradient checkpointing (the dense recipe used it; with ~10 GB of 80 GB in use it "
                        "only costs an extra forward per layer)")
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=None,
                   help="keep only the newest N checkpoints locally")
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--max-rows", type=int, default=None, help="keep only the first N rows of every dataset (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", action="store_true", help="resume from the newest COMPLETE checkpoint in --out, if any")
    p.add_argument("--stop-step", type=int, default=None,
                   help="stop after this optimizer step (the LR schedule is still built for --max-steps)")
    p.add_argument("--eval-save-steps", default="", help="comma list: weights-only snapshots at these steps -> OUT/eval_ckpt/step-N")
    p.add_argument("--proj-init", default=None, help="file with an initial projection matrix (torch.save of {'weight': [proj_dim, hidden]})")
    p.add_argument("--proj-lr-mult", type=float, default=1.0, help="projection head LR = this x --lr (separate param group)")
    p.add_argument("--no-instruction-mask", action="store_true")
    p.add_argument("--score-fn", choices=["meanmaxsim", "maxsim"], default="meanmaxsim",
                   help="training score: meanmaxsim (cosine-like range; the dense temperatures apply) or maxsim (raw sum, "
                        "pplx's released scoring; use e.g. --temperature 1.0 --kd-student-temp 1.0)")
    p.add_argument("--guide", default="microsoft/harrier-oss-v1-0.6b", help="GIST guide (dense); 'none' disables")
    p.add_argument("--guide-margin", type=float, default=-0.1)
    p.add_argument("--save-init-only", action="store_true", help="build the model, save it to OUT/eval_ckpt/step-0 and exit")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--mini-batch-pad-tokens", type=int, default=None,
                   help="long-sequence runs: also cap each GradCache embedding chunk at this many PADDED tokens "
                        "(rows x chunk width), on top of --mini-batch-size. 16384 = 32 x 512 keeps the memory of the "
                        "512-token runs and leaves chunking unchanged whenever every sequence is <= 512 tokens")
    p.add_argument("--guide-batch-size", type=int, default=64, help="no-grad guide embedding chunk")
    p.add_argument("--ddp-find-unused", action="store_true", help="ddp_find_unused_parameters=True")
    p.add_argument("--staged-dir", default=None,
                   help="dir of save_to_disk() datasets, one subdir per task; loaded if complete, else built and saved "
                        "by rank 0 (ignored with --max-rows)")
    return p.parse_args()


def load_or_build_datasets(train_specs, cfg, staged_dir, save):
    """Rank 0 builds the seeded rows and saves them under staged_dir; later ranks and later launches load them."""
    from datasets import load_from_disk
    names = [s.name for s in train_specs]
    sd = Path(staged_dir) if staged_dir else None
    if sd is not None and all((sd / n / "dataset_info.json").exists() for n in names):
        log.info("[data] loading staged datasets from %s", sd)
        return {n: load_from_disk(str(sd / n)) for n in names}
    sets = build_train_datasets(train_specs, data_cfg=cfg.data, global_seed=cfg.seed)
    if sd is not None and save:
        for n, ds in sets.items():
            ds.save_to_disk(str(sd / n))
            log.info("[data] saved %s (%d rows) to %s", n, len(ds), sd / n)
    return sets


def main():
    args = parse_args()
    logging.basicConfig(level=logging.WARN, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for name in ("specter3", "late_interaction"):
        logging.getLogger(name).setLevel(logging.INFO)
    # 4 h process-group timeout: rank 0 builds the datasets inside main_process_first()
    # (~100 min for all 10 tasks) while the other ranks wait at a barrier; the default 10 min killed the run.
    state = PartialState(timeout=datetime.timedelta(hours=4))
    term = {"seen": False}

    def _on_term(signum, frame):
        term["seen"] = True
        log.warning("[signal] %s received: will checkpoint and stop at the next optimizer-step boundary", signum)
    signal.signal(signal.SIGTERM, _on_term)
    device = str(state.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    train_specs = [d for d in cfg.data.datasets if d.split == "train"]
    for d in train_specs:
        d.query_group_label = True  # label = [gid, teacher scores...] always (staged rows carry it); masking is a loss flag
    torch.manual_seed(args.seed)

    model = build_model(args.init, bidirectional=args.bidirectional, proj_dim=args.proj_dim,
                        query_length=args.query_length, document_length=args.document_length,
                        attention_dropout=None if args.attention_dropout < 0 else args.attention_dropout,
                        device=device, init_mv=args.init_mv, mask_instruction=not args.no_instruction_mask,
                        proj_init=args.proj_init, trust_remote_code=args.trust_remote_code)
    if args.save_init_only:
        dst = out / "eval_ckpt" / "step-0"
        model.save_pretrained(str(dst))
        log.info("saved init model to %s", dst)
        return
    saved_prompts = dict(model.prompts or {})
    if state.is_main_process:
        log.info("model:\n%s", model)

    with state.main_process_first():
        staged_ok = args.staged_dir and all((Path(args.staged_dir) / d.name / "dataset_info.json").exists() for d in train_specs)
        train_sets = load_or_build_datasets(train_specs, cfg, staged_dir=args.staged_dir if (staged_ok or not args.max_rows) else None,
                                            save=state.is_main_process and not args.max_rows)
        if args.max_rows:   # smoke tests: the first N rows of every task
            train_sets = {n: ds.select(range(min(len(ds), args.max_rows))) for n, ds in train_sets.items()}
    prompts = build_prompts(train_specs, style=args.prompt_style, native=saved_prompts)
    if state.is_main_process:
        for n, ds in train_sets.items():
            log.info("[data] %s: %d rows, columns %s", n, len(ds), ds.column_names)
            log.info("[data] %s prompts: %s", n, (prompts or {}).get(n))

    guide = None
    if args.guide and args.guide.lower() != "none":
        from sentence_transformers import SentenceTransformer
        guide = SentenceTransformer(args.guide, device=device,
                                    model_kwargs={"attn_implementation": "sdpa", "torch_dtype": torch.bfloat16})
        guide.max_seq_length = max(args.query_length, args.document_length) + 8
        log.info("[guide] %s (frozen, cosine, margin %s absolute, own explicit negatives protected)", args.guide,
                 args.guide_margin)
    if args.mini_batch_pad_tokens:
        _install_padded_budget(args.mini_batch_pad_tokens)
    loss = ColbertGistKLLoss(model, guide=guide, guide_margin=args.guide_margin, guide_batch_size=args.guide_batch_size,
                             guide_strip=tuple(v for v in saved_prompts.values() if v and v.strip()),
                             score_fn=args.score_fn, temperature=args.temperature, kd_weight=args.kd_weight,
                             kd_student_temp=args.kd_student_temp, kd_teacher_temp=args.kd_teacher_temp,
                             mask_same_query=not args.no_same_query_mask,
                             mini_batch_size=args.mini_batch_size,
                             score_mini_batch_size=args.score_mini_batch_size,
                             gather_across_devices=state.num_processes > 1)

    run_name = args.run_name or out.name
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", "specter3-train")
        os.environ.setdefault("WANDB_RUN_GROUP", "late_interaction")
        os.environ["WANDB_LOG_MODEL"] = "false"
    targs = MultiVectorEncoderTrainingArguments(
        output_dir=str(out), max_steps=args.max_steps, num_train_epochs=1,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=not args.no_grad_ckpt, learning_rate=args.lr, warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine", weight_decay=args.weight_decay, max_grad_norm=args.max_grad_norm,
        bf16=True, logging_steps=args.logging_steps, eval_strategy="no",
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit, seed=args.seed,
        report_to="wandb" if args.wandb else "none", run_name=run_name,
        multi_dataset_batch_sampler=RankSyncedProportionalBatchSampler, prompts=prompts,
        dataloader_drop_last=True, dataloader_num_workers=args.num_workers, ddp_find_unused_parameters=args.ddp_find_unused,
        learning_rate_mapping=({r"^model\.1\.linear\.": args.lr * args.proj_lr_mult} if args.proj_lr_mult != 1.0 else None),
    )
    meta = {"args": vars(args), "config": args.config, "init": args.init, "loss": loss.get_config_dict(),
            "datasets": {n: len(ds) for n, ds in train_sets.items()}, "prompts": prompts,
            "stop_step": args.stop_step, "world_size": state.num_processes, "effective_batch": args.batch_size * args.grad_accum * state.num_processes,
            "started": datetime.datetime.now().isoformat(timespec="seconds")}
    if state.is_main_process:
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        log.info("effective batch %d (%d/device x %d accum x %d ranks)", meta["effective_batch"],
                 args.batch_size, args.grad_accum, state.num_processes)

    eval_steps = {int(x) for x in args.eval_save_steps.split(",") if x.strip()}
    stop_step = args.stop_step or args.max_steps

    def save_weights(step: int):
        dst = out / "eval_ckpt" / f"step-{step}"
        if (dst / ".complete").exists():
            return
        tmp = out / "eval_ckpt" / f".tmp-step-{step}"
        import shutil
        shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
        model.save_pretrained(str(tmp))
        os.rename(tmp, dst)
        (dst / ".complete").write_text(datetime.datetime.now().isoformat(timespec="seconds"))
        log.info("[eval-ckpt] saved weights at step %d -> %s", step, dst)

    class Control(TrainerCallback):
        """Stop at --stop-step (schedule built for --max-steps), weights-only eval snapshots, SIGTERM -> checkpoint
        and stop, and a .complete marker per trainer checkpoint (a kill mid-write must not be resumed from)."""
        def on_train_begin(self, a, st, control, **kw):
            opt = kw.get("optimizer")
            if opt is not None and st.is_world_process_zero:
                for i, g in enumerate(opt.param_groups):
                    log.info("[optim] group %d: %d tensors, %d params, lr(target)=%s initial_lr=%s wd=%s", i,
                             len(g["params"]), sum(p.numel() for p in g["params"]), g.get("initial_lr", g["lr"]),
                             g.get("initial_lr"), g.get("weight_decay"))
            log.info("[sched] max_steps=%d (schedule length) warmup=%s stop_step=%d resume_step=%d",
                     st.max_steps, a.warmup_steps, stop_step, st.global_step)

        def on_substep_end(self, a, st, control, **kw):
            self._tick("micro")

        def _tick(self, kind):
            import time
            now = time.time()
            prev = getattr(self, "_t", None)
            self._t = now
            if prev is not None:
                self._acc = getattr(self, "_acc", 0.0) + (now - prev)
            if kind == "step":
                log.info("[time] optimizer step took %.1fs", getattr(self, "_acc", 0.0))
                self._acc = 0.0

        def on_step_end(self, a, st, control, **kw):
            if st.is_world_process_zero:
                self._tick("step")
                if st.global_step in eval_steps:
                    save_weights(st.global_step)
            # Every rank must stop at --stop-step: if only rank 0 did, with stop_step < max_steps the other ranks would go on to
            # the next step and the job would hang in mismatched NCCL collectives.
            if st.global_step >= stop_step:
                control.should_save = True
                control.should_training_stop = True
            elif st.is_world_process_zero and term["seen"]:
                control.should_save = True
                control.should_training_stop = True

        def on_log(self, a, st, control, logs=None, **kw):
            if st.is_world_process_zero and logs is not None and "loss" in logs:
                im = next((m for m in model if isinstance(m, InstructionMask)), None)
                log.info("[step %d] loss=%s lr=%s grad_norm=%s | loss_stats=%s | instr_mask(cumulative, query rows incl. GradCache double pass)=%s",
                         st.global_step, logs.get("loss"), logs.get("learning_rate"), logs.get("grad_norm"),
                         loss.last_stats, im.last_stats if im is not None else None)

        def on_save(self, a, st, control, **kw):
            if st.is_world_process_zero:
                ck = out / f"checkpoint-{st.global_step}"
                if ck.is_dir():
                    (ck / ".complete").write_text(datetime.datetime.now().isoformat(timespec="seconds"))

    trainer = MultiVectorEncoderTrainer(model=model, args=targs, train_dataset=train_sets, loss=loss,
                                        callbacks=[Control()])
    resume = False
    if args.resume:
        # Every rank must resume from the same checkpoint: if only rank 0 did, after a DDP restart the other
        # ranks trained from the initial weights at step 0 (different weights, LR and data position per rank).
        import shutil
        cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if state.is_main_process:
            for ck in cks:
                if not (ck / ".complete").exists():
                    log.warning("[resume] removing incomplete checkpoint %s", ck)
                    shutil.rmtree(ck, ignore_errors=True)
        cks = [ck for ck in cks if (ck / ".complete").exists()]
        resume = str(cks[-1]) if cks else False
    log.info("resume from %s", resume)
    done_marker = out / "DONE"
    if resume and int(Path(resume).name.split("-")[1]) >= stop_step:
        log.info("already at stop step (%s)", resume)
    else:
        trainer.train(resume_from_checkpoint=resume)
    step = trainer.state.global_step if trainer.state.global_step else (int(Path(resume).name.split("-")[1]) if resume else 0)
    if state.is_main_process:
        if step >= stop_step:
            if stop_step in eval_steps or not eval_steps:
                save_weights(stop_step)
            done_marker.write_text(json.dumps({"step": step, "finished": datetime.datetime.now().isoformat(timespec="seconds")}))
            log.info("DONE at step %d", step)
        else:
            log.warning("stopped early at step %d (< %d): SIGTERM=%s", step, stop_step, term["seen"])
            sys.exit(EXIT_PREEMPTED if term["seen"] else 3)


if __name__ == "__main__":
    main()
