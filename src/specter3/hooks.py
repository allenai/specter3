"""Training-time hooks for sentence-transformers' CachedGISTEmbedLoss: an
optional score-sniffing hook that buffers ``scores``-tensor summaries via
``sys.monitoring`` (3.12+), and the wandb callback that drains those buffers and
logs them. 
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import asdict

import torch

from transformers.integrations import WandbCallback

from sentence_transformers.sentence_transformer.losses import cached_gist_embed

from specter3.config import Config
from specter3 import diagnostics
from specter3.diagnostics import (
    _DIAGNOSTIC_BUFFER,
    _EVAL_DIAGNOSTIC_BUFFER,
    drain,
    score_block_cosines,
    score_block_layout,
    score_block_masses,
)

logger = logging.getLogger("specter3")


def _find_scores_target_line() -> int | None:
    """Locate the `scores = scores / self.temperature` line inside calculate_loss."""
    import inspect

    src, start = inspect.getsourcelines(
        cached_gist_embed.CachedGISTEmbedLoss.calculate_loss
    )
    for offset, text in enumerate(src):
        stripped = text.strip()
        if stripped.startswith("scores = scores / self.temperature"):
            return start + offset
    return None


def enable_scores_sniffing():
    target_line = _find_scores_target_line()
    if target_line is None:
        logger.warning(
            "enable_scores_sniffing: could not locate the "
            "'scores = scores / self.temperature' line in calculate_loss; "
            "sniffing disabled (library may have changed)."
        )
        return

    mon = sys.monitoring
    tool_id = mon.DEBUGGER_ID
    mon.use_tool_id(tool_id, "gist_scores_sniff")

    code = cached_gist_embed.CachedGISTEmbedLoss.calculate_loss.__code__

    def on_line(code_obj, line_no):
        if line_no != target_line:
            return mon.DISABLE  # interpreter stops calling us for other lines
        frame = sys._getframe(1)
        f = frame.f_locals
        raw_scores = f.get("scores")
        if not isinstance(raw_scores, torch.Tensor):
            return
        self = f.get("self")
        scores = raw_scores / self.temperature
        candidates = f.get("candidates")
        batch_size = f.get("batch_size")
        offset = f.get("offset", 0)
        begin = f.get("begin", 0)
        if self is None or candidates is None or batch_size is None:
            return

        blocks = score_block_layout(self, candidates, batch_size)
        stats = score_block_masses(scores, blocks, offset, begin)
        stats.update(score_block_cosines(raw_scores, blocks, offset, begin))
        diagnostics.append_stats(stats)

    mon.register_callback(tool_id, mon.events.LINE, on_line)
    mon.set_local_events(tool_id, code, mon.events.LINE)
    logger.info("GIST scores sniffing enabled (target line %d).", target_line)


class Specter3WandbCallback(WandbCallback):
    """WandbCallback subclass that injects tags/group/sweep config keys and logs
    the buffered additional loss diagnostic stats. 
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self._cfg = cfg
        os.environ["WANDB_LOG_MODEL"] = "false"

    def setup(self, args, state, model, **kwargs):
        if state.is_world_process_zero:
            sweep_id = os.environ.pop("WANDB_SWEEP_ID", None)
            if sweep_id and self._wandb.run is None:
                self._wandb.init(settings=self._wandb.Settings(sweep_id=sweep_id))
        super().setup(args, state, model, **kwargs)
        wc = self._cfg.wandb
        if not state.is_world_process_zero or self._wandb.run is None:
            return
        if wc.run_tags:
            self._wandb.run.tags = self._wandb.run.tags + tuple(wc.run_tags)
        # Log the full resolved specter3 config under `cfg`, so any field is
        # filterable in the wandb runs table by dot-path (e.g. cfg.loss.name).
        self._wandb.config.update({"cfg": asdict(self._cfg)}, allow_val_change=True)
        # Pin every chart's x-axis to the optimizer step. The stock WandbCallback logs
        # `train/global_step` as a field on each log() but still lets wandb's INTERNAL
        # _step auto-advance; with multiple eval datasets (SequentialEvaluator + the eval
        # dict) each eval fires extra step-less log() calls, so _step drifts ahead of the
        # optimizer step. define_metric makes wandb plot all metrics against the logged
        # `train/global_step` field instead of _step, so eval log calls never shift the
        # x-axis — robust regardless of how many log() calls fire per step, and safe
        # across resume (no mixing of explicit step= and auto-increment within a run).
        self._wandb.define_metric("train/global_step")
        self._wandb.define_metric("*", step_metric="train/global_step", step_sync=True)

    def _gather_and_log_diagnostics(self, drained, state, section: str, subsection: str = "gist"):
        """On rank 0,
        log the cross-rank mean of each key at the current global step."""
        from accelerate.utils import gather_object

        gathered = gather_object([drained])
        if not state.is_world_process_zero or self._wandb.run is None:
            return
        per_key: dict[str, list[float]] = {}
        for wrapped in gathered:
            # tolerate a bare value in case gather_object's wrapping contract shifts
            d = wrapped[0] if isinstance(wrapped, (list, tuple)) else wrapped
            if d is None:
                continue
            for k, v in d.items():
                per_key.setdefault(k, []).append(v)
        flat = {
            f"{section}/{subsection}/{k}": sum(vals) / len(vals)
            for k, vals in per_key.items()
        }
        # commit=False so gist stats share the chart x-axis with the base metrics
        if flat:
            flat["train/global_step"] = state.global_step
            self._wandb.log(flat, commit=False)

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        # Parent logs each metric dict plus a `train/global_step` field via a step-less
        # wandb.log(). We rely on define_metric(step_metric="train/global_step") set in
        # setup() to anchor the x-axis to that field, so wandb's internal _step
        # auto-advancing (incl. the extra eval log calls) does not shift any chart.
        super().on_log(args, state, control, model=model, logs=logs, **kwargs)
        # Only drain train buffers on a real training log step (carries 'loss');
        # eval's on_log firings drain in on_evaluate instead. 'loss' is present in
        # lockstep across ranks, keeping the collective gathers below symmetric.
        if not logs or "loss" not in logs:
            return
        if not self._cfg.loss.log_loss_diagnostics:
            return
        subsection = "hard_neg" if self._cfg.loss.name == "hard_neg_infonce" else "gist"
        self._gather_and_log_diagnostics(drain(_DIAGNOSTIC_BUFFER), state, section="train", subsection=subsection)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        super().on_evaluate(args, state, control, metrics=metrics, **kwargs)
        if not self._cfg.loss.log_loss_diagnostics:
            return
        # Eval buffer drains once per eval run — one averaged point, parity with
        # eval loss. Fires on every rank.
        subsection = "hard_neg" if self._cfg.loss.name == "hard_neg_infonce" else "gist"
        self._gather_and_log_diagnostics(drain(_EVAL_DIAGNOSTIC_BUFFER), state, section="eval", subsection=subsection)
