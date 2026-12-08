"""Loss diagnostics: process-local stat buffers. ``HardNegInfoNCELoss`` (losses.py) appends a flat
``{name: float}`` stats dict per mini-batch via :func:`append_stats`; ``Specter3WandbCallback`` drains the
buffers via :func:`drain` at log time.
"""

from __future__ import annotations

import torch


# Process-local diagnostic buffers shared by every loss's diagnostics path.
# Only one loss runs per process, so a single train/eval pair suffices; the
# wandb subsection (gist/hard_neg) is chosen from loss.name at drain time. Train
# (grad) and eval (no-grad) forwards drain on separate clocks via
# Specter3WandbCallback; appends are gated by log_loss_diagnostics.
_DIAGNOSTIC_BUFFER: list[dict] = []
_EVAL_DIAGNOSTIC_BUFFER: list[dict] = []


def append_stats(stats: dict) -> None:
    """Append a per-minibatch stats dict to the grad (train) or no-grad (eval)
    buffer, selected by the current autograd state. Append-only: a collective op
    here could deadlock on ragged batches, so the callback drains and gathers at
    a Trainer barrier instead."""
    buf = _DIAGNOSTIC_BUFFER if torch.is_grad_enabled() else _EVAL_DIAGNOSTIC_BUFFER
    buf.append(stats)


def drain(buf: list[dict]) -> dict | None:
    """Mean each key over all buffered per-minibatch dicts, then empty the buffer."""
    if not buf:
        return None
    keys = set().union(*(d.keys() for d in buf))
    out = {}
    for k in keys:
        vals = [d[k] for d in buf if k in d]
        if vals:
            out[k] = sum(vals) / len(vals)
    buf.clear()
    return out
