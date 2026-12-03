"""Shared loss diagnostics: process-local stat buffers and the routines that
compute per-minibatch summaries off a GIST ``scores`` matrix.

Both diagnostics producers depend on this module: ``HardNegInfoNCELoss`` in
losses.py and the ``sys.monitoring`` score-sniffer in hooks.py both build a
flat ``{name: float}`` stats dict and hand it to :func:`append_stats`.
``Specter3WandbCallback`` drains the buffers via :func:`drain` at log time.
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


def score_block_layout(loss, candidates, batch_size):
    """Reconstruct the labeled column blocks of the concatenated `scores` row,
    in the order calculate_loss appends them: list of (label, start, end).

    Widths aren't uniform under `gather_across_devices`: candidates are gathered
    to `batch_size * world_size` columns but anchors aren't, so `ap`/`pp`/`neg_*`
    are `cand_width` (candidates[0].size(0)) while `aa` is the local batch_size."""
    cand_width = candidates[0].size(0)
    spec = [("ap", cand_width)]  # anchor-positive: always present
    if loss.contrast_anchors:
        spec.append(("aa", batch_size))  # anchors not gathered
    if loss.contrast_positives:
        spec.append(("pp", cand_width))
    # one anchor-negative block per explicit negative (candidates[1:])
    for i in range(1, len(candidates)):
        spec.append((f"neg_{i}", cand_width))

    layout = []
    start = 0
    for label, width in spec:
        layout.append((label, start, start + width))
        start += width
    return layout


def score_block_masses(scores, blocks, offset, begin):
    """Softmax each row over the full score vector, then sum probability mass per
    block. Averaged over rows."""
    _NAME = {"aa": "anchor_anchor_softmax", "pp": "positive_positive_softmax"}
    with torch.no_grad():
        logits = scores.float()  # (mbsz, num_cols)
        probs = torch.softmax(logits, dim=1)
        mbsz = probs.size(0)
        rows = torch.arange(mbsz, device=probs.device)
        diag_cols = offset + begin + rows  # true-positive column per row

        stats = {}
        # own-mined (diagonal) vs other samples' (off-diagonal), summed disjointly
        # across all neg_i blocks.
        hard_neg_diag = None
        hard_neg_offdiag = None
        for label, start, end in blocks:
            block_mass = probs[:, start:end].sum(dim=1)  # (mbsz,)
            if label == "ap":
                tp = probs[rows, diag_cols]
                stats["true_positive_softmax"] = tp.mean().item()
                stats["inbatch_positive_softmax"] = (block_mass - tp).mean().item()
            elif label.startswith("neg_"):
                own = probs[rows, start + diag_cols]
                other = block_mass - own
                hard_neg_diag = own if hard_neg_diag is None else hard_neg_diag + own
                hard_neg_offdiag = other if hard_neg_offdiag is None else hard_neg_offdiag + other
            else:
                stats[_NAME[label]] = block_mass.mean().item()
        if hard_neg_diag is not None:
            stats["hard_negative_softmax"] = hard_neg_diag.mean().item()
            stats["inbatch_negative_softmax"] = hard_neg_offdiag.mean().item()

        # Cross-entropy over just the true-positive column + each anchor's own
        # mined hard-negative column, from raw logits restricted to that subset
        # (ignores all in-batch columns).
        neg_starts = [s for label, s, _ in blocks if label.startswith("neg_")]
        if neg_starts:
            cols = [diag_cols.unsqueeze(1)]  # tp column per row
            cols += [(s + diag_cols).unsqueeze(1) for s in neg_starts]
            subset_cols = torch.cat(cols, dim=1)  # (mbsz, 1 + n_neg)
            sub_logits = logits.gather(1, subset_cols)
            targets = torch.zeros(mbsz, dtype=torch.long, device=logits.device)  # tp at position 0
            ce = torch.nn.functional.cross_entropy(sub_logits, targets)
            stats["hard_negative_loss"] = ce.item()
    return stats


def score_block_cosines(raw_scores, blocks, offset, begin):
    """Raw (pre-temperature) cosines off the score matrix: anchor↔true-positive
    (ap-block diagonal) and anchor↔hardest-own-mined-negative (max over the
    neg_i block diagonals)."""
    with torch.no_grad():
        s = raw_scores.float()
        mbsz = s.size(0)
        rows = torch.arange(mbsz, device=s.device)
        diag_cols = offset + begin + rows  # true-positive column per row
        stats = {"true_positive_cosine": s[rows, diag_cols].mean().item()}
        neg_starts = [start for label, start, _ in blocks if label.startswith("neg_")]
        if neg_starts:
            own = torch.stack([s[rows, start + diag_cols] for start in neg_starts], dim=1)
            stats["best_hard_negative_cosine"] = own.max(dim=1).values.mean().item()
    return stats
