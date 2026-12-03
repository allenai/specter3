"""LSEPair objective (arXiv:2602.12727) — a multi-positive, pairwise log-sum-exp loss.

For a query q with its positive ROWS {(p_i, N_i)} in the batch (N_i = that row's OWN
filter-mined hard negatives), plus cross-query in-batch documents B_q:

    L_q = log( 1 + Σ_i exp(-s(q,p_i)) · [ Σ_{n∈N_i} e^{s(q,n)} + Σ_{n∈B_q\\masked} e^{s(q,n)} ] )
        = logsumexp( {0} ∪ { s(q,n) - s(q,p_i) : i, n∈N_i∪B_q } )          # stable form

Key design (per Aman):
  * Negatives are NOT pooled across a query's positives: p_i is contrasted only against
    its own N_i (+ the shared cross-query B_q). A doc reused across positives happens only
    if it is independently that positive's mined negative.
  * B_q = documents from OTHER queries in the batch (their positives AND mined negatives) —
    same in-batch set as the GIST loss uses. Same-query docs (co-positives) are excluded by
    construction (group mask), and the ModernBERT filter additionally drops cross-query
    false negatives — exactly as the filter-guide does, reused here (self._fg).
  * Single positive per query ⇒ this reduces to standard InfoNCE.

Standalone from filter_guide.py so both objectives can be A/B compared. Non-cached
(plain forward); port to gradient-caching later if memory needs it.
"""
from __future__ import annotations
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from .filter_guide import _decode_column, _strip_prompt, _serialize, _retain_scores, _dedup_neg_idx

logger = logging.getLogger(__name__)


class LSEPairLoss(nn.Module):
    def __init__(self, model, temperature: float = 0.01):
        super().__init__()
        self.model = model
        self.scale = 1.0 / temperature
        self._fg = None          # set by install_lsepair_filter() to enable filter masking
        self._calls = 0

    # ---- text decode (reuses the filter-guide helpers; strips training prompts) ----
    def _column_texts(self, sentence_features):
        texts = [_decode_column(self, sf) for sf in sentence_features]
        texts[0] = _strip_prompt(texts[0], self._fg["prompt_strip"])
        cs = self._fg.get("candidate_strip")
        if cs:
            texts[1:] = [_strip_prompt(col, cs) for col in texts[1:]]
        return texts

    def forward(self, sentence_features, labels):
        reps = [self.model(sf)["sentence_embedding"] for sf in sentence_features]
        anchors = F.normalize(reps[0], dim=-1)                 # (B, d)
        docs = [F.normalize(r, dim=-1) for r in reps[1:]]      # K1 tensors (B,d): [pos, neg_1..neg_K]
        B = anchors.size(0)
        K1 = len(docs)                                         # 1 (positive) + num_negatives
        doc_emb = torch.cat(docs, dim=0)                       # (K1*B, d), order [pos | neg1 | ... | negK]
        sim = (anchors @ doc_emb.t()) * self.scale             # (B, K1*B): sim[i, m] = scale·<q_i, doc_m>
        # own-neg columns for row i are doc indices (1+c)*B + i, c=0..K-2 (the K negatives)
        own_cols = torch.arange(1, K1, device=sim.device) * B  # (K,)

        # decode candidate texts (for filter masking and/or dedup) whenever the filter is installed
        doc_txt = None
        if self._fg is not None:
            texts = self._column_texts(sentence_features)
            a_txt, pos_txt = texts[0], texts[1]
            doc_txt = [t for col in texts[1:] for t in col]    # aligned with doc_emb order

        # TRAIN only. Eval datasets are keyed to HardNegInfoNCELoss (own hard negs, no
        # filter/in-batch), so this objective never runs in eval and needs no eval branch here.
        if labels is None:
            raise ValueError("LSEPairLoss needs a `label` column carrying group_id (query id) for training.")
        groups = labels.view(-1).to(anchors.device)           # (B,)
        doc_group = groups.repeat(K1)                          # (K1*B,) query each doc belongs to

        # cross-query mask: doc m usable as an in-batch negative for row i iff it belongs to a
        # DIFFERENT query. This automatically excludes p_i itself and all same-query co-positives.
        cross = doc_group.unsqueeze(0).ne(groups.unsqueeze(1))  # (B, K1*B) True = eligible in-batch neg
        drop = torch.zeros_like(cross)                         # True = filter says remove -> drop

        if self._fg is not None:
            setting, shape, thr = self._fg["setting"], self._fg["task_shape"], self._fg["threshold"]
            idx = cross.nonzero(as_tuple=False)                # (P, 2): [row i, doc m]
            triples = [_serialize(setting, a_txt[i], pos_txt[i], doc_txt[m], task_shape=shape)
                       for i, m in idx.tolist()]
            retain = _retain_scores(self, triples) if triples else torch.empty(0)
            n_masked = 0
            for (i, m), r in zip(idx.tolist(), retain.tolist()):
                if r < thr:
                    drop[i, m] = True; n_masked += 1
            self._calls += 1
            if self._calls % 50 == 1:
                tot = int(cross.sum())
                logger.info("[lsepair] call %d: filter masked %d/%d cross-query in-batch (%.1f%%) at retain<%.3f",
                            self._calls, n_masked, tot, 100.0 * n_masked / max(tot, 1), thr)

        eligible = cross & ~drop                               # (B, K1*B)

        losses = []
        for g in torch.unique(groups):
            rows = (groups == g).nonzero(as_tuple=True)[0]
            zs = [sim.new_zeros(1)]                            # the "1+" baseline: exp(0)
            for i in rows.tolist():
                s_pi = sim[i, i]                               # positive of row i (positive block, index i)
                neg_idx = torch.cat([own_cols + i, eligible[i].nonzero(as_tuple=True)[0]])
                if doc_txt is not None:                        # dedup by text across own + cross-query union
                    neg_idx = _dedup_neg_idx(neg_idx, doc_txt, doc_txt[i])
                s_neg = sim[i, neg_idx]
                zs.append(s_neg - s_pi)
            losses.append(torch.logsumexp(torch.cat(zs), dim=0))
        return torch.stack(losses).mean()


class GroupPreservingBatchSampler:
    """Yield batches made of COMPLETE query groups (never splitting a query's positive rows
    across batches), so LSEPair jointly optimizes all of a query's positives in one step.
    Greedily packs whole groups up to `batch_size`; a group is never split."""
    def __init__(self, labels, batch_size: int, drop_last: bool = True, seed: int = 0):
        import collections
        groups = collections.OrderedDict()
        for i, l in enumerate(labels):
            groups.setdefault(int(l), []).append(i)
        self.group_list = list(groups.values())
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self._len = sum(1 for _ in self._batches(0))  # deterministic count for HF trainer

    def _batches(self, epoch):
        import random
        rng = random.Random(self.seed + epoch)
        order = [g[:self.batch_size] for g in self.group_list]  # cap pathological groups
        rng.shuffle(order)
        batch = []
        for g in order:
            if batch and len(batch) + len(g) > self.batch_size:
                yield batch; batch = []
            batch.extend(g)
        if batch and not self.drop_last:
            yield batch

    def __iter__(self):
        it = self._batches(self.epoch); self.epoch += 1
        return it

    def __len__(self):
        return self._len


def install_lsepair_filter(loss: "LSEPairLoss", tok, mdl, threshold: float, setting: str,
                           prompt_strip: str | None, candidate_strip: str | None = None,
                           task_shape: str = "triplet", maxlen: int = 512, infer_bs: int = 64):
    """Attach the remove/retain ModernBERT filter so cross-query in-batch false negatives are
    dropped (same mechanism as filter_guide). Without this, LSEPair still runs — cross-query
    negatives are then taken as-is (only same-query co-positives are excluded, by group mask)."""
    loss._fg = {"tok": tok, "mdl": mdl, "threshold": threshold, "setting": setting,
                "prompt_strip": prompt_strip, "candidate_strip": candidate_strip,
                "task_shape": task_shape, "maxlen": maxlen, "infer_bs": infer_bs}
    logger.info("[lsepair] filter installed: setting=%s shape=%s threshold=%.4f prompt_strip=%r candidate_strip=%r",
                setting, task_shape, threshold, prompt_strip, candidate_strip)
    return loss
