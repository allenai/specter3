"""hyb-gate objective for a multi-vector (ColBERT) student.

Subclass of sentence-transformers 6's CachedMultiVectorMultipleNegativesRankingLoss (GradCache:
embed in no-grad mini-batches, score the whole batch, cache per-embedding grads, re-embed with grad).
It keeps that class's contrastive term (each anchor against every candidate column of every row in the
cross-rank batch, i.e. its own positive + 10 hard negatives + all other rows' candidates) and adds the two
pieces of the dense recipe (configs/recipe_mt_hyb_gate.yaml, specter3.st_patches.patch_cached_gist_mask_control):

  - same-query masking: in-batch positives of OTHER rows of the same anchor are true positives, so they
    are masked out of the softmax (label column 0 = query-group id, prepended by data_train when
    spec.query_group_label is set);
  - zerank-2 distillation: KL(teacher || student) over each row's [positive, neg_1..neg_K] for rows that
    carry teacher scores (label columns 1..K+1; NaN = no target, e.g. quote's plain rows).

Scores are MeanMaxSim (MaxSim / number of scored query tokens), so they live in roughly [-1, 1] like the
dense cosine and the dense recipe's temperatures (0.05 contrastive, 0.05 / 2.0 for the KL) carry over.

  - GIST guide false-negative masking (added 2026-11-10; the dense recipe's gist_guide microsoft/harrier-oss-v1-0.6b,
    gist_margin -0.1 absolute, gist_mask_explicit_negs false): the frozen dense guide embeds the same texts the
    student sees (student input_ids decoded, native "[Q] "/"[D] " markers stripped, so it gets the hyb-gate
    formatting "Instruct: ..\nQuery: .." / raw documents). For anchor i with guide cosine g, every candidate of
    ANOTHER row (its positive and its 10 negatives) with g(a_i, cand) > g(a_i, pos_i) + 0.1 is masked out of
    the softmax; the row's own positive and own explicit negatives are never masked. Same rule as
    specter3.st_patches.patch_cached_gist_mask_control with contrast_anchors/positives off.

NOTE: recipe_mt_hyb_gate.yaml does NOT set loss.gist_mask_same_query (default False), i.e. the dense hyb-gate run
had no same-query masking. It is kept here as an option (mask_same_query) because the user asked for it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from sentence_transformers.multi_vector_encoder.losses import CachedMultiVectorMultipleNegativesRankingLoss
from sentence_transformers.multi_vector_encoder.scoring import colbert_scores, mean_colbert_scores
from sentence_transformers.util import (
    all_gather_padded,
    cat_padded_token_embeddings,
    get_rank,
    stack_padded_token_embeddings,
)


def _dist_ready() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _all_gather_1d(x: Tensor) -> Tensor:
    x = x.contiguous()
    parts = [torch.empty_like(x) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(parts, x)
    return torch.cat(parts)


def _all_gather_nd(x: Tensor) -> list[Tensor]:
    x = x.contiguous()
    parts = [torch.empty_like(x) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(parts, x)
    return parts


class ColbertGistKLLoss(CachedMultiVectorMultipleNegativesRankingLoss):
    def __init__(self, model, *, temperature: float = 0.05, kd_weight: float = 1.0,
                 kd_student_temp: float = 0.05, kd_teacher_temp: float = 2.0,
                 mask_same_query: bool = True, guide=None, guide_margin: float = -0.1,
                 guide_batch_size: int = 64, guide_strip: tuple[str, ...] = (), has_group_label: bool = True,
                 score_fn: str = "meanmaxsim", **kw):
        # meanmaxsim (default): MaxSim / #scored query tokens, in [-1, 1] like a cosine -> the dense temperatures apply.
        # maxsim: the raw ColBERT sum (pplx-late's released scoring); temperatures are then in sum units (ColBERT
        # convention: temperature 1.0, kd_student_temp 1.0).
        if score_fn not in ("meanmaxsim", "maxsim"):
            raise ValueError(score_fn)
        self.score_fn = score_fn
        super().__init__(model, scale=1.0 / temperature,
                         similarity_fct=mean_colbert_scores if score_fn == "meanmaxsim" else colbert_scores, **kw)
        self.kd_weight = kd_weight
        self.kd_student_temp = kd_student_temp
        self.kd_teacher_temp = kd_teacher_temp
        self.mask_same_query = mask_same_query
        self.has_group_label = has_group_label   # label column 0 = query-group id (staged rows always carry it)
        self.guide_margin = guide_margin
        self.guide_batch_size = guide_batch_size
        self.guide_strip = tuple(guide_strip)
        # Frozen guide kept OUT of the module tree (not saved, not optimised, not moved with the loss).
        object.__setattr__(self, "_guide", guide)
        if guide is not None:
            guide.requires_grad_(False)
            guide.eval()
        self._guide_reps: list[Tensor] | None = None
        self._labels: Tensor | None = None
        self.last_stats: dict = {}

    def get_config_dict(self):
        d = super().get_config_dict()
        d.update(score_fn=self.score_fn, kd_weight=self.kd_weight, kd_student_temp=self.kd_student_temp,
                 kd_teacher_temp=self.kd_teacher_temp, mask_same_query=self.mask_same_query,
                 guide=None if self._guide is None else "frozen dense guide, cosine", guide_margin=self.guide_margin,
                 guide_margin_strategy="absolute", guide_mask_explicit_negs=False)
        return d

    def forward(self, sentence_features, labels: Tensor | None = None) -> Tensor:
        # The base forward never hands labels to calculate_loss; stash them. The backward hook that
        # re-embeds with grad doesn't need them (it only replays the cached embedding gradients).
        self._labels = labels
        if self._guide is not None:
            self._guide_reps = [self._embed_guide(sf) for sf in sentence_features]
        try:
            return super().forward(sentence_features, labels)
        finally:
            self._labels = None
            self._guide_reps = None

    @torch.no_grad()
    def _embed_guide(self, sf) -> Tensor:
        """[B, d] L2-normalised guide embeddings of one column: decode the student's (truncated) input_ids and
        re-tokenise for the guide, as CachedGISTEmbedLoss does (must_retokenize)."""
        tok = self.model.tokenizer
        texts = tok.batch_decode(sf["input_ids"], skip_special_tokens=True)
        if self.guide_strip:
            out = []
            for t in texts:
                t = t.lstrip()
                for pre in self.guide_strip:
                    if pre and t.startswith(pre):
                        t = t[len(pre):].lstrip(" ")
                        break
                out.append(t)
            texts = out
        g = self._guide
        reps = []
        for b in range(0, len(texts), self.guide_batch_size):
            feats = g.preprocess(texts[b:b + self.guide_batch_size])
            feats = {k: (v.to(g.device) if hasattr(v, "to") else v) for k, v in feats.items()}
            reps.append(F.normalize(g(feats)["sentence_embedding"].float(), dim=-1))
        return torch.cat(reps)

    def calculate_loss(self, reps, masks_chunks, *, with_backward: bool = False) -> Tensor:
        catted = [cat_padded_token_embeddings(r, m) for r, m in zip(reps, masks_chunks)]
        anchors, q_mask = catted[0]
        docs = [e for e, _ in catted[1:]]
        dmasks = [m for _, m in catted[1:]]
        B, N = anchors.size(0), len(docs)
        dev = anchors.device

        labels = self._labels
        gid = teacher = None
        if labels is not None and labels.dim() == 2:
            labels = labels.to(dev, torch.float32)
            if self.has_group_label:
                gid, teacher = (labels[:, 0] if self.mask_same_query else None), labels[:, 1:]
            else:
                teacher = labels
            if teacher.size(1) != N:
                teacher = None  # label layout doesn't match the candidate columns: no KD
        offset = 0
        gid_all = gid
        if self.gather_across_devices:
            gathered = [all_gather_padded(e, m, with_grad=True) for e, m in zip(docs, dmasks)]
            docs = [e for e, _ in gathered]
            dmasks = [m for _, m in gathered]
            offset = get_rank() * B
            if gid is not None and _dist_ready():
                gid_all = _all_gather_1d(gid)
        # (B_global, N, T, D); the scorer flattens rows x columns row-major, so column index = g*N + c.
        docs_stacked, dmask_stacked = stack_padded_token_embeddings(docs, dmasks)
        B_global = docs_stacked.size(0)
        pos_idx = (torch.arange(B, device=dev) + offset) * N

        g_anchor = g_docs = None
        if self._guide_reps is not None:
            g_anchor = self._guide_reps[0].to(dev)                              # [B, d]
            g_cols = [g.to(dev) for g in self._guide_reps[1:]]
            if self.gather_across_devices and _dist_ready():
                g_cols = [torch.cat(_all_gather_nd(g)) for g in g_cols]
            g_docs = torch.stack(g_cols, dim=1)                                  # [B_global, N, d]
        n_guide_masked = n_guide_masked_pos = 0

        use_kd = self.kd_weight > 0 and teacher is not None
        if use_kd:
            valid_all = ~torch.isnan(teacher[:, 0])
            kd_n = max(1, int(valid_all.sum()))
        n_masked = 0
        losses = []
        for b in range(0, B, self.score_mini_batch_size):
            e = min(b + self.score_mini_batch_size, B)
            m = e - b
            scores = self.similarity_fct(anchors[b:e], docs_stacked, queries_mask=q_mask[b:e],
                                         documents_mask=dmask_stacked)  # [m, B_global*N], MeanMaxSim
            logits = scores * self.scale
            if gid is not None:
                eq = gid[b:e, None] == gid_all[None, :]                       # [m, B_global]
                rows = torch.arange(m, device=dev)
                eq[rows, offset + b + rows] = False                            # keep the row's own positive
                mask = torch.zeros(m, B_global * N, dtype=torch.bool, device=dev)
                mask[:, 0::N] = eq                                             # other same-query positives
                n_masked += int(mask.sum())
                logits = logits.masked_fill(mask, float("-inf"))
            if g_docs is not None:
                g = torch.einsum("md,gnd->mgn", g_anchor[b:e], g_docs)        # [m, B_global, N] guide cosine
                rows = torch.arange(m, device=dev)
                g_pos = g[rows, offset + b + rows, 0]                          # guide score of the own positive
                gmask = g > (g_pos[:, None, None] - self.guide_margin)        # absolute margin (-0.1 => > pos + 0.1)
                gmask[rows, offset + b + rows, :] = False                      # own positive + own explicit negatives
                n_guide_masked += int(gmask.sum())
                n_guide_masked_pos += int(gmask[:, :, 0].sum())
                logits = logits.masked_fill(gmask.reshape(m, B_global * N), float("-inf"))
            loss_mb = F.cross_entropy(logits, pos_idx[b:e], reduction="sum") / B
            if use_kd:
                valid = valid_all[b:e]
                if bool(valid.any()):
                    own_idx = pos_idx[b:e, None] + torch.arange(N, device=dev)[None, :]   # [m, N]
                    own = torch.gather(scores, 1, own_idx)[valid]                        # [v, N]
                    stu = F.log_softmax(own / self.kd_student_temp, dim=-1)
                    tea = F.log_softmax(teacher[b:e][valid] / self.kd_teacher_temp, dim=-1)
                    kl = (tea.exp() * (tea - stu)).sum()
                    loss_mb = loss_mb + self.kd_weight * kl / kd_n
            if with_backward:
                loss_mb.backward()
                loss_mb = loss_mb.detach()
            losses.append(loss_mb)
        self.last_stats = {"n_same_query_masked": n_masked, "kd_rows": int(kd_n) if use_kd else 0,
                           "n_guide_masked": n_guide_masked, "n_guide_masked_inbatch_pos": n_guide_masked_pos,
                           "q_tokens_scored_mean": float(q_mask.sum(1).float().mean()),
                           "B_global": B_global}
        return torch.stack(losses).sum()
