#!/usr/bin/env python3
"""Contrastive training entrypoint.

Usage:
    python scripts/train.py configs/base.yaml [key=value ...]
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()
import logging
logger = logging.getLogger("specter3")

def patch_cached_gist_to_device():
    """Monkey-patch CachedGISTEmbedLoss.embed_minibatch to fix two
    incompatibilities with sentence-transformers 5.x:
      (a) the post-retokenize `.to(device)` dict comprehension crashes on
          non-tensor values (`modality: str`, `max_length_q/k: int`);
      (b) when the main model uses flash_attention_2, inputs are flattened
          via DataCollatorWithFlattening into a single packed sequence, so
          batch_decode collapses the batch to one concatenated string and the
          guide produces [1, hdim] instead of [batch, hdim]. We split the
          flat input_ids back into per-sample sequences via `cu_seq_lens_q`
          before decoding."""
    from sentence_transformers.sentence_transformer.losses import cached_gist_embed
    from sentence_transformers.sentence_transformer.losses.cached_multiple_negatives_ranking import (
        _create_minibatch,
    )
    from contextlib import nullcontext
    import torch
    RandContext = cached_gist_embed.RandContext

    def _decode_main_inputs(self, sf):
        input_ids = sf["input_ids"]
        cu_seq_lens = sf.get("cu_seq_lens_q")
        if cu_seq_lens is not None and input_ids.dim() == 2 and input_ids.shape[0] == 1:
            flat = input_ids[0]
            cu = cu_seq_lens.tolist()
            return [self.tokenizer.decode(flat[cu[i]:cu[i+1]], skip_special_tokens=True) for i in range(len(cu) - 1)]
        return self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)

    def _guide_texts(self, sentence_feature, sf_mb):
        """gist_guide_prompts_from: this column's student texts with the student's prefix swapped for the guide's, so the guide
        sees the reference recipe's format. None when no override applies (no install, or same prefix: the tokens are reused)."""
        fmt = getattr(self, "_guide_fmt", None)
        col = getattr(self, "_sf_cols", {}).get(id(sentence_feature))
        if fmt is None or col is None:
            return None
        sp, gp = fmt["query"] if col == 0 else fmt["doc"]
        if sp == gp:
            return None
        texts = _decode_main_inputs(self, sf_mb)
        bad = [t[:80] for t in texts if not t.startswith(sp)]
        if bad:
            raise RuntimeError(f"[guide-format {fmt['name']}] column {col}: {len(bad)} texts lack the student prefix {sp!r}, e.g. {bad[0]!r}")
        out = [gp + t[len(sp):] for t in texts]
        if not fmt["logged"].get(col == 0):
            fmt["logged"][col == 0] = True
            logger.info("[guide-format %s] %s column: student %r -> guide %r, e.g. %r", fmt["name"], "query" if col == 0 else "doc",
                        sp[:60], gp[:60], out[0][:120])
        return out

    def _embed_teacher(self, sentence_feature, sf_mb):
        """loss.emb_distill_*: the frozen teacher's embeddings of this minibatch (L2-normalised, first emb_distill_teacher_dims dims), appended
        to self._t_reps[column]. The teacher sees the student's texts with the student's document prompt swapped for its own."""
        cfg = self.emb_cfg; col = self._sf_cols.get(id(sentence_feature))
        if col is None or (cfg["columns"] == "query_pos" and col > 1):
            return
        texts = _decode_main_inputs(self, sf_mb)
        sp, tp = cfg["doc"]
        if col > 0 and sp != tp:
            bad = [t[:80] for t in texts if not t.startswith(sp)]
            if bad:
                raise RuntimeError(f"[emb-distill] column {col}: {len(bad)} texts lack the student document prompt {sp!r}, e.g. {bad[0]!r}")
            texts = [tp + t[len(sp):] for t in texts]
        t = self.emb_teacher
        with torch.no_grad():
            feats = {k: (v.to(t.device) if hasattr(v, "to") else v) for k, v in t.preprocess(texts).items()}
            e = t(feats)["sentence_embedding"].float()
        if cfg["dims"]:
            e = e[:, :cfg["dims"]]
        self._t_reps.setdefault(col, []).append(torch.nn.functional.normalize(e, dim=-1))
        if not cfg.setdefault("logged", set()) >= {min(col, 1)}:
            cfg["logged"].add(min(col, 1))
            logger.info("[emb-distill] teacher %s column e.g. %r", "query" if col == 0 else "doc", texts[0][:120])

    def embed_minibatch(self, sentence_feature, begin, end, with_grad, copy_random_state, random_state=None):
        grad_context = nullcontext if with_grad else torch.no_grad
        random_state_context = nullcontext() if random_state is None else random_state
        sentence_feature_minibatch = _create_minibatch(sentence_feature, begin, end)
        with random_state_context:
            with grad_context():
                random_state = RandContext(*sentence_feature_minibatch.values()) if copy_random_state else None
                reps = self.model(sentence_feature_minibatch)["sentence_embedding"]
            if getattr(self, "_t_collect", False):
                _embed_teacher(self, sentence_feature, sentence_feature_minibatch)
            if getattr(self, "_fg", None) is not None or (getattr(self, "emb_cfg", None) or {}).get("only"):
                # filter-guide: cosine guide reps are unused -> skip the guide forward entirely
                guide_reps = reps.detach()
            else:
                cache = getattr(self, "_guide_cache", None)
                if cache is not None:          # loss.gist_guide_cache: precomputed guide embeddings keyed by the decoded student text
                    with torch.no_grad():
                        return reps, cache.lookup(_decode_main_inputs(self, sentence_feature_minibatch), reps.device), random_state
                with torch.no_grad():
                    swapped = _guide_texts(self, sentence_feature, sentence_feature_minibatch)
                    if swapped is not None or self.must_retokenize:
                        decoded = swapped if swapped is not None else _decode_main_inputs(self, sentence_feature_minibatch)
                        sentence_feature_minibatch = self.guide.preprocess(decoded)
                        sentence_feature_minibatch = {
                            key: (value.to(self.guide.device) if hasattr(value, "to") else value)
                            for key, value in sentence_feature_minibatch.items()
                        }
                    guide_reps = self.guide(sentence_feature_minibatch)["sentence_embedding"]
        return reps, guide_reps, random_state

    cached_gist_embed.CachedGISTEmbedLoss.embed_minibatch = embed_minibatch


def distill_kl(anchors, row_cands, labels, student_temp: float, teacher_temp: float):
    """Summed KL(teacher || student) over the rows of one mini-batch that have teacher scores.
    anchors [m, d]; row_cands: list of [m, d] (each row's positive, then its explicit negatives, aligned with anchors);
    labels [m, 1 + K] teacher scores in the same order (NaN in column 0 = no target for that row).
    Student = cosine(anchor, candidate) / student_temp; teacher = labels / teacher_temp; softmax over the row's candidates."""
    import torch
    import torch.nn.functional as F
    valid = ~torch.isnan(labels[:, 0])
    if not bool(valid.any()):
        return anchors.new_zeros(())
    stu = torch.stack([F.cosine_similarity(anchors, c, dim=-1) for c in row_cands], dim=1)[valid] / student_temp
    tea = labels[valid].to(stu.dtype) / teacher_temp
    log_t = F.log_softmax(tea, dim=-1)
    return (log_t.exp() * (log_t - F.log_softmax(stu, dim=-1))).sum()


def emb_distill_loss(self, reps):
    """loss.emb_distill_*: weight * the distillation term over this device's rows, from the student reps (per column, local, before any
    gather) and the teacher's (self._t_reps). mse (pplx-context / LEAF): mean over queries of ||q_S - q_T||^2 + mean over the rows' documents
    of ||c_S - c_T||^2, both sides L2-normalised. cos_proj (jina-v5 Eq. 1): per row, the sum over its query and document(s) of
    1 - cos(proj(z_S), z_T), averaged over rows (the paper sums over the batch; the mean keeps lambda_D on InfoNCE's per-row scale)."""
    import torch
    import torch.nn.functional as F
    cfg = self.emb_cfg; T = {c: torch.cat(v) for c, v in self._t_reps.items()}
    assert 0 in T and len(T) > 1, f"emb-distill: teacher columns {sorted(T)}"

    def dist(c):
        s = torch.cat(reps[c]).float(); t = T[c].to(s.device)
        if cfg["mode"] == "cos_proj":
            return 1 - F.cosine_similarity(self.emb_proj(s), t, dim=-1)
        return (F.normalize(s, dim=-1) - t).pow(2).sum(-1)
    docs = torch.stack([dist(c) for c in sorted(T) if c > 0], dim=1)
    q = dist(0).mean()
    d = docs.mean(1).mean() if cfg["mode"] == "mse" else docs.sum(1).mean()
    self._last_emb_distill = (float(q.detach()), float(d.detach()))
    out = cfg["weight"] * (q + d)
    if cfg.get("xnce"):
        # cross-model InfoNCE: this device's student queries against the teacher's documents of this device's rows (positives first, then
        # each negative column), teacher-guided false-negative masking (mask where teacher(q, d) > teacher(q, own positive) - margin)
        sq = F.normalize(torch.cat(reps[0]).float(), dim=-1); cols = sorted(c for c in T if c > 0)
        tq, td = T[0].to(sq.device), torch.cat([T[c] for c in cols]).to(sq.device)          # [B, d], [B * n_docs, d]
        b = sq.size(0); own = torch.arange(b, device=sq.device)
        g = tq @ td.T; gpos = g[own, own].unsqueeze(1)
        mask = g > gpos - self.margin; mask[own, own] = False
        logits = (sq @ td.T).masked_fill(mask, float("-inf")) / self.temperature
        x = F.cross_entropy(logits, own)
        self._last_emb_distill = self._last_emb_distill + (float(x.detach()),)
        out = out + cfg["xnce"] * x
    return out


def decode_features(tokenizer, sf) -> list:
    """Texts of one feature dict (padded, or flash-attention packed with cu_seq_lens_q), special tokens dropped."""
    ids = sf["input_ids"]; cu = sf.get("cu_seq_lens_q")
    if cu is not None and ids.dim() == 2 and ids.shape[0] == 1:
        c = cu.tolist()
        return [tokenizer.decode(ids[0][c[i]:c[i + 1]], skip_special_tokens=True) for i in range(len(c) - 1)]
    return tokenizer.batch_decode(ids, skip_special_tokens=True)


def joint_terms(self, sentence_features, reps, reps_guided):
    """loss.joint_* (joint training, 2026-11-03): the jointly trained model's own GIST + KL loss (its Matryoshka dims; same rows, labels and
    guide masks as the main model) + a cross-model ranking loss (the main GIST + KL loss with the main model's queries and the joint
    model's documents; until 2026-11-05 a separate InfoNCE that also masked the anchor's own negatives) + an MSE between the two models'
    L2-normalised embeddings of the same texts (query and documents), all on the joint model's first joint_dims dims. Gradients flow
    into both models. Uncached loss only."""
    import torch
    import torch.nn.functional as F
    from sentence_transformers.sentence_transformer.losses.cached_gist_embed import is_dist_initialized
    J = self.joint; jm = J["model"]; d = J["dims"]; sp, jp = J["doc"]
    t_reps = []
    for col, sf in enumerate(sentence_features):
        texts = decode_features(J["tokenizer"], sf)
        if col > 0 and sp != jp:
            texts = [jp + t[len(sp):] if t.startswith(sp) else jp + t for t in texts]
        feats = {k: (v.to(jm.device) if hasattr(v, "to") else v) for k, v in jm.preprocess(texts).items()}
        t_reps.append([jm(feats)["sentence_embedding"]])
    if not J.get("logged"):
        J["logged"] = True; logger.info("[joint] joint-model doc input e.g. %r", texts[0][:120])
    # 1) the joint model's own ranking loss
    saved = getattr(self, "mrl_dims", None); self.mrl_dims = J["mrl_dims"]
    try:
        r_joint = self.calculate_loss(t_reps, reps_guided, with_backward=False)
    finally:
        self.mrl_dims = saved
    # 2) shared-space embeddings
    S = [F.normalize(torch.cat(r).float(), dim=-1) for r in reps]
    T = [F.normalize(torch.cat(r)[:, :d].float(), dim=-1) for r in t_reps]
    mse = ((S[0] - T[0]) ** 2).sum(-1).mean() + torch.stack([((S[c] - T[c]) ** 2).sum(-1) for c in range(1, len(S))]).mean()
    # 3) cross-model ranking loss: the main GIST loss itself (same guide masks with own negatives protected, same-query masking, zerank KL,
    #    candidate gathering) with the main model's queries and the joint model's documents (first d dims)
    saved = getattr(self, "mrl_dims", None); self.mrl_dims = None
    try:
        x = self.calculate_loss([reps[0]] + [[torch.cat(r)[:, :d]] for r in t_reps[1:]], reps_guided, with_backward=False)
    finally:
        self.mrl_dims = saved
    self._last_joint = (float(r_joint.detach()), float(x.detach()), float(mse.detach()))
    self._joint_calls = getattr(self, "_joint_calls", 0) + 1
    if self._joint_calls % 50 == 1 and (not is_dist_initialized() or torch.distributed.get_rank() == 0):
        logger.info("[joint] call %d: joint-model rank loss %.4f | xnce %.4f | mse %.4f", self._joint_calls, *self._last_joint)
    return J["w_rank"] * r_joint + J["w_x"] * x + J["w_mse"] * mse


def gather_query_groups(gid):
    """all_gather this rank's per-row query-group ids (1-D) in rank order. all_gather needs contiguous tensors; a label-column slice is not."""
    import torch
    gid = gid.contiguous()
    parts = [torch.empty_like(gid) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(parts, gid)
    return torch.cat(parts)


def same_query_mask(gid_rows, gid_all, own_mask):
    """[m, B_global] bool: in-batch positive j belongs to the same query as anchor row r (gid equal), excluding r's own positive."""
    return (gid_rows[:, None] == gid_all[None, :]) & ~own_mask


def spread_out_loss(x):
    """GOR spread-out term (Zhang et al. 2017; as in "When Queries Crowd", EMNLP 2026, Eq. 2): mean squared cosine similarity over the
    off-diagonal pairs of one batch of embeddings (B x D). 0 for B < 2."""
    import torch
    b = x.size(0)
    if b < 2:
        return x.new_zeros(())
    x = torch.nn.functional.normalize(x.float(), dim=-1); g = x @ x.T
    return ((g ** 2).sum() - (g.diagonal() ** 2).sum()) / (b * (b - 1))


def quarto_weight(loss, sentence_feature) -> float:
    """QUARTO batch coefficient ("When Queries Crowd", Eq. 5-6 + App. G): mean over the batch's queries of
    clip(log10(r) / log10(max(len_i, 10)), 0.2, 4.0), len_i = the query's token count under the student tokenizer. Our anchors carry the
    instruction prefix ("Instruct: {prompt}\n{label}: "), which is task-constant and not part of the query, so it is stripped before
    counting. Returns 1.0 when QUARTO is off (loss.quarto_ref unset)."""
    import math, re
    r = getattr(loss, "quarto_ref", None)
    if not r:
        return 1.0
    m = getattr(loss.model, "module", loss.model)                      # DDP / DeepSpeed wrap the model under training
    ids = sentence_feature["input_ids"]; cu = sentence_feature.get("cu_seq_lens_q"); tok = m.tokenizer
    if cu is not None and ids.dim() == 2 and ids.shape[0] == 1:          # flash-attention packed batch: split back into rows
        c = cu.tolist(); texts = [tok.decode(ids[0][c[i]:c[i + 1]], skip_special_tokens=True) for i in range(len(c) - 1)]
    else:
        texts = tok.batch_decode(ids, skip_special_tokens=True)
    texts = [re.sub(r"^Instruct: [^\n]*\n[^:\n]{1,40}: ", "", t, count=1) for t in texts]
    lens = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]
    ws = [min(4.0, max(0.2, math.log10(r) / math.log10(max(n, 10)))) for n in lens]
    return sum(ws) / max(1, len(ws))


def self_align_loss(self, q, d):
    """loss.self_align_* (2026-11-20): weight * alignment of each row's anchor DOCUMENT embedding d (column anchor_doc) to its own query
    embedding q (column anchor). cos: mean 1 - cos(d, q). nce: InfoNCE d_i -> q_i among this device's queries, other rows of the same query
    (same query-group id) masked. Query side detached when stopgrad."""
    import torch
    import torch.nn.functional as F
    cfg = self.align_cfg; t = q.detach() if cfg["stopgrad"] else q
    d, t = F.normalize(d.float(), dim=-1), F.normalize(t.float(), dim=-1)
    cos = (d * t).sum(-1)
    if cfg["mode"] == "cos":
        loss = (1 - cos).mean()
    else:
        logits = d @ t.T
        lab = getattr(self, "_distill_labels", None); own = torch.arange(d.size(0), device=d.device)
        if getattr(self, "mask_same_query", False) and torch.is_tensor(lab) and lab.dim() == 2 and lab.size(0) == d.size(0):
            g = lab[:, 0].to(d.device)
            dup = (g[:, None] == g[None, :]); dup[own, own] = False
            logits = logits.masked_fill(dup, float("-inf"))
        loss = F.cross_entropy(logits / self.temperature, own)
    self._last_align = (float(loss.detach()), float(cos.mean().detach()))
    return cfg["weight"] * loss


def patch_cached_gist_mask_control():
    """Patch CachedGISTEmbedLoss.calculate_loss so that when ``self.mask_explicit_negs``
    is False, the guide false-negative masking is skipped on the EXPLICIT negative columns
    (hard negs kept unmasked); in-batch (ap/aa/pp) masking is unchanged. When the attr is
    absent or True, behaviour is byte-identical to upstream. Only the neg block differs."""
    from sentence_transformers.sentence_transformer.losses import cached_gist_embed
    from sentence_transformers.sentence_transformer.losses.cached_gist_embed import (
        all_gather_with_grad, is_dist_initialized,
    )
    import torch, tqdm

    def calculate_loss(self, reps, reps_guided, with_backward: bool = False):
        if len(reps) != len(reps_guided):
            raise ValueError("reps and reps_guided must have the same length")
        # Optional embedding distillation from a teacher embedder (loss.emb_distill_*): its term first; alone when emb_distill_only.
        losses = []
        # Optional self-alignment (loss.self_align_*, a separate loss instance for the self_align datasets): the LAST column is anchor_doc,
        # never a candidate; its term is added and the column is dropped before the ranking loss.
        if getattr(self, "align_cfg", None) is not None:
            if len(reps) < 3:
                raise ValueError(f"self_align loss got {len(reps)} columns; expected anchor, positive, negatives..., anchor_doc")
            al = self_align_loss(self, torch.cat(reps[0]), torch.cat(reps[-1]))
            reps, reps_guided = reps[:-1], reps_guided[:-1]
            if with_backward:
                al.backward()
                al = al.detach()
            losses.append(al)
            self._al_calls = getattr(self, "_al_calls", 0) + 1
            if self._al_calls % 50 == 1 and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
                logger.info("[self-align] call %d: loss %.4f | mean cos(doc, query) %.4f (x weight %.2f, %s)", self._al_calls,
                            *self._last_align, self.align_cfg["weight"], self.align_cfg["mode"])
        if getattr(self, "emb_cfg", None) is not None:
            self._t_collect = False                       # the teacher ran in the no-grad pass; never in the backward re-embedding
            ed = emb_distill_loss(self, reps)
            if with_backward:
                ed.backward()
                ed = ed.detach()
            losses.append(ed)
            self._ed_calls = getattr(self, "_ed_calls", 0) + 1
            if self._ed_calls % 50 == 1 and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
                logger.info("[emb-distill] call %d: query %.4f docs %.4f (x weight %.2f)%s", self._ed_calls, *self._last_emb_distill[:2],
                            self.emb_cfg["weight"], f" | xnce {self._last_emb_distill[2]:.4f}" if len(self._last_emb_distill) > 2 else "")
            if self.emb_cfg["only"]:
                return sum(losses)
        anchors = torch.cat(reps[0])
        anchors_guide = torch.cat(reps_guided[0])
        candidates = [torch.cat(r) for r in reps[1:]]
        candidates_guide = [torch.cat(r) for r in reps_guided[1:]]
        batch_size = anchors.size(0)
        offset = 0
        if self.gather_across_devices:
            candidates = [all_gather_with_grad(c) for c in candidates]
            candidates_guide = [all_gather_with_grad(c) for c in candidates_guide]
            if is_dist_initialized():
                offset = torch.distributed.get_rank() * batch_size
        range_labels = torch.arange(offset, offset + batch_size, device=anchors.device)
        mask_negs = getattr(self, "mask_explicit_negs", True)
        # Optional teacher distillation (gist_distill_weight > 0): labels = per-row teacher scores [pos, neg_1..neg_K], stashed by forward().
        kd_w = float(getattr(self, "distill_weight", 0.0) or 0.0); kd_lab = getattr(self, "_distill_labels", None)
        # Optional same-query masking (gist_mask_same_query): label column 0 = query-group id; in-batch positives of other rows of the
        # anchor's own query are true positives, so they are masked out of the anchor's positive block (own positive kept).
        gid = gid_all = None
        if getattr(self, "mask_same_query", False) and torch.is_tensor(kd_lab) and kd_lab.dim() == 2:
            gid = kd_lab[:, 0].to(anchors.device, torch.float32).contiguous(); kd_lab = kd_lab[:, 1:]
            gid_all = gather_query_groups(gid) if self.gather_across_devices and is_dist_initialized() else gid
        use_kd = kd_w > 0 and torch.is_tensor(kd_lab) and kd_lab.dim() == 2 and kd_lab.size(1) == len(candidates)
        if use_kd:
            kd_lab = kd_lab.to(anchors.device, torch.float32)
            kd_n = max(1, int((~torch.isnan(kd_lab[:, 0])).sum()))
        # Optional Matryoshka (loss.mrl_dims) and binary quantisation-aware training (loss.mrl_binary): the same loss on the first d dims of
        # every embedding (cos_sim renormalises) and, with mrl_binary, also on their sign vectors through a straight-through estimator
        # (forward +-1, gradient of the identity). The variants are AVERAGED (sentence-transformers' MatryoshkaLoss sums them; averaging
        # keeps the loss scale and so the effective LR of the plain recipe). The guide's masks always use its full embeddings.
        dims = list(getattr(self, "mrl_dims", None) or [None])
        ste = lambda x: x + (torch.sign(x) - x).detach()
        variants = [(d, False) for d in dims] + ([(d, True) for d in dims] if getattr(self, "mrl_binary", False) else [])
        vscale = 1.0 / len(variants)
        for d, binary in variants:
            A = anchors if d is None else anchors[:, :d]
            C = candidates if d is None else [c[:, :d] for c in candidates]
            if binary:
                A, C = ste(A), [ste(c) for c in C]
            for begin in tqdm.trange(0, batch_size, self.mini_batch_size, desc="Calculating loss",
                                     disable=not self.show_progress_bar):
                end = begin + self.mini_batch_size
                ap_sim = self.sim_matrix(A[begin:end], C[0])
                guided_ap_sim = self.sim_matrix(anchors_guide[begin:end], candidates_guide[0])
                guided_sim = guided_ap_sim.diagonal(offset=offset + begin).view(-1, 1)

                def mask_false_negatives(guided_sim_mat, sim_mat, positive_mask=None):
                    if self.margin_strategy == "absolute":
                        mask = guided_sim_mat > (guided_sim - self.margin)
                    else:
                        mask = guided_sim_mat > (guided_sim - guided_sim.abs() * self.margin)
                    if positive_mask is not None:
                        mask = mask & ~positive_mask
                    sim_mat[mask] = -torch.inf
                    return sim_mat

                positive_mask = torch.zeros_like(guided_ap_sim, dtype=torch.bool)
                rows = torch.arange(guided_ap_sim.size(0), device=guided_ap_sim.device)
                positive_mask[rows, offset + begin + rows] = True
                ap_sim = mask_false_negatives(guided_ap_sim, ap_sim, positive_mask=positive_mask)
                if gid is not None:
                    ap_sim[same_query_mask(gid[begin:end], gid_all, positive_mask)] = -torch.inf
                scores = [ap_sim]
                if self.contrast_anchors:
                    aa_sim = self.sim_matrix(A[begin:end], A)
                    guided_aa_sim = self.sim_matrix(anchors_guide[begin:end], anchors_guide)
                    scores.append(mask_false_negatives(guided_aa_sim, aa_sim))
                if self.contrast_positives:
                    pp_sim = self.sim_matrix(C[0][offset + begin: min(offset + end, offset + batch_size)], C[0])
                    guided_pp_sim = self.sim_matrix(candidates_guide[0][offset + begin: min(offset + end, offset + batch_size)], candidates_guide[0])
                    scores.append(mask_false_negatives(guided_pp_sim, pp_sim))
                if len(C) > 1:
                    for i in range(1, len(C)):
                        neg_sim = self.sim_matrix(A[begin:end], C[i])
                        guided_neg_sim = self.sim_matrix(anchors_guide[begin:end], candidates_guide[i])
                        if mask_negs:
                            neg_sim = mask_false_negatives(guided_neg_sim, neg_sim)
                        else:
                            # surgical: still mask cross-row false-neg usages of these negs (they are
                            # in-batch negatives for OTHER anchors), but PROTECT each anchor's OWN hard
                            # neg (the [i, offset+begin+i] diagonal) so it is never masked (HNI-like).
                            neg_protect = torch.zeros_like(guided_neg_sim, dtype=torch.bool)
                            neg_protect[rows, offset + begin + rows] = True
                            neg_sim = mask_false_negatives(guided_neg_sim, neg_sim, positive_mask=neg_protect)
                        scores.append(neg_sim)
                scores = torch.cat(scores, dim=1) / self.temperature
                loss_mbatch = self.cross_entropy_loss(scores, range_labels[begin:end]) * len(scores) / batch_size * vscale
                if use_kd:
                    a_mb = A[begin:end]; lo = offset + begin
                    loss_mbatch = loss_mbatch + kd_w * distill_kl(a_mb, [c[lo:lo + a_mb.size(0)] for c in C], kd_lab[begin:end],
                                                                 self.distill_student_temp, self.distill_teacher_temp) / kd_n * vscale
                if with_backward:
                    loss_mbatch.backward()
                    loss_mbatch = loss_mbatch.detach()
                losses.append(loss_mbatch)
        # Optional spread-out (GOR) regularizer (loss.gist_spread_weight > 0), QUARTO-scaled when loss.quarto_ref is set: over this device's
        # batch, squared off-diagonal cosines among the anchors + among their own positives (not the gathered candidates).
        so_w = float(getattr(self, "spread_weight", 0.0) or 0.0)
        if so_w > 0:
            so = so_w * float(getattr(self, "_quarto_wbar", 1.0)) * (spread_out_loss(anchors) + spread_out_loss(torch.cat(reps[1])))
            self._last_spread = float(so.detach())
            if with_backward:
                so.backward()
                so = so.detach()
            losses.append(so)
        return sum(losses)

    cached_gist_embed.CachedGISTEmbedLoss.calculate_loss = calculate_loss

    # forward() receives the batch labels but upstream never passes them to calculate_loss: stash them for the distillation term.
    if not getattr(cached_gist_embed.CachedGISTEmbedLoss.forward, "_specter3_stash", False):
        _orig_forward = cached_gist_embed.CachedGISTEmbedLoss.forward

        def forward(self, sentence_features, labels=None):
            self._distill_labels = labels
            sentence_features = list(sentence_features)
            self._sf_cols = {id(sf): i for i, sf in enumerate(sentence_features)}   # column of each feature dict (0 = anchor), for the guide-format swap
            self._quarto_wbar = quarto_weight(self, sentence_features[0]) if getattr(self, "spread_weight", 0.0) else 1.0
            self._t_reps, self._t_collect = {}, getattr(self, "emb_cfg", None) is not None   # teacher reps of this batch (emb distillation)
            try:
                return _orig_forward(self, sentence_features, labels)
            finally:
                self._distill_labels = None
                self._t_reps, self._t_collect = {}, False
        forward._specter3_stash = True
        cached_gist_embed.CachedGISTEmbedLoss.forward = forward
