"""Use the remove/retain ModernBERT filter (the model that built the eval set + hard
negatives) as the GIST guide. Instead of masking in-batch candidates by cosine similarity
(guide_sim > pos_sim - margin), we mask candidate j for anchor i iff the filter classifies
(anchor_i, positive_i, candidate_j) as *remove* — i.e. score_retain < threshold.

Scope: IN-BATCH candidates only (off-diagonal of the anchor-positive matrix and of each
explicit-negative slot). The diagonal (true positive) and each anchor's OWN hard negs are
protected — the latter were already filter-retained at data-construction time.

Single-GPU / gather_across_devices=False is assumed so all candidate texts are local.
"""
from __future__ import annotations
import logging
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


def load_filter(model_dir: str, device: str | None = None, maxlen: int = 512):
    """Load the filter onto the current process's own device. Each DDP rank calls this
    independently (gather_across_devices=False), so `device` defaults to this process's
    local device via accelerate's PartialState rather than a hardcoded "cuda" (which would
    place every rank's copy on cuda:0)."""
    rank = None
    if device is None:
        from accelerate import PartialState
        state = PartialState()
        device = state.device
        rank = state.process_index
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    l2i = mdl.config.label2id
    assert l2i.get("remove") == 0 and l2i.get("retain") == 1, f"bad label map {l2i}"
    logger.info("[filter-guide] rank=%s loaded ModernBERT filter from %s onto %s (maxlen=%d)",
                rank, model_dir, device, maxlen)
    return tok, mdl


def _serialize(setting: str, anchor: str, positive: str, candidate: str,
               task_shape: str = "triplet") -> str:
    # Per the remove/retain filter input contract: pairwise (query-style) labels the
    # first field "Query:", triplet (anchor-style) labels it "Anchor text:". Same three
    # texts either way (anchor==query for pairwise).
    first = "Query" if task_shape == "pairwise" else "Anchor text"
    return (
        f"Dataset setting: {setting}\n\n"
        f"Task shape: {task_shape}\n\n"
        f"{first}:\n{anchor.strip()}\n\n"
        f"Reference known relevant text:\n{positive.strip()}\n\n"
        f"Candidate under review:\n{candidate.strip()}"
    )


def _decode_column(loss, sentence_feature) -> list[str]:
    """Decode a column's per-sample texts from tokenized input_ids, handling flash-attn
    DataCollatorWithFlattening packing (cu_seq_lens_q) exactly like the guide-decode patch."""
    model = loss.model
    model = getattr(model, "module", model)  # unwrap DistributedDataParallel
    tok = model.tokenizer
    input_ids = sentence_feature["input_ids"]
    cu = sentence_feature.get("cu_seq_lens_q")
    if cu is not None and input_ids.dim() == 2 and input_ids.shape[0] == 1:
        flat = input_ids[0]
        cu = cu.tolist()
        return [tok.decode(flat[cu[i]:cu[i + 1]], skip_special_tokens=True) for i in range(len(cu) - 1)]
    return tok.batch_decode(input_ids, skip_special_tokens=True)


@torch.inference_mode()
def _retain_scores(loss, triples: list[str]) -> torch.Tensor:
    """Return P(retain) for each serialized triple. Batched, bf16, on the filter device."""
    fg = loss._fg
    tok, mdl, maxlen = fg["tok"], fg["mdl"], fg["maxlen"]
    out = []
    bs = fg["infer_bs"]
    for i in range(0, len(triples), bs):
        enc = tok(triples[i:i + bs], padding=True, truncation=True, max_length=maxlen,
                  pad_to_multiple_of=8, return_tensors="pt")
        enc = {k: v.to(mdl.device) for k, v in enc.items()}
        p = torch.softmax(mdl(**enc).logits, dim=-1)[:, 1].float()
        out.append(p)
    return torch.cat(out) if out else torch.empty(0)


def _strip_prompt(texts: list[str], prompt: str | None) -> list[str]:
    if not prompt:
        return texts
    p = prompt.strip()
    out = []
    for t in texts:
        s = t.strip()
        # ST prepends the prompt string; strip it (allow a stray leading space/newline).
        if s.startswith(p):
            s = s[len(p):].lstrip()
        out.append(s)
    return out


def _dedup_neg_idx(neg_idx, doc_txt, pos_text):
    """Keep each candidate TEXT once across a row's negative set, and drop any candidate identical
    to the row's positive. Returns a LongTensor of surviving doc indices."""
    seen = {pos_text}
    keep = []
    for m in neg_idx.tolist():
        t = doc_txt[m]
        if t not in seen:
            seen.add(t); keep.append(m)
    return neg_idx.new_tensor(keep, dtype=torch.long)


def _fg_forward(self, sentence_features, labels):
    """Wrap forward to capture decoded per-column texts before embedding. The filter
    is fed RAW query/positive/candidate, so strip the instruction prefixes the model
    trains on: the query prefix off the anchor column, and the doc/candidate prefix
    off every candidate column (positive + negatives)."""
    sfs = list(sentence_features)
    texts = [_decode_column(self, sf) for sf in sfs]
    texts[0] = _strip_prompt(texts[0], self._fg["prompt_strip"])   # anchor carries the query prefix
    cand_strip = self._fg.get("candidate_strip")
    if cand_strip:
        texts[1:] = [_strip_prompt(col, cand_strip) for col in texts[1:]]  # positive + negatives carry the doc prefix
    self._col_texts = texts
    return self._fg["orig_forward"](self, sfs, labels)


def _apply_dedup_masks(masks, col_texts, B, ncols):
    """For each anchor i, ensure each candidate TEXT counts as a negative at most once (and drop any
    candidate identical to the anchor's own positive). Marks duplicates True in `masks` on top of the
    filter masks. col_texts = [anchor, pos, neg_1..neg_K]; candidate column c ↔ col_texts[1+c]."""
    cand_texts = col_texts[1:]                           # cand_texts[c][j]; c=0 is the positive column
    n = 0
    for i in range(B):
        seen = {cand_texts[0][i]}                        # the anchor's positive text
        for c in range(ncols):
            for j in range(B):
                if c == 0 and j == i:
                    continue                             # the anchor's positive (target) — never mask
                if masks[c][i, j]:
                    continue                             # already filter-masked
                t = cand_texts[c][j]
                if t in seen:
                    masks[c][i, j] = True; n += 1
                else:
                    seen.add(t)
    return n


def _fg_calculate_loss(self, reps, reps_guided, with_backward: bool = False):
    """GIST loss where the in-batch mask is decided by the remove/retain filter, not cosine.
    Assumes gather_across_devices=False (single GPU): candidate index j aligns with _col_texts[*][j].

    TRAIN only: filter-masked cross-query in-batch + own hard negs, with duplicate-text negatives
    deduped. Eval datasets are keyed to HardNegInfoNCELoss, so this loss never runs in eval."""
    import torch
    if self.gather_across_devices:
        raise RuntimeError("filter-guide requires gather_across_devices=False (single GPU)")
    anchors = torch.cat(reps[0])
    candidates = [torch.cat(r) for r in reps[1:]]        # [positives, neg_1..neg_K], each (B, d)
    B = anchors.size(0)
    ncols = len(candidates)     # 1 (pos) + K

    thr = self._fg["threshold"]; setting = self._fg["setting"]; shape = self._fg.get("task_shape", "triplet")
    a_txt = self._col_texts[0]; cand_txt = self._col_texts[1:]   # cand_txt[c][j], c: 0=pos,1..K=negs
    pos_txt = self._col_texts[1]
    range_labels = torch.arange(0, B, device=anchors.device)

    # ---- build all filter triples for off-diagonal in-batch entries, across ap + neg slots ----
    triples, coords = [], []   # coords: (matrix_index tc, i, j)
    for c in range(ncols):
        for i in range(B):
            for j in range(B):
                if i == j:      # diagonal: true positive (c==0) or own hard neg (c>0) -> protect
                    continue
                triples.append(_serialize(setting, a_txt[i], pos_txt[i], cand_txt[c][j], task_shape=shape))
                coords.append((c, i, j))
    retain = _retain_scores(self, triples) if triples else torch.empty(0)
    # mask[c] is (B,B) bool: True = mask this entry (filter says remove)
    masks = [torch.zeros(B, B, dtype=torch.bool, device=anchors.device) for _ in range(ncols)]
    n_scored = len(coords); n_masked = 0
    for (c, i, j), r in zip(coords, retain.tolist()):
        if r < thr:
            masks[c][i, j] = True; n_masked += 1

    # ---- dedup: a candidate TEXT is a negative for anchor i at most once ----
    n_dedup = _apply_dedup_masks(masks, self._col_texts, B, ncols)

    self._fg["last_mask_rate"] = (n_masked / n_scored) if n_scored else 0.0
    self._fg["_calls"] = self._fg.get("_calls", 0) + 1
    if self._fg["_calls"] % 50 == 1:
        logger.info("[filter-guide] setting=%s call %d: masked %d/%d in-batch (%.1f%%) at retain<%.3f; deduped %d",
                    setting, self._fg["_calls"], n_masked, n_scored, self._fg["last_mask_rate"]*100, thr, n_dedup)

    # ---- assemble scores with filter+dedup mask applied (set masked entries to -inf) ----
    scores = []
    for c in range(ncols):
        sim = self.sim_matrix(anchors, candidates[c])   # (B,B)
        sim = sim.clone()
        sim[masks[c]] = float("-inf")
        scores.append(sim)
    scores = torch.cat(scores, dim=1) / self.temperature
    loss = self.cross_entropy_loss(scores, range_labels) * len(scores) / B
    if with_backward:
        loss.backward()
        loss = loss.detach()
    return loss


def install_filter_guide(loss, tok, mdl, threshold: float, setting: str,
                         prompt_strip: str | None, candidate_strip: str | None = None,
                         task_shape: str = "triplet", maxlen: int = 512, infer_bs: int = 64):
    """Attach the filter to a CachedGISTEmbedLoss instance and patch forward/calculate_loss (class-level,
    gated on the presence of self._fg so only filter-guide instances are affected).

    prompt_strip    : instruction prefix prepended to the anchor/query column.
    candidate_strip : TYPE prefix prepended to the positive+negative columns (None/"" if none)."""
    from sentence_transformers.sentence_transformer.losses import cached_gist_embed as cge
    cls = cge.CachedGISTEmbedLoss
    if not getattr(cls, "_fg_patched", False):
        orig_forward = cls.forward
        orig_calc = cls.calculate_loss
        def forward(self, sentence_features, labels):
            if getattr(self, "_fg", None) is not None:
                self._fg.setdefault("orig_forward", orig_forward)
                return _fg_forward(self, sentence_features, labels)
            return orig_forward(self, sentence_features, labels)
        def calculate_loss(self, reps, reps_guided, with_backward=False):
            if getattr(self, "_fg", None) is not None:
                return _fg_calculate_loss(self, reps, reps_guided, with_backward)
            return orig_calc(self, reps, reps_guided, with_backward)
        cls.forward = forward
        cls.calculate_loss = calculate_loss
        cls._fg_patched = True
    loss._fg = {"tok": tok, "mdl": mdl, "threshold": threshold, "setting": setting,
                "prompt_strip": prompt_strip, "candidate_strip": candidate_strip,
                "task_shape": task_shape, "maxlen": maxlen, "infer_bs": infer_bs, "last_mask_rate": 0.0}
    logger.info("[filter-guide] installed on device=%s: setting=%s shape=%s threshold=%.4f maxlen=%d prompt_strip=%r candidate_strip=%r",
                mdl.device, setting, task_shape, threshold, maxlen, prompt_strip, candidate_strip)
    return loss