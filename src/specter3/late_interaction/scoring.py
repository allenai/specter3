"""MaxSim scoring for late-interaction (multi-vector) models; used by specter3.eval.

MaxSimScorer encodes queries and documents with a `MultiVectorEncoder` (sentence-transformers >= 6.2). Token embeddings
are parked on CPU in fp16, packed into one `FlatTokenStore` on the device when they fit, and otherwise scored per query
with the model's own `similarity()`.
"""
from __future__ import annotations

import logging

import torch
from tqdm.auto import tqdm


logger = logging.getLogger(__name__)

def resolve_device(device: str | None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sorted_chunks(texts: list[str], chunk: int):
    """Index chunks over `texts`, longest first, so each encode call pads similar lengths."""
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    for s in range(0, len(order), chunk):
        yield order[s:s + chunk]


class FlatTokenStore:
    """All documents' token embeddings as one [total_tokens, dim] tensor on the scoring device.

    Scoring a query against its candidates is then one matmul over the candidates' tokens and a
    per-document max, with no host-device copies or padding per query. Plain MaxSim (sum over query
    tokens of the max over document tokens); a checkpoint scoring MeanMaxSim divides by the query's
    token count, which is constant per query and so ranks identically."""

    # Fraction of free device memory the store may take; the rest is left for the per-query
    # [query_tokens, candidate_tokens] similarity matrix.
    MEMORY_FRACTION = 0.6

    def __init__(self, tokens: torch.Tensor, offsets: torch.Tensor, lengths: torch.Tensor):
        self.tokens, self.offsets, self.lengths = tokens, offsets, lengths

    @classmethod
    def build(cls, docs: list[torch.Tensor], device: str) -> "FlatTokenStore | None":
        """None when the store would not fit on `device` (the caller falls back to per-query
        copies)."""
        lengths = torch.tensor([d.shape[0] for d in docs], dtype=torch.long)
        n_tok, dim = int(lengths.sum()), docs[0].shape[1]
        dtype = docs[0].dtype if device.startswith("cuda") else torch.float32  # no fp16 matmul on CPU
        need = n_tok * dim * torch.tensor([], dtype=dtype).element_size()
        if device.startswith("cuda"):
            free, _ = torch.cuda.mem_get_info(torch.device(device))
            if need > cls.MEMORY_FRACTION * free:
                logger.warning("[maxsim] %d doc tokens need %.1f GB > %.0f%% of %.1f GB free; "
                               "scoring with per-query copies", n_tok, need / 1e9,
                               100 * cls.MEMORY_FRACTION, free / 1e9)
                return None
        elif device != "cpu":
            return None  # mps: keep the per-query path
        tokens = torch.cat(docs).to(device=device, dtype=dtype)
        offsets = torch.cumsum(lengths, 0) - lengths
        logger.info("[maxsim] %d docs / %d tokens on %s (%.1f GB)", len(docs), n_tok, device,
                    need / 1e9)
        return cls(tokens, offsets.to(device), lengths.to(device))

    def maxsim(self, q: torch.Tensor, cand: list[int]) -> torch.Tensor:
        """[len(cand)] MaxSim scores of query token matrix `q` against documents `cand`."""
        dev = self.tokens.device
        c = torch.as_tensor(cand, dtype=torch.long, device=dev)
        lens = self.lengths[c]
        seg = torch.repeat_interleave(torch.arange(len(cand), device=dev), lens)
        starts = torch.repeat_interleave(self.offsets[c] - (torch.cumsum(lens, 0) - lens), lens)
        idx = starts + torch.arange(seg.numel(), device=dev)
        sims = q.to(self.tokens.dtype) @ self.tokens[idx].T                # [q_tok, cand_tok]
        best = torch.full((q.shape[0], len(cand)), float("-inf"), device=dev, dtype=sims.dtype)
        best.scatter_reduce_(1, seg.expand(q.shape[0], -1), sims, reduce="amax")
        return best.float().sum(0)


class MaxSimScorer:
    score_function_name = "maxsim"

    def __init__(self, model_name: str, device: str, batch_size: int = 32,
                 doc_max_length: int = 4096, encode_chunk: int = 2048,
                 trust_remote_code: bool = False):
        from sentence_transformers import MultiVectorEncoder

        model_kwargs = {"dtype": torch.bfloat16} if device.startswith("cuda") else {}
        self.model = MultiVectorEncoder(model_name, device=device, model_kwargs=model_kwargs,
                                        trust_remote_code=trust_remote_code)
        self.device = device
        self.batch_size = batch_size
        self.encode_chunk = encode_chunk
        tr = self.model[0]
        # Attention direction: a checkpoint saved with config.is_causal=False (bidirectional finetune of a decoder,
        # or a natively bidirectional model) must have the flag on every layer too, or SDPA re-applies causality
        # whenever the padding mask is skipped. Then verify what the loaded model actually does.
        am = tr.auto_model
        cfgs = [am.config, getattr(am.config, "text_config", None)]
        if any(getattr(c, "is_causal", None) is False for c in cfgs if c is not None):
            for mod in am.modules():
                if hasattr(mod, "is_causal"):
                    mod.is_causal = False
        with torch.no_grad():
            ia = self.model.tokenizer(["alpha beta gamma"], return_tensors="pt").input_ids.to(device)
            ib = self.model.tokenizer(["alpha beta gamma delta epsilon"], return_tensors="pt").input_ids.to(device)
            delta = float((am(input_ids=ia).last_hidden_state[0, 0].float()
                           - am(input_ids=ib).last_hidden_state[0, 0].float()).abs().max())
        self.attention = "bidirectional" if delta > 0 else "causal"
        logger.info("[maxsim] attention: %s (token-0 change %.4g); modules: %s", self.attention, delta,
                    [type(m).__name__ for m in self.model])
        self.tokenizer = tr.tokenizer
        # Shipped query knobs; "native" restores these, an int query length overrides them.
        self._native_query_length = tr.query_length
        self._native_expansion = dict(tr.query_expansion) if tr.query_expansion else None
        # Backbone context, not `max_seq_length`: that mirrors the shipped document_length
        # (LateOn: 300), which would truncate most abstracts and patents.
        model_max = getattr(tr.auto_model.config, "max_position_embeddings", None) or doc_max_length
        self.doc_length = min(model_max, doc_max_length)
        logger.info("[maxsim] %s: prompts=%s shipped query_length=%s query_expansion=%s "
                    "shipped document_length=%s -> document_length=%d", model_name,
                    self.model.prompts, tr.query_length, tr.query_expansion, tr.document_length,
                    self.doc_length)
        tr.document_length = self.doc_length
        self.query_cap = self.native_query_cap()

    def native_query_cap(self) -> int:
        exp = self._native_expansion
        if exp and exp["strategy"] == "fixed":
            return exp["length"]
        return self._native_query_length or self.model.max_seq_length

    def set_query_length(self, query_length: int | str) -> int:
        """Apply a group's query length; returns the effective token cap.

        "native" restores the checkpoint's own settings. An int raises the real-token cap only: a
        shipped [MASK] expansion keeps its native length as a floor (strategy "min"), so queries
        shorter than it are padded exactly as in training and longer ones pass through unpadded,
        truncated at the cap. (Widening a "fixed" expansion to the cap, as PyLate does, pads a
        19-token query with ~490 scored [MASK] tokens and swamps MaxSim with them.) Checkpoints
        shipping no expansion get none."""
        tr = self.model[0]
        if query_length == "native":
            tr.query_expansion = None  # clear first so the setter's length check can't trip
            tr.query_length = self._native_query_length
            tr.query_expansion = self._native_expansion
        else:
            tr.query_expansion = None
            tr.query_length = int(query_length)
            if self._native_expansion:
                tr.query_expansion = {**self._native_expansion, "strategy": "min",
                                      "length": min(self._native_expansion["length"],
                                                    int(query_length))}
        self.query_cap = self.native_query_cap() if query_length == "native" else int(query_length)
        return self.query_cap

    def query_token_counts(self, texts: list[str]) -> list[int]:
        """Untruncated token counts of the queries as the model sees them (prompt + specials)."""
        prompt = self.model.prompts.get("query") or ""
        enc = self.tokenizer([prompt + t for t in texts], add_special_tokens=True,
                             truncation=False, verbose=False)
        return [len(ids) for ids in enc["input_ids"]]

    def _encode(self, fn, texts: list[str], desc: str) -> list[torch.Tensor]:
        out: list[torch.Tensor | None] = [None] * len(texts)
        n_chunks = (len(texts) + self.encode_chunk - 1) // self.encode_chunk
        for idx in tqdm(_sorted_chunks(texts, self.encode_chunk), total=n_chunks, desc=desc,
                        unit="chunk"):
            embs = fn([texts[i] for i in idx], batch_size=self.batch_size, show_progress_bar=False)
            for i, e in zip(idx, embs):
                out[i] = e.to("cpu", torch.float16)
        return out  # type: ignore[return-value]

    def _release_device_state(self) -> None:
        # Drop the previous dataset's on-device doc store / queries *before* encoding the next
        # dataset; otherwise they (tens of GB for long-doc triplet sets) sit on the GPU during
        # encoding and OOM models with large attention buffers (jina-colbert-v2).
        self._store = None
        self._q_dev = None
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def encode_queries(self, texts: list[str]) -> None:
        self._release_device_state()
        self._q = self._encode(self.model.encode_query, texts, "encode queries")

    def encode_documents(self, texts: list[str]) -> None:
        self._release_device_state()
        self._d = self._encode(self.model.encode_document, texts, "encode documents")
        self._store = FlatTokenStore.build(self._d, self.device)
        if self._store is not None:
            self._q_dev = [q.to(self.device) for q in self._q]

    def score(self, qi: int, cand: list[int]) -> torch.Tensor:
        if self._store is not None:
            return self._store.maxsim(self._q_dev[qi], cand).float().cpu()
        # Fallback when the documents' token embeddings don't fit on the device: per-query copies.
        sims = self.model.similarity([self._q[qi]], [self._d[i] for i in cand], device=self.device)
        return sims[0].float().cpu()

    def info(self) -> dict:
        tr = self.model[0]
        return {"score_function": self.score_function_name, "prompts": dict(self.model.prompts),
                "native_query_cap": self.native_query_cap(),
                "native_query_expansion": self._native_expansion,
                "query_expansion": dict(tr.query_expansion) if tr.query_expansion else None,
                "document_length": self.doc_length, "similarity_fn": self.model.similarity_fn_name,
                "attention": self.attention, "modules": [type(m).__name__ for m in self.model]}
