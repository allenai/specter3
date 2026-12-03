"""Precomputed GIST guide embeddings (loss.gist_guide_cache): a frozen guide too large to run during training (e.g. an 8B embedder) is
encoded once over every text the run's guide will see, keyed by the text EXACTLY as the loss decodes it from the student's tokens
(st_patches._decode_main_inputs). At train time the loss hashes the decoded texts and gathers their embeddings; no guide model is loaded.
Directory layout: keys.npy (uint64, sorted: first 8 bytes of sha1(text), big-endian) + emb.npy (float16 [n, dim], L2-normalised, same
order), both memory-mapped (shared page cache across ranks). A missing text gets a zero vector (cosine 0 -> never masked) and is counted."""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import torch

logger = logging.getLogger("specter3")


def key64(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode("utf-8", "surrogatepass")).digest()[:8], "big")


class GuideCache:
    def __init__(self, path: str):
        self.path = path
        self.keys = np.load(f"{path}/keys.npy", mmap_mode="r")
        self.emb = np.load(f"{path}/emb.npy", mmap_mode="r")
        self.hits = self.misses = self.calls = 0
        logger.info("[guide-cache] %s: %d texts x %d dims", path, len(self.keys), self.emb.shape[1])

    def lookup(self, texts: list[str], device) -> torch.Tensor:
        ks = np.fromiter((key64(t) for t in texts), dtype=np.uint64, count=len(texts))
        idx = np.clip(np.searchsorted(self.keys, ks), 0, len(self.keys) - 1)
        ok = self.keys[idx] == ks
        out = np.zeros((len(texts), self.emb.shape[1]), dtype=np.float16)
        if ok.any():
            out[ok] = self.emb[np.sort(idx[ok])][np.argsort(np.argsort(idx[ok]))]   # sorted gather from the memmap, original order
        self.hits += int(ok.sum()); self.misses += int((~ok).sum()); self.calls += 1
        if self.calls in (1, 10, 100, 500) or self.calls % 2000 == 0:
            logger.info("[guide-cache] calls %d: hit rate %.5f (%d misses)", self.calls, self.hits / max(1, self.hits + self.misses), self.misses)
        return torch.from_numpy(out).to(device=device, dtype=torch.float32)
