from __future__ import annotations
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sentence_transformers import SentenceTransformer

from specter3.diagnostics import append_stats


class HardNegInfoNCELoss(nn.Module):
    """InfoNCE loss computed only over explicit hard negatives (no in-batch negatives).

    Each row's loss is -log(exp(sim(a,p)/τ) / (exp(sim(a,p)/τ) + Σ_k exp(sim(a,n_k)/τ))),
    where the denominator includes only the row's own hard negatives, not other batch rows.
    """

    def __init__(self, model: SentenceTransformer, scale: float = 20.0, loss_cfg=None) -> None:
        super().__init__()
        self.model = model
        self.scale = scale
        self.log_diagnostics = bool(loss_cfg is not None and loss_cfg.log_loss_diagnostics)

    def forward(self, sentence_features: Iterable[dict[str, Tensor]], labels: Tensor) -> Tensor:
        embeddings = [self.model(sf)["sentence_embedding"] for sf in sentence_features]
        # embeddings[0]: [B, D] anchors; embeddings[1]: [B, D] positives; embeddings[2:]: hard negatives
        a = embeddings[0]
        all_docs = torch.stack(embeddings[1:], dim=1)          # [B, 1+K, D]
        cos = F.cosine_similarity(a.unsqueeze(1).expand_as(all_docs), all_docs, dim=-1)  # [B, 1+K] raw cosine
        sims = cos * self.scale
        if self.log_diagnostics:
            self._log_diagnostics_fn(cos)
        targets = torch.zeros(sims.size(0), dtype=torch.long, device=sims.device)
        return F.cross_entropy(sims, targets)
    
    def _log_diagnostics_fn(self, cos):
        with torch.no_grad():
            stats = {"true_positive_cosine": cos[:, 0].mean().item()}
            if cos.size(1) > 1:
                stats["best_hard_negative_cosine"] = cos[:, 1:].max(dim=1).values.mean().item()
            append_stats(stats)
