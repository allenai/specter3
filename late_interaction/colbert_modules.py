"""Custom sentence-transformers modules for the ColBERT arms (saved inside the model, so train and eval agree).

InstructionMask: removes the task-instruction tokens from the QUERY side of MaxSim. Queries are formatted as
    [<native marker, e.g. "[Q] ">]Instruct: {task}\nQuery: {text}
The encoder still attends to the instruction; only the scoring mask (features["attention_mask"], as left by
MultiVectorMask) is cleared for the span from the "Instruct" token through the first "Query:" (inclusive).
Tokens before the span (BOS / "[Q]" marker) and the query text itself stay scored. Rows without the span are
left untouched. Place it right after MultiVectorMask.

Loading a saved model needs this file importable: put /weka/shriya/specter3/colbert_ft on sys.path / PYTHONPATH
(modules.json records the type as "colbert_modules.InstructionMask").
"""
from __future__ import annotations

import torch
from torch import Tensor

from sentence_transformers.base.modules.module import Module

START_TEXT = "Instruct"
END_TEXT = "\nQuery:"


class InstructionMask(Module):
    config_keys: list[str] = ["start_ids", "end_ids", "max_span"]
    forward_kwargs: set[str] = {"task"}

    def __init__(self, start_ids: list[int] | None = None, end_ids: list[int] | None = None, max_span: int = 128) -> None:
        super().__init__()
        self.start_ids = list(start_ids) if start_ids else None   # token ids of "Instruct"
        self.end_ids = list(end_ids) if end_ids else None         # token ids of "Query", ":" (as tokenized after "\n")
        self.max_span = max_span
        self.last_stats: dict = {}

    def on_model_ready(self, model) -> None:
        if self.start_ids is None or self.end_ids is None:
            self.resolve_with_tokenizer(model.tokenizer)

    def resolve_with_tokenizer(self, tokenizer) -> None:
        probe = "Instruct: Given a query, find relevant passages from scientific papers.\nQuery: deep learning"
        ids = tokenizer(probe, add_special_tokens=False)["input_ids"]
        toks = tokenizer.convert_ids_to_tokens(ids)
        s = tokenizer("Instruct", add_special_tokens=False)["input_ids"]
        if ids[:len(s)] != s:
            raise ValueError(f"cannot locate the 'Instruct' start tokens: {toks[:4]}")
        # end marker = the tokens spelling "Query:" in context (the preceding "\n" may be merged with ".")
        e = tokenizer("Query:", add_special_tokens=False)["input_ids"]
        pos = [i for i in range(len(ids) - len(e) + 1) if ids[i:i + len(e)] == e]
        if len(pos) != 1:
            raise ValueError(f"cannot locate the 'Query:' end tokens in {toks}")
        self.start_ids, self.end_ids = s, e

    def span_mask(self, input_ids: Tensor) -> Tensor:
        """[B, T] bool, True on the instruction span of each row (all False for rows without one)."""
        B, T = input_ids.shape
        dev = input_ids.device
        ns, ne = len(self.start_ids), len(self.end_ids)
        if T < ns + ne:
            return torch.zeros(B, T, dtype=torch.bool, device=dev)
        pos = torch.arange(T, device=dev)

        def first_match(pattern: list[int]):
            n = len(pattern)
            m = torch.ones(B, T - n + 1, dtype=torch.bool, device=dev)
            for k, tid in enumerate(pattern):
                m &= input_ids[:, k:T - n + 1 + k] == tid
            has = m.any(1)
            return has, m.int().argmax(1)

        has_s, s = first_match(self.start_ids)
        # the instruction starts within the first few tokens (after BOS / a native marker such as "[Q] ")
        has_s &= s <= 8
        # first "Query:" after the start
        n = ne
        m = torch.ones(B, T - n + 1, dtype=torch.bool, device=dev)
        for k, tid in enumerate(self.end_ids):
            m &= input_ids[:, k:T - n + 1 + k] == tid
        m &= pos[None, :T - n + 1] > s[:, None]
        has_e = m.any(1)
        e = m.int().argmax(1) + n - 1                       # last token of "Query:"
        ok = has_s & has_e & (e - s < self.max_span)
        return ok[:, None] & (pos[None, :] >= s[:, None]) & (pos[None, :] <= e[:, None])

    def forward(self, features: dict[str, Tensor], task: str | None = None) -> dict[str, Tensor]:
        if task != "query" or "input_ids" not in features or self.start_ids is None:
            return features
        span = self.span_mask(features["input_ids"])
        mask = features["attention_mask"].bool()
        new_mask = mask & ~span
        # never leave a query without scored tokens (instruction-only / empty query): keep the original mask there
        empty = ~new_mask.any(1)
        if bool(empty.any()):
            new_mask[empty] = mask[empty]
        if self.training:  # cumulative counters over training forwards (logged by train_colbert.py)
            st = self.last_stats or {"rows": 0, "rows_with_instruction": 0, "tokens_masked": 0, "tokens_scored": 0}
            st["rows"] += int(span.size(0)); st["rows_with_instruction"] += int(span.any(1).sum())
            st["tokens_masked"] += int((mask & ~new_mask).sum()); st["tokens_scored"] += int(new_mask.sum())
            self.last_stats = st
        features["attention_mask"] = new_mask
        return features

    def save(self, output_path: str, *args, safe_serialization: bool = True, **kwargs) -> None:
        self.save_config(output_path)
