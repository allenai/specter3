"""Scoring backends for the dev_full headroom round.

Every backend exposes `score_pairs(queries, docs, pairs) -> list[float]` semantics
indirectly through `score_dataset`, but the two families need different plumbing:

  * bi-encoders (qwen3-emb-*, harrier-*, specter2-*) embed each unique text ONCE
    and take cosines -- so a 2000x100 candidate set costs ~one forward pass per
    unique document, not per pair.
  * the cross-encoder (zerank-2) must see every (query, candidate) pair.

Prompting follows specter3.instructions exactly:
    query = "Instruct: {prompt}\n" + "Query: " + text        (no query_type in dev.yaml)
    doc   = text                                             (no candidate_type in dev.yaml)
SentenceTransformer's own configured prompts are cleared so the only instruction
applied is the registry one.
"""
from __future__ import annotations

import os

import numpy as np

MAX_SEQ_LENGTH = 4096   # matches configs/base.yaml model.max_seq_length

REGISTRY: dict[str, dict] = {
    "qwen3-emb-4b":   dict(kind="st", model="Qwen/Qwen3-Embedding-4B", prompted=True, params="4B",
                         batch_size=16),
    "qwen3-emb-0.6b": dict(kind="st", model="Qwen/Qwen3-Embedding-0.6B", prompted=True, params="0.6B",
                         batch_size=64),
    "harrier-0.6b":   dict(kind="st", model="microsoft/harrier-oss-v1-0.6b", prompted=True, params="0.6B",
                         batch_size=64),
    "harrier-270m":   dict(kind="st", model="microsoft/harrier-oss-v1-270m", prompted=True, params="270M",
                         batch_size=128),
    # SPECTER2 is not instruction-aware (BERT + task adapter, title[SEP]abstract input),
    # so it runs unprompted. "sym" = proximity adapter on both sides (paper<->paper);
    # "asym" = adhoc_query adapter on the query side, proximity on the document side
    # (the model card's recipe for query->paper retrieval).
    "specter2-prx":     dict(kind="specter2", mode="sym", prompted=False, params="110M",
                         batch_size=128,
                         model="allenai/specter2_base + proximity (both sides)"),
    "specter2-base": dict(kind="specter2", mode="none", prompted=False, params="110M",
                         batch_size=128,
                         model="allenai/specter2_base (no adapter, CLS)"),
    "specter2-prx-qry": dict(kind="specter2", mode="asym", prompted=False, params="110M",
                         batch_size=128,
                         model="allenai/specter2_base + adhoc_query (query) / proximity (doc)"),
    # "-fix" (2026-10-26): text that is not "Title: ...\nAbstract: ..." (search queries, claims, passages, mentions) goes in as plain text,
    # as the SPECTER2 card feeds queries; the two configs above fed it as "[SEP]text" (empty title + separator). Separate names so the
    # content-addressed cache (keyed on the text BEFORE this formatting) cannot hand back the old embeddings.
    "specter2-prx-fix": dict(kind="specter2", mode="sym", prompted=False, params="110M", batch_size=128, untitled_plain=True,
                         model="allenai/specter2_base + proximity (both sides); untitled text without a leading [SEP]"),
    # "-l2" (2026-10-26, user): the fixed input format AND SPECTER2's own geometry: raw (unnormalised) CLS embeddings ranked by
    # negative Euclidean distance (devfull4.run.evaluate: score="l2"), the distance its triplet loss was trained with.
    "specter2-prx-l2": dict(kind="specter2", mode="sym", prompted=False, params="110M", batch_size=128, untitled_plain=True,
                         normalize=False, score="l2",
                         model="allenai/specter2_base + proximity (both sides); untitled text plain; raw CLS, -L2 distance"),
    "specter2-prx-qry-l2": dict(kind="specter2", mode="asym", prompted=False, params="110M", batch_size=128, untitled_plain=True,
                         normalize=False, score="l2",
                         model="allenai/specter2_base + adhoc_query (query) / proximity (doc); untitled text plain; raw CLS, -L2 distance"),
    # "-fixcos": the -l2 configs' cached raw embeddings, L2-normalised and scored by cosine (separates the input fix from the L2 switch;
    # eval only -- cache_as reads the -l2 store, nothing new is embedded)
    "specter2-prx-fixcos": dict(kind="specter2", mode="sym", prompted=False, params="110M", untitled_plain=True, normalize=False,
                         score="cos", cache_as="specter2-prx-l2", model="specter2-prx-l2 embeddings, cosine"),
    "specter2-prx-qry-fixcos": dict(kind="specter2", mode="asym", prompted=False, params="110M", untitled_plain=True, normalize=False,
                         score="cos", cache_as="specter2-prx-qry-l2", model="specter2-prx-qry-l2 embeddings, cosine"),
    "specter2-prx-qry-fix": dict(kind="specter2", mode="asym", prompted=False, params="110M", batch_size=128, untitled_plain=True,
                         model="allenai/specter2_base + adhoc_query (query) / proximity (doc); untitled text without a leading [SEP]"),
    # aug2023refresh: base re-pretrained on a citation set with more recent papers; its proximity adapter is
    # the repo allenai/specter2_aug2023refresh.
    "specter2r-prx":    dict(kind="specter2", mode="sym", prompted=False, params="110M", batch_size=128,
                         base="allenai/specter2_aug2023refresh_base", proximity="allenai/specter2_aug2023refresh",
                         model="allenai/specter2_aug2023refresh_base + specter2_aug2023refresh proximity (both sides)"),
    "specter2r-base":   dict(kind="specter2", mode="none", prompted=False, params="110M", batch_size=128,
                         base="allenai/specter2_aug2023refresh_base",
                         model="allenai/specter2_aug2023refresh_base (no adapter, CLS)"),
    # zerank-2: trained cross-encoder (ZeroEntropy fine-tune of Qwen3-4B). Plain CE --
    # no instruction, as in the earlier headroom rounds.
    "zerank-2":       dict(kind="cross", model="zeroentropy/zerank-2", prompted=False,
                           params="4B", max_length=4096, batch_size=32),
    # pplx-decider (decision models): noul judgement per (task prompt, query, candidate), scored in its own
    # env by /root/specterv3_development/scratch/jev/decider_eval.py, which also writes these caches (`cache` phase).
    # prompted=True only makes the cache key carry the task prompt (the decider reads it as the question, see
    # decider_eval.noul_request); `-noul` caches the raw logit margin true - false, `-noul-prob` the calibrated P(true).
    # The decider reads gsrm's whole reviewer profile at once, so gsrm is not in these caches (list mode splits anchors).
    # `-qv2-` caches use framing v2 (question built from the NL prompt, decider_eval.FRAMES_V2), `-qv0-` no task
    # prompt (zerank-2's input); no infix = v1 (task prompt + generic search question).
    **{f"{name}{frame}-noul{suffix}": dict(kind="cross", decider=True, model=f"perplexity-ai/{name}", prompted=True,
                                           params=params)
       for name, params in (("pplx-decider-v1.2", "27B"), ("pplx-decider-flash-v1.2", "4B"))
       for frame in ("", "-qv2", "-qv0") for suffix in ("", "-prob")},
}


def query_prefix(prompt: str | None) -> str:
    """specter3.instructions.query_prefix with qtype=None."""
    return f"Instruct: {prompt}\nQuery: " if prompt else ""


# ------------------------------------------------------------------- bi-encoders

class STEmbedder:
    """SentenceTransformer bi-encoder (Qwen3-Embedding / harrier)."""

    is_cross_encoder = False

    def __init__(self, model: str, device: str = "cuda", batch_size: int = 32,
                 max_seq_length: int = MAX_SEQ_LENGTH):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device=device, model_kwargs={"torch_dtype": "auto"})
        self.m.max_seq_length = max_seq_length
        # clear the model's built-in prompts: instructions.py formatting is applied by us
        self.m.prompts = {"query": "", "document": ""}
        self.m.default_prompt_name = None
        self.m.eval()
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.m.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)


class Specter2Embedder:
    """allenai/specter2_base + task adapter, CLS pooling, `title[SEP]abstract` input.

    mode="sym"  -> proximity adapter for queries and documents (paper<->paper tasks)
    mode="asym" -> adhoc_query adapter for the query side, proximity for documents
    mode="none" -> NO adapter: plain specter2_base CLS embeddings. arXiv:2303.16750
                   describes Specter2 as adapter-based but never names the adapter,
                   deferring to the OpenReview toolkit defaults, so base-only is the
                   assumption-free reading of their "Specter2" row.
    Requires the `adapters` package (run these two configs under the s2env
    interpreter; see devfull/README.md).
    """

    is_cross_encoder = False
    _TA = None

    def __init__(self, mode: str = "sym", device: str = "cuda", batch_size: int = 64,
                 max_length: int = 512, base: str = "allenai/specter2_base",
                 proximity: str = "allenai/specter2", untitled_plain: bool = False, normalize: bool = True):
        import re
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer
        Specter2Embedder._TA = re.compile(r"\s*Title:\s*(.*?)\n\s*Abstract:\s*(.*)", re.S)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base)
        self.model = AutoAdapterModel.from_pretrained(base)
        self.mode = mode
        if mode != "none":
            self.model.load_adapter(proximity, source="hf", load_as="proximity")
        if mode == "asym":
            self.model.load_adapter("allenai/specter2_adhoc_query", source="hf",
                                    load_as="adhoc_query")
        self.model.eval().to(device)
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.untitled_plain = untitled_plain   # True: text without a Title/Abstract header is fed as-is (no "[SEP]text")
        self.normalize = normalize             # False: raw CLS vectors (SPECTER2 was trained with an L2-distance triplet loss)

    def _split_ta(self, t: str) -> tuple[str | None, str]:
        m = self._TA.match(t)
        return (m.group(1).strip(), m.group(2).strip()) if m else (None if self.untitled_plain else "", t.strip())

    def _set(self, adapter: str) -> None:
        if self.mode == "none":
            self.model.set_active_adapters(None)   # plain base encoder
            return
        self.model.set_active_adapters(adapter)

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i:i + self.batch_size]
                inp = [b if a is None else a + self.tok.sep_token + b for a, b in map(self._split_ta, chunk)]
                enc = self.tok(inp, padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
                emb = self.model(**enc).last_hidden_state[:, 0, :]   # CLS
                emb = self.torch.nn.functional.normalize(emb, dim=1) if self.normalize else emb
                out.append(emb.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        self._set("adhoc_query" if self.mode == "asym" else "proximity")
        return self._embed(texts)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        self._set("proximity")
        return self._embed(texts)


# ------------------------------------------------------------------ cross-encoder

class Zerank2:
    """zeroentropy/zerank-2 via sentence-transformers CrossEncoder (raw "Yes" logits)."""

    is_cross_encoder = True

    def __init__(self, model: str = "zeroentropy/zerank-2", device: str = "cuda",
                 batch_size: int = 16, max_length: int = 4096):
        from sentence_transformers import CrossEncoder
        self.ce = CrossEncoder(model, device=device, max_length=max_length,
                               model_kwargs={"torch_dtype": "auto"})
        self.batch_size = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        s = self.ce.predict(pairs, batch_size=self.batch_size, show_progress_bar=False,
                            convert_to_numpy=True)
        return [float(x) for x in s]


def resolve(config: str) -> tuple[str, dict]:
    """(short_name, spec) for a registry key OR an ad-hoc checkpoint.

    Ad-hoc forms let a FINETUNED SPECTER3 checkpoint be scored on the exact same
    materialized instances as the baselines, with no code change:
        st:/weka/aps/specter3/step2_nl/run1            -> prompted bi-encoder
        st-noprompt:/path/to/ckpt                      -> same, instruction disabled
        st:NAME=/path/to/ckpt                          -> as above, reported as NAME
    """
    if config in REGISTRY:
        return config, REGISTRY[config]
    for tag, prompted in (("st:", True), ("st-noprompt:", False)):
        if config.startswith(tag):
            rest = config[len(tag):]
            name, _, path = rest.partition("=")
            if not path:
                name, path = os.path.basename(rest.rstrip("/")), rest
            return name, dict(kind="st", model=path, prompted=prompted, params="checkpoint",
                              checkpoint=path)
    raise KeyError(f"unknown config {config!r}; known: {sorted(REGISTRY)} "
                   f"or st:/path, st-noprompt:/path")


def build(config: str, device: str = "cuda", **kw):
    _, spec = resolve(config)
    # ST/SentenceTransformer sorts by length internally, so a larger batch mostly
    # buys throughput; sizes are per-model so the 4B configs stay inside 80GB.
    if spec["kind"] == "st":
        return STEmbedder(spec["model"], device=device,
                          **{"batch_size": spec.get("batch_size", 32), **kw})
    if spec["kind"] == "specter2":
        return Specter2Embedder(mode=spec["mode"], device=device,
                                **{k: spec[k] for k in ("base", "proximity", "untitled_plain", "normalize") if k in spec},
                                **{"batch_size": spec.get("batch_size", 128), **kw})
    if spec.get("decider"):
        raise NotImplementedError(f"{config}: score with scratch/jev/decider_eval.py (torch 2.14 venv), which fills "
                                  f"the score cache that devfull4 eval reads")
    if spec["kind"] == "cross":
        return Zerank2(spec["model"], device=device, batch_size=spec["batch_size"],
                       max_length=spec["max_length"], **kw)
    raise NotImplementedError(spec["kind"])
