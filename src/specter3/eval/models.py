"""Model list (configs/eval/models.yaml), encoders and the on-disk embedding cache."""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import os
import re
import uuid
from pathlib import Path

import numpy as np
import yaml

from specter3.eval.data import config_file

MODELS_FILE = config_file("models.yaml")
LONG_CONTEXT = 32768
# patembed-large's own (query, document) prompts on the PatenTEB sets, from its config_sentence_transformers.json
PATENTEB_PROMPTS = {
    "patenteb_retrieval_in": ("encode query for same document retrieval: ", "encode document for same retrieval: "),
    "patenteb_retrieval_out": ("encode query for different document retrieval: ", "encode document for different retrieval: "),
    "patenteb_retrieval_mixed": ("encode query for mixed document retrieval: ", "encode document for mixed retrieval: "),
    "patenteb_title2full": ("encode title query for document retrieval: ", "encode document for retrieval: "),
    "patenteb_problem2full": ("encode problem query for document retrieval: ", "encode document for retrieval: "),
    "patenteb_effect2full": ("encode effect query for document retrieval: ", "encode document for retrieval: "),
    "patenteb_effect2substance": ("encode effect query for substance retrieval: ", "encode substance for retrieval: "),
    "patenteb_problem2solution": ("encode problem query for solution retrieval: ", "encode solution for retrieval: "),
}


def select_models(which: str, rerankers: bool = False) -> dict[str, dict]:
    """A name, a group or a model id (comma-separated) -> {name: spec}. An unknown name is loaded as a Sentence Transformers id."""
    known = yaml.safe_load(open(MODELS_FILE))
    for extra in filter(None, os.environ.get("SPECTER3_MODELS", "").split(",")):   # --models of scripts/evaluate.py
        known.update(yaml.safe_load(open(extra)) or {})
    out = {}
    for item in which.split(","):
        group = {n: s for n, s in known.items() if s.get("group") == item}
        if group:
            out.update(group)
        elif item in known:
            out[item] = known[item]
        else:
            name = "__".join(item.rstrip("/").split("/")[-2:])   # runs/specter3-small -> runs__specter3-small: never a listed model's name
            out[name] = {"id": item, "prompts": "all"}
    if rerankers:
        out.update({n: s for n, s in known.items() if s.get("group") == "rerankers"})
    ordered = {}   # an ensemble reads its members' saved results, so they are scored before it
    for n, s in out.items():
        ordered.update({m: known[m] for m in s.get("members", []) if m not in out})
    return {**ordered, **{n: s for n, s in out.items() if not s.get("members")}, **{n: s for n, s in out.items() if s.get("members")}}


def in_env(env: str | None) -> bool:
    """Whether this interpreter can load the models of environment `env` (scripts/setup_env.sh)."""
    if env == "late":
        try:
            import sentence_transformers
        except ImportError:
            return False
        return hasattr(sentence_transformers, "MultiVectorEncoder")
    if env == "decider":
        return importlib.util.find_spec("pplx_decider") is not None
    return True


def env_python(env: str) -> str | None:
    """The interpreter of environment `env`: SPECTER3_VENVS/<env> or <clone>/.venvs/<env>; None if it is not set up."""
    root = os.environ.get("SPECTER3_VENVS") or Path(__file__).resolve().parents[3] / ".venvs"
    py = Path(root) / env / "bin" / "python"
    return str(py) if py.exists() else None


def prefixes(spec: dict, s: dict) -> tuple[str, str]:
    """(query prefix, document prefix) of a model on a set."""
    use = spec.get("prompts", "all")
    if use == "patenteb":   # patembed-large: its own prompts on the PatenTEB sets, the task instruction in its style elsewhere
        if s["name"] in PATENTEB_PROMPTS:
            return PATENTEB_PROMPTS[s["name"]]
        return s["prompt"].strip().rstrip(".") + ": ", "encode document for retrieval: "
    prompted = s.get("prompt") and (use == "all" or (use == "asymmetric" and not s.get("symmetric")))
    # prompt ablations: another instruction for some parts (part_prompts) or for every prompted set (default_prompt)
    prompt = spec.get("part_prompts", {}).get(s["part"], spec.get("default_prompt", s.get("prompt")))
    query = spec.get("query_prefix") or (f"Instruct: {prompt}\nQuery: " if prompted else "")
    if s.get("symmetric") and not prompted and "symmetric_query_prefix" in spec:   # e.g. a document prompt on both sides
        query = spec["symmetric_query_prefix"]
    return query, spec.get("doc_prefix", "")


class Cache:
    """Embeddings on disk, keyed by the exact text encoded; float16, as the report's results were scored."""

    def __init__(self, root: str, name: str, max_len: int):
        self.dir = os.path.join(root, name.replace("/", "_"), f"len{max_len}")
        os.makedirs(self.dir, exist_ok=True)
        self.index, self.chunks = {}, []
        for f in sorted(glob.glob(f"{self.dir}/*.npz")):
            self._add(np.load(f))

    @staticmethod
    def key(side: str, text: str) -> bytes:
        return hashlib.sha1((side + "\x1f" + text).encode("utf-8", "surrogatepass")).digest()

    def _add(self, z):
        self.index.update({k.tobytes(): (len(self.chunks), i) for i, k in enumerate(z["keys"])})
        self.chunks.append(z["vals"])

    def put(self, keys: list[bytes], vals: np.ndarray):
        z = {"keys": np.frombuffer(b"".join(keys), np.uint8).reshape(len(keys), 20), "vals": vals.astype(np.float16)}
        np.savez(f"{self.dir}/{uuid.uuid4().hex[:12]}.npz", **z)
        self._add(z)

    def get(self, keys: list[bytes]) -> np.ndarray:
        return np.stack([self.chunks[c][i] for c, i in (self.index[k] for k in keys)]).astype(np.float32)


def _title_abstract(text: str, sep: str, lone_abstract: bool) -> str:
    """'Title: T\nAbstract: A' -> 'T<sep>A' for the encoder-only models. With `lone_abstract`, also after a prompt and for a bare 'Abstract: A'."""
    head, body = "", text
    if lone_abstract and (m := re.match(r"(.{1,400}?: )(?=\s*(Title|Abstract):)", text, re.S)):
        head, body = m.group(1), text[m.end():]
    if m := re.fullmatch(r"\s*Title:\s*(.*?)\n\s*Abstract:\s*(.*)", body, re.S):
        return head + (m.group(1).strip() + sep + m.group(2).strip()).strip()
    if lone_abstract and (m := re.fullmatch(r"\s*Abstract:\s*(.*)", body, re.S)):
        return head + m.group(1).strip()
    return head + body.strip()


class Embedder:
    def __init__(self, name: str, spec: dict, cache_dir: str, device: str = "cuda"):
        self.name, self.spec, self.device, self.model = name, spec, device, None
        self.cache_dir = cache_dir
        self._caches: dict[int, Cache] = {}

    def _load(self, max_seq_length: int):
        import torch
        if self.spec.get("loader") == "hf":
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.spec["id"])
            self.model = AutoModel.from_pretrained(self.spec["id"], dtype=torch.bfloat16).to(self.device).eval()
            return
        from sentence_transformers import SentenceTransformer
        kwargs = {"torch_dtype": "auto"}
        if self.spec.get("attention") == "eager" and max_seq_length <= 4096:
            kwargs["attn_implementation"] = "eager"
        self.model = SentenceTransformer(self.spec["id"], device=self.device, model_kwargs=kwargs)
        self.model.max_seq_length = max_seq_length
        self.model.prompts = {"query": "", "document": ""}
        self.model.default_prompt_name = None
        self.model.eval()

    def _encode(self, texts: list[str], long: bool, max_len: int) -> np.ndarray:
        if self.model is None or getattr(self, "_max_len", None) != max_len:
            self._load(max_len)
            self._max_len = max_len
        batch = self.spec.get("batch_size", 128 if self.spec.get("loader") == "hf" else 32)
        if long:
            batch = 1 if (self.spec.get("attention") == "eager" or batch <= 16) else 4
        elif self.spec.get("attention") == "eager":
            batch = min(batch, 16)
        if self.spec.get("loader") == "hf":
            return self._encode_hf(texts, batch, max_len)
        return self.model.encode(texts, batch_size=batch, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

    def _encode_hf(self, texts: list[str], batch: int, max_len: int) -> np.ndarray:
        import torch
        sep = self.spec.get("sep", " {sep} ").format(sep=self.tok.sep_token)
        texts = [_title_abstract(t, sep, self.spec.get("strip_abstract_label", False)) for t in texts]
        order = np.argsort([-len(t) for t in texts], kind="stable")
        out = [None] * len(texts)
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                idx = order[i:i + batch]
                enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt",
                               return_token_type_ids=False).to(self.device)
                h = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = ((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9) if self.spec.get("pooling", "mean") == "mean" else h[:, 0]).float()
                e = (e if self.spec.get("score") == "l2" else torch.nn.functional.normalize(e, dim=1)).cpu().numpy()
                for j, v in zip(idx, e):
                    out[j] = v
        return np.stack(out)

    def embed(self, texts: list[str], side: str, long: bool = False) -> np.ndarray:
        """Embeddings of `texts` (already prefixed), encoding only what is not cached."""
        # The same document may be truncated in one set and read in full in another.
        max_len = LONG_CONTEXT if long else self.spec.get("max_seq_length", 4096)
        if max_len not in self._caches:
            self._caches[max_len] = Cache(self.cache_dir, self.name, max_len)
        cache = self._caches[max_len]
        keys = [Cache.key(side, t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in cache.index}
        order = sorted(todo, key=lambda k: len(todo[k]))
        for i in range(0, len(order), 20000):
            chunk = order[i:i + 20000]
            cache.put(chunk, self._encode([todo[k] for k in chunk], long, max_len))
        return cache.get(keys)


class Reranker:
    """Cross-encoder scoring each (query, candidate) pair."""

    def __init__(self, name: str, spec: dict, device: str = "cuda"):
        from sentence_transformers import CrossEncoder
        self.name, self.spec = name, spec
        self.model = CrossEncoder(spec["id"], device=device, max_length=spec.get("max_seq_length", 4096), model_kwargs={"torch_dtype": "auto"})

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        s = self.model.predict([pairs[i] for i in order], batch_size=self.spec.get("batch_size", 32), show_progress_bar=False, convert_to_numpy=True)
        out = np.empty(len(pairs), np.float32)
        out[order] = s
        return out


class Late:
    """Late-interaction (multi-vector) model scored with MaxSim. Needs the late environment (scripts/setup_env.sh late)."""

    def __init__(self, name: str, spec: dict, device: str = "cuda"):
        from specter3.late_interaction.scoring import MaxSimScorer
        self.name, self.spec = name, spec
        self.scorer = MaxSimScorer(spec["id"], device, batch_size=spec.get("batch_size", 32), doc_max_length=spec.get("max_seq_length", 8192),
                                   trust_remote_code=spec.get("trust_remote_code", False))
        self.scorer.set_query_length(spec.get("query_length", spec.get("max_seq_length", 8192)))

    def encode(self, queries: list[str], docs: list[str]):
        import torch
        batch = self.scorer.batch_size
        while True:
            try:
                self.scorer.encode_queries(queries)
                self.scorer.encode_documents(docs)
                break
            except torch.OutOfMemoryError:
                self.scorer._release_device_state()
                if self.scorer.batch_size <= 1:
                    raise
                self.scorer.batch_size //= 2
        self.scorer.batch_size = batch

    def sim(self, query: int, docs: list[int], mean: bool = False) -> np.ndarray:
        """MaxSim of one encoded query against encoded documents; `mean` divides by the query's token count."""
        s = self.scorer.score(query, docs).numpy()
        return s / max(1, self.scorer._q[query].shape[0]) if mean else s


class Decider:
    """pplx-decider: one request per (query, candidate) pair, scored by the logit margin of Yes over No. The request
    carries no task instruction. Needs the decider environment (scripts/setup_env.sh decider)."""

    INSTRUCTION = "Should a search for the query return the candidate?"
    CRITERIA = {"true": "Yes: the candidate is a relevant result for the query.",
                "false": "No: the candidate is not a relevant result for the query."}

    def __init__(self, name: str, spec: dict, device: str = "cuda"):
        import torch
        from pplx_decider import Decider as Model
        self.name, self.spec = name, spec
        self.model = Model.from_pretrained(spec["id"], device=device, fast=spec.get("fast", True), max_length=spec.get("max_seq_length", 32768))

        class Readout(torch.nn.Module):
            """The decision head in float32. The stock head is a bfloat16 Linear, whose rounded logits tie many margins."""

            def __init__(self, weight):
                super().__init__()
                self.register_buffer("weight", weight.detach().float())

            def forward(self, x):
                return torch.nn.functional.linear(x.float(), self.weight)

        self.model.readout = Readout(self.model.readout.weight)

    @classmethod
    def request(cls, query: str, candidate: str) -> dict:
        return {"state": f"Query:\n{query}\n\nCandidate:\n{candidate}",
                "questions": {"relevant": {"type": "noul", "instructions": cls.INSTRUCTION, "criteria": cls.CRITERIA}}}

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out, chunk = np.empty(len(pairs), np.float32), self.spec.get("chunk", 2000)
        for i in range(0, len(order), chunk):
            idx = order[i:i + chunk]
            logits = self.model.logits([self.request(*pairs[j]) for j in idx])
            for j, lg in zip(idx, logits):
                no, yes = next(iter(lg.values()))   # a noul question returns [false, true]
                out[j] = yes - no
        return out


def build(name: str, spec: dict, cache_dir: str, device: str = "cuda"):
    loader = spec.get("loader", "st")
    if loader == "late":
        return Late(name, spec, device)
    if loader == "decider":
        return Decider(name, spec, device)
    if loader == "cross_encoder":
        return Reranker(name, spec, device)
    return Embedder(name, spec, cache_dir, device)
