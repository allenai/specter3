"""(2026-11-28, user: "add denseOn or whichever model is the best on mteb under 150M params as a baseline to table 6")
Small (<= ~150M) general embedders as TEST baselines, registered in-process into devfull's model registry (shared harness untouched), as
scratch/mxbai/mxbai_reg.py does for mxbai. Import AFTER the runner module that sets the cache.

- denseon (lightonai/DenseOn, 149M, Apache-2.0, released 2026-03): ModernBERT-base, CLS pooling, 768-d, cosine; its own prompts
  "query: " on the query side and "document: " on candidates (config_sentence_transformers.json), on every set (as mxbai's fixed query prefix);
  512 tokens (sentence_bert_config.json). Card: best base-size dense retriever on BEIR (56.20 nDCG@10, self-reported).
- ultrabert-150m (dmis-lab/UltraBERT-Embed-150M, 151M, Apache-2.0, 2026-10): CLS pooling, 768-d; query prompt
  "Instruct: Given a question, retrieve passages that answer the question\nQuery: ", documents raw (its config); highest self-reported
  MTEB(eng, v2) score near this size (67.24). Needs trust_remote_code; tried only if it loads in our env.
"""
from devfull import models
from devfull4 import run

SMALL = {
    "denseon": dict(kind="st", model="lightonai/DenseOn", prompted=True, params="149M", batch_size=128, qprefix="query: ", dprefix="document: ", max_len=512),
    "ultrabert-150m": dict(kind="st", model="dmis-lab/UltraBERT-Embed-150M", prompted=True, params="151M", batch_size=128,
                           qprefix="Instruct: Given a question, retrieve passages that answer the question\nQuery: ", dprefix="", max_len=512, remote=True),
}
for k, v in SMALL.items():
    models.REGISTRY.setdefault(k, v)

_ST = models.STEmbedder


class _SmallST(_ST):
    def __init__(self, model, *a, **k):
        spec = next((v for v in SMALL.values() if v["model"] == str(model)), None)
        if spec is None:
            return super().__init__(model, *a, **k)
        k["max_seq_length"] = spec["max_len"]
        if spec.get("remote"):
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(model, device=k.get("device", "cuda"), trust_remote_code=True, model_kwargs={"torch_dtype": "auto"})
            self.m.max_seq_length = spec["max_len"]; self.m.prompts = {"query": "", "document": ""}; self.m.default_prompt_name = None
            self.m.eval(); self.batch_size = k.get("batch_size", 32)
        else:
            super().__init__(model, *a, **k)


models.STEmbedder = _SmallST
_pre = run._prefixes
run._prefixes = lambda spec, mspec: (mspec["qprefix"], mspec["dprefix"]) if mspec.get("dprefix") is not None and mspec.get("qprefix") is not None else _pre(spec, mspec)
