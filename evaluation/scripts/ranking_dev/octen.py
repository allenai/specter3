"""Octen-Embedding-0.6B as a headroom baseline (registered in-process; shared harness untouched): Qwen3-0.6B embedder, prompted like the
other Qwen3/harrier columns ("Instruct: {task prompt}\\nQuery: " on the query side); documents get the model's own Sentence-Transformers
document prompt, a single space (config_sentence_transformers.json; its base Qwen3-Embedding-0.6B uses ""). Until 2026-10-23 21:40 this
column used "- " (the Octen-8B card's workaround for Qwen3-Embedding-8B NaNs on some first tokens, never reported for 0.6B); those
results are kept in results_octen_dash/. The prefix is part of the cache key, so these embeddings never mix with another model's or
setting's. Import after c500 (needs devfull4.run)."""
from devfull import models
from devfull4 import run

models.REGISTRY["octen-0.6b"] = dict(kind="st", model="Octen/Octen-Embedding-0.6B", prompted=True, params="0.6B", batch_size=64,
                                     doc_prefix=" ")
models.REGISTRY["octen-4b"] = dict(kind="st", model="Octen/Octen-Embedding-4B", prompted=True, params="4B", batch_size=16,
                                   doc_prefix=" ")      # same shipped prompt config as the 0.6B (document prompt " "); 500q only
_prefixes = run._prefixes


def prefixes(spec, mspec):
    q, d = _prefixes(spec, mspec)
    return q, mspec.get("doc_prefix", "") + d


run._prefixes = prefixes

# Octen-4B student checkpoints (2026-10-27): "octen-4b-<run>-s<step>", prompted like the other checkpoint columns, document prompt " "
# (both runs train with model.doc_prompt " "). 500q only (run500.jobs: any name but octen-0.6b -> c500.JOBS).
import glob as _glob, os as _os
O4B_RUNS = {"citmix": "/weka/aps/specter3/multitask_runs/mt_octen4b_citmix", "v2t": "/weka/aps/specter3/multitask_runs/mt_octen4b_citmix_v2t",
            "syn10": "/weka/aps/specter3/multitask_runs/mt_octen4b_synced_neg10",   # syn10: no-teacher all-10 synced neg10 (2026-10-29)
            "mrl": "/weka/aps/specter3/multitask_runs/mt_octen4b_citmix_mrl", "mrlbq": "/weka/aps/specter3/multitask_runs/mt_octen4b_citmix_mrlbq"}   # 2026-10-30
for _tag, _d in O4B_RUNS.items():
    for _c in _glob.glob(f"{_d}/checkpoint-*"):
        models.REGISTRY[f"octen-4b-{_tag}-s{_c.rsplit('-', 1)[1]}"] = dict(kind="st", model=_c, prompted=True, params="4B", batch_size=16,
                                                                           doc_prefix=" ")

# Joint 0.6B + 4B training (2026-11-03): the jointly trained 4B is saved per checkpoint under <checkpoint>/joint_model; registered as
# "octen-4b-joint-s<step>" with Octen's document prompt " " (500q only).
JOINT_DIR = "/weka/aps/specter3/multitask_runs/mt_joint_citmix06_octen4bmrl_v2"   # v2 relaunch (2026-11-04)
for _c in _glob.glob(f"{JOINT_DIR}/checkpoint-*/joint_model"):
    models.REGISTRY[f"octen-4b-joint-s{_c.rsplit('/', 2)[-2].rsplit('-', 1)[1]}"] = dict(kind="st", model=_c, prompted=True, params="4B", batch_size=16,
                                                                                        doc_prefix=" ")
# Joint training from the UNTRAINED bases (2026-11-04 control): registered as "octen-4b-jointbase-s<step>".
JOINT_BASE_DIR = "/weka/aps/specter3/multitask_runs/mt_joint_base06_octen4bbase"
for _c in _glob.glob(f"{JOINT_BASE_DIR}/checkpoint-*/joint_model"):
    models.REGISTRY[f"octen-4b-jointbase-s{_c.rsplit('/', 2)[-2].rsplit('-', 1)[1]}"] = dict(kind="st", model=_c, prompted=True, params="4B",
                                                                                            batch_size=16, doc_prefix=" ")
# v3gist (2026-11-05): v2 with the cross term = the recipe GIST + KL loss; registered as "octen-4b-jointv3gist-s<step>".
for _c in _glob.glob("/weka/aps/specter3/multitask_runs/mt_joint_citmix06_octen4bmrl_v3gist/checkpoint-*/joint_model"):
    models.REGISTRY[f"octen-4b-jointv3gist-s{_c.rsplit('/', 2)[-2].rsplit('-', 1)[1]}"] = dict(kind="st", model=_c, prompted=True, params="4B",
                                                                                              batch_size=16, doc_prefix=" ")


# SciTBERT-2025-CI baseline (2026-11-10, tech-report plan §2 [0.5]: best SciTBERT checkpoint on our test sets). Paper protocol, as in
# scratch/prx_repro (exact reproduction of the authors' SciRepEval / PatRepEval numbers): AutoModel (ModernBERT), masked mean pooling over
# the last hidden states, `title {sep} abstract` (untitled text as-is), max 512 tokens, bf16, cosine. Runs in the training env.
class HFMeanEmbedder:
    is_cross_encoder = False

    def __init__(self, path, device="cuda", batch_size=128, max_length=512, pooling="mean", normalize=True, sep_join=" {sep} "):
        import re, torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch; self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.device, self.batch_size, self.max_length = device, batch_size, max_length
        self.pooling, self.normalize, self.sep_join = pooling, normalize, sep_join.format(sep=self.tok.sep_token)
        self._ta = re.compile(r"\s*Title:\s*(.*?)\n\s*Abstract:\s*(.*)", re.S)

    def _fmt(self, t):
        m = self._ta.match(t)
        return (m.group(1).strip() + self.sep_join + m.group(2).strip()).strip() if m else t.strip()

    def encode(self, texts):
        import numpy as np
        texts = [self._fmt(t) for t in texts]; order = np.argsort([-len(t) for t in texts], kind="stable")
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        with self.torch.inference_mode():
            for s in range(0, len(texts), self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt", return_token_type_ids=False).to(self.device)
                h = self.model(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9) if self.pooling == "mean" else h[:, 0, :]
                e = e.float(); out[idx] = (self.torch.nn.functional.normalize(e, dim=1) if self.normalize else e).cpu().numpy()
        return out


models.REGISTRY["scitbert-ci"] = dict(kind="hfmean", model="gebhart/scitbert-2025-ci", prompted=False, params="150M", batch_size=128,
                                      model_desc="SciTBERT-2025-CI (ModernBERT, masked mean pooling, title [SEP] abstract, cosine)")
# SciNCL (moved here from kind="specter2": that path needs the `adapters` package, i.e. s2env, which loads from weka too slowly). Same
# format and geometry as the specter2-*-l2 configs: title + [SEP] + abstract (no spaces, as Specter2Embedder joins), raw CLS, -L2 distance.
models.REGISTRY["scincl-l2"] = dict(kind="hfmean", model="malteos/scincl", prompted=False, params="110M", batch_size=128, pooling="cls",
                                    normalize=False, sep_join="{sep}", score="l2",
                                    model_desc="malteos/scincl (CLS, title[SEP]abstract); raw CLS, -L2 distance")
_build_orig = models.build


def _build_with_hfmean(config, device="cuda", **kw):
    _, spec = models.resolve(config)
    if spec.get("kind") == "hfmean":
        return HFMeanEmbedder(spec["model"], device=device, batch_size=kw.get("batch_size", spec.get("batch_size", 128)),
                              **{k: spec[k] for k in ("pooling", "normalize", "sep_join") if k in spec})
    return _build_orig(config, device=device, **kw)


models.build = _build_with_hfmean
