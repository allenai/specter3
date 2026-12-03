"""(2026-12-01) Gemma-3 check for hay_lq.py (memory: gemma3-sdpa-padding-bug): a random sample of the v112 long-query haystack inputs of
SPECTER3-small and harrier-270m, re-encoded with eager attention in float32 at batch size 1, vs the vectors in the haystack cache.
Usage: hay_lq_gemma_check.py <n per task>"""
import random, sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sys.argv = [sys.argv[0]]
sys.path.insert(0, "/root/specterv3_development/scratch/haystack")
import hay_lq as L
import numpy as np, torch
from sentence_transformers import SentenceTransformer
from devfull4 import cache, run
H = L.H; nz = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
MODELS = {"harrier-270m": ("harrier-270m", "microsoft/harrier-oss-v1-270m"),
          "ladder-newL7r3t-mrl270-s1756": ("st:ladder-newL7r3t-mrl270-s1756=/weka/aps/specter3/ladder/runs/ladder_newL7r3t_mrl_270m/checkpoint-1756",
                                           "/weka/aps/specter3/ladder/runs/ladder_newL7r3t_mrl_270m/checkpoint-1756")}
for name, (cfg, path) in MODELS.items():
    short, mspec = run.resolve(cfg); store = cache.Store(name)
    m = SentenceTransformer(path, device="cuda", model_kwargs={"attn_implementation": "eager", "torch_dtype": torch.float32}); m.max_seq_length = 4096
    for t, d, sp, il in H.splits():
        items, *_ = H.inputs(t, d, sp, il, mspec); ks = sorted(items); random.Random(0).shuffle(ks); ks = ks[:N]
        ref = nz(np.asarray(m.encode([items[k][1] for k in ks], batch_size=1, convert_to_numpy=True), np.float32))
        got = nz(store.get(ks).astype(np.float32)); c = (ref * got).sum(1)
        print(f"{name} {t}: {len(ks)} sampled, cos<.99: {int((c < .99).sum())}, min cos {c.min():.4f}, median {np.median(c):.5f}", flush=True)
