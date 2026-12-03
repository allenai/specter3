"""Ground truth for the 270M (Gemma-3) batch dependence: eager attention in float32 at batch 1 vs SDPA at batch 1 / default batch, and
whether eager attention is batch-invariant."""
import sys, numpy as np, torch
sys.argv = [sys.argv[0]]
from sentence_transformers import SentenceTransformer
sys.path.insert(0, "/root/specterv3_development/scratch/newsets"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import run_new  # noqa: F401
from devfull4 import materialize
CK = "/weka/aps/specter3/ladder/runs/ladder_newL7r3t_mrl_270m/checkpoint-1756"
texts = list(dict.fromkeys(materialize.load("s2and_author_disambiguation_v2", "test")["texts"]))[:1500]
nz = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
def enc(attn, dtype, bs):
    m = SentenceTransformer(CK, device="cuda", model_kwargs={"attn_implementation": attn, "torch_dtype": dtype}); m.max_seq_length = 4096
    return nz(np.asarray(m.encode(texts, batch_size=bs, convert_to_numpy=True), np.float32))
gold = enc("eager", torch.float32, 1)
for attn, dt, bs in (("sdpa", torch.bfloat16, 1), ("sdpa", torch.bfloat16, 32), ("eager", torch.float32, 32), ("eager", torch.bfloat16, 32), ("sdpa", torch.float32, 32)):
    c = (enc(attn, dt, bs) * gold).sum(1)
    print(f"{attn:5s} {str(dt):15s} batch {bs:3d} vs eager fp32 batch 1: mismatches {int((c < 0.999).sum())} of {len(c)}, min cos {c.min():.4f}", flush=True)
