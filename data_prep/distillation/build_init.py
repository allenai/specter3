"""Compatible-student init: harrier-0.6b + a fixed ORTHOGONAL rotation R (Procrustes) onto the 4B MRL teacher's first 1024 dims, fitted on
sampled training texts (fit_texts.json: queries with their prompt, documents with the student's doc prefix; the teacher gets its own " "
document prompt). A rotation preserves every cosine, so the init ranks exactly like harrier while living in the teacher's coordinates.
Reports held-out (20%) mean cosine to the teacher for identity / Procrustes / least squares (queries and documents separately).
Saves the model as harrier modules + Dense(1024, 1024, no bias, identity, weight R^T) + Normalize.
Usage: build_init.py <teacher checkpoint> <out dir>"""
import json, sys
import numpy as np, torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Normalize

TEA, OUT = sys.argv[1], sys.argv[2]; D = 1024; STU = sys.argv[3] if len(sys.argv) > 3 else "microsoft/harrier-oss-v1-0.6b"   # student to rotate (default harrier base)
T = json.load(open("/root/specterv3_development/scratch/emb_distill/compat/fit_texts.json"))
kw = dict(model_kwargs={"torch_dtype": torch.bfloat16, "attn_implementation": "flash_attention_2"})


def load(name):
    m = SentenceTransformer(name, device="cuda", **kw); m.max_seq_length = 4096
    m.prompts = {"query": "", "document": ""}; m.default_prompt_name = None
    return m


nz = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
order = np.argsort([len(t["text"]) for t in T])              # length-sorted batches
s = load(STU); X = np.zeros((len(T), D), np.float32)
X[order] = s.encode([T[i]["text"] for i in order], batch_size=32, convert_to_numpy=True).astype(np.float32); del s; torch.cuda.empty_cache()
t = load(TEA); Y = np.zeros((len(T), t.get_embedding_dimension()), np.float32)
Y[order] = t.encode([(" " if T[i]["role"] == "d" else "") + T[i]["text"] for i in order], batch_size=16, convert_to_numpy=True).astype(np.float32)
del t; torch.cuda.empty_cache()
X, Y = nz(X), nz(Y[:, :D])
role = np.array([x["role"] for x in T]); rng = np.random.default_rng(0); test = rng.random(len(T)) < 0.2


def fit(idx):
    w = np.where(role[idx] == "q", 1 / (role[idx] == "q").sum(), 1 / (role[idx] == "d").sum())[:, None]
    U, _, Vt = np.linalg.svd((X[idx] * w).T @ Y[idx]); R = U @ Vt                       # orthogonal Procrustes
    A = X[idx] * np.sqrt(w); W = np.linalg.solve(A.T @ A + 1e-4 * np.eye(D), A.T @ (Y[idx] * np.sqrt(w)))   # least squares (for reference)
    return R, W


R, W = fit(~test)
for r in ("q", "d"):
    k = test & (role == r)
    c = lambda P: float((nz(P) * Y[k]).sum(1).mean())
    print(f"held-out {r} (n={k.sum()}): cos identity {c(X[k]):.3f} | Procrustes {c(X[k] @ R):.3f} | least squares {c(X[k] @ W):.3f}", flush=True)
R, _ = fit(np.ones(len(T), bool))
s = load(STU)
mods = [s[i] for i in range(len(s))] + [Dense(D, D, bias=False, activation_function=torch.nn.Identity(), init_weight=torch.tensor(R.T, dtype=torch.float32)), Normalize()]
m = SentenceTransformer(modules=mods, device="cuda"); m.prompts = {"query": "", "document": ""}; m.default_prompt_name = None
m.save(OUT)
chk = SentenceTransformer(OUT, device="cuda", **kw); chk.prompts = {"query": "", "document": ""}; chk.default_prompt_name = None
probe = [T[i]["text"] for i in rng.choice(len(T), 64, replace=False)]
a = chk.encode(probe, convert_to_numpy=True); b = nz(s.encode(probe, convert_to_numpy=True).astype(np.float32) @ R)
print("saved", OUT, "| reload check: max |diff| vs harrier @ R =", float(np.abs(a - b).max()), flush=True)
np.save(OUT + "_R.npy", R)
