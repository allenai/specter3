"""Starting model of the compatibility arm of the 4B-distillation ablation.

Takes a student embedder (default microsoft/harrier-oss-v1-0.6b) and adds a linear layer initialised to the orthogonal
(Procrustes) rotation of its embeddings onto the first --dims dimensions of a teacher (default allenai/specter3-large).
The rotation is fitted on texts sampled from the training datasets of a config: --rows rows per dataset, the query with
its instruction, the positive and the first two negatives. A rotation keeps every cosine, so the saved model ranks
exactly like the student while its embeddings lie in the teacher's coordinates.

    python scripts/build_compat_init.py --out runs/init/harrier-0.6b-procrustes-specter3-large
    python scripts/train.py configs/train/ladder/L6_reranker_distillation.yaml \
        model.name=runs/init/harrier-0.6b-procrustes-specter3-large loss.emb_distill_teacher=allenai/specter3-large \
        loss.emb_distill_mode=mse loss.emb_distill_teacher_dims=1024 loss.emb_distill_xnce_weight=1.0 \
        "loss.emb_distill_teacher_doc_prompt=' '" training.output_dir=runs/ablation_compat

Prints the mean cosine to the teacher on a held-out fifth of the texts (unchanged student, rotation, least squares),
saves the model to --out and the rotation to <out>_R.npy.
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Normalize

from specter3.config import load_config
from specter3.data_train import build_train_datasets
from specter3.instructions import doc_prefix, query_prefix


def sample_texts(config: str, rows: int, seed: int = 7) -> list[dict]:
    """[{role: q|d, text}] formatted as in training."""
    cfg = load_config(config)
    specs = [d for d in cfg.data.datasets if d.split == "train"]
    for s in specs:
        s.sample_rows = min(s.sample_rows or 4 * rows, 4 * rows)
    sets = build_train_datasets(specs, data_cfg=cfg.data, global_seed=seed)
    out, rng = [], random.Random(seed)
    for s in specs:
        d = sets[s.name]
        qp, dp = query_prefix(s.prompt, s.query_type), doc_prefix(s.prompt, s.candidate_type)
        for i in rng.sample(range(len(d)), min(rows, len(d))):
            r = d[i]
            out.append({"role": "q", "text": qp + r["anchor"]})
            out += [{"role": "d", "text": dp + r[c]} for c in ("positive", "negative_1", "negative_2") if r.get(c)]
    return out


def load(name: str) -> SentenceTransformer:
    kwargs = {"torch_dtype": torch.bfloat16}
    try:
        import flash_attn  # noqa: F401
        kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass
    m = SentenceTransformer(name, device="cuda", model_kwargs=kwargs)
    m.max_seq_length = 4096
    m.prompts, m.default_prompt_name = {"query": "", "document": ""}, None
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default="microsoft/harrier-oss-v1-0.6b")
    ap.add_argument("--teacher", default="allenai/specter3-large")
    ap.add_argument("--teacher-doc-prompt", default=" ", help="prepended to the teacher's documents (specter3-large: ' ')")
    ap.add_argument("--dims", type=int, default=1024, help="leading teacher dimensions; must equal the student's dimension")
    ap.add_argument("--config", default="configs/train/ladder/L6_reranker_distillation.yaml")
    ap.add_argument("--rows", type=int, default=400, help="rows sampled per training dataset")
    a = ap.parse_args()
    T = sample_texts(a.config, a.rows)
    role = np.array([t["role"] for t in T])
    print(f"{len(T)} texts ({(role == 'q').sum()} queries, {(role == 'd').sum()} documents)", flush=True)
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    order = np.argsort([len(t["text"]) for t in T])              # batches of similar length

    def encode(model, prompt, batch):
        E = model.encode([(prompt if T[i]["role"] == "d" else "") + T[i]["text"] for i in order], batch_size=batch, convert_to_numpy=True)
        out = np.zeros(E.shape, np.float32)
        out[order] = E
        return out

    student = load(a.student)
    X = unit(encode(student, "", 32))
    del student
    torch.cuda.empty_cache()
    teacher = load(a.teacher)
    Y = unit(encode(teacher, a.teacher_doc_prompt, 16)[:, :a.dims])
    del teacher
    torch.cuda.empty_cache()
    if X.shape[1] != a.dims:
        raise SystemExit(f"the student has {X.shape[1]} dimensions: pass --dims {X.shape[1]} (the teacher needs at least as many)")

    def fit(idx):   # queries and documents weigh the same in total
        w = np.where(role[idx] == "q", 1 / (role[idx] == "q").sum(), 1 / (role[idx] == "d").sum())[:, None]
        U, _, Vt = np.linalg.svd((X[idx] * w).T @ Y[idx])
        A = X[idx] * np.sqrt(w)
        return U @ Vt, np.linalg.solve(A.T @ A + 1e-4 * np.eye(a.dims), A.T @ (Y[idx] * np.sqrt(w)))   # rotation, least squares (reference)

    test = np.random.default_rng(0).random(len(T)) < 0.2
    R, W = fit(~test)
    for r, label in (("q", "queries"), ("d", "documents")):
        k = test & (role == r)
        cos = lambda P: float((unit(P) * Y[k]).sum(1).mean())
        print(f"held-out {label} (n={k.sum()}): cosine to the teacher {cos(X[k]):.3f} unchanged | {cos(X[k] @ R):.3f} rotation | "
              f"{cos(X[k] @ W):.3f} least squares", flush=True)
    R, _ = fit(np.ones(len(T), bool))
    student = load(a.student)
    layer = Dense(a.dims, a.dims, bias=False, activation_function=torch.nn.Identity(), init_weight=torch.tensor(R.T, dtype=torch.float32))
    model = SentenceTransformer(modules=[student[i] for i in range(len(student))] + [layer, Normalize()], device="cuda")
    model.prompts, model.default_prompt_name = {"query": "", "document": ""}, None
    model.save(a.out)
    np.save(a.out.rstrip("/") + "_R.npy", R)
    probe = [T[i]["text"] for i in np.random.default_rng(0).choice(len(T), 64, replace=False)]
    diff = np.abs(load(a.out).encode(probe, convert_to_numpy=True) - unit(student.encode(probe, convert_to_numpy=True).astype(np.float32) @ R)).max()
    print(f"saved {a.out}; reloaded model against student x rotation: largest difference {diff:.4f}")


if __name__ == "__main__":
    main()
