#!/usr/bin/env python3
"""PCA initialisation of the 1024 -> 128 token projection for the C arms.

Encodes a random sample of training documents (positives and hard negatives, equal share per task, deduplicated)
with the FROZEN dense backbone in the arm's attention mode (causal or bidirectional), at document length 512, and
accumulates the first and second moments of every scored token state (real tokens minus the punctuation skiplist,
i.e. exactly the tokens MaxSim scores) on the GPU in float64 - no token states are kept. Saves the top-128
eigenvectors as `components` [128, 1024] (orthonormal rows; the Dense layer has no bias):
  variant "centered"   = eigenvectors of the covariance (classic PCA; applied WITHOUT subtracting the mean)
  variant "uncentered" = eigenvectors of the second-moment matrix E[x x^T]
Both are written (OUT and OUT with _uncentered / _centered suffix); --variant picks which one OUT holds.

Usage: pca_init.py --init DENSE_CKPT --staged-dir staged/hybgate_all10 --out pca/Cbidir_pca128.pt [--bidirectional]
"""
import argparse, logging, os, random, string, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SPECTER3_COMPONENT", "/weka/shriya/specter3/colbert_ft/repo_snapshot/specter3_training")
import torch
from datasets import load_from_disk
from sentence_transformers import MultiVectorEncoder
from sentence_transformers.base.modules import Transformer
from sentence_transformers.multi_vector_encoder.modules import MultiVectorMask
from train_colbert import check_direction, make_bidirectional

log = logging.getLogger("pca_init")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True); p.add_argument("--staged-dir", required=True)
    p.add_argument("--out", required=True); p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--n-docs", type=int, default=50000); p.add_argument("--dim", type=int, default=128)
    p.add_argument("--document-length", type=int, default=512); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--variant", choices=["centered", "uncentered"], default="centered")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rng = random.Random(a.seed)
    tasks = sorted(d.name for d in Path(a.staged_dir).iterdir() if (d / "dataset_info.json").exists())
    per_task = a.n_docs // len(tasks)
    docs, seen = [], set()
    for t in tasks:
        ds = load_from_disk(str(Path(a.staged_dir) / t))
        cols = [c for c in ds.column_names if c == "positive" or c.startswith("negative_")]
        rows = rng.sample(range(len(ds)), min(len(ds), per_task))
        sub = ds.select(sorted(rows))
        n0 = len(docs)
        for r in sub:
            x = r[rng.choice(cols)]
            if x and x not in seen:
                seen.add(x); docs.append(x)
        log.info("%s: %d docs (of %d rows; columns %d)", t, len(docs) - n0, len(ds), len(cols))
    log.info("%d unique documents from %d tasks", len(docs), len(tasks))
    docs.sort(key=len, reverse=True)

    dev = "cuda"
    tr = Transformer(a.init, max_seq_length=a.document_length, model_args={"attn_implementation": "sdpa", "torch_dtype": torch.bfloat16},
                     query_length=a.document_length, document_length=a.document_length)
    tr.auto_model.to(dev)
    if a.bidirectional:
        make_bidirectional(tr.auto_model)
    d = check_direction(tr)
    log.info("[direction] token-0 change %.4g (0 = causal); bidirectional=%s", d, a.bidirectional)
    assert (d > 0) == a.bidirectional
    model = MultiVectorEncoder(modules=[tr, MultiVectorMask(skiplist_words=list(string.punctuation), skiplist_tasks="document")],
                               similarity_fn_name="maxsim", device=dev)
    model.prompts = {"query": "", "document": ""}; model.default_prompt_name = None
    model.eval()
    H = tr.get_word_embedding_dimension()
    s1 = torch.zeros(H, dtype=torch.float64, device=dev); s2 = torch.zeros(H, H, dtype=torch.float64, device=dev); n = 0
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(docs), a.batch_size):
            feats = model.preprocess(docs[b:b + a.batch_size], task="document")
            feats = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in feats.items()}
            out = model(feats, task="document")
            x = out["token_embeddings"][out["attention_mask"].bool()].double()   # [n_tok, H]
            s1 += x.sum(0); s2 += x.T @ x; n += x.size(0)
            if (b // a.batch_size) % 50 == 0:
                log.info("%d/%d docs, %d tokens, %.0fs", b, len(docs), n, time.time() - t0)
    mean = s1 / n
    m2 = s2 / n
    cov = m2 - torch.outer(mean, mean)
    res = {}
    for variant, M in (("centered", cov), ("uncentered", m2)):
        ev, evec = torch.linalg.eigh(M)
        ev, evec = ev.flip(0), evec.flip(1)
        comp = evec[:, :a.dim].T.contiguous().float().cpu()          # [dim, H], orthonormal rows
        res[variant] = {"components": comp, "eigenvalues": ev.float().cpu(), "mean": mean.float().cpu(),
                        "explained": float(ev[:a.dim].sum() / ev.sum()), "n_tokens": n, "n_docs": len(docs),
                        "variant": variant, "bidirectional": a.bidirectional, "init": a.init,
                        "document_length": a.document_length}
        log.info("%s: top-%d explain %.4f of the %s; top eigenvalues %s", variant, a.dim, res[variant]["explained"],
                 "variance" if variant == "centered" else "second moment", [round(float(v), 2) for v in ev[:5]])
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    for variant, blob in res.items():
        torch.save(blob, out.with_name(out.stem + f"_{variant}.pt"))
    torch.save(res[a.variant], out)
    log.info("saved %s (%s) in %.0fs; mean norm %.2f, mean token norm^2 %.2f", out, a.variant, time.time() - t0,
             float(mean.norm()), float(torch.trace(m2)))


if __name__ == "__main__":
    main()
