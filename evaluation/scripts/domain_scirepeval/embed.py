"""Encode SciRepEval / PatRepEval PRX documents (and, for instruction models, per-task prompted queries).

  embed.py --model scibert --bench sci|pat [--what docs|queries|all] [--shard i --nshards n] [--precision fp32|bf16]

Docs are encoded in fixed chunks of CHUNK texts (in the key order of the prep files); every chunk is saved to
emb/<model>/<bench>_docs/part_<start>.npy, so runs resume and can be split across GPUs (chunk c goes to shard
c % nshards). `merge.py`-style concatenation happens lazily in score.py.

hf models (paper protocol): AutoModel, mean pooling over the final hidden states with the attention mask,
text = title {sep} abstract (SciRepEval: " {sep} ".join(fields).strip(); PatRepEval: " {sep} ".join(stripped)),
truncation at 512 tokens, raw (unnormalised) embeddings saved.
st models: SentenceTransformer with its own modules (last-token pooling + Normalize), bf16 + flash_attention_2,
max_seq_length 4096; docs = doc_prefix + "Title: ..\n\nAbstract: ..", queries = "Instruct: {desc}\nQuery: " + text.
"""
import argparse, os, pickle, sys, time
DEV = os.environ.get("PRX_DEVICE", "cuda")
ATTN = os.environ.get("PRX_ATTN", "flash_attention_2")
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, EMB, MODELS, SCI_DESC, PAT_DESC, paper_text, query_prefix, LADDER_SYM, SCI_ADHOC

CHUNK = 100_000


class HFMean:
    def __init__(self, path, precision, max_length=512, bs=128, pooling="mean"):
        from transformers import AutoModel, AutoTokenizer
        self.pooling = pooling   # "mean" (paper protocol) | "cls" (2026-11-24: SciNCL)
        self.tok = AutoTokenizer.from_pretrained(path)
        dt = dict(fp32=torch.float32, bf16=torch.bfloat16)[precision]
        self.model = AutoModel.from_pretrained(path, dtype=dt).to(DEV).eval()
        self.max_length, self.bs = max_length, bs
        self.sep = self.tok.sep_token
        print("hf model", path, type(self.model).__name__, "sep", repr(self.sep), "attn",
              getattr(self.model.config, "_attn_implementation", "?"), flush=True)

    @torch.inference_mode()
    def encode(self, texts):
        lens = np.array([len(t) for t in texts]); order = np.argsort(-lens, kind="stable")
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for s in range(0, len(texts), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt", return_token_type_ids=False).to(DEV)
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = h[:, 0] if self.pooling == "cls" else (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out[idx] = pooled.float().cpu().numpy()
        return out


class S2Adapter:
    """2026-11-24: allenai/specter2_base + proximity / adhoc_query adapters (adapters package: run under s2env), CLS pooling,
    raw vectors, max 512 tokens, fp32 (as devfull's Specter2Embedder, normalize=False)."""
    def __init__(self, cfg, bs=64):
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(cfg["path"]); self.sep = self.tok.sep_token
        self.model = AutoAdapterModel.from_pretrained(cfg["path"])
        self.model.load_adapter(cfg["proximity"], source="hf", load_as="proximity")
        self.model.load_adapter(cfg["adhoc"], source="hf", load_as="adhoc_query")
        self.model.eval().to(DEV); self.bs = bs; self.adapter = "proximity"
        print("s2 model", cfg["path"], "adapters proximity / adhoc_query, sep", repr(self.sep), flush=True)

    @torch.inference_mode()
    def encode(self, texts):
        self.model.set_active_adapters(self.adapter)
        lens = np.array([len(t) for t in texts]); order = np.argsort(-lens, kind="stable")
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for s in range(0, len(texts), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
            out[idx] = self.model(**enc).last_hidden_state[:, 0].float().cpu().numpy()
        return out


class ST:
    def __init__(self, path, bs):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(path, device=DEV, model_kwargs={"torch_dtype": torch.bfloat16,
                                                                    "attn_implementation": ATTN})
        self.m.max_seq_length = 4096
        self.m.prompts = {"query": "", "document": ""}
        self.m.default_prompt_name = None
        self.m.eval()
        self.bs = bs
        print("st model", path, self.m, flush=True)

    def encode(self, texts):
        return self.m.encode(texts, batch_size=self.bs, convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False).astype(np.float32)


def sci_doc_texts(cfg, enc):
    st = cfg["kind"] == "st"
    d = pickle.load(open(f"{DATA}/sci_tasks.pkl", "rb"))
    keys, texts = [], []
    for g, docs in d["groups"].items():
        for i, v in docs.items():
            keys.append(f"{g}\t{i}")
            if not st:
                texts.append((f" {enc.sep} ".join(v["parts"])).strip())
            elif v["qstr"]:   # adhoc query string (TREC-CoVID joins its fields with a literal " [SEP] ")
                texts.append(cfg["doc_prefix"] + v["title"].replace(" [SEP] ", "\n"))
            else:
                texts.append(cfg["doc_prefix"] + paper_text(v["title"], v["abstract"]))
    return keys, texts


def pat_doc_texts(cfg, enc):
    df = pd.read_parquet(f"{DATA}/pat_docs.parquet")
    if cfg["kind"] == "st":
        texts = [cfg["doc_prefix"] + paper_text(t, a) for t, a in zip(df.title, df.abstract)]
    else:   # patrepeval.encoder.join_text_fields with the model's SEP token
        sep = f" {enc.sep} "
        texts = [sep.join(v.strip() for v in (t, a) if isinstance(v, str) and v) for t, a in zip(df.title, df.abstract)]
    return list(df.key), texts


def s2_adhoc_query_sets():
    """2026-11-24, kind s2: the adhoc query strings of NFCorpus / Search / TREC-CoVID, texts exactly as the hf doc path builds
    them (" {sep} ".join(parts)), to be encoded with the adhoc_query adapter. -> [(task, keys, texts)] (sep filled in later)"""
    d = pickle.load(open(f"{DATA}/sci_tasks.pkl", "rb")); out = []
    for name in SCI_ADHOC:
        t = d["tasks"][name]; docs = d["groups"][t["group"]]
        qids = [q for q in t["qrels"] if q in docs]
        out.append((name, qids, [docs[q]["parts"] for q in qids]))
    return out


def query_sets(bench):
    """[(task, keys, raw_texts)] for the prompted query side (st models)."""
    out = []
    if bench == "sci":
        d = pickle.load(open(f"{DATA}/sci_tasks.pkl", "rb"))
        for name, t in d["tasks"].items():
            docs = d["groups"][t["group"]]
            qids = [q for q in t["qrels"] if q in docs]
            texts = [docs[q]["title"].replace(" [SEP] ", "\n") if docs[q]["qstr"] else paper_text(docs[q]["title"], docs[q]["abstract"]) for q in qids]
            out.append((name, qids, [query_prefix(SCI_DESC[name]) + x for x in texts]))
    else:
        tasks = pickle.load(open(f"{DATA}/pat_tasks.pkl", "rb"))
        df = pd.read_parquet(f"{DATA}/pat_docs.parquet").set_index("key")
        for name, t in tasks.items():
            keys = list(dict.fromkeys(t["query_keys"]))
            sub = df.loc[keys]
            out.append((name, keys, [query_prefix(PAT_DESC[name]) + paper_text(a, b) for a, b in zip(sub.title, sub.abstract)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--bench", required=True, choices=["sci", "pat"])
    ap.add_argument("--what", default="all", choices=["docs", "queries", "all"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--precision", default="fp32"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = MODELS[a.model]
    if cfg["kind"] == "hf":
        enc = HFMean(cfg["path"], a.precision, pooling=cfg.get("pooling", "mean"))
    elif cfg["kind"] == "s2":
        enc = S2Adapter(cfg)
    else:
        enc = ST(cfg["path"], cfg["bs"])
    tag = "" if cfg["kind"] in ("st", "s2") or a.precision == "fp32" else f"_{a.precision}"
    out = f"{EMB}/{a.model}{tag}/{a.bench}"
    os.makedirs(out, exist_ok=True)
    dtype = np.float32 if (a.bench == "sci" and cfg["kind"] in ("hf", "s2")) else np.float16
    if a.what in ("docs", "all"):
        keys, texts = (sci_doc_texts if a.bench == "sci" else pat_doc_texts)({**cfg, "kind": "hf" if cfg["kind"] == "s2" else cfg["kind"]}, enc)
        if a.limit:
            keys, texts = keys[:a.limit], texts[:a.limit]
        if a.shard == 0 and not a.limit:
            with open(f"{out}/doc_keys.txt", "w") as f:
                f.write("\n".join(keys))
            print("example doc text:", repr(texts[0][:300]), flush=True)
        os.makedirs(f"{out}/docs", exist_ok=True)
        for c, s in enumerate(range(0, len(texts), CHUNK)):
            if c % a.nshards != a.shard:
                continue
            fn = f"{out}/docs/part_{s:08d}.npy"
            if os.path.exists(fn):
                continue
            t0 = time.time()
            e = enc.encode(texts[s:s + CHUNK]).astype(dtype)
            np.save(fn + ".tmp.npy", e); os.replace(fn + ".tmp.npy", fn)
            print(f"[{a.model}/{a.bench}] docs {s}-{s + len(e)} of {len(texts)} in {time.time() - t0:.0f}s", flush=True)
    if a.what in ("queries", "all") and cfg["kind"] == "s2" and a.bench == "sci":
        os.makedirs(f"{out}/queries", exist_ok=True); enc.adapter = "adhoc_query"
        for i, (name, keys, parts) in enumerate(s2_adhoc_query_sets()):
            if i % a.nshards != a.shard:
                continue
            fn = f"{out}/queries/{name.replace(' ', '_')}.npz"
            if os.path.exists(fn):
                continue
            texts = [(f" {enc.sep} ".join(p)).strip() for p in parts]
            print("example adhoc query:", repr(texts[0][:200]), flush=True)
            e = enc.encode(texts).astype(np.float32)
            np.savez(fn + ".tmp.npz", emb=e, keys=np.array(keys)); os.replace(fn + ".tmp.npz", fn)
            print(f"[{a.model}/{a.bench}] adhoc queries {name} n={len(e)}", flush=True)
        enc.adapter = "proximity"
    if a.what in ("queries", "all") and cfg["kind"] == "st":
        os.makedirs(f"{out}/queries", exist_ok=True)
        for i, (name, keys, texts) in enumerate(query_sets(a.bench)):
            if i % a.nshards != a.shard:
                continue
            if cfg.get("ladder") and name in LADDER_SYM:   # ladder format: these tasks use the unprompted document embedding
                continue
            fn = f"{out}/queries/{name.replace(' ', '_')}.npz"
            if os.path.exists(fn):
                continue
            t0 = time.time()
            print("example query:", repr(texts[0][:300]), flush=True)
            e = enc.encode(texts).astype(np.float16)
            np.savez(fn + ".tmp.npz", emb=e, keys=np.array(keys)); os.replace(fn + ".tmp.npz", fn)
            print(f"[{a.model}/{a.bench}] queries {name} n={len(e)} in {time.time() - t0:.0f}s", flush=True)
    print("DONE", a.model, a.bench, a.what, a.shard, flush=True)


if __name__ == "__main__":
    main()
