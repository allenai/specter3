"""(2026-11-26) Merge a LoRA adapter checkpoint (ladder_newL7r3t_lora, adapter-only: adapter_config.json + adapter_model.safetensors) into its
base model and save a FULL sentence-transformers checkpoint, so the dev / test harness (no peft in its env) scores the trained model rather
than silently loading the base. Check: the merged model's embeddings must differ from the base's and match the adapter model's.
Usage: PYTHONPATH=/weka/aps/specter3/envs/peft_only merge_lora.py <adapter ckpt dir> <out dir>"""
import os, shutil, sys
import numpy as np, torch
from sentence_transformers import SentenceTransformer
from peft import PeftModel
src, out = sys.argv[1], sys.argv[2]
texts = ["Matryoshka representation learning for retrieval", "A randomized trial of statins in older adults"]
base = SentenceTransformer("microsoft/harrier-oss-v1-0.6b", device="cpu"); e_base = base.encode(texts, normalize_embeddings=True)
st = SentenceTransformer("microsoft/harrier-oss-v1-0.6b", device="cpu")
mod = st[0]; tm = mod.auto_model
key = next(k for k, v in mod._modules.items() if v is tm)          # the attribute that really holds the HF model (auto_model may be a property)
print("model attribute:", key, flush=True)
pm = PeftModel.from_pretrained(tm, src); setattr(mod, key, pm)
e_adapt = st.encode(texts, normalize_embeddings=True)
setattr(mod, key, pm.merge_and_unload())
e_merged = st.encode(texts, normalize_embeddings=True)
print(f"max |adapter - base| = {float(np.abs(e_adapt - e_base).max()):.4f}", flush=True)
d_base, d_merge = float(np.abs(e_merged - e_base).max()), float(np.abs(e_merged - e_adapt).max())
print(f"max |merged - base| = {d_base:.4f}   max |merged - adapter| = {d_merge:.6f}", flush=True)
if d_base < 1e-3 or d_merge > 1e-2: sys.exit("merge check FAILED")
st.save(out)
for f in ("1_Pooling", "2_Normalize", "config_sentence_transformers.json", "sentence_bert_config.json", "modules.json"):   # the run's own module configs
    p = os.path.join(src, f)
    if os.path.isdir(p): shutil.rmtree(os.path.join(out, f), ignore_errors=True); shutil.copytree(p, os.path.join(out, f))
    elif os.path.exists(p): shutil.copy(p, os.path.join(out, f))
print("saved", out, sorted(os.listdir(out)))
