#!/usr/bin/env python3
"""Build late-24L's starting point: pplx-embed-v2-late-0.6b grown back to the 24 text layers of Qwen3.5-0.8B-Base.

The 12 text layers of pplx-embed-v2-late-0.6b are layers 0, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20 and 23 of
Qwen3.5-0.8B-Base (every full-attention layer and the first Gated DeltaNet layer of each block of four). This script
puts the 12 dropped Gated DeltaNet layers back at their positions, taken from Qwen3.5-0.8B-Base, with their two
residual-branch output projections (linear_attn.out_proj, mlp.down_proj) set to zero. Every inserted layer is then the
identity, so the grown model computes exactly what pplx-embed-v2-late-0.6b computes (block expansion as in LLaMA Pro,
Wu et al. 2024). Everything else (embeddings, final norm, the 1024 -> 128 projection, markers, configuration) is
unchanged. Train it with late_interaction/train_colbert.py --init <out> --init-mv.

    .venvs/late/bin/python late_interaction/grow_layers.py --out runs/pplx-v2-late-grow24 [--check cuda]

--check encodes a few texts with both models and prints the largest difference between their token vectors.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

LATE = ("perplexity-ai/pplx-embed-v2-late-0.6b", "7bba8e7cf2075dec747fa8557f41eb90e70361ed")
BASE = ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68")
KEEP = [0, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23]          # Qwen3.5 layer index of the late model's layer i
ZERO = ("linear_attn.out_proj.weight", "mlp.down_proj.weight")
SAME = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "linear_num_key_heads",
        "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim")


def grow(late: str, base: str, out: str) -> None:
    base_cfg = json.load(open(f"{base}/config.json"))["text_config"]
    late_cfg = json.load(open(f"{late}/config.json"))
    base_types, late_types = base_cfg["layer_types"], late_cfg["text_config"]["layer_types"]
    assert len(base_types) == 24 and len(late_types) == 12 and [base_types[k] for k in KEEP] == late_types, "layer types do not line up"
    for k in SAME:
        assert base_cfg[k] == late_cfg["text_config"][k], k
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(late, tmp, symlinks=False)                # resolves the Hugging Face cache symlinks
    os.remove(f"{tmp}/model.safetensors")
    base_weights = glob.glob(f"{base}/*.safetensors")
    assert len(base_weights) == 1, base_weights
    V, Q = safe_open(f"{late}/model.safetensors", "pt"), safe_open(base_weights[0], "pt")
    weights, source = {}, {}
    for k in V.keys():
        if not k.startswith("language_model.layers."):
            weights[k], source[k] = V.get_tensor(k), "late"
            continue
        i, rest = k[len("language_model.layers."):].split(".", 1)
        new = f"language_model.layers.{KEEP[int(i)]}.{rest}"
        weights[new], source[new] = V.get_tensor(k), f"late layer {i}"
    ref = {k.split(".", 3)[3]: V.get_tensor(k) for k in V.keys() if k.startswith("language_model.layers.0.")}   # a Gated DeltaNet layer of the late model
    for j in range(24):
        if j in KEEP:
            continue
        assert base_types[j] == "linear_attention", j
        prefix = f"model.language_model.layers.{j}."
        names = {k[len(prefix):] for k in Q.keys() if k.startswith(prefix)}
        assert names == set(ref), (j, sorted(names ^ set(ref)))
        for r in sorted(names):
            t = Q.get_tensor(prefix + r).to(ref[r].dtype)
            assert t.shape == ref[r].shape, (j, r, t.shape, ref[r].shape)
            new = f"language_model.layers.{j}.{r}"
            weights[new] = (torch.zeros_like(t) if r in ZERO else t).contiguous()
            source[new] = f"Qwen3.5 layer {j}" + (" (zeroed)" if r in ZERO else "")
    assert len({k.split(".")[2] for k in weights if k.startswith("language_model.layers.")}) == 24
    save_file(weights, f"{tmp}/model.safetensors", metadata={"format": "pt"})
    cfg = json.loads(json.dumps(late_cfg))
    cfg["text_config"]["num_hidden_layers"], cfg["text_config"]["layer_types"] = 24, base_types
    json.dump(cfg, open(f"{tmp}/config.json", "w"), indent=2)
    count = lambda keep: sum(t.numel() for k, t in weights.items() if keep(k))
    meta = {"late": LATE, "base": BASE, "keep": KEEP, "zeroed": ZERO,
            "text_layer_params": count(lambda k: k.startswith("language_model.layers.")),
            "inserted_params": count(lambda k: "Qwen3.5" in source[k]), "source_of": source}
    json.dump(meta, open(f"{tmp}/GROW_META.json", "w"), indent=1)
    os.rename(tmp, out)
    print(f"wrote {out}: text-layer parameters {meta['text_layer_params']:,}, of which inserted {meta['inserted_params']:,}")


def check(late: str, out: str, device: str) -> None:
    from sentence_transformers import MultiVectorEncoder
    queries = ["graph neural networks for molecule property prediction", "Which drugs inhibit BRAF V600E in melanoma?"]
    docs = ["We propose a message passing neural network for predicting quantum chemical properties of small molecules. " * 3,
            "Vemurafenib is a selective BRAF inhibitor approved for metastatic melanoma with the V600E mutation."]
    vectors = {}
    for name, path in (("late", late), ("grown", out)):
        m = MultiVectorEncoder(path, device=device).eval()
        with torch.no_grad():
            vectors[name] = m.encode_query(queries) + m.encode_document(docs)
        del m
    diff = max(float((torch.as_tensor(a).float() - torch.as_tensor(b).float()).abs().max()) for a, b in zip(vectors["late"], vectors["grown"]))
    print(f"largest difference between the two models' token vectors on {device}: {diff:.3e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", metavar="DEVICE", help="compare the grown model with the original on this device (cpu or cuda)")
    a = ap.parse_args()
    late = snapshot_download(LATE[0], revision=LATE[1])
    if os.path.exists(a.out):
        print(f"{a.out} exists: not rebuilt")
    else:
        grow(late, snapshot_download(BASE[0], revision=BASE[1], allow_patterns=["config.json", "*.safetensors"]), a.out)
    if a.check:
        check(late, a.out, a.check)


if __name__ == "__main__":
    main()
