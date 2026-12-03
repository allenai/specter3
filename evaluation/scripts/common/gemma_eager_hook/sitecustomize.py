"""(2026-12-01) Workaround for a transformers 5.14 SDPA bug with the Gemma-3 270M encoders (harrier-oss-v1-270m and SPECTER3-small): with
padded batches, SDPA returns wrong embeddings (cosine ~0 to the true one) for ~0.1-1% of texts, depending on batch composition. Eager
attention at any batch size and SDPA at batch size 1 both agree with an eager float32 batch-1 reference (scratch/fix_small/attn_gold.py).
Active only when GEMMA_EAGER=1 (put this directory on PYTHONPATH). For Gemma-3 models only, SentenceTransformer.encode then runs with
  * eager attention and at most 16 texts per batch (memory) when max_seq_length <= 4096 (every normal set);
  * SDPA at batch size 1 when max_seq_length > 4096 (the 32,768-token long-context sets: eager attention would not fit in memory).
Every other model is untouched."""
import os
if os.environ.get("GEMMA_EAGER") == "1":
    try:
        from sentence_transformers import SentenceTransformer
        _encode = SentenceTransformer.encode

        def _set_attn(am, impl):
            if getattr(am.config, "_attn_implementation", None) == impl:
                return
            if hasattr(am, "set_attn_implementation"):
                am.set_attn_implementation(impl)
            else:
                am.config._attn_implementation = impl

        def encode(self, *args, **kw):
            try:
                am = self._first_module().auto_model
                gemma = str(getattr(am.config, "model_type", "")).startswith("gemma3")
            except Exception:
                gemma = False
            if gemma:
                long = (self.max_seq_length or 0) > 4096
                _set_attn(am, "sdpa" if long else "eager")
                kw["batch_size"] = 1 if long else min(int(kw.get("batch_size", 32)), 16)
            return _encode(self, *args, **kw)
        SentenceTransformer.encode = encode
    except Exception as e:  # never break the interpreter
        print("[gemma-eager hook] not applied:", e)
