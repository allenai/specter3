"""mxbai-embed-large-v1 (S2's production embedder) as a baseline, registered exactly as cached500q/vespa500.py does (that module also
registers it, but imports c500, which conflicts with the test modules): fixed query prefix on every set
('Represent this sentence for searching relevant passages: '), documents raw, CLS + normalise (its ST config), 512 tokens."""
from devfull import models
from devfull4 import run
MX_PREFIX = "Represent this sentence for searching relevant passages: "
if "mxbai-large" not in models.REGISTRY:
    models.REGISTRY["mxbai-large"] = dict(kind="st", model="mixedbread-ai/mxbai-embed-large-v1", prompted=True, params="335M", batch_size=64, qprefix=MX_PREFIX)
    _ST = models.STEmbedder
    def _st(model, *a, **k):
        if "mxbai" in str(model): k["max_seq_length"] = 512
        return _ST(model, *a, **k)
    models.STEmbedder = _st
    _pre = run._prefixes
    run._prefixes = lambda spec, mspec: (mspec["qprefix"], "") if mspec.get("qprefix") is not None else _pre(spec, mspec)
