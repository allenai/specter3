from types import SimpleNamespace

import numpy as np
import pytest

from specter3.eval.models import Embedder, LONG_CONTEXT


@pytest.mark.parametrize("long_first", [False, True])
def test_embedding_cache_respects_context_length(tmp_path, monkeypatch, long_first):
    calls = []

    def load(self, max_seq_length):
        def encode(texts, **kwargs):
            calls.append(max_seq_length)
            return np.array([[len(t.split()[:max_seq_length])] for t in texts])

        self.model = SimpleNamespace(encode=encode)

    monkeypatch.setattr(Embedder, "_load", load)
    texts = ["evidence comes last"]
    model = Embedder("tiny", {"max_seq_length": 2}, tmp_path)
    for long in (long_first, not long_first):
        assert model.embed(texts, "d", long).item() == (3 if long else 2)

    # Both lengths survive a restart. A changed default must not reuse either.
    model = Embedder("tiny", {"max_seq_length": 2}, tmp_path)
    assert model.embed(texts, "d").item() == 2
    assert model.embed(texts, "d", long=True).item() == 3
    assert sorted(calls) == [2, LONG_CONTEXT]
    shorter = Embedder("tiny", {"max_seq_length": 1}, tmp_path)
    assert shorter.embed(texts, "d").item() == 1
