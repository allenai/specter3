"""Content-addressed score cache: every embedding / cross-encoder score is computed ONCE per model and reused
across tasks, variants, and reruns.

Keys (sha1 over the exact model input):
  bi-encoder : "q" | "d"  +  \\x1f  +  <text as fed to the model (prompt prefix included on the query side)>
  cross-enc. : <prefixed query>  +  \\x1e  +  <candidate>
Storage: <OUT_ROOT>/scorecache/<model>/<writer>_<n>.npz with arrays `keys` (uint8 [n, 20] raw digests -- NOT numpy
`S20`, which strips trailing NUL bytes and silently corrupts ~1/256 digests) and `vals`
(float16 [n, dim] embeddings or float32 [n] scores). Append-only: each writer process writes its own chunk
files, so shards on different GPUs never contend; readers load every chunk. A key present in several chunks
(two shards raced on it) holds identical values, so first-wins is exact."""
from __future__ import annotations

import glob, hashlib, os, socket, uuid
import numpy as np
from devfull4 import specs

ROOT = getattr(specs, "CACHE_ROOT", f"{specs.OUT_ROOT}/scorecache")


def digest(s: str) -> bytes:
    return hashlib.sha1(s.encode("utf-8", "surrogatepass")).digest()


def emb_key(side: str, text: str) -> bytes:
    return digest(side + "\x1f" + text)


def pair_key(q: str, d: str) -> bytes:
    return digest(q + "\x1e" + d)


class Store:
    def __init__(self, model: str):
        self.dir = os.path.join(ROOT, model.replace("/", "_"))
        os.makedirs(self.dir, exist_ok=True)
        self.index: dict[bytes, tuple[int, int]] = {}
        self.chunks: list[np.ndarray] = []
        self.seen: set[str] = set()
        self.refresh()
        self._n = 0
        self._tag = uuid.uuid4().hex[:8]   # per instance: a process that opens the same model's Store twice (two fill passes) must not reuse chunk names

    def refresh(self) -> None:
        """Load chunk files written since the last refresh (e.g. by other shards)."""
        for f in sorted(glob.glob(os.path.join(self.dir, "*.npz"))):
            if f in self.seen:
                continue
            z = np.load(f)
            ci = len(self.chunks); self.chunks.append(z["vals"]); self.seen.add(f)
            for r, k in enumerate(z["keys"]):
                self.index.setdefault(k.tobytes(), (ci, r))

    def missing(self, keys) -> list[bytes]:
        return [k for k in dict.fromkeys(keys) if k not in self.index]

    def get(self, keys) -> np.ndarray:
        return np.stack([self.chunks[c][r] for c, r in (self.index[k] for k in keys)])

    def add(self, keys: list[bytes], vals: np.ndarray) -> None:
        if not keys:
            return
        vals = np.asarray(vals)
        vals = vals.astype(np.float16) if vals.ndim == 2 else vals.astype(np.float32)
        name = f"{socket.gethostname()}_{os.getpid()}_{self._tag}_{self._n:05d}.npz"; self._n += 1
        path = os.path.join(self.dir, name); tmp = path + ".partial"   # not *.npz: readers glob *.npz
        karr = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), 20)
        with open(tmp, "wb") as f:
            np.savez(f, keys=karr, vals=vals)
        os.replace(tmp, path)
        ci = len(self.chunks); self.chunks.append(vals); self.seen.add(path)
        for r, k in enumerate(keys):
            self.index.setdefault(k, (ci, r))

    def __len__(self) -> int:
        return len(self.index)
