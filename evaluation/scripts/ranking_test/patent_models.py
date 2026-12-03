"""Patent-embedder baselines for the TEST sets only (user, 2026-11-24): PaECTER (mpi-inno-comp/paecter) and PatenTEB's patembed-large
(datalyes/patembed-large). Registered in-process into devfull's model registry (shared harness untouched); import AFTER the runner module
that sets the cache (run_t500v81 / run_t500v95 / newsets run_new), since it imports octen (HFMeanEmbedder).

Formats (from the model cards / configs, read 2026-11-24):
- PaECTER: BERT-large (patent vocabulary), 1024-d, masked MEAN pooling, max 512 tokens, cosine, no prompts (card usage). Input
  `title [SEP] abstract` (SPECTER-style citation-informed training, as SPECTER2 / SciNCL here); untitled text as-is. Apache-2.0.
- patembed-large: BERT-large, 1024-d, masked MEAN pooling (prompt tokens included), max 512 tokens, cosine. Trained with one prompt per
  PatenTEB task (its config_sentence_transformers.json; PatenTEB README: "Pass the prompt of your task"). On our 8 PatenTEB test sets we use
  those exact query / document prompts; every other set gets no prompt (the card's generic usage). Input `title abstract` (labels
  "Title:" / "Abstract:" stripped). CC BY-NC-SA 4.0 (evaluation only)."""
import re
from devfull import models
from devfull4 import run
import octen  # noqa: F401  (HFMeanEmbedder, hfmean build hook, document-prefix hook)

PATEMBED_PROMPTS = {   # our test task -> (query prefix, document prefix), from datalyes/patembed-large config_sentence_transformers.json
    "patenteb_retrieval_in": ("encode query for same document retrieval: ", "encode document for same retrieval: "),
    "patenteb_retrieval_out": ("encode query for different document retrieval: ", "encode document for different retrieval: "),
    "patenteb_retrieval_mixed": ("encode query for mixed document retrieval: ", "encode document for mixed retrieval: "),
    "patenteb_title2full": ("encode title query for document retrieval: ", "encode document for retrieval: "),
    "patenteb_problem2full": ("encode problem query for document retrieval: ", "encode document for retrieval: "),
    "patenteb_effect2full": ("encode effect query for document retrieval: ", "encode document for retrieval: "),
    "patenteb_effect2substance": ("encode effect query for substance retrieval: ", "encode substance for retrieval: "),
    "patenteb_problem2solution": ("encode problem query for solution retrieval: ", "encode solution for retrieval: "),
}


class PrefixHFMeanEmbedder(octen.HFMeanEmbedder):
    """HFMeanEmbedder whose title/abstract reformatting also works when a task prompt precedes the text, and strips a lone "Abstract:"."""
    _rx = re.compile(r"(.*?)\s*Title:\s*(.*?)\n\s*Abstract:\s*(.*)", re.S)
    _ra = re.compile(r"(.*?)\s*Abstract:\s*(.*)", re.S)

    def _fmt(self, t):
        for pfx in sorted({p for qd in PATEMBED_PROMPTS.values() for p in qd} | {"encode document for retrieval: "}, key=len, reverse=True):
            if t.startswith(pfx):
                return pfx + self._fmt_body(t[len(pfx):])
        m = re.match(r"(.{1,400}?: )(?=\s*(Title|Abstract):)", t, re.S)   # instruction prefix (patembed-large-allprompt) before a title/abstract text
        if m:
            return m.group(1) + self._fmt_body(t[len(m.group(1)):])
        return self._fmt_body(t)

    def _fmt_body(self, t):
        m = self._rx.fullmatch(t.strip())
        if m and not m.group(1).strip():
            return (m.group(2).strip() + self.sep_join + m.group(3).strip()).strip()
        m = self._ra.fullmatch(t.strip())
        if m and not m.group(1).strip():
            return m.group(2).strip()
        return t.strip()


models.REGISTRY["paecter"] = dict(kind="hfmean_pfx", model="mpi-inno-comp/paecter", prompted=False, params="344M", batch_size=128,
                                  sep_join=" {sep} ", model_desc="PaECTER (BERT-large patents, mean pooling, title [SEP] abstract, cosine)")
models.REGISTRY["patembed-large"] = dict(kind="hfmean_pfx", model="datalyes/patembed-large", prompted=False, params="344M", batch_size=128,
                                         sep_join=" ", patembed=True,
                                         model_desc="PatenTEB patembed-large (BERT-large, mean pooling, PatenTEB task prompts on PatenTEB sets, none elsewhere)")

# 2026-11-24 (user): PatenTEB's no-prompt ablation (config prompts are empty strings): no prompt anywhere, same format as patembed-large
models.REGISTRY["patembed-large-noprompt"] = dict(kind="hfmean_pfx", model="datalyes/patembed-large_no_prompts", prompted=False, params="344M",
                                                  batch_size=128, sep_join=" ",
                                                  model_desc="PatenTEB patembed-large_no_prompts (BERT-large, mean pooling, no prompts)")
# 2026-11-24 (user): patembed-large with a prompt on EVERY set: PatenTEB sets -> its PatenTEB prompts; other sets -> the harrier/Qwen task
# instruction in PatenTEB's prompt style (query "<instruction without final period>: ", documents PatenTEB's generic "encode document for retrieval: ")
models.REGISTRY["patembed-large-allprompt"] = dict(kind="hfmean_pfx", model="datalyes/patembed-large", prompted=False, params="344M", batch_size=128,
                                                   sep_join=" ", patembed=True, patembed_all=True,
                                                   model_desc="PatenTEB patembed-large, PatenTEB prompts on PatenTEB sets, task instruction in PatenTEB style elsewhere")
_build = models.build


def _build_pfx(config, device="cuda", **kw):
    _, spec = models.resolve(config)
    if spec.get("kind") == "hfmean_pfx":
        return PrefixHFMeanEmbedder(spec["model"], device=device, batch_size=kw.get("batch_size", spec.get("batch_size", 128)),
                                    sep_join=spec.get("sep_join", " {sep} "))
    return _build(config, device=device, **kw)


models.build = _build_pfx
_prefixes = run._prefixes


def _prefixes_patembed(spec, mspec):
    if mspec.get("patembed"):
        if spec["task"] in PATEMBED_PROMPTS or not mspec.get("patembed_all"):
            return PATEMBED_PROMPTS.get(spec["task"], ("", ""))
        return spec["prompt"].strip().rstrip(".") + ": ", "encode document for retrieval: "
    return _prefixes(spec, mspec)


run._prefixes = _prefixes_patembed
