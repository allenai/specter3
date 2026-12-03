"""Shared helpers for the train/eval overlap audit: text normalization + hashing, paper-id keys, title keys."""
import hashlib
import re
import unicodedata

PROMPTS = [  # every training / eval prompt string (stripped if a text starts with one); prompts are applied at encode time,
    # so stored texts normally carry none, this is only a safety net
    "Given a query that uses an abstractive description or high level group term, find passages from scientific papers that answer the query and match any concrete entity of the group.",
    "Given a query, find relevant scientific papers using their title and abstract.",
    "Given a question about a scientific paper, find passages from the paper that provide evidence for its answer.",
    "Given a claim from a patent application, find passages from other patents that support or refute it.",
    "Given a query, find relevant passages from scientific papers.",
    "Given a biomedical text passage with a marked entity mention, find the corresponding knowledge base (KB) entity.",
]
_INSTRUCT_RE = re.compile(r"^\s*instruct:.*?\n\s*query:\s*", re.I | re.S)
_PREFIX_RE = re.compile(r"^\s*(query|passage|search_query|search_document)\s*:\s*", re.I)
_WS = re.compile(r"\s+")


def strip_prompt(t: str) -> str:
    t = _INSTRUCT_RE.sub("", t)
    for p in PROMPTS:
        if t.startswith(p):
            t = t[len(p):]
            break
    return _PREFIX_RE.sub("", t)


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "")
    t = strip_prompt(t)
    return _WS.sub(" ", t.lower()).strip()


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little", signed=True)


def text_hash(t: str) -> int | None:
    n = norm(t)
    return h64(n) if n else None


_TITLE_RE = re.compile(r"^\s*title\s*:\s*", re.I)
_ABS_SPLIT = re.compile(r"\n\s*\n|\babstract\s*:", re.I)


def title_parts(raw: str, whole_is_title: bool = False):
    """(title, abstract) for title+abstract formatted texts ("Title: X\\n\\nAbstract: Y"); None if not paper-shaped."""
    if not raw:
        return None
    raw = unicodedata.normalize("NFKC", raw)
    if whole_is_title:
        return raw, ""
    if not (_TITLE_RE.match(raw) or re.search(r"\n\s*\n\s*abstract\s*:", raw, re.I)):
        return None
    body = _TITLE_RE.sub("", raw, count=1)
    parts = _ABS_SPLIT.split(body, maxsplit=1)
    title = parts[0]
    abstract = parts[1] if len(parts) > 1 else ""
    abstract = re.sub(r"^\s*(abstract\s*:)?\s*(abstract\b)?", "", abstract, flags=re.I)
    return title, abstract


def title_keys(raw: str, whole_is_title: bool = False):
    """(loose, strict) title keys. loose = normalized title (>= 6 words); strict = title + first 20 abstract words (abstract >= 20 words)."""
    tp = title_parts(raw, whole_is_title)
    if not tp:
        return None, None
    t = re.sub(r"[^\w ]", " ", norm(tp[0]))
    t = _WS.sub(" ", t).strip().rstrip(".")
    words = t.split()
    loose = h64("T|" + t) if len(words) >= 6 else None
    a = _WS.sub(" ", re.sub(r"[^\w ]", " ", norm(tp[1]))).split()
    strict = h64("TA|" + t + "|" + " ".join(a[:20])) if (len(words) >= 3 and len(a) >= 20) else None
    return loose, strict


_CORPUS_RE = re.compile(r"(?:^|:)corpus:(\d+)")
_ARXIV_RE = re.compile(r":paper:(\d{4}\.\d{4,5})")
_PATENT_RE = re.compile(r"(?:^|[:|])patent_(\d+)")
_EP_RE = re.compile(r"^([A-Z]{2}\d{5,}[A-Z]?\d?)_\d+$")
_PMID_RE = re.compile(r":mention:(\d+):")


def paper_keys(doc_id: str = "", corpus_id: str = "", original_document_id: str = "", numeric_ns: str | None = None) -> set[str]:
    """Paper-level identity keys a document carries: S2 corpus id ("s2:"), arXiv id, internal patent id ("pat:"), EP number,
    PubMed id. A bare numeric original_document_id is only used when the caller says which namespace it is in (numeric_ns:
    "s2" for S2-corpus-id sources such as citations/search/mdcr/litsearch, "pmid" for RELISH), since PMIDs and S2 corpus ids
    are both plain integers."""
    ks = set()
    doc_id = doc_id or ""
    od = original_document_id or ""
    if corpus_id and str(corpus_id).isdigit():
        ks.add("s2:" + str(corpus_id))
    m = _CORPUS_RE.search(doc_id)
    if m:
        ks.add("s2:" + m.group(1))
    m = _ARXIV_RE.search(doc_id)
    if m:
        ks.add("arxiv:" + m.group(1))
    m = _PATENT_RE.search(od) or _PATENT_RE.search(doc_id)
    if m:
        ks.add("pat:" + m.group(1))
    if od.isdigit() and numeric_ns:
        ks.add(f"{numeric_ns}:{od}")
    m = re.match(r"^pmid_(\d+)$", od) or re.search(r"(?:^|:)pmid:(\d+)", doc_id)
    if m:
        ks.add("pmid:" + m.group(1))
    m = _EP_RE.match(od)
    if m:
        ks.add("ep:" + m.group(1))
    m = _PMID_RE.search(doc_id)
    if m:
        ks.add("pmid:" + m.group(1))
    return ks


ROLE_Q, ROLE_POS, ROLE_NEG = 1, 2, 4
