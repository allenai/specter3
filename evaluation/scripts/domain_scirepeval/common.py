"""Shared model registry, text formatting and task descriptions for the PRX reproduction / extension."""
import os

ROOT = "/root/specterv3_development/scratch/prx_repro"
DATA = f"{ROOT}/data"
EMB = os.environ.get("PRX_EMB_DIR", f"{ROOT}/emb")

# kind "hf": paper protocol (AutoModel, mean pooling over last hidden states, `title {sep} abstract`, max 512 tokens).
# kind "st": instruction-tuned Sentence-Transformers model with its own pooling (last token + normalize), max 4096.
MODELS = {
    "scibert": dict(kind="hf", path="allenai/scibert_scivocab_uncased"),
    "specter2": dict(kind="hf", path="allenai/specter2_base"),
    "scitbert": dict(kind="hf", path="gebhart/scitbert-2025"),
    "scitbert_ci": dict(kind="hf", path="gebhart/scitbert-2025-ci"),
    "harrier06": dict(kind="st", path="microsoft/harrier-oss-v1-0.6b", doc_prefix="", bs=64),
    "octen06": dict(kind="st", path="Octen/Octen-Embedding-0.6B", doc_prefix=" ", bs=64),
    "harrier270": dict(kind="st", path="microsoft/harrier-oss-v1-270m", doc_prefix="", bs=64),   # 2026-11-25: untrained 270M base (per-domain table)
    "octen4b": dict(kind="st", path="Octen/Octen-Embedding-4B", doc_prefix=" ", bs=16),
    "mrl06": dict(kind="st", path="/weka/aps/specter3/multitask_runs/mt_hyb_p85k5_citmix_mrl/checkpoint-1000",
                  doc_prefix="", bs=64),
    "mrl4b": dict(kind="st", path="/weka/aps/specter3/multitask_runs/mt_octen4b_citmix_mrl/checkpoint-1500",
                  doc_prefix=" ", bs=16),
    # 2026-11-24 (per-domain science table; SciRepEval only):
    # kind "s2": allenai/specter2_base + adapters (s2env), CLS, raw vectors, `title {sep} abstract` (harness text format).
    #   Docs (incl. the query documents of proximity tasks) with the proximity adapter; the adhoc query strings of
    #   NFCorpus / Search / TREC-CoVID are also encoded with the adhoc_query adapter (score variant "qry_*" = SPECTER2-qry).
    "specter2_prx": dict(kind="s2", path="allenai/specter2_base", proximity="allenai/specter2", adhoc="allenai/specter2_adhoc_query"),
    # SciNCL: paper-protocol hf model but CLS pooling (its training pooling; as our scincl-l2 column).
    "scincl": dict(kind="hf", path="malteos/scincl", pooling="cls"),
    # Our final MRL checkpoints in the LADDER prompt format: no prompt on the document-to-document tasks (LADDER_SYM),
    # "Instruct: {desc}\nQuery: " on the adhoc search tasks; docs raw ("Title: ..\n\nAbstract: .."). Score variant "ladder".
    "mrl270_final": dict(kind="st", path="/weka/aps/specter3/ladder/runs/ladder_newL7r3t_mrl_270m/checkpoint-1756",
                         doc_prefix="", bs=64, ladder=True),
    "mrl06_final": dict(kind="st", path="/weka/aps/specter3/ladder/runs/ladder_newL7r3t_mrl/checkpoint-1756",
                        doc_prefix="", bs=64, ladder=True),
    # 2026-11-25: the 4B final MRL checkpoint (Octen-4B base -> Octen's document prompt " "), ladder format, SciRepEval only
    "mrl4b_final": dict(kind="st", path="/weka/aps/specter3/ladder/runs/ladder_newL7r3t_mrl_4b/checkpoint-1756",
                        doc_prefix=" ", bs=16, ladder=True),
}
LADDER_SYM = ["Highly Influential Citations", "Same Author Detection", "SciDocs Cite", "SciDocs CoCite", "SciDocs CoRead",
              "SciDocs CoView", "RELISH"]   # document <-> document: our checkpoints get no query prompt (as on the test sets)
SCI_ADHOC = ["NFCorpus", "Search", "TREC-CoVID"]


def paper_text(title, abstract):
    """Document text for the instruction-tuned models (project convention, components/specterv3_dataset)."""
    title = (title or "").strip(); abstract = (abstract or "").strip()
    return f"Title: {title}\n\nAbstract: {abstract}" if abstract else f"Title: {title}"


def query_prefix(desc):
    return f"Instruct: {desc}\nQuery: "


# One NL task description per task (query side only).
SCI_DESC = {
    "Highly Influential Citations": "Given a scientific paper title and abstract, find the papers it cites that most influenced it.",
    "Same Author Detection": "Given a scientific paper title and abstract, find other papers written by the same author.",
    "SciDocs Cite": "Given a scientific paper title and abstract, find papers it cites.",
    "SciDocs CoCite": "Given a scientific paper title and abstract, find papers that are frequently cited together with it.",
    "SciDocs CoRead": "Given a scientific paper title and abstract, find papers that readers of this paper also read.",
    "SciDocs CoView": "Given a scientific paper title and abstract, find papers that are frequently viewed together with it.",
    "NFCorpus": "Given a nutrition or health question, retrieve medical research papers relevant to it.",
    "RELISH": "Given a biomedical paper title and abstract, find papers that are relevant to it.",
    "Search": "Given a search query from an academic search engine, retrieve relevant scientific papers.",
    "TREC-CoVID": "Given a question about COVID-19, retrieve scientific papers that answer it.",
}
PAT_DESC = {
    "same_inventor": "Given a patent title and abstract, find other patents by the same inventor.",
    "patent_cite": "Given a patent title and abstract, find the patents it cites.",
    "patent_cocite": "Given a patent title and abstract, find patents that are frequently cited together with it by later patents.",
    "same_initial_assignee": "Given a patent title and abstract, find other patents owned by the same initial assignee.",
    "assignee_patent_match": "Given a patent title and abstract from a company's portfolio, find other patents held by the same company.",
    "patent_paper_citation": "Given a patent title and abstract, find the scientific papers it cites.",
    "paper_patent_retrieval": "Given a scientific paper title and abstract, find patents that cite it.",
    "papers_cocite": "Given a scientific paper title and abstract, find papers that are cited together with it by patents.",
    "ppp_paper_patent": "Given a scientific paper title and abstract, find the patent that discloses the same invention.",
    "pqr_patent_paper": "Given a patent title and abstract, find scientific papers written by an inventor of the patent.",
    "pqr_paper_patent": "Given a scientific paper title and abstract, find patents invented by an author of the paper.",
}
# Strictly symmetric (same document type, symmetric relation): also scored with plain (unprompted) queries.
SCI_SYM = ["Same Author Detection", "SciDocs CoCite", "SciDocs CoRead", "SciDocs CoView", "RELISH"]
PAT_SYM = ["same_inventor", "patent_cocite", "same_initial_assignee", "assignee_patent_match", "papers_cocite"]

PAT_NAMES = {
    "same_inventor": "Same Inventor", "patent_cite": "Patent Cite", "patent_cocite": "Patent Cocite",
    "same_initial_assignee": "Same Initial Assignee", "assignee_patent_match": "Assignee Patent Match",
    "patent_paper_citation": "Patent Paper Citation", "paper_patent_retrieval": "Paper Patent Retrieval",
    "papers_cocite": "Papers Cocite", "ppp_paper_patent": "PPP Paper Patent", "pqr_patent_paper": "PQR Patent Paper",
    "pqr_paper_patent": "PQR Paper Patent",
}

# Paper numbers (Table 9: HIC/SAD = MAP, others nDCG; Table 11: all MAP), x100.
PAPER_SCI = {
    "specter2": [42.4, 84.8, 83.2, 88.0, 83.7, 82.4, 62.7, 88.9, 73.2, 87.3],
    "scibert": [39.5, 82.7, 70.4, 76.0, 70.8, 73.3, 56.0, 85.6, 71.3, 82.8],
    "scitbert": [38.9, 79.3, 62.5, 66.0, 63.5, 66.2, 55.7, 84.9, 69.8, 84.2],
    "scitbert_ci": [43.9, 86.8, 87.6, 88.8, 85.6, 83.7, 59.4, 90.9, 71.2, 88.8],
}
SCI_ORDER = ["Highly Influential Citations", "Same Author Detection", "SciDocs Cite", "SciDocs CoCite", "SciDocs CoRead",
             "SciDocs CoView", "NFCorpus", "RELISH", "Search", "TREC-CoVID"]
# Table 11 column order: APM, PPR, Papers Cocite, Patent Cite, Patent Cocite, PPC, PPP, PQR Paper Patent,
# PQR Patent Paper, SIA, Same Inventor
PAT_ORDER_T11 = ["assignee_patent_match", "paper_patent_retrieval", "papers_cocite", "patent_cite", "patent_cocite",
                 "patent_paper_citation", "ppp_paper_patent", "pqr_paper_patent", "pqr_patent_paper",
                 "same_initial_assignee", "same_inventor"]
PAPER_PAT = {
    "specter2": [17.8, 8.9, 8.1, 10.0, 11.0, 3.8, 74.6, 2.7, 2.0, 25.5, 10.4],
    "scibert": [13.9, 2.9, 4.5, 6.6, 7.7, 1.4, 43.2, 1.1, 0.8, 21.8, 8.1],
    "scitbert": [13.2, 1.5, 3.1, 6.3, 7.6, 0.9, 31.4, 0.6, 0.6, 20.6, 8.1],
    "scitbert_ci": [21.7, 12.1, 10.5, 19.6, 19.6, 4.5, 79.7, 3.6, 2.3, 30.7, 14.2],
}
