"""Print reproduction tables (paper vs ours) and the extension table from results/*.json.
  make_tables.py [--sci-var l2|cos] [--pat-var code|code+exself] [--sci-tag ""] [--pat-tag _bf16]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, PAPER_SCI, PAPER_PAT, SCI_ORDER, PAT_ORDER_T11, PAT_NAMES, SCI_SYM, PAT_SYM

SCI_SHORT = ["HIC", "SAD", "Cite", "CoCite", "CoRead", "CoView", "NFC", "RELISH", "Search", "TREC"]
PAT_SHORT = ["APM", "PPR", "PapCoc", "PatCite", "PatCoc", "PPC", "PPP", "PQR-PaPt", "PQR-PtPa", "SIA", "SameInv"]


def sci_val(r, task, var):
    m = "map" if task in SCI_ORDER[:6] else "ndcg"   # SciDocs columns in Table 9 are MAP (verified on SciBERT)
    return r["sci"][task][var][m]


def load(name):
    fn = f"{ROOT}/results/{name}.json"
    return json.load(open(fn)) if os.path.exists(fn) else None


def row(label, vals, w=8):
    return f"{label:28s}" + "".join(f"{v:>{w}.1f}" if isinstance(v, (int, float)) else f"{str(v):>{w}s}" for v in vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sci-var", default="l2"); ap.add_argument("--pat-var", default="code")
    ap.add_argument("--sci-tag", default=""); ap.add_argument("--pat-tag", default="_bf16")
    ap.add_argument("--ext", action="store_true")
    a = ap.parse_args()
    print(f"== SciRepEval PRX (HIC, SAD, SciDocs x4 = MAP; NFC, RELISH, Search, TREC = nDCG), ours = {a.sci_var}{a.sci_tag}")
    print(row("model", SCI_SHORT + ["mean"]))
    for m in PAPER_SCI:
        r = load(m + a.sci_tag)
        print(row(m + " paper", PAPER_SCI[m] + [sum(PAPER_SCI[m]) / 10]))
        if r and "sci" in r:
            v = [sci_val(r, t, a.sci_var) for t in SCI_ORDER]
            print(row(m + " ours", v + [sum(v) / 10]))
            print(row("  diff", [x - y for x, y in zip(v, PAPER_SCI[m])] + [(sum(v) - sum(PAPER_SCI[m])) / 10]))
    print(f"\n== PatRepEval PRX (MAP), ours = {a.pat_var}{a.pat_tag}")
    print(row("model", PAT_SHORT + ["mean"]))
    for m in PAPER_PAT:
        r = load(m + a.pat_tag)
        print(row(m + " paper", PAPER_PAT[m] + [sum(PAPER_PAT[m]) / 11]))
        if r and "pat" in r:
            v = [r["pat"][t][a.pat_var if a.pat_var in r["pat"][t] else "code"]["map"] for t in PAT_ORDER_T11]
            print(row(m + " ours", v + [sum(v) / 11]))
            print(row("  diff", [x - y for x, y in zip(v, PAPER_PAT[m])] + [(sum(v) - sum(PAPER_PAT[m])) / 11]))


if __name__ == "__main__":
    main()


def ext():
    """Extension table: baselines (paper protocol) + instruction models (prompted queries); plain-query variants
    for the symmetric tasks in a second block."""
    rows = [("scibert", ""), ("specter2", ""), ("scitbert", ""), ("scitbert_ci", ""),
            ("harrier06", ""), ("octen06", ""), ("octen4b", ""), ("mrl06", ""), ("mrl4b", "")]
    out = {}
    print("\n== EXTENSION: SciRepEval PRX (HIC, SAD, SciDocs = MAP; NFC, RELISH, Search, TREC = nDCG) | PatRepEval PRX (MAP)")
    print(row("model", SCI_SHORT + ["SciMean"], 7) + " |" + row("", PAT_SHORT + ["PatMean"], 7)[28:])
    for m, _ in rows:
        rs, rp = load(m), load(m + "_bf16") if m in PAPER_SCI else load(m)
        if not rs or "sci" not in rs or not rp or "pat" not in rp:
            continue
        hf = m in PAPER_SCI
        for var in (["cos"] if hf else ["prompt", "plain"]):
            sv = []
            for t in SCI_ORDER:
                v = var if var in rs["sci"][t] else "prompt"
                sv.append(sci_val(rs, t, v))
            pv = []
            for t in PAT_ORDER_T11:
                v = "code" if hf else (var if var in rp["pat"][t] else "prompt")
                pv.append(rp["pat"][t][v]["map"])
            lab = m if hf else f"{m} {'prompt' if var == 'prompt' else 'plain-sym'}"
            print(row(lab, sv + [sum(sv) / 10], 7) + " |" + row("", pv + [sum(pv) / 11], 7)[28:])
            out[lab] = dict(sci=dict(zip(SCI_ORDER, sv)), pat=dict(zip(PAT_ORDER_T11, pv)), sci_mean=sum(sv) / 10, pat_mean=sum(pv) / 11)
    json.dump(out, open(f"{ROOT}/results/extension_table.json", "w"), indent=1)
    print("(plain-sym = prompted queries except unprompted on symmetric tasks: SAD, CoCite, CoRead, CoView, RELISH | "
          "SameInv, PatCoc, SIA, APM, PapCoc)")


if __name__ == "__main__" and "--ext" in sys.argv:
    ext()
