"""(2026-11-28) Dev checkpoint selection for the ColBERT L8 runs: mean nDCG@10 over the 28 main-ladder dev sets (her registry_L8, scored by her
eval watcher at every eval checkpoint), from the harness result CSVs (last row = the set's mean). Only checkpoints with all 28 sets compete.
Usage: select_dev.py RUN [RUN ...]   -> prints one line per step and writes selection_<RUN>.json {best_step, best_dev, steps: {step: {n, mean, per}}}"""
import csv, glob, json, os, re, sys
W = "/weka/shriya/specter3/colbert_ft"; HERE = os.path.dirname(os.path.abspath(__file__)); NSETS = 28
for run in sys.argv[1:]:
    steps = {}
    for d in glob.glob(f"{W}/eval/*__runs__{run}__eval_ckpt__step-*__{run}_s*"):
        s = int(re.search(r"step-(\d+)__", d).group(1)); per = {}
        for f in glob.glob(f"{d}/PerQueryReranking_*_results.csv"):
            rows = list(csv.DictReader(open(f)))
            if rows: per[os.path.basename(f)[len("PerQueryReranking_"):-len("_results.csv")]] = float(rows[-1]["maxsim_ndcg@10"])
        steps[s] = dict(n=len(per), mean=sum(per.values()) / len(per) if per else None, per=per)
    full = {s: v for s, v in steps.items() if v["n"] == NSETS}
    best = max(full, key=lambda s: full[s]["mean"]) if full else None
    for s in sorted(steps): print(f"{run} step {s}: {steps[s]['n']}/{NSETS} sets  mean {steps[s]['mean'] or 0:.4f}" + ("  <- best" if s == best else ""))
    json.dump(dict(run=run, best_step=best, best_dev=full[best]["mean"] if best else None, steps={str(s): v for s, v in sorted(steps.items())}),
              open(f"{HERE}/selection_{run}.json", "w"), indent=1)
