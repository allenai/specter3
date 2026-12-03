"""(2026-12-01) Full vs opt-in DEV averages (28 dev sets; the 7 Asta-derived sets swapped for their opt-in copies) for every dev / dev_final /
ladder column, the ladder step deltas, and the DECISIONS table, via build_data's own load / means / paired / decisions.
Out: scratch/optin/results_dev_summary.json  {cols: {col: {full: means, opt: means}}, ladder: [...], decisions: {full: [...], opt: [...]}}"""
import json, sys, copy
sys.path.insert(0, "/root/specterv3_development/scratch/finalpage"); sys.path.insert(0, "/root/specterv3_development/scratch/optin")
import build_data as B
import optin_paths
cols = list(dict.fromkeys([c for c, *_ in B.DEV_BASE] + [c for c, *_ in B.FINAL] + [c for _, _, c, _ in B.LADDER]))
out = {"cols": {}, "ladder": [], "decisions": {}}
Df = B.load(cols); dec_full = B.decisions()
optin_paths.patch(B)
Do = B.load(cols); dec_opt = B.decisions()
for c in cols:
    out["cols"][c] = {"full": B.means(Df, c), "opt": B.means(Do, c)}
for i, (k, d, c, ck) in enumerate(B.LADDER):
    out["ladder"].append(dict(step=k, col=c, full=B.paired(Df, c, B.LADDER[i - 1][2]) if i else None, opt=B.paired(Do, c, B.LADDER[i - 1][2]) if i else None))
out["decisions"] = {"full": dec_full, "opt": dec_opt}
json.dump(out, open("/root/specterv3_development/scratch/optin/results_dev_summary.json", "w"), indent=1)
lab = {c: l for c, l, *_ in B.DEV_BASE}; lab.update({c: l for c, l, *_ in B.FINAL})
for c in cols:
    f, o = out["cols"][c]["full"], out["cols"][c]["opt"]
    print(f"{lab.get(c, c)[:34]:34s} overall {f['overall']:.4f} -> {o['overall']:.4f}  trained {f['trained']:.4f} -> {o['trained']:.4f}  heldout {f['heldout']:.4f} -> {o['heldout']:.4f}")
for r in out["ladder"][1:]:
    print(f"ladder {r['step']} overall delta full {r['full']['overall'][0]:+.4f} [{r['full']['overall'][1]:+.4f},{r['full']['overall'][2]:+.4f}]  opt {r['opt']['overall'][0]:+.4f} [{r['opt']['overall'][1]:+.4f},{r['opt']['overall'][2]:+.4f}]")
for a, b in zip(dec_full, dec_opt):
    fa, ob = a.get("all"), b.get("all")
    if fa is None or ob is None: print(f"decision {a['key']}: n/a"); continue
    print(f"decision {a['key']:14s} all full {fa[0]:+.4f} [{fa[1]:+.4f},{fa[2]:+.4f}]  opt {ob[0]:+.4f} [{ob[1]:+.4f},{ob[2]:+.4f}]  sets {a['n_sets']}/{b['n_sets']}")
