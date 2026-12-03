import json, glob, sys, numpy as np
R = f"/weka/aps/specter3/ladder/runs/{sys.argv[1]}"
ps = sorted(glob.glob(f"{R}/checkpoint-*/trainer_state.json"), key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))
s = json.load(open(ps[-1])); by = {}
for x in s["log_history"]:
    for k, v in x.items():
        if k.startswith("eval_") and k.endswith("ndcg@10") and "500q" in k: by.setdefault(x["step"], {})[k] = v
have = {int(p.split("checkpoint-")[1].split("/")[0]) for p in ps}
m = {st: np.mean(list(d.values())) for st, d in by.items() if st in have and len(d) >= 27}
print(max(m, key=lambda st: (round(m[st], 4), st)))
