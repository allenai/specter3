"""Block until some scoring pass not listed in --seen is complete, then print the newly completed passes and exit.
A pass = (bundle, tag, mode); complete = every request id of the bundle's mode has a score line in any writer file."""
import argparse, glob, json, time

B = "/weka/aps/specter3/jev_decider"
PASSES = [(b, t, m) for b in ("page_gpt_v1", "page_gpt_v2", "page_gpt_v0") for t in ("v12-fp32", "flash12-fp32") for m in ("noul", "choice")]


def ids(path):
    out = set()
    for p in glob.glob(path):
        for l in open(p):
            if l.endswith("}\n"):
                out.add(json.loads(l)["id"])
    return out


ap = argparse.ArgumentParser(); ap.add_argument("--seen", default=""); ap.add_argument("--every", type=int, default=180)
a = ap.parse_args()
seen = set(a.seen.split(",")) - {""}
need = {(b, m): ids(f"{B}/{b}/requests_{m}.jsonl") for b in ("page_gpt_v1", "page_gpt_v2", "page_gpt_v0") for m in ("noul", "choice")}
while True:
    done, status = [], []
    for b, t, m in PASSES:
        key = f"{b}/{t}/{m}"
        have = ids(f"{B}/{b}/{t}/{m}_scores_*.jsonl")
        miss = len(need[(b, m)] - have)
        status.append(f"{key}: {len(need[(b, m)]) - miss}/{len(need[(b, m)])}")
        if miss == 0 and key not in seen:
            done.append(key)
    if done:
        print("COMPLETE:", ",".join(done)); print("\n".join(status)); break
    time.sleep(a.every)
