"""Render REPORT.md = summary.md (hand-written findings) + generated table + generated examples, from results.json / examples.json.
Usage: python make_report.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, HERE)
R = json.load(open(f"{HERE}/results.json"))
EX = json.load(open(f"{HERE}/examples.json"))
TS = json.load(open("/root/specterv3_development/scratch/finalpage/data.json"))["test_sets"]


def f(x):
    return "0" if not x else (f"{x:.1f}" if x >= 0.05 else "<0.1")


def sc(d, k):
    return f"{f(d.get(k, 0))} ({f(d.get(k + '_same', 0))}/{f(d.get(k + '_cross', 0))})"


rows = [r for r in R["results"] if "queries" in r]
order = {"trained": 0, "heldout": 1, "science": 2, "patenteb": 3, "patrepeval": 4, "dev_trained": 5, "dev_heldout": 6, "haystack": 7}
T = ["| set | group | n q | n pos | %q seen (same/cross) | %pos seen (same/cross) | %pos as train anchor/pos (same/cross) | "
     "pairs seen: n / n eval (%) [+rev] | %paper q: full (text differs) | %paper pos: full (text differs) | %paper pos incl. snippets |",
     "|---|---|---:|---:|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (order.get(r["group"], 9), r["kind"], r["set"])):
    q, p, pr = r["queries"], r["positives"], r["pairs"]
    grp = {"dev_trained": "dev (trained)", "dev_heldout": "dev (heldout)"}.get(r["group"], r["group"])
    if r["kind"].startswith("haystack"):
        grp = r["kind"].replace("_", " ")
    nseen = pr.get("count_seen", 0)
    pair = f"{nseen} / {pr['n']:,} ({f(pr.get('seen', 0))})" + (f" +{pr['count_seen_rev']} rev" if pr.get("count_seen_rev") else "")
    if nseen and pr.get("count_seen_cross"):
        pair += f" [{pr['count_seen_cross']} cross-task]"
    T.append(f"| {r['set']} | {grp} | {q['n']:,} | {p['n']:,} | {sc(q, 'seen')} | {sc(p, 'seen')} | "
             f"{f(p.get('seen_same_qp', 0))}/{f(p.get('seen_cross_qp', 0))} | {pair} | "
             f"{f(q.get('paper_full', 0))} ({f(q.get('paper_full_only', 0))}) | {f(p.get('paper_full', 0))} ({f(p.get('paper_full_only', 0))}) | "
             f"{f(p.get('paper', 0))} |")
miss = [r["set"] for r in R["results"] if "missing" in r]

# examples: every leaked (query, positive) pair set, plus top cross-task text overlaps
E = ["## Examples (auto-extracted; first per set; texts truncated)\n"]
for key, v in EX.items():
    if v["pairs"]:
        e = v["pairs"][0]
        E.append(f"- **{key}** {e['kind']} (trained in {', '.join(e['train_tasks'])}; row `{e['train_row_id'][:110]}`)\n"
                 f"  - eval query: {json.dumps(e['query'][:200], ensure_ascii=False)}\n  - eval positive: {json.dumps(e['positive'][:160], ensure_ascii=False)}")
for key in ("test:mir", "test:litsearch", "test:patrepeval_paper_patent_retrieval", "test:patenteb_retrieval_in", "test:belb_entity_linking"):
    its = EX.get(key, {}).get("items", [])
    for e in its[:2]:
        E.append(f"- **{key}** {e['kind']} — text seen in {e['text_seen_in'] or '-'}; paper (text differs) seen in {e['paper_seen_in'] or '-'}: "
                 f"{json.dumps(e['text'][:160], ensure_ascii=False)}")

from _summary_text import SUMMARY as summary
out = summary + "\n## Table (all sets)\n\n" + "\n".join(T) + "\n" + (f"\nMissing payloads: {', '.join(miss)}\n" if miss else "") + "\n" + "\n".join(E) + "\n"
open(f"{HERE}/REPORT.md", "w").write(out)
print(out[:3000])
