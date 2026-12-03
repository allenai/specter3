"""(2026-12-01) Duplicate-document audit of the haystack corpora (same text under several doc_ids; see hay_eval._dedup). Writes twins_stats.json."""
import pyarrow.dataset as pad, pyarrow.ipc as ipc, glob, os, hashlib
import pandas as pd
rows=[]
# 2026-12-02: TWINS_ROOTS / TWINS_OUT (opt-in: the PRE-dedup opt-in copies optin, optin_lc, optin_v113_lq -> twins_stats_optin.json)
ROOTS=os.environ.get("TWINS_ROOTS","v97,v102,v103,v104,v98,v112,v101").split(",")
for root in ROOTS:
    for d in sorted(glob.glob(f"/weka/aps/specter3/haystack/{root}/*")):
        if not os.path.isdir(f"{d}/qrels"): continue
        try: t=ipc.open_file(f"{d}/document_store.arrow").read_all().select(["doc_id","text"]).to_pandas()
        except Exception as e: print("skip",d,e); continue
        h=dict(zip(t.doc_id,[hashlib.sha1((x or "").encode()).hexdigest() for x in t.text]))
        for sp in sorted(glob.glob(f"{d}/qrels/split=*")):
            s=sp.split("split=")[1]
            if not s.startswith("test"): continue
            qr=pad.dataset(sp,format="parquet").to_table().to_pandas()
            c=pad.dataset(f"{d}/corpus/split={s}",format="parquet").to_table().to_pandas()
            c["h"]=c.doc_id.map(h); grp=c.groupby("h").doc_id.apply(list)
            ndup=int((c.h.map(grp.map(len))>1).sum())
            if "skip" not in qr: qr["skip"]=False
            pos=qr[(qr.label==1)&(~qr.skip.astype(bool))]
            posset=set(zip(pos.query_id,pos.doc_id)); skipset=set(zip(qr[qr.skip.astype(bool)].query_id,qr[qr.skip.astype(bool)].doc_id))
            bad=0; badq=set()
            for q,x in zip(pos.query_id,pos.doc_id):
                hx=h.get(x)
                if hx is None or hx not in grp.index: continue
                for y in grp[hx]:
                    if y!=x and (q,y) not in posset and (q,y) not in skipset: bad+=1; badq.add(q)
            nq=pos.query_id.nunique()
            rows.append((root,d.split('/')[-1]+("" if s=="test" else f" [{s}]"),len(c),ndup,nq,len(badq),bad))
            print(f"{root:5s} {rows[-1][1]:58s} corpus {len(c):7d} docs-with-twin {ndup:6d} | queries {nq:5d} affected {len(badq):5d} ({len(badq)/max(nq,1):.0%}) harmful twins {bad}",flush=True)
# (2026-12-01) saved for the results page: per haystack dir/split -> corpus, docs with an identical twin, queries, queries with a positive whose
# identical twin counts as non-relevant (unjudged or judged negative, not skipped), number of such twins
import json as _j
_j.dump([dict(root=r[0], set=r[1], corpus=r[2], docs_with_twin=r[3], queries=r[4], affected_queries=r[5], harmful_twins=r[6]) for r in rows],
        open(os.environ.get("TWINS_OUT","/root/specterv3_development/scratch/haystack/twins_stats.json"), "w"), indent=1)
