"""Keep the 48 zerank scoring jobs alive: every 5 min, a job whose latest Beaker experiment is finalized (pre-empted, crashed or done) while any of
its shards (sorted pairs[j::48]) is still unscored gets resubmitted (max 3 resubmits per job; scored shards are skipped on restart). When every shard
is scored: write a README and push scores + scripts to s3://ai2-s2-aps/specter3/zerank_scores/, then exit printing ALL_SCORED."""
import glob, json, os, subprocess, time
R = "/weka/aps/specter3/zr_all"; H = "/root/specterv3_development/scratch/zr_all"; J = int(os.environ.get("ZR_J", 48)); MAXRE = 3; S3 = "s3://ai2-s2-aps/specter3/zerank_scores"
PY = "/weka/aps/specter3-training-env/bin/python"; SUBMIT = "/weka/aps/specter3/overnight/safe_submit.py"
pairs = sorted(glob.glob(f"{R}/pairs/*/{os.environ.get('ZR_GLOB', 'part_*')}.parquet")); ids = {int(k): v for k, v in json.load(open(f"{H}/{os.environ.get('ZR_JOBS', 'jobs_v2.json')}")).items()}
log = lambda m: open(f"{H}/watch_resubmit.log", "a").write(f"[{time.strftime('%F %T')}] {m}\n")
scored = lambda p: os.path.exists(f"{R}/scores/{p.split('/')[-2]}/{os.path.basename(p)}")
def finalized(eid):
    out = subprocess.run(["beaker", "experiment", "get", eid, "--format", "json"], capture_output=True, text=True).stdout
    try: st = json.loads(out)[0]["jobs"][0]["status"]
    except Exception: return False      # unknown / API hiccup: leave it alone this round
    return bool(st.get("finalized"))
log(f"watching {J} jobs over {len(pairs)} shards")
while True:
    left = [p for p in pairs if not scored(p)]
    if not left: break
    for j in range(J):
        if all(scored(p) for p in pairs[j::J]): continue
        if not finalized(ids[j][-1]): continue
        if len(ids[j]) > MAXRE: log(f"job {j}: gave up after {MAXRE} resubmits (shards left: {sum(not scored(p) for p in pairs[j::J])})"); continue
        out = subprocess.run([PY, SUBMIT, f"{R}/beaker/{os.environ.get('ZR_YAML', 'zr_all')}_{j}.yaml", f"specter3-zr-{os.environ.get('ZR_NAME', 'all2')}-{j}-r{len(ids[j])}-{time.strftime('%m%d-%H%M')}"], capture_output=True, text=True).stdout
        new = [w for w in out.split() if w.startswith("01M")][:1]
        if new: ids[j].append(new[0]); json.dump({str(k): v for k, v in ids.items()}, open(f"{H}/{os.environ.get('ZR_JOBS', 'jobs_v2.json')}", "w")); log(f"job {j}: finalized with shards left -> resubmitted {new[0]}")
        else: log(f"job {j}: resubmit failed: {out[-200:]}")
    log(f"{len(pairs) - len(left)}/{len(pairs)} shards scored"); time.sleep(300)
info = {t: json.load(open(f"{R}/pairs/{t}/info.json")) for t in sorted(os.listdir(f"{R}/pairs"))}
info_b = {t: json.load(open(f"{R}/pairs/{t}/info_b.json")) for t in info if os.path.exists(f"{R}/pairs/{t}/info_b.json")}
g = lambda t, k: info[t][k] + info_b.get(t, {}).get(k, 0)
open(f"{R}/scores/README.md", "w").write(
    "# zerank-2 scores for SPECTER3 training rows (all 10 multitask tasks), Oct 2026\n\n"
    "Teacher: zeroentropy/zerank-2 (Qwen3-4B cross-encoder, bf16), raw relevance logit per (query text, candidate text), no instruction, max_length 2048.\n"
    "Rows: per task a uniformly random sample of train rows from the neg10 multitask recipe's datasets (seeded shuffle; rows with >= 10 negatives taken\n"
    "first). part_NNN = first 100k rows (seed 41); part_bNNN = top-up rows (seed 43, disjoint from part_NNN) so that ~100k rows survive the\n"
    "distillation filter. Each row = its first positive + up to 12 random negatives. Anchor text and entity markers are resolved exactly as the\n"
    "specter3 training loader does. Files: scores/<task>/part_*.parquet with row_id, query_id, cand (doc_id), label (1 = positive), zr.\n"
    "Scripts: prep_pairs.py / prep_more.py (rows -> pairs), score_pairs.py (Beaker scorer), zr_cache.py (reuses scores of identical (query text,\n"
    "candidate text) pairs). Earlier citation-only set: citations_200k/ (200k mix5 v6 rows, up to 8 negatives).\n\n"
    "| task | rows | rows with >= 10 negatives | pairs |\n|---|---|---|---|\n" + "".join(f"| {t} | {g(t, 'rows_sampled'):,} | {g(t, 'rows_full'):,} | {g(t, 'pairs'):,} |\n" for t in info))
for a in (["aws", "s3", "cp", "--recursive", "--only-show-errors", f"{R}/scores/", f"{S3}/all_tasks/scores/"],
          ["aws", "s3", "cp", "--only-show-errors", f"{H}/prep_pairs.py", f"{S3}/all_tasks/scripts/prep_pairs.py"],
          ["aws", "s3", "cp", "--only-show-errors", f"{H}/score_pairs.py", f"{S3}/all_tasks/scripts/score_pairs.py"],
          ["aws", "s3", "cp", "--recursive", "--only-show-errors", "--exclude", "*", "--include", "shard*.parquet", "/weka/aps/specter3/trap_exp/zr/", f"{S3}/citations_200k/"]):
    r = subprocess.run(a, capture_output=True, text=True); log(f"{' '.join(a[:3])} ... -> rc {r.returncode} {r.stderr[-200:]}")
log("ALL_SCORED and pushed to S3"); print("ALL_SCORED")
