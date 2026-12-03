"""PatRepEval PRX test sets of collection v95 (user, 2026-11-16: "there should be new patent test sets in the updated latest.yaml ... only
evaluate the baselines"): the six PatRepEval proximity tasks with a gpt_sol_6_1_labels_cached_test_500q variant (v88: five; v95: pqr_patent_paper).
The four structural PRX tasks (same_inventor, same_initial_assignee, papers_cocite, patent_cocite) were withdrawn and have no labelled variant.
Every query is a test query; rows are anchor-style (query title+abstract, one positive per row, retained BM25 negatives), scored per row like
the other test 500q sets (per_query). The registry has no entry for these tasks: the prompts below were written here from the PatRepEval paper's
task definitions (arXiv 2610.12207, §Proximity), in the style of the patent prompts already on the page.
Import instead of t500v81 (it registers ct500 + v81 + these). JOBS_PRX = the 6 sets."""
import sys, yaml
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
import t500v81
ct500 = t500v81.ct500; V = ct500.V
LATEST = "/root/specterv3_development/scratch/testlabels/v95.yaml"     # collection v95 (fetched 2026-11-16)
col = {d["name"]: d for d in yaml.safe_load(open(LATEST))["datasets"]}
PRX = {   # task -> prompt (written here; no registry entry)
    "patrepeval_patent_cite": "Given a patent title and abstract, find the patents it cites using their title and abstract.",
    "patrepeval_patent_paper_citation": "Given a patent title and abstract, find the scientific papers it cites using their title and abstract.",
    "patrepeval_paper_patent_retrieval": "Given a scientific paper title and abstract, find the patents that cite it using their title and abstract.",
    "patrepeval_ppp_paper_patent": "Given a scientific paper title and abstract, find the patent that discloses the same invention using its title and abstract.",
    "patrepeval_pqr_patent_paper": "Given a patent title and abstract, find scientific papers written by a researcher who is also an inventor of the patent, using their title and abstract.",
    "patrepeval_pqr_paper_patent": "Given a scientific paper title and abstract, find patents invented by a researcher who is also an author of the paper, using their title and abstract.",
}
# 2026-11-25 (user): collection v101 adds 500q labels for the four structural PRX tasks (withdrawn in v95); same layout as the six above.
# Prompts written here from the PatRepEval task definitions (HF gebhart/patrepeval meta: same inventor / same original assignee / co-cited with
# min_cocites 2). All four are symmetric (patent<->patent, paper<->paper): our checkpoints get NO prompt on them (test_eval_ckpt.SYM_TEST).
col101 = {d["name"]: d for d in yaml.safe_load(open("/root/specterv3_development/scratch/testlabels/v101.yaml"))["datasets"]}
PRX101 = {
    "patrepeval_same_inventor": "Given a patent title and abstract, find other patents by the same inventor using their title and abstract.",
    "patrepeval_same_initial_assignee": "Given a patent title and abstract, find other patents originally assigned to the same organization, using their title and abstract.",
    "patrepeval_patent_cocite": "Given a patent title and abstract, find patents that are cited together with it by other patents, using their title and abstract.",
    "patrepeval_papers_cocite": "Given a scientific paper title and abstract, find scientific papers that are cited together with it in patents, using their title and abstract.",
}
for t in PRX101:
    col[t] = col101[t]
PRX.update(PRX101)
JOBS_PRX = []
for t, prompt in PRX.items():
    vs = {v["name"]: v["uri"] for v in col[t].get("variants") or []}
    ct500.TASKS[t] = dict(group="test_only", dev_task=None, entry=t, split="test", root=vs[V].replace("s3://", ""), eval_type="per_query",
                          entity_marker_mode=None, prompt=prompt, prompt_from=("written 2026-11-25" if t in PRX101 else "written 2026-11-16") + " (PatRepEval paper task definition)")
    JOBS_PRX.append((t, V))
JOBS = t500v81.JOBS + JOBS_PRX
# 2026-12-01 (user: "ideally we should have 54 tasks"): collection v110 adds gpt_sol_6_1_labels_cached_test_500q for PatRepEval Assignee
# Patent Match (495 queries; the query is an assignee profile = its 20 most recent patents joined by "\n\n---\n\n"; candidates are single
# patents). Scored as a LIST set (eval_type "list": every profile patent is a query, a candidate's score is the top-3 aggregate
# s1 + s2/2 + s3/3), as the haystack Assignee set (user, 2026-12-01: top-3 for list-wise sets). Baselines get the Same Initial Assignee prompt
# on the query side (= haystack/hay_assignee.py PROMPT); our checkpoints no prompt (symmetric, test_eval_ckpt.SYM_TEST).
col110 = {d["name"]: d for d in yaml.safe_load(open("/root/specterv3_development/scratch/testlabels/v112.yaml"))["datasets"]}
ASG = "patrepeval_assignee_patent_match"
_vs = {v["name"]: v["uri"] for v in col110[ASG].get("variants") or []}
ct500.TASKS[ASG] = dict(group="test_only", dev_task=None, entry=ASG, split="test", root=_vs[V].replace("s3://", ""), eval_type="list",
                        entity_marker_mode=None, prompt=PRX101["patrepeval_same_initial_assignee"],
                        prompt_from="written 2026-11-25 (= Same Initial Assignee; haystack Assignee prompt)")
JOBS_PRX.append((ASG, V)); JOBS = t500v81.JOBS + JOBS_PRX
