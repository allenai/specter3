"""Test 500q sets of collection v81 (user, 2026-11-07: "evaluate the models ... on the remaining test sets and fill whatever cell remains"):
ct500's 17 sets (v74) + the 22 test-split mirrors of the dev 500q tasks that now have a gpt_sol_6_1_labels_cached_test_500q variant
(devtest's mirror tasks: same prompt / split / eval mode as the filtered test page; claim_evidence and gsrm have no test 500q variant).
Import instead of ct500 (it registers both). JOBS_OLD = ct500's 17, JOBS_NEW = the 22 mirrors, JOBS = all."""
import sys, yaml
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
import ct500
from devtest import specs as dt
V = ct500.V
LATEST = "/root/specterv3_development/scratch/newsets/latest_v80.yaml"     # collection v81 (fetched 2026-11-07)
col = {d["name"]: d for d in yaml.safe_load(open(LATEST))["datasets"]}
JOBS_OLD = list(ct500.JOBS); JOBS_NEW = []
for t, d in dt.TASKS.items():
    if d["group"] != "mirror":
        continue
    vs = {v["name"]: v["uri"] for v in col[d["entry"]].get("variants") or []}
    if V not in vs:
        continue
    ct500.TASKS[t] = dict(d, root=vs[V].replace("s3://", ""))
    JOBS_NEW.append((t, V))
JOBS = JOBS_OLD + JOBS_NEW
