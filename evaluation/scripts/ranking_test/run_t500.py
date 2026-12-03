"""Headroom baselines on the gpt_sol_6_1_labels_cached_test_500q sets (ct500): fill <model> i/N | eval <model>.
<model> = a headroom column name (config from its devfull4 result file) or a registry name (octen-*, specter2-*-l2)."""
import json, sys
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import ct500
import octen  # noqa: F401  (Octen registry entries + document-prompt hook)
from devfull4 import run
from devfull import models
# A6000 (48 GB): the registry batch sizes were set on 80 GB A100s and OOM on the longest test texts (patents, profiles) -> embedders at 1/4
try:
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 60 * 2 ** 30:
        _res = models.resolve      # one place for registry names and st:NAME=/path checkpoint configs (built in resolve())
        def _resolve_small(cfg, _res=_res):
            short, ms = _res(cfg)
            if ms.get("kind") == "st": ms = {**ms, "batch_size": max(4, ms.get("batch_size", 64) // 4)}
            return short, ms
        models.resolve = _resolve_small
except Exception as _e:
    print("batch-size scaling skipped:", _e, flush=True)


def config(model):
    if model.startswith("octen-") or model.endswith(("-l2", "-fixcos", "-fix")):
        return model
    return json.load(open(f"/weka/aps/specter3/devfull4/results/{model}__mdcr__filtered.json"))["config_arg"]


if __name__ == "__main__":
    phase, model = sys.argv[1], sys.argv[2]; cfg = config(model)
    if phase == "fill":
        i, n = map(int, sys.argv[3].split("/")); run.fill(cfg, ct500.JOBS, (i, n))
    else:
        for t, v in ct500.JOBS:
            run.evaluate(cfg, t, v)
        print(f"[eval {model}] {len(ct500.JOBS)} sets done", flush=True)
