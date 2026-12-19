import numpy as np

from specter3.eval import metrics, stats
from specter3.eval.rank import ensemble_set


def test_aggregate():
    sims = np.array([[0.9, 0.1], [0.5, 0.3]])
    assert metrics.aggregate(sims, "top3") == metrics.top3(sims) == 0.9 + 0.5 / 2 + 0.3 / 3
    assert metrics.aggregate(sims, "max") == 0.9
    assert np.isclose(metrics.aggregate(sims, "mean"), 0.45)
    assert metrics.aggregate(sims, "p75") == 0.9   # 75th percentile of the four values is 0.6


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    b = rng.random(400)
    qids = [f"q{i // 2}" for i in range(400)]   # two rows per query
    res = stats.paired({"s1": (list(b + 0.05), list(b), qids), "s2": (list(b), list(b), qids)}, {"all": ["s1", "s2"]})
    assert np.isclose(res["s1"]["diff"], 0.05) and res["s1"]["significant"]
    assert res["s2"]["diff"] == 0 and not res["s2"]["significant"]
    assert np.isclose(res["all"]["diff"], 0.025) and res["all"]["sets"] == 2
    noisy = stats.paired({"s": (list(b + rng.normal(0, 0.5, 400)), list(b), qids)}, {})["s"]
    assert noisy["low"] < noisy["diff"] < noisy["high"]


def test_ensemble_is_mean_of_z_scores():
    rows = [{"qid": "a"}]
    member = lambda scores: {"model": "m", "full": {"rows": rows, "candidates": [{"n_pos": 1, "scores": scores}]}}
    # the first member puts the positive last, the second (on a larger scale) puts it first by a wider margin
    out = ensemble_set([member([0.1, 0.2, 0.3]), member([100.0, 0.0, 50.0])])
    assert out["full"]["rows"][0]["mrr"] == 0.5
