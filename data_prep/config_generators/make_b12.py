"""B12 quantization-aware branches (user 2026-11-24): the FINAL recipe (recipe_ladder_newL7r3t_mrl.yaml = L7-r3t + MRL 256/512/1024, 0.6B,
no gradient cache, 4 GPUs x batch 32 x accum 4) with ONE change each, the loss settings of the earlier citmix arms:
  gor    : loss.gist_spread_weight 1.0                               (= recipe_mt_hyb_p85k5_citmix_gor.yaml; w10 was worse)
  quarto : loss.gist_spread_weight 1.0 + loss.gist_quarto_ref 256    (= recipe_mt_hyb_p85k5_citmix_quarto.yaml)
  bq     : loss.gist_mrl_binary true                                 (= recipe_mt_octen4b_citmix_mrlbq.yaml)
Smoke variants from recipe_ladder_newL7r3t_mrl_nc_smoke.yaml (30 steps)."""
C = "/root/specterv3_development/components/specter3_training/configs/"
ARMS = {"gor": "  gist_spread_weight: 1.0\n", "quarto": "  gist_spread_weight: 1.0\n  gist_quarto_ref: 256\n", "bq": "  gist_mrl_binary: true\n"}
def rep(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)
for src, old, suf in (("recipe_ladder_newL7r3t_mrl.yaml", "ladder_newL7r3t_mrl", ""), ("recipe_ladder_newL7r3t_mrl_nc_smoke.yaml", "ladder_newL7r3t_mrl_nc_smoke", "_smoke")):
    base = open(C + src).read()
    for arm, add in ARMS.items():
        n = f"ladder_newL7r3t_mrl_{arm}{suf}"
        s = rep(base, "  gist_cached: false\n", "  gist_cached: false\n" + add)
        s = rep(s, f"  output_dir: /weka/aps/specter3/ladder/runs/{old}\n", f"  output_dir: /weka/aps/specter3/ladder/runs/{n}\n")
        s = rep(s, f"  run_name: {old}\n", f"  run_name: {n}\n")
        open(C + f"recipe_{n}.yaml", "w").write(f"# {n} (generated 2026-11-24 by scratch/ladder/make_b12.py): final recipe + B12 arm '{arm}'.\n" + s)
        print("wrote", n)
