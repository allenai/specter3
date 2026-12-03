"""Final-recipe MRL family (user 2026-11-24): L7-r3t recipe + Matryoshka for 0.6B / 4B / 270M, ALL without the gradient cache (loss.gist_cached: false,
as the Octen-4B runs), each on 4 GPUs at batch 32 x accum 4 = 512 rows/step (= the L7-r3t recipe's 4 x 32; in-batch pool 128 gathered).
  0.6B harrier-oss-v1-0.6b: recipe_ladder_newL7r3t_mrl_nc.yaml (= recipe_ladder_newL7r3t_mrl.yaml uncached, batch 32; copied over recipe_ladder_newL7r3t_mrl.yaml
       at the switch so train_ladder.sh resumes the same run dir), MRL 256/512/1024.
  4B   Octen/Octen-Embedding-4B: lr 2e-5, ZeRO-2, doc_prompt ' ', MRL 256/512/1024/2560 (= mt_octen4b_citmix_mrl's model settings).
  270M harrier-oss-v1-270m: lr 4e-5, MRL 256/512/640 (= mt_hyb_p85k5_citmix_mrl_h270m's model settings).
Everything else (data, rows, prompts, loss, schedule, seed) = recipe_ladder_newL7r3t_mrl.yaml. Smoke variants from recipe_ladder_newL7r3t_mrl_smoke.yaml."""
import re
C = "/root/specterv3_development/components/specter3_training/configs/"
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a, s.count(a)); return s.replace(a, b)
def common(s):
    s = rep(s, "  gist_mini_batch_size: 32\n", "  gist_mini_batch_size: 32\n  gist_cached: false\n")
    s = re.sub(r"(?m)^  batch_size: 16$", "  batch_size: 32", s); assert "\n  batch_size: 32\n" in s and "\n  gradient_accumulation_steps: 4\n" in s
    return s
def m4b(s, tag):
    s = rep(s, "  name: microsoft/harrier-oss-v1-0.6b\n", "  name: Octen/Octen-Embedding-4B\n  doc_prompt: ' '\n")
    s = rep(s, "  - 1024\n", "  - 1024\n  - 2560\n")
    s = rep(s, "  learning_rate: 4.0e-05\n", "  learning_rate: 2.0e-05\n")
    s = rep(s, "  deepspeed_config: null\n", "  deepspeed_config: /root/specterv3_development/components/specter3_training/configs/deepspeed_zero2_auto.json\n")
    return s
def m270(s, tag):
    s = rep(s, "  name: microsoft/harrier-oss-v1-0.6b\n", "  name: microsoft/harrier-oss-v1-270m\n")
    s = rep(s, "  - 1024\n", "  - 640\n")
    return s
HDR = "# {n} (generated 2026-11-24 by scratch/ladder/make_mrl_family.py): L7-r3t + MRL, {what}, NO gradient cache, 4 GPUs x batch 32 x accum 4.\n"
for src, suf in (("recipe_ladder_newL7r3t_mrl.yaml", ""), ("recipe_ladder_newL7r3t_mrl_smoke.yaml", "_smoke")):
    base = open(C + src).read()
    for tag, f, what in (("nc", lambda s, t: s, "harrier-0.6b"), ("4b", m4b, "Octen-Embedding-4B (lr 2e-5, ZeRO-2, MRL +2560)"), ("270m", m270, "harrier-270m (MRL 256/512/640)")):
        n = f"ladder_newL7r3t_mrl_{tag}{suf}"; s = f(common(base), tag)
        old = "ladder_newL7r3t_mrl" + suf
        if tag == "nc" and not suf:   # resumes the existing run: keep its output_dir / run_name
            pass
        else:
            s = rep(s, f"  output_dir: /weka/aps/specter3/ladder/runs/{old}\n", f"  output_dir: /weka/aps/specter3/ladder/runs/{n}\n")
            s = rep(s, f"  run_name: {old}\n", f"  run_name: {n}\n")
        open(C + f"recipe_{n}.yaml", "w").write(HDR.format(n=n, what=what) + s); print("wrote", n)
