# Training configurations

```bash
export SPECTER3_DATA=/path/to/specter3_data      # written by `specter3-datasets pull`
python scripts/train.py configs/train/specter3-base.yaml
```

Dataset paths in a config are relative to `SPECTER3_DATA`: `<part>/train` is a training set,
`<part>/train/training_rows.parquet` lists the rows the released models trained on (ten negatives per row, with
zerank-2 scores where the task is distilled), and `<part>/dev` is a development set scored during training.

| Config | Model |
|---|---|
| `specter3-base.yaml` | SPECTER3-base (harrier-oss-v1-0.6b). Holds the full dataset list and every setting. |
| `specter3-small.yaml` | SPECTER3-small (harrier-oss-v1-270m) |
| `specter3-large.yaml` | SPECTER3-large (Octen-Embedding-4B), 8 GPUs with DeepSpeed |

Quote is upsampled to 100,000 rows, as for the released models: `quote_up_train` repeats a seeded sample of 33,539 of the
66,461 quote rows (`sample_rows`).

The other configs start from `specter3-base.yaml` (`base:`) and list only what they change. Any setting can
also be changed on the command line as `key=value`.

## Recipe ladder

The data release contains the final training rows only: filtered, selected with the teacher, and with teacher
scores for the tasks that are distilled. The ladder steps that changed the rows themselves (L3 filtering,
L5 per-task gating, L6 row selection) therefore cannot be told apart from their neighbours here, and L1-L2
train on filtered rows, so their scores will be somewhat above the report's.

| Step in the report | Config |
|---|---|
| L1 multi-task training, hard negatives | `ladder/L1_hard_negatives.yaml` |
| L2 in-batch negatives (L3 on the released rows) | `ladder/L2_inbatch_negatives.yaml` |
| L4-L6 reranker distillation, ten negatives | `ladder/L6_reranker_distillation.yaml` |
| L7 Matryoshka training | `specter3-base.yaml` |

## Ablations

Each ablation is the config in the second column plus the overrides, for example:

```bash
python scripts/train.py configs/train/ladder/L6_reranker_distillation.yaml \
  training.train_with_prompts=false training.eval_with_prompts=false training.output_dir=runs/no_prompts
```

| Ablation | Start from | Overrides |
|---|---|---|
| Five negatives instead of ten | L6 | `data.num_negatives=5` |
| Guide masking | L2 | `loss.gist_guide=microsoft/harrier-oss-v1-0.6b loss.gist_margin=-0.1` |
| No prompts | L6 | `training.train_with_prompts=false training.eval_with_prompts=false` |
| LoRA | L6 | `model.use_lora=true training.learning_rate=2e-4` |
| Embedding distillation, MSE only | L6 | `loss.emb_distill_teacher=allenai/specter3-large loss.emb_distill_only=true loss.emb_distill_teacher_dims=1024 "loss.emb_distill_teacher_doc_prompt=' '"` |
| Embedding distillation, added term | L6 | `loss.emb_distill_teacher=allenai/specter3-large loss.emb_distill_mode=cos_proj loss.emb_distill_weight=2.0 loss.emb_distill_columns=query_pos "loss.emb_distill_teacher_doc_prompt=' '"` |
| Spread-out regulariser (GOR) | base | `loss.gist_spread_weight=1.0` |
| QUARTO | base | `loss.gist_spread_weight=1.0 loss.gist_quarto_ref=256` |
| Binary quantisation-aware training | base | `loss.gist_mrl_binary=true` |
| Embedding distillation, compatible with the 4B model | L6 | see below |

### Compatibility with the 4B model

The third distillation arm trains the 0.6B model so that its queries can search an index built with SPECTER3-large.
It starts from the base model plus a linear layer initialised to the Procrustes rotation onto the teacher's first 1,024
dimensions, and adds a mean squared error to the teacher's embeddings and a cross-model contrastive term:

```bash
python scripts/build_compat_init.py --out runs/init/harrier-0.6b-procrustes-specter3-large
python scripts/train.py configs/train/ladder/L6_reranker_distillation.yaml \
  model.name=runs/init/harrier-0.6b-procrustes-specter3-large loss.gist_cached=true \
  loss.emb_distill_teacher=allenai/specter3-large loss.emb_distill_mode=mse loss.emb_distill_teacher_dims=1024 \
  loss.emb_distill_xnce_weight=1.0 "loss.emb_distill_teacher_doc_prompt=' '" training.output_dir=runs/ablation_compat
python scripts/evaluate_cross.py --large specter3-large --student runs/ablation_compat/checkpoint-500 \
  --base specter3-base --sets dev
```

`evaluate_cross.py` scores each model's queries over the other's documents, and the same for `--base` mapped onto the
large model's space by a rotation with no training (fitted on the 24 main development sets, leaving out the scored
one), with a paired bootstrap between the two. The report scored the
run at step 500.

### Ablations that change single datasets

Overrides cannot reach one entry of the dataset list, so `scripts/make_config.py` writes these configs in full, with
the evaluation settings of the run in a `.models.yaml` file beside it:

```bash
python scripts/make_config.py group_prompts          # -> configs/train/ablations/group_prompts.yaml, .models.yaml
python scripts/train.py configs/train/ablations/group_prompts.yaml
python scripts/evaluate.py --models configs/train/ablations/group_prompts.models.yaml --model group_prompts --sets dev
python scripts/compare.py group_prompts <your L6 run> --sets dev
```

| Ablation | `make_config.py` name | What changes |
|---|---|---|
| One prompt for every asymmetric task | `one_prompt` | every instruction becomes "Given a query, find relevant documents." |
| Three group prompts | `group_prompts` | one instruction each for paper, passage and entity tasks |
| Intent tokens | `intent_tokens` | `q2d`, `d2d` (PatentMatch) or `e2d` (entity linking) in place of the instruction |
| Symmetric prompts, one or two vectors per paper | `symmetric_prompts` | citations, patent citations and statement train with an instruction; scored without it on symmetric sets (`symmetric_prompts`) or with it (`symmetric_prompts_two_vectors`) |
| Document prompt on every input | `doc_prompt` | "Document: " before every document, and on both sides of the unprompted tasks |
| Symmetric prompts + self-alignment | `self_align_cos`, `self_align_nce` | adds a loss pulling a paper's unprompted embedding to its prompted one |
| Document prompt + self-alignment | `doc_prompt_self_align` | both of the above (cosine) |
| Half of the symmetric inputs prompted | `half_prompted` | a seeded half of the rows of the three symmetric tasks keeps the instruction, the other half has none |
| Per-task teacher | `teacher_choice --rows <dir>` | rows from `scripts/score_teacher.py` (below) |

The instructions themselves are in `src/specter3/prompts.py` and at the top of `scripts/make_config.py`. To write a
variant of your own by hand, copy the dataset list of `specter3-base.yaml` into a config that starts with
`base: ../specter3-base.yaml` and edit its `prompt:` lines; a dataset without a `prompt:` trains without an instruction.

### Teacher choice

The released rows carry zerank-2 scores. `scripts/score_teacher.py` scores the same rows with pplx-decider (in its own
environment, `scripts/setup_env.sh decider`; eleven query-candidate pairs per row of eight tasks, so run one process
per GPU with `--shard i/N`) and builds rows whose teacher is, per task, the ensemble of the two, pplx-decider alone, or
the released scores:

```bash
python scripts/score_teacher.py score --teacher pplx-decider --out runs/teacher        # resumable
python scripts/score_teacher.py build --out runs/teacher
python scripts/make_config.py teacher_choice --rows runs/teacher/rows
python scripts/train.py configs/train/ablations/teacher_choice.yaml
```

### Not a training run

| Comparison | Command |
|---|---|
| Set-to-set aggregation (top-3 weighted sum, mean above the 75th percentile, maximum, whole set as one text, mean) | `python scripts/evaluate.py --model <model> --sets dev:gsrm,dev:s2and --aggregation top3\|p75\|max\|whole\|mean` |
| Significance of any difference | `python scripts/compare.py <model A> <model B> --sets dev` |
| Late interaction | main README, Training |
