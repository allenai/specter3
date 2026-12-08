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
66,461 quote rows (`sample_rows`). The sample is drawn here, so it is not the same 33,539 rows the released models saw.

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

Not reproducible from the release, because they need training rows or teacher scores that are not part of it:
teacher choice, the other prompt variants, S2AND training format, long-context training and the staged finish.
