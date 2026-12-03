# SPECTER3

Training and evaluation code for SPECTER3, a family of embedding models for scientific papers and patents, and for
SPECTER-Bench, the benchmark it is trained and evaluated on.

> Status: initial import. The code is copied from the internal development repository and still refers to internal
> storage paths; datasets will be read from the Hugging Face Hub.

## Layout

| Path | Contents |
|---|---|
| `src/specter3/` | Training package: config, data loading, GIST-style contrastive loss with reranker distillation and Matryoshka training, samplers, in-training evaluation |
| `src/specter3/late_interaction/` | MaxSim scoring and datasets for multi-vector evaluation |
| `scripts/train.py` | Training entry point: `python scripts/train.py configs/train/specter3/specter3-base.yaml` |
| `scripts/eval_late_interaction.py` | Multi-vector evaluation entry point |
| `configs/train/specter3/` | The three released models (small, base, large) |
| `configs/train/ladder/` | Recipe ladder L1-L6 |
| `configs/train/ablations/` | Ablation runs: negatives, guide masking, teacher choice, prompts, LoRA, distillation, compression, S2AND format, long context, staged finish, abstractions |
| `data_prep/` | Builders of the training row selections and teacher (zerank-2) scores |
| `evaluation/configs/` | Development, test and haystack set lists; model and checkpoint lists |
| `evaluation/scripts/` | Evaluation by experiment: ranking (dev, test), whole-corpus retrieval, rerankers, compression, list-wise, late interaction, SciRepEval, overlap audit, results tables |
| `late_interaction/` | Fine-tuning of a multi-vector (ColBERT-style) model on the same training data |
| `filter/` | ModernBERT false-negative filter: fine-tuning and threshold selection |
| `configs/filter/` | Configuration of the released ModernBERT filter run |
| `labeling/` | Labelling prompts: Gemini (filter training labels) and GPT (development and test relabelling) |
| `tests/` | Unit tests |

## Setup

```bash
uv sync --extra cuda
```

## False-negative filter

The filter is `answerdotai/ModernBERT-large` fine-tuned as a two-class (remove / retain) sequence classifier on
Gemini 3.1 Pro labels produced with the prompts in `labeling/gemini_filter_labels.py` (borderline counts as remove).
Each input file is JSONL with one example per line: `sample_id`, `split`, `dataset_setting`, `task_shape`
(`pairwise` or `triplet`), `teacher_label`, and the texts: `query`, `text_a` (reference positive) and `text_b`
(candidate) for pairwise rows; `text_a` (anchor), `text_b` (reference positive) and `text_c` (candidate) for triplet
rows.

Fine-tune (the released run used one GPU and `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime`):

```bash
python filter/remove_retain_selected_filter_entrypoint.py \
  --config configs/filter/modernbert-large-remove-retain.json \
  --train-pairwise-input train_pairwise_examples.jsonl \
  --train-triplet-input train_triplet_examples.jsonl \
  --eval-pairwise-input eval_pairwise_examples.jsonl \
  --eval-triplet-input eval_triplet_examples.jsonl \
  --predictions-output out/predictions.jsonl \
  --metrics-output out/metrics.json \
  --run-summary-output out/run_summary.json \
  --adapter-output-dir out/model
```

Select a retain-score threshold on the development split:

```bash
python filter/remove_retain_finetune_eval.py \
  --predictions out/predictions.jsonl --output-dir out/threshold \
  --run-name modernbert-large-neutral-structured-len1024-auc --split dev --metric f1
```

Pass `--backend fake` to the fine-tuning script for a dry run without a GPU.
