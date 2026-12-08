# SPECTER3

Training and evaluation code for SPECTER3, a family of embedding models for scientific papers and patents, and for
SPECTER-Bench, the benchmark it is trained and evaluated on.

> Status: initial import. The code is copied from the internal development repository and still refers to internal
> storage paths; datasets will be read from the Hugging Face Hub.

## Layout

| Path | Contents |
|---|---|
| `src/specter3/` | Training package: config, data loading, GIST-style contrastive loss with reranker distillation and Matryoshka training, samplers, in-training evaluation |
| `src/specter3/late_interaction/` | MaxSim scoring for the late-interaction (multi-vector) models |
| `scripts/train.py` | Training entry point: `python scripts/train.py configs/train/specter3-base.yaml` |
| `configs/train/` | Training configurations: the three released models, the recipe ladder, and the ablations as command-line overrides (see its README) |
| `src/specter3/eval/` | Evaluation package: set and model lists, ranking, whole-corpus retrieval, compression, metrics |
| `scripts/evaluate.py` | Evaluation entry point: `python scripts/evaluate.py --model specter3-base --sets test` |
| `configs/eval/` | The 28 development and 54 test sets (`sets.yaml`), the models of the report (`models.yaml`), and the report's per-set values for the released models (`expected.json`) |
| `late_interaction/` | Fine-tuning of a multi-vector (ColBERT-style) model on the same training data |
| `filter/` | ModernBERT false-negative filter: fine-tuning and threshold selection |
| `configs/filter/` | Configuration of the released ModernBERT filter run |
| `labeling/` | Labelling prompts: Gemini (filter training labels) and GPT (development and test relabelling) |
| `tests/` | Unit tests |

## Setup

```bash
uv sync --extra cuda
```

## Evaluation

Run from a clone of this repository, with `SPECTER3_DATA` set to the folder holding the data release.

```bash
python scripts/evaluate.py --model specter3 --sets test                # ranking on the 54 test sets: nDCG@10, MRR
python scripts/evaluate.py --model specter3 --sets test --retrieval    # whole-corpus retrieval: recall@k
python scripts/evaluate.py --model specter3 --sets test --compress     # truncated and binary embeddings (also with --retrieval)
python scripts/evaluate.py --model baselines --sets dev,test --rerankers
python scripts/eval_scirepeval.py --model specter3                     # needs: pip install -e ".[scirepeval]"
```

`--model` takes a name or a group (`specter3`, `baselines`, `late`, `rerankers`) from `configs/eval/models.yaml`, or
any Sentence Transformers id. Results go to `results/<model>/`, embeddings are cached, and a rerun only computes what is
missing. For the released models the script prints the difference from the report's per-set values.

The late-interaction models (`--model late`, ranking only) need a newer Sentence Transformers than training pins:
`pip install -U "sentence-transformers>=6.2" flash-linear-attention` in a separate environment.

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
