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
| `filter/` | ModernBERT false-negative filter: fine-tuning and inference |
| `labeling/` | Labelling prompts: Gemini (filter training labels) and GPT (development and test relabelling) |
| `tests/` | Unit tests |

## Setup

```bash
uv sync --extra cuda
```
