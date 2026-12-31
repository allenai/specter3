# SPECTER3

Training and evaluation code for SPECTER3, a family of embedding models for scientific papers and patents, and for
SPECTER-Bench, the benchmark it is trained and evaluated on.

[![Papers with Code: #3 on SPECTER-Bench](https://paperswithcode.co/api/v1/papers/134795/leaderboard-badge.svg?eval=52739&live=1)](https://paperswithcode.co/api/v1/papers/134795/leaderboard-badge-link?eval=52739)

Models and Experiment Results: [`allenai/specter3-small`, `-base`, `-large`, `-late`](https://huggingface.co/collections/allenai/specter3).

Data: [`allenai/specter-bench`](https://huggingface.co/datasets/allenai/specter-bench)

Blog: [`allenai.org/blog/specter3`](https://allenai.org/blog/specter3)

Tech Report: [`allenai.org/papers/specter3`](https://allenai.org/papers/specter3)

## Layout

| Path | Contents |
|---|---|
| `src/specter3/` | Training package: config, data loading, GIST-style contrastive loss with reranker distillation and Matryoshka training, samplers, in-training evaluation |
| `src/specter3/late_interaction/` | MaxSim scoring for the late-interaction (multi-vector) models |
| `src/specter3/datasets/` | `specter3-datasets` CLI: downloads the data release and rebuilds its ids-only parts ([reference](docs/datasets.md)) |
| `scripts/train.py` | Training entry point: `python scripts/train.py configs/train/specter3-base.yaml` |
| `configs/train/` | Training configurations: the three released models, the recipe ladder, and the ablations as command-line overrides or as configs written by `scripts/make_config.py` (see its README) |
| `src/specter3/eval/` | Evaluation package: set and model lists, ranking, whole-corpus retrieval, compression, metrics |
| `scripts/evaluate.py` | Evaluation entry point: `python scripts/evaluate.py --model specter3-base --sets test` |
| `configs/eval/` | The 28 development and 54 test sets (`sets.yaml`), the models of the report (`models.yaml`), and the report's per-set values for the released models (`expected.json`) |
| `scripts/compare.py` | Difference between two scored models with the report's paired bootstrap |
| `scripts/evaluate_cross.py`, `scripts/build_compat_init.py` | Cross-model compatibility ablation: queries of one model over documents of another; the Procrustes-initialised starting model |
| `scripts/score_teacher.py` | Teacher-choice ablation: scores the training rows with another reranker and builds rows with a per-task teacher |
| `late_interaction/` | Training of the late-interaction (multi-vector) models on the same training data |
| `scripts/setup_env.sh`, `envs/` | The two extra environments (late interaction, pplx-decider) |
| `filter/` | ModernBERT false-negative filter: fine-tuning and threshold selection |
| `configs/filter/` | Configuration of the released ModernBERT filter run |
| `labeling/` | Labelling prompts: Gemini (filter training labels) and GPT (development and test relabelling) |
| `tests/` | Unit tests (`tests/datasets/` for the dataset CLI) |

## Setup

Python 3.11+, git and a CUDA GPU (tested with PyTorch 2.6.0, CUDA 12.4). From a clone of this repository:

```bash
git clone https://github.com/allenai/specter3 && cd specter3
pip install -e ".[datasets,scirepeval]"
pip install --no-build-isolation flash-attn==2.7.4.post1 deepspeed    # training only
```

That environment covers the dense models and every baseline embedder. Two groups of models need package versions it
cannot hold, and each gets its own environment under `.venvs/`, created by one command:

```bash
scripts/setup_env.sh late       # late interaction: Sentence Transformers 6.2 (SPECTER3-late, pplx-embed-v2-late, LateOn)
scripts/setup_env.sh decider    # pplx-decider: its own package and pins (torch 2.14); Python 3.12+, Hugging Face token with access
```

You never activate them. `scripts/evaluate.py` and `scripts/score_teacher.py` start the right interpreter by themselves
for the models that need it (`env:` in `configs/eval/models.yaml`), and write to the same results folder. Only the
late-interaction trainer is launched from its environment explicitly (`.venvs/late/bin/torchrun`, see Training).
`SPECTER3_VENVS=<folder>` puts the environments elsewhere; `envs/*.txt` list what each adds. SPECTER2 is the one model
of the report that is not runnable here: its `adapters` package needs transformers 4.x.

## Datasets

The SPECTER3 training and evaluation data are released as the Hugging Face dataset
[`allenai/specter-bench`](https://huggingface.co/datasets/allenai/specter-bench). Most parts are hosted there. A few come from sources whose terms do
not allow redistributing their text, and the `specter3-datasets` tool rebuilds those from the original
provider on your machine. One `pull` gives the whole dataset in one layout:

```bash
pip install "specter3[datasets] @ git+https://github.com/allenai/specter3"

# What the release contains, and which parts are hosted or rebuilt
specter3-datasets list --release allenai/specter-bench@v1.2

# Everything: hosted parts are downloaded, ids-only parts rebuilt; each split goes to
# ./specter3_data/<part>/<split>/
specter3-datasets pull --release allenai/specter-bench@v1.2 --out ./specter3_data \
  --source umls_2017aa=/path/to/umls-2017AA-full.zip

# Only the hosted parts (no upstream downloads), or one part, or one split of one part
specter3-datasets pull --hosted-only --release allenai/specter-bench@v1.2 --out ./specter3_data
specter3-datasets pull search --release allenai/specter-bench@v1.2 --out ./specter3_data
specter3-datasets pull belb_entity_linking:test --source umls_2017aa=/path/to/umls-2017AA-full.zip \
  --release allenai/specter-bench@v1.2 --out ./specter3_data

# Check an existing copy against the release without downloading the data again
specter3-datasets verify ./specter3_data --release allenai/specter-bench@v1.2
```

- Every hosted file is checked against the release's sha256 manifest, and every rebuilt text against
  its published hash. A rebuilt part whose upstream changed is not written; `--allow-partial` keeps the
  rows that still match and writes a discrepancy report. Mesh, rebuilt from live PubMed records, is
  written that way by default (`--exact` turns it off).
- `--source KEY=PATH` passes a file you download yourself (BELB needs your licensed UMLS 2017AA
  `umls-2017AA-full.zip`). Without it, a whole-release pull skips that part, says how to get the file,
  and writes everything else.

- Downloads are cached in `~/.cache/specter3-datasets` (`--cache` or `SPECTER3_DATASETS_CACHE` to change
  it) and resume, so rerunning a command is safe.

[`docs/datasets.md`](docs/datasets.md) covers the options, exit codes, output layout, release manifest
format and the upstream adapters. Tests: `pytest tests/datasets` (no network).

## Before you pull the data

`specter3-datasets pull` (above) needs three things from you. Without these three it still writes everything else and
skips those parts; evaluation and training then skip them too, with a message.

1. **PatenTEB (8 test sets).** Accept the terms on each dataset page with that account: `effect2full`,
   `effect2substance`, `problem2full`, `problem2solution`, `retrieval_IN`, `retrieval_OUT`, `retrieval_MIXED` and
   `title2full` under [huggingface.co/datalyes](https://huggingface.co/datalyes).
2. **HealthVer (dev and test sets).** Download the MultiVerS archive and pass it to `pull` (do not extract it):
   `curl -L -O https://scifact.s3.us-west-2.amazonaws.com/longchecker/latest/data.tar.gz`, then
   `--source longchecker_data=data.tar.gz`.
3. **BELB (training, dev and test sets).** Needs the UMLS 2017AA release, which requires a free UMLS licence; see the
   Datasets section. Pass it with `--source umls_2017aa=umls-2017AA-full.zip`. The released models were trained with
   BELB; without it the training configs run on the other ten datasets.

The whole release, as this code expects it:

```bash
specter3-datasets pull --release allenai/specter-bench@v1.2 --out ./specter3_data \
  --source longchecker_data=data.tar.gz --source umls_2017aa=umls-2017AA-full.zip
export SPECTER3_DATA=./specter3_data
```

## Evaluation

Run from the clone, with `SPECTER3_DATA` set to the folder holding the data release.

```bash
python scripts/evaluate.py --model specter3 --sets test                # ranking on the 54 test sets: nDCG@10, MRR
python scripts/evaluate.py --model specter3 --sets test --retrieval    # whole-corpus retrieval: recall@k
python scripts/evaluate.py --model specter3 --sets test --compress     # truncated and binary embeddings (also with --retrieval)
python scripts/evaluate.py --model baselines --sets dev,test --rerankers
python scripts/evaluate.py --model late --sets test                    # late interaction (ranking only), in .venvs/late
python scripts/evaluate.py --model deciders --sets test                # pplx-decider, -flash and the zerank-2 + pplx-decider ensemble
python scripts/evaluate.py --model specter3-base --sets dev --aggregation max    # set-to-set sets with another aggregation
python scripts/compare.py specter3-base harrier-0.6b --sets test       # difference with a paired-bootstrap 95% interval
python scripts/eval_scirepeval.py --model specter3                     # needs: pip install -e ".[scirepeval]"
```

`--model` takes a name or a group (`specter3`, `baselines`, `late`, `rerankers`, `deciders`) from `configs/eval/models.yaml`, or
any Sentence Transformers id or local folder (`--model runs/specter3-small`). Results go to `results/<model>/`,
and embeddings are cached in `results/embeddings/<model>/len<limit>/` by the encoder's sequence length limit.
Older embedding files without a length are ignored because they may contain truncated papers. Existing result
JSON files are still reused. To rescore with a fresh cache and fresh results, use a new `--out` directory
and omit `--cache` or point it to a new location.
A folder is cached under its last two path components, so delete that cache after retraining into the same folder. For the released models
the script prints the difference from the report's per-set values.

Each call uses one GPU. To use several, start one call per GPU with a different `--model`
(`CUDA_VISIBLE_DEVICES=1 python scripts/evaluate.py --model harrier-0.6b ...`); they can share `--out`.

Sets whose data is not in the data folder are skipped.

**Scoring your own checkpoint.** A folder given to `--model` is scored with the task instruction on every set and
without compressed variants. The SPECTER3 models are trained and scored differently: no instruction on the symmetric
sets (paper to paper, passage to passage), and `--compress` needs the Matryoshka dimensions. To score a retrained
model as in the report, describe it in a small file in the format of `configs/eval/models.yaml` and pass it with `--models`:

```yaml
# my_models.yaml
my-base:
  id: runs/specter3-base/checkpoint-1682
  prompts: asymmetric
  dims: [1024, 512, 256]
```

```bash
python scripts/evaluate.py --models my_models.yaml --model my-base --sets dev --compress
python scripts/compare.py my-base specter3-base --sets dev
```

`scripts/make_config.py` writes such a file next to every ablation config it generates.

The rerankers read each query-candidate pair jointly. pplx-decider (27B, about 52 GB of weights) scores one request
per pair with no task instruction, by the logit margin of Yes over No, and reads a reviewer's or author's whole profile
as one text. `zerank-2+pplx-decider` averages the two models' z-scored scores per row from their saved results, and
scores the two members first if they are missing.

## Training

```bash
export SPECTER3_DATA=./specter3_data
bash scripts/train_recipe.sh configs/train/specter3-small.yaml     # 4 GPUs; NPROC=8 for specter3-large
python scripts/train.py configs/train/specter3-base.yaml training.max_steps=10    # single process on one GPU, any key=value override
```

`configs/train/README.md` maps the report's recipe ladder and ablations to configs and overrides. Checkpoints go to
`runs/<name>/`; `train_recipe.sh` resumes from the newest one. Datasets missing from the data folder are skipped with a
warning (BELB needs a licensed UMLS copy to build). The release withholds some documents, so 12% of the `citations_mix5`
rows and 4% of the `search` rows list fewer than 10 negatives; rows with fewer negatives than the config's
`num_negatives` are not trained on (logged per dataset).

**Late interaction.** SPECTER3-late trains the same rows, instructions and teacher scores with MaxSim scoring, in the
late environment:

```bash
SPECTER3_DATA=./specter3_data .venvs/late/bin/torchrun --nproc_per_node 4 late_interaction/train_colbert.py \
    --config configs/train/specter3-base.yaml --out runs/specter3-late \
    --init perplexity-ai/pplx-embed-v2-late-0.6b --init-mv --guide none --ddp-find-unused \
    --lr 2e-5 --temperature 0.02 --kd-student-temp 0.02 --query-length 4096 --document-length 4096 \
    --batch-size 32 --grad-accum 4 --mini-batch-size 32 --score-mini-batch-size 8 --mini-batch-pad-tokens 16384 \
    --no-grad-ckpt --max-steps 1682 --stop-step 1682 --warmup-steps 168 --save-steps 20 --save-total-limit 2 \
    --eval-save-steps 1682 --resume
```

The final weights are in `runs/specter3-late/eval_ckpt/step-1682`. The two larger backbones of the report use the same
command with another `--init`: late-v1 is `--init perplexity-ai/pplx-embed-v1-late-0.6b --trust-remote-code`, and
late-24L starts from the 24-layer model that `.venvs/late/bin/python late_interaction/grow_layers.py --out
runs/pplx-v2-late-grow24 --check cuda` builds. Score a trained late model through a `--models` file with
`loader: late`, `env: late`, `prompts: asymmetric` and `trust_remote_code: true`.

## False-negative filter

The filter is `answerdotai/ModernBERT-large` fine-tuned as a two-class (remove / retain) sequence classifier on
Gemini 3.1 Pro labels produced with the prompts in `labeling/gemini_filter_labels.py` (borderline counts as remove).
Each input file is JSONL with one example per line: `sample_id`, `split`, `dataset_setting`, `task_shape`
(`pairwise` or `triplet`), `teacher_label`, and the texts: `query`, `text_a` (reference positive) and `text_b`
(candidate) for pairwise rows; `text_a` (anchor), `text_b` (reference positive) and `text_c` (candidate) for triplet
rows.

Fine-tune:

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

## Citation

If you use SPECTER3 or SPECTER-Bench, please cite:

```bibtex
@techreport{singh2026specter3,
  title       = {{SPECTER3}: Embeddings for Scientific Search and Patent Retrieval},
  author      = {Singh, Amanpreet and Atmakuri, Shriya and Haddad, Dany and Kishore, Varsha and
                 Tiktinsky, Aryeh and Downey, Doug and Feldman, Sergey},
  institution = {Allen Institute for AI},
  type        = {Technical Report},
  year        = {2026},
  month       = dec,
  url         = {https://allenai.org/papers/specter3}
}
```
