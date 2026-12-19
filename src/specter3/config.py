from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
from omegaconf import OmegaConf, MISSING
from pathlib import Path


@dataclass
class ModelConfig:
    name: str = "allenai/specter2_base"
    max_seq_length: int = 512
    use_flash_attention: bool = True
    dropout: Optional[float] = None
    # --- LoRA / rsLoRA (PEFT) ---
    # When use_lora is True, build_model wraps the backbone via SentenceTransformer.add_adapter
    # (peft.LoraConfig). PEFT freezes all base params automatically; only adapter weights train.
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Any = "all-linear"  # str ("all-linear") or list[str]; peft accepts either
    lora_bias: str = "none"                   # "none" | "all" | "lora_only"
    use_rslora: bool = False                  # rsLoRA: scale by alpha/sqrt(r) instead of alpha/r
    lora_modules_to_save: Optional[list[str]] = None  # extra full-train modules (usually None for bi-encoders)
    doc_prompt: str = ""          # model-specific document prompt prepended to every document text (train + eval), e.g. Octen-Embedding's
                                  # single space (its config_sentence_transformers.json "document" prompt); "" = none (harrier, Qwen3)


@dataclass
class DatasetConfig:
    name: str = MISSING
    path: str = MISSING           # <part>/<split> under the data folder (specter3.paths), or an absolute path
    split: str = "train"
    num_positives: Any = 1        # int, "all", or "random"
    num_negatives: int = 1
    query_group_label: bool = False  # derived-only (not user-set): train.py sets it from loss.gist_mask_same_query. Prepends a per-row query-group id to `label` ([gid, teacher scores...]).
    # Instruction for this task, applied when train_with_prompts/eval_with_prompts.
    # Fills the {prompt} slot: an intent token ("q2d"/"d2d") OR an NL sentence.
    # Empty/absent => no instruction (raw text on both sides).
    prompt: Optional[str] = None
    query_type: Optional[str] = None      # query TYPE prefix, e.g. "Query" | "Title_Abs_Paper" | "Passage_Patent"
    candidate_type: Optional[str] = None  # candidate/doc TYPE prefix, e.g. "Title_Abs_Paper" | "Passage_Paper"
    max_anchors: Optional[int] = None  # if set, cap the number of anchors sampled
    eval_max_negatives: Optional[int] = None  # eval-only: cap negatives/query in per_query rerank (seeded sample); None == all
    # Train-only: parquet of the exact training rows, with columns row_id, query_id, negative_doc_ids (at least
    # num_negatives candidate doc_ids; the first num_negatives are used) and optionally zerank2_scores (teacher scores
    # [positive, negatives...]). When set, anchor/row sampling (max_anchors, num_positives) is bypassed: exactly these
    # rows are emitted, each with exactly these negatives. The data release ships one per training set as
    # <part>/train/training_rows.parquet.
    row_selection_path: Optional[str] = None
    sample_rows: Optional[int] = None  # with row_selection_path: train on a seeded sample of this many of its rows
    sample_half: Optional[str] = None  # with row_selection_path: "first" | "second" half of a seeded shuffle of its rows (two entries of one
                                       # part, e.g. one prompted and one not, then train on disjoint rows)
    # Train-only (prompt ablations). self_align adds an `anchor_doc` column = the anchor text encoded as a DOCUMENT (the model's document
    # prompt, raw if none); the loss with loss.self_align_weight > 0 pulls it toward the anchor's own (prompted) query embedding, so the one
    # stored document vector can serve as the query of a symmetric search. anchor_as_doc: an UNPROMPTED dataset's anchor and documents all
    # get the model's document prompt (symmetric task trained in document format).
    self_align: bool = False
    anchor_as_doc: bool = False
    keep_row_id: bool = False     # derived-only (scripts/score_teacher.py): emit each row's row_id as a column
    dataset_setting: Optional[str] = None  # dataset_setting=<x> partition value; inferred from path if None
    seed: Optional[int] = None    # per-dataset RNG seed; inherits from Config.seed if None
    eval_mode: str = "per_query"  # eval-only. "per_query" | "list"
    entity_marker_mode: Optional[str] = None  # BELB-style [MS]/[ME] target-mention markers: None/"wrapped" (leave as-is, default) | "repeated_span" (strip markers, append bare mention once at the end). Set per-dataset in the registry (belb_* only).


@dataclass
class DataConfig:
    datasets: list[DatasetConfig] = field(default_factory=list)
    multi_dataset_sampler: str = "proportional"  # "proportional", "round_robin" or "proportional_rank_synced" (same dataset on every rank per micro-step)
    root: Optional[str] = None  # folder the data release was downloaded to; None = the SPECTER3_DATA environment variable
    num_negatives: Optional[int] = None  # if set, overrides num_negatives of every training dataset

@dataclass
class LossConfig:
    name: str = "gist"                  # "gist" | "hard_neg_infonce"
    gist_guide: Optional[str] = None    # CachedGISTEmbedLoss: guide model name/path
    gist_temperature: float = 0.01      # CachedGISTEmbedLoss only
    gist_mini_batch_size: int = 32      # CachedGISTEmbedLoss only
    gist_cached: bool = True            # False: the same GIST loss (specter3 patches included) WITHOUT the gradient cache: one
                                        # forward per text, whole per-device batch's activations held (benchmarking)
    gist_contrast_anchors: bool = False  # CachedGISTEmbedLoss only
    gist_contrast_positives: bool = False # CachedGISTEmbedLoss only
    log_loss_diagnostics: bool = False  # log HardNegInfoNCE cosines (true positive, best hard negative) to wandb
    gist_margin: float = 0.0            # CachedGISTEmbedLoss false-negative masking margin: mask neg if guide_sim > pos_sim - margin (>0 = more aggressive)
    gist_margin_strategy: str = "absolute"  # "absolute" | "relative"
    gist_mask_explicit_negs: bool = True    # if False, guide masking is NOT applied to explicit hard-neg columns (in-batch masking unchanged)
    gist_distill_weight: float = 0.0        # >0: add weight * KL(teacher || student) over each row's [positive, neg_1..neg_K], teacher scores from the
                                            # row-selection file's teacher_scores (emitted as "label"; rows with NaN get no distillation term)
    gist_distill_teacher_temp: float = 2.0  # teacher logits / this -> target distribution
    gist_distill_student_temp: float = 0.05 # student cosines / this -> student distribution
    gist_mask_same_query: bool = False      # mask in-batch positives that belong to the SAME query as the anchor (another row of that query in the
                                            # gathered batch): its positive is a true positive, not a negative. Needs the query-group id in `label`.
    self_align_weight: float = 0.0          # >0 (with dataset self_align): + w * alignment of each anchor's DOCUMENT embedding (column anchor_doc) to its
                                            # own query embedding (column anchor) -- a separate loss instance for the self_align datasets
    self_align_mode: str = "cos"            # "cos": mean 1 - cos(doc, query); "nce": InfoNCE doc -> own query among the device batch's queries
                                            # (other rows of the same query masked), temperature = gist_temperature
    self_align_stopgrad: bool = True        # query side detached: only the document embedding moves toward the query
    gist_spread_weight: float = 0.0         # spread-out (GOR) regularizer ("When Queries Crowd", EMNLP 2026): + w * (mean off-diagonal squared
                                            # cosine among the device batch's anchors + among their positives); 0 = off
    gist_mrl_dims: Optional[list] = None     # Matryoshka: the GIST loss (with its KD term) on the first d dims of every embedding for each d, averaged
                                            # (e.g. [256, 512, 1024, 2560]); None = full dimension only
    gist_mrl_binary: bool = False           # binary QAT: also the same loss on sign(embedding[:d]) via a straight-through estimator, for every MRL dim
    gist_quarto_ref: Optional[int] = None   # QUARTO: scale that term by the batch mean of clip(log10(r)/log10(max(query tokens, 10)), .2, 4);
                                            # r = this reference length (paper: 256 for embedding dim >= 1024). None = fixed weight
    emb_distill_teacher: Optional[str] = None  # embedding distillation from a trained embedder (run online, frozen, no grad): its embeddings of
                                            # the batch texts are the targets for the student's
    emb_distill_mode: str = "mse"           # "mse": LEAF / pplx-context (arXiv 2610.38854 §2.3): mean ||q_S - q_T||^2 over queries + mean over rows of
                                            # the mean ||c_S - c_T||^2 over that row's documents, all L2-normalised, student dim must equal the
                                            # (truncated) teacher dim. "cos_proj": jina-v5 (arXiv 2602.15547 Eq. 1): 1 - cos(W z_S + b, z_T) with a
                                            # trainable linear projection student dim -> teacher dim (discarded at inference), mean over rows
    emb_distill_weight: float = 1.0         # weight of the distillation term (jina-v5 retrieval: lambda_D = 2, lambda_NCE = 1)
    emb_distill_only: bool = False          # True: the distillation term alone (no GIST contrastive / KL term; the guide is not run)
    emb_distill_columns: str = "all"        # "all": the query and every document of the row; "query_pos": the query and its positive (jina-v5's pairs)
    emb_distill_teacher_dims: Optional[int] = None  # use the first d teacher dims, renormalised (pplx: the teacher's 1024-d MRL prefix)
    emb_distill_teacher_doc_prompt: str = ""  # the teacher's own document prompt (Octen-Embedding: " "), swapped in for the student's
    emb_distill_xnce_weight: float = 0.0    # cross-model InfoNCE (compatibility: 0.6B queries searching 4B documents): student query vs the
                                            # TEACHER's documents (the row's positive + negatives + every other device row's, at the teacher dims),
                                            # temperature gist_temperature; in-batch teacher documents the teacher itself scores above its own
                                            # positive - gist_margin are masked (GIST-style, teacher as guide). Needs emb_distill_columns: all


@dataclass
class TrainingConfig:
    output_dir: str = "outputs/run"
    num_epochs: int = 3
    batch_size: int = 32
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    lr_scheduler_type: str = "cosine"
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    warmup_steps: float = 0.05  # float in [0,1) is treated as a ratio by Transformers v5+
    logging_steps: int = 10
    eval_steps: int = 500
    eval_batch_size: int = 32   # batch size passed to InformationRetrievalEvaluator.encode()
    save_strategy: str = "steps"  # "steps", "epoch", or "no"
    save_steps: int = 1000
    metric_for_best_model: Optional[str] = None  # e.g. "cosine_ndcg@10"; None -> ndcg@100 default. Averaged across eval datasets.
    fp16: bool = False
    bf16: bool = True
    deepspeed_config: Optional[str] = None
    max_steps: int = -1  # if > 0, stop after this many optimizer steps regardless of num_epochs
    train_with_prompts: bool = False
    resume_from_checkpoint: Optional[str] = None  # path to checkpoint dir, or "true" to resume from latest
    eval_only: bool = False  # skip training; run the IR evaluator once then exit
    eval_on_start: bool = False  # run one evaluation pass before step 0 (baseline)
    eval_with_prompts: bool = False  # setting-2 eval: prepend each dataset's `prompt` to the query/anchor side
    dataloader_num_workers: int = 4  # DataLoader worker procs; set 0 for MPS (workers can't share MPS tensors)


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "specter3"
    entity: Optional[str] = None
    run_name: Optional[str] = None
    run_group: Optional[str] = None
    run_tags: list = field(default_factory=list)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    seed: int = 42


def _load_yaml_chain(yaml_path: str):
    """Load a YAML file, recursively merging any `base` it declares first."""
    file_cfg = OmegaConf.load(yaml_path)
    base_ref = OmegaConf.select(file_cfg, "base")
    if base_ref is None:
        return file_cfg
    base_path = Path(yaml_path).parent / base_ref
    base_cfg = _load_yaml_chain(str(base_path))
    # Strip the `base` key before merging so it doesn't land in the final config
    file_cfg = OmegaConf.masked_copy(file_cfg, [k for k in file_cfg if k != "base"])
    return OmegaConf.merge(base_cfg, file_cfg)


def load_config(yaml_path: str | list[str], overrides: list[str] | None = None) -> Config:
    if isinstance(yaml_path, list):
        merged = OmegaConf.merge(OmegaConf.structured(Config), _load_yaml_chain(yaml_path[0]))
        for path in yaml_path[1:]:
            extra = OmegaConf.load(path)
            # Strip base: so secondary configs don't re-apply the chain
            if OmegaConf.select(extra, "base") is not None:
                extra = OmegaConf.masked_copy(extra, [k for k in extra if k != "base"])
            merged = OmegaConf.merge(merged, extra)
    else:
        merged = OmegaConf.merge(OmegaConf.structured(Config), _load_yaml_chain(yaml_path))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(overrides))
    cfg = OmegaConf.to_object(merged)
    if cfg.data.num_negatives is not None:
        for d in cfg.data.datasets:
            if d.split == "train":
                d.num_negatives = cfg.data.num_negatives
    return cfg
