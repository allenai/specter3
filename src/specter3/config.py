from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, List, Optional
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
    path: str = MISSING           # s3://bucket/prefix or /local/path
    split: str = "train"
    num_positives: Any = 1        # int, "all", or "random"
    num_negatives: int = 1
    group_by_query: bool = False  # derived-only (not user-set): load_config sets True when loss.name=="lsepair". Emits a `group_id`/`label` per row so LSEPair can group a query's positive rows.
    query_group_label: bool = False  # derived-only (not user-set): train.py sets it from loss.gist_mask_same_query. Prepends a per-row query-group id to `label` ([gid, teacher scores...]).
    # Instruction for this task, applied when train_with_prompts/eval_with_prompts.
    # Fills the {prompt} slot: an intent token ("q2d"/"d2d") OR an NL sentence.
    # Empty/absent => no instruction (raw text on both sides).
    prompt: Optional[str] = None
    query_type: Optional[str] = None      # query TYPE prefix, e.g. "Query" | "Title_Abs_Paper" | "Passage_Patent"
    candidate_type: Optional[str] = None  # candidate/doc TYPE prefix, e.g. "Title_Abs_Paper" | "Passage_Paper"
    max_anchors: Optional[int] = None  # if set, cap the number of anchors sampled
    max_rows: Optional[int] = None  # train-only: after rows are built + shuffled, keep a uniform random max_rows of them (None == all)
    eval_max_negatives: Optional[int] = None  # eval-only: cap negatives/query in per_query rerank (seeded sample); None == all
    longform: bool = False        # False = Layout A (filter queue output); True = Layout B (filter queue input)
    negative_source_priority: Optional[List[str]] = None  # e.g. [synthetic_neg, hard_neg, easy_neg]: draw negatives tier by tier by candidate source (takes precedence over hard_negatives_first); "a,b" puts prefixes a and b in one tier
    hard_negatives_first: bool = False  # order non-random (hard_neg|*, synthetic_neg|*) negatives first before taking num_negatives (else random sample)
    # query_records + train-only: when picking which of an anchor's rows to keep, prefer rows that
    # actually carry >= num_negatives negatives instead of picking a row at random and letting
    # build_rows drop it. Default False = legacy behaviour (earlier runs reproduce exactly).
    # Matters when num_negatives approaches the data's per-row cap: on the filtered citation mixes
    # only ~31-32% of rows hold 10 negatives, so the random pick discards ~2/3 of the anchor budget
    # AND selects positives by how many negatives they happen to attract. See docs in data_train.
    prefer_full_negative_rows: bool = False
    # query_records + train-only: parquet of PRE-SELECTED training rows with columns row_id, query_id,
    # neg_doc_ids (list of exactly num_negatives candidate doc_ids). When set, anchor/row sampling
    # (max_anchors, num_positives, prefer_full_negative_rows) is bypassed: exactly these rows are
    # emitted, each with exactly these negatives. Lets an offline selection (e.g. rows the base model
    # fails on) be scored on the SAME negatives the model then trains on.
    row_selection_path: Optional[str] = None
    # Prompt-free index representation (2026-11-20): train-only. self_align adds an `anchor_doc` column = the anchor text encoded as a
    # DOCUMENT (the model's document prompt, raw if none); the loss with loss.self_align_weight > 0 pulls it toward the anchor's own (prompted)
    # query embedding, so the one stored document vector can serve as the query of a symmetric search. anchor_as_doc: an UNPROMPTED dataset's
    # anchor and documents all get the model's document prompt (symmetric task trained in document format). Both default off.
    self_align: bool = False
    anchor_as_doc: bool = False
    rows_path: Optional[str] = None  # local parquet of ready-made training rows (anchor, positive, negative_1..K[, qgroup]); bypasses the S3 query_records / docstore path (2026-11-03, run a)
    dataset_setting: Optional[str] = None  # dataset_setting=<x> partition value; inferred from path if None
    filter_threshold: Optional[float] = None  # per-dataset override for loss.gist_filter_threshold (remove/retain filter guide)
    task_shape: Optional[str] = None  # per-dataset override for loss.gist_filter_task_shape: "triplet" | "pairwise"
    gist_margin: Optional[float] = None  # per-dataset override for loss.gist_margin (cosine GIST guide); None = the global margin
    seed: Optional[int] = None    # per-dataset RNG seed; inherits from Config.seed if None
    eval_mode: str = "per_query"  # eval-only. "per_query" | "corpus" | "list"
    local_cache_dir: Optional[str] = None  # per-dataset override for S3 cache dir; DataConfig.local_cache_dir used if None
    groups: list[str] = field(default_factory=list)  # group labels this dataset belongs to; selectable via data.selected
    # Optional dataset TAG (see shared/task-dataset-collections/latest.yaml `tags:`): a
    # sidecar table joined on (dataset_setting, split, query_id) that labels a SUBSET of
    # this dataset's queries. Eval-only: the subset's metrics are aggregated from the same
    # per-query scores as the full set (one encode pass, a post-hoc join) and reported as
    # extra metrics; the subset does NOT take part in checkpoint selection.
    tag_uri: Optional[str] = None       # tag artifact root, e.g. s3://.../internal_quote_v3/abstract_query/v1
    tag_name: Optional[str] = None      # metric-name suffix, e.g. "abstract_query"
    tag_path: str = "query_tags"        # partitioned dir inside the artifact
    tag_column: str = "tag_value"       # column holding the label
    tag_include: Optional[str] = None   # keep queries whose tag_column equals this
    entity_marker_mode: Optional[str] = None  # BELB-style [MS]/[ME] target-mention markers: None/"wrapped" (leave as-is, default) | "repeated_span" (strip markers, append bare mention once at the end). Set per-dataset in the registry (belb_* only).


@dataclass
class DataConfig:
    datasets: list[DatasetConfig] = field(default_factory=list)
    multi_dataset_sampler: str = "proportional"  # "proportional", "round_robin" or "proportional_rank_synced" (same dataset on every rank per micro-step)
    local_cache_dir: Optional[str] = None  # default S3 cache dir for all datasets
    dataset_registry: Optional[str] = None  # path to a YAML mapping name -> dataset identity (path/split/prompt/...)
    selected: Optional[list[str]] = None  # dataset names, group labels, or "all"; resolves into `datasets`. CLI-overridable.
    # Run-specific sampling defaults applied to every dataset resolved from the registry via `selected`.
    default_num_positives: Any = 1  # train-split datasets
    default_eval_num_positives: Any = None  # eval-intent (dev*/test*) datasets
    default_num_negatives: int = 1
    default_max_anchors: Optional[int] = None  # train-split datasets; None == no cap (all)
    default_eval_max_anchors: Optional[int] = None  # eval-intent (dev*/test*) datasets; None == no cap (all)
    default_eval_max_negatives: Optional[int] = None  # eval-intent datasets: cap negatives/query in rerank; None == all

@dataclass
class LossConfig:
    name: str = "mnrl"                  # "mnrl" | "triplet" | "gist"
    triplet_margin: float = 5.0         # TripletLoss only
    gist_guide: Optional[str] = None    # CachedGISTEmbedLoss: guide model name/path
    gist_temperature: float = 0.01      # CachedGISTEmbedLoss only
    gist_mini_batch_size: int = 32      # CachedGISTEmbedLoss only
    gist_cached: bool = True            # False: the same GIST loss (specter3 patches included) WITHOUT the gradient cache: one
                                        # forward per text, whole per-device batch's activations held (benchmarking)
    gist_contrast_anchors: bool = False  # CachedGISTEmbedLoss only
    gist_contrast_positives: bool = False # CachedGISTEmbedLoss only
    log_loss_diagnostics: bool = False  # log per-loss diagnostics to wandb: GIST score-block masses/cosines, HardNegInfoNCE cosines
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
    joint_model: Optional[str] = None       # JOINT training (2026-11-03): a second, larger embedder trained together with the main model (needs
                                            # gist_cached: false). It gets its own copy of the GIST + KL loss (with joint_mrl_dims), and the two are tied by
                                            # a cross-model InfoNCE (main-model queries vs the joint model's documents, in-batch candidates gathered across
                                            # GPUs) and an MSE between their embeddings of the same text, both on the joint model's first joint_dims dims;
                                            # gradients flow into BOTH models. Saved per checkpoint under <checkpoint>/joint_model.
    joint_doc_prompt: str = ""              # the joint model's own document prompt (Octen-Embedding: " ")
    joint_dims: int = 1024                  # shared space = the joint model's first joint_dims dims (must equal the main model's dim)
    joint_mrl_dims: Optional[list] = None   # Matryoshka dims for the joint model's own GIST loss (None = full only)
    joint_rank_weight: float = 1.0          # weight of the joint model's own GIST + KL loss
    joint_xnce_weight: float = 1.0          # weight of the cross-model ranking loss (main GIST + KL, main queries vs joint documents)
    joint_mse_weight: float = 1.0           # weight of the cross-model MSE
    gist_guide_cache: Optional[str] = None  # dir of precomputed guide embeddings (specter3.guide_cache); replaces the guide model's forward
    gist_guide_prompts_from: Optional[str] = None  # recipe yaml (absolute, or relative to configs/): the cosine GIST GUIDE sees every training
                                            # dataset in THAT recipe's prompt format (student keeps its own), so prompt-format runs mask the same
                                            # in-batch negatives as the reference. One GIST loss per training dataset; the guide re-tokenizes.
    gist_filter_guide_dir: Optional[str] = None   # if set, use the remove/retain ModernBERT filter as the guide (in-batch mask via retain<threshold) instead of cosine
    gist_filter_threshold: float = 0.871          # mask in-batch candidate if score_retain < this (statement per-setting = 0.871)
    # Per-training-dataset filter settings default to each DatasetConfig's own `dataset_setting`
    # (inferred from its path if unset) and `prompt` (used as prompt_strip). These two fields are
    # only fallbacks for when a dataset's own values can't be resolved.
    gist_filter_setting: str = "statement"        # fallback filter dataset_setting (paper/quote/statement)
    gist_filter_task_shape: str = "triplet"       # filter serialization shape: "triplet" (anchor-style) | "pairwise" (query-style)
    gist_filter_maxlen: int = 512
    gist_filter_prompt_strip: Optional[str] = None  # prompt string to strip from the decoded anchor column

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
    first_path = yaml_path[0] if isinstance(yaml_path, list) else yaml_path
    _resolve_selected_datasets(merged, base_dir=Path(first_path).parent)
    return OmegaConf.to_object(merged)  # type: ignore[return-value]


ALL_DATASETS = "all"  # reserved token in `selected` meaning "every registry entry"


def _load_registry(registry_ref: str, base_dir: Path) -> dict:
    """Load data.dataset_registry from a YAML file or a directory of YAML files.

    If registry_ref points to a directory, every top-level ``*.yaml`` in it is
    loaded (sorted by name) and merged into a single mapping; a key defined in
    more than one file is an error. Paths are resolved relative to base_dir if
    not found as-is.
    """
    p = Path(registry_ref)
    if not p.exists():
        p = base_dir / registry_ref
    if not p.exists():
        raise FileNotFoundError(f"dataset_registry path not found: {registry_ref} (also tried {p})")

    if p.is_dir():
        files = sorted(p.glob("*.yaml"))
        if not files:
            raise ValueError(f"{p} is a directory but contains no *.yaml files")
        merged: dict = {}
        for f in files:
            part = OmegaConf.load(f)
            if not part:
                continue
            dupes = set(part) & set(merged)
            if dupes:
                raise ValueError(f"Duplicate registry keys {sorted(dupes)} in {f.name}")
            merged.update({k: part[k] for k in part})
        registry = OmegaConf.create(merged)
    else:
        registry = OmegaConf.load(p)

    if not registry:
        raise ValueError(f"{p} is empty; expected a top-level mapping of name -> dataset config")
    return registry


def _resolve_selected_datasets(cfg, base_dir: Path) -> None:
    """If data.selected is set, resolve it into data.datasets.

    Mutates cfg in place. No-op when selected is unset (preserves an explicit
    data.datasets list). data.dataset_registry is a path to a YAML holding the
    registry. Each entry in `selected` is a registry dataset name, a group label
    (matching any dataset's `groups`), or "all" (whole registry). A group resolves
    to its members in registry order.
    """
    selected = OmegaConf.select(cfg, "data.selected")
    if not selected:
        return

    registry_ref = OmegaConf.select(cfg, "data.dataset_registry")
    if not registry_ref:
        raise ValueError("data.selected is set but data.dataset_registry (path) is not")
    registry = _load_registry(registry_ref, base_dir)

    # group label -> dataset names, in registry order
    group_members: dict[str, list[str]] = {}
    for ds_name, ds in registry.items():
        for g in (ds.groups or []):
            group_members.setdefault(g, []).append(ds_name)

    overlap = set(registry) & set(group_members)
    if overlap:
        raise ValueError(f"Names used as both a dataset and a group (forbidden): {sorted(overlap)}")
    if ALL_DATASETS in registry or ALL_DATASETS in group_members:
        raise ValueError(f"{ALL_DATASETS!r} is reserved and cannot be a dataset or group name")

    resolved: list[str] = []  # dataset names, first-seen order
    seen = set()

    def add_dataset(name: str) -> None:
        if name not in seen:
            seen.add(name)
            resolved.append(name)

    for entry in selected:
        if entry == ALL_DATASETS:
            for ds_name in registry:
                add_dataset(ds_name)
        elif entry in group_members:
            for ds_name in group_members[entry]:
                add_dataset(ds_name)
        elif entry in registry:
            add_dataset(entry)
        else:
            known = sorted(set(registry) | set(group_members) | {ALL_DATASETS})
            raise ValueError(f"Unknown dataset/group {entry!r} in data.selected. Known: {known}")

    # Run-specific sampling defaults (registry holds identity only, not these).
    # Both caps are independent; unset means None == no cap ("all").
    train_max_anchors = OmegaConf.select(cfg, "data.default_max_anchors")
    eval_max_anchors = OmegaConf.select(cfg, "data.default_eval_max_anchors")
    train_num_positives = OmegaConf.select(cfg, "data.default_num_positives")
    eval_num_positives = OmegaConf.select(cfg, "data.default_eval_num_positives")
    common_defaults = {
        "num_negatives": OmegaConf.select(cfg, "data.default_num_negatives"),
    }

    def build(name: str):
        reg_entry = registry[name]
        if OmegaConf.select(reg_entry, "name") is None:
            reg_entry = OmegaConf.merge(reg_entry, {"name": name})
        # max_anchors/num_positives defaults are split-aware (matches train.py's eval/train split):
        # dev*/test* datasets are eval-intent, everything else is train.
        split = OmegaConf.select(reg_entry, "split") or ""
        is_eval = split.startswith("dev") or split.startswith("test")
        # group_by_query is IMPLIED by the LSEPair objective (it needs a query's positive rows
        # grouped into one batch) — derived from loss.name, not a user-set config. Never for eval
        # sets (they use a plain rerank metric / HNI eval loss, no grouping).
        want_group = (OmegaConf.select(cfg, "loss.name") == "lsepair")
        defaults = {**common_defaults,
                    "num_positives": eval_num_positives if is_eval else train_num_positives,
                    "max_anchors": eval_max_anchors if is_eval else train_max_anchors,
                    "eval_max_negatives": (OmegaConf.select(cfg, "data.default_eval_max_negatives")
                                           if is_eval else None),
                    "group_by_query": (want_group and not is_eval)}
        entry = OmegaConf.merge(OmegaConf.structured(DatasetConfig), defaults, reg_entry)
        # (future) per-dataset overrides from cfg.data.dataset_overrides[name] would merge here, last.
        return entry

    cfg.data.datasets = [build(name) for name in resolved]
