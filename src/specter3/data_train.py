"""Training-dataset construction (anchor / positive / negative_* triplet rows)."""
from __future__ import annotations
import logging
import os
import random
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pad
from datasets import Dataset

from specter3.config import DataConfig, DatasetConfig
from specter3.paths import resolve
from specter3.data_io import (
    _QUERY_RECORDS_COLS,
    _apply_entity_marker_mode,
    _get_docstore,
    _files_for_path,
    _resolve_dataset_paths,
    _resolve_text,
    _parse_candidates,
    _present_cols,
    _empty_output,
)

logger = logging.getLogger(__name__)


def _sample_anchor_ids(pad_ds, id_col: str, spec: DatasetConfig, rng: random.Random, is_eval: bool = False) -> tuple[set, int]:
    """Pass 1: read only id_col, cap down to max_anchors if needed.

    Train datasets sample max_anchors randomly (seeded). Eval datasets (dev*/test*,
    fed to the trainer for dev-loss) instead take a deterministic first-N so eval
    stays reproducible/comparable across runs regardless of scan order changes.
    """
    unique_ids = pad_ds.scanner(columns=[id_col]).to_table().column(id_col).unique()
    n_total = len(unique_ids)
    logger.info("[%s] found %d unique anchors", spec.name, n_total)
    if spec.max_anchors and n_total > spec.max_anchors:
        if is_eval:
            selected_ids = unique_ids.take(list(range(spec.max_anchors)))
        else:
            idx = rng.sample(range(n_total), spec.max_anchors)
            selected_ids = unique_ids.take(idx)
    else:
        selected_ids = unique_ids
    return set(selected_ids.to_pylist()), n_total


def _scan_filtered(pad_ds, id_col: str, selected_set: set, n_total: int, wanted: list[str]) -> pa.Table:
    """Pass 2: read wanted columns, pushing down a filter when only a subset is selected."""
    needed = _present_cols(wanted, pad_ds.schema.names)
    if len(selected_set) < n_total:
        return pad_ds.scanner(columns=needed, filter=pad.field(id_col).isin(list(selected_set))).to_table()
    return pad_ds.scanner(columns=needed).to_table()


def _cast_to_large(table: pa.Table) -> pa.Table:
    """Cast string/binary columns to their large_ variants so take() won't overflow
    int32 offsets when a column's total bytes exceed 2GB (ArrowInvalid: offset overflow)."""
    large = {pa.string(): pa.large_string(), pa.binary(): pa.large_binary()}
    fields = []
    for field in table.schema:
        fields.append(field.with_type(large.get(field.type, field.type)))
    new_schema = pa.schema(fields)
    if new_schema.equals(table.schema):
        return table
    return table.cast(new_schema)


def _attach_query_groups(ds: Dataset, spec_name: str) -> Dataset:
    """gist_mask_same_query: factorize the per-row query id into a contiguous group id and PREPEND it to `label`
    ([gid, teacher scores...]); rows without teacher scores get NaN scores (no distillation term for them). The loss
    strips column 0 back off. Ids are per dataset (batches never mix tasks under the rank-synced sampler) and < 2^24,
    so they are exact in float32."""
    idx: dict = {}
    gids = [idx.setdefault(g, len(idx)) for g in ds["qgroup"]]
    n_cand = 1 + sum(c.startswith("negative_") for c in ds.column_names)
    old = ds["label"] if "label" in ds.column_names else None
    lab = [[float(g)] + ([float(x) for x in old[k]] if old is not None else [float("nan")] * n_cand) for k, g in enumerate(gids)]
    ds = ds.remove_columns([c for c in ("qgroup", "label") if c in ds.column_names]).add_column("label", lab)
    logger.info("[%s] gist_mask_same_query: %d rows across %d query groups (group id prepended to label)", spec_name, len(ds), len(idx))
    return ds


def _map_and_shuffle(table, build_rows, spec_name: str, seed: int) -> Dataset:
    ds = Dataset(table)
    # Opt-in: SPECTER3_MAP_CACHE_DIR writes the mapped rows to an Arrow file there (memory-mapped) instead of one
    # in-memory buffer. For multi-million-row sets that buffer reaches 100+ GB and its regrowth can stall for an
    # hour under host memory pressure (-> NCCL timeout on the other rank). Unset = previous behaviour.
    map_kw = {}
    cache_dir = os.environ.get("SPECTER3_MAP_CACHE_DIR")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        map_kw["cache_file_name"] = os.path.join(cache_dir, f"{spec_name}_seed{seed}_pid{os.getpid()}.arrow")
    ds = ds.map(build_rows, batched=True, remove_columns=ds.column_names, **map_kw)
    if "qgroup" in ds.column_names:
        ds = _attach_query_groups(ds, spec_name)
    logger.info("[%s] emitted %d training rows", spec_name, len(ds))
    return ds.shuffle(seed=seed)


def _build_training_dataset_query_records(spec: DatasetConfig, rng: random.Random, seed: int, is_eval: bool = False) -> Dataset:
    """Build training rows from a dataset in the release layout (query_records + document_store.arrow)."""
    qr_path, docstore_path = _resolve_dataset_paths(spec)
    logger.info("[%s] resolved qr_path=%s docstore=%s", spec.name, qr_path, docstore_path)

    logger.info("[%s] loading docstore", spec.name)
    docstore, doc_index = _get_docstore(docstore_path)
    text_col = docstore.column("text")
    logger.info("[%s] docstore loaded: %d docs", spec.name, len(doc_index))

    files = _files_for_path(qr_path)
    logger.info("[%s] reading %d parquet file(s)", spec.name, len(files))

    pad_ds = pad.dataset(files, format="parquet")
    num_neg = spec.num_negatives
    num_pos = spec.num_positives

    # Pre-selected rows (offline selection): emit exactly these rows with exactly these negatives.
    selection_negs = None
    selection_labels = None
    if getattr(spec, "row_selection_path", None) and not is_eval:
        import pyarrow.parquet as pq
        sel_path = resolve(spec.row_selection_path)
        names = pq.read_schema(sel_path).names
        # Column names of the data release (negative_doc_ids, zerank2_scores); the older names are still read.
        neg_col = "negative_doc_ids" if "negative_doc_ids" in names else "neg_doc_ids"
        score_col = next((c for c in ("zerank2_scores", "teacher_scores") if c in names), None)
        sel = pq.read_table(sel_path, columns=["row_id", "query_id", neg_col] + ([score_col] if score_col else [])).to_pydict()
        # The released rows list 10 negatives; a config with a smaller num_negatives uses the first num_negatives of
        # them (and the matching teacher scores).
        selection_negs = {r: v[:num_neg] for r, v in zip(sel["row_id"], sel[neg_col])}
        # The release withholds some documents, so a few rows list fewer negatives: those rows are not trained on.
        short = {r for r, v in selection_negs.items() if len(v) < num_neg}
        if short:
            logger.warning("[%s] dropping %d of %d rows with fewer than num_negatives=%d negatives",
                           spec.name, len(short), len(selection_negs), num_neg)
        # Optional distillation targets: teacher scores [positive, neg_1..neg_K] per row, emitted as the "label" column that
        # sentence-transformers passes to the loss. A row without scores gets NaN (no distillation term for it); a file
        # with no scores at all (a dataset trained without distillation) emits no label column.
        selection_labels = None
        if score_col and any(v is not None for v in sel[score_col]):
            nan_row = [float("nan")] * (num_neg + 1)
            selection_labels = {r: (v[:num_neg + 1] if v is not None else nan_row) for r, v in zip(sel["row_id"], sel[score_col])
                                if r not in short}
        if selection_labels and any(len(v) != num_neg + 1 for v in selection_labels.values()):
            raise ValueError(f"[{spec.name}] {score_col} must list the positive and at least num_negatives={num_neg} scores per row")
        if len(selection_negs) != len(sel["row_id"]):
            raise ValueError(f"[{spec.name}] row_selection_path has duplicate row_ids")
        keep = [r for r in selection_negs if r not in short]
        if spec.sample_half:   # the same shuffle for both entries of a part, whatever their own seeds
            order = sorted(keep)
            random.Random(20261121).shuffle(order)
            keep = order[:len(order) // 2] if spec.sample_half == "first" else order[len(order) // 2:]
        if spec.sample_rows and spec.sample_rows < len(keep):
            keep = rng.sample(keep, spec.sample_rows)
        selection_negs = {r: selection_negs[r] for r in keep}
        sel_anchors = {q for r, q in zip(sel["row_id"], sel["query_id"]) if r in selection_negs}
        table = _scan_filtered(pad_ds, "query_id", sel_anchors, len(sel_anchors) + 1, _QUERY_RECORDS_COLS + ["row_id"])
        table = table.filter(pc.is_in(table.column("row_id"), value_set=pa.array(list(selection_negs))))
        if len(table) != len(selection_negs):
            raise ValueError(f"[{spec.name}] row_selection_path lists {len(selection_negs)} rows, "
                             f"only {len(table)} found in {qr_path}")
        logger.info("[%s] row_selection_path: %d pre-selected rows across %d anchors (sampling bypassed)",
                    spec.name, len(table), len(sel_anchors))
    else:
        # Pass 1: sample anchor IDs (reads only query_id column)
        selected_set, n_total = _sample_anchor_ids(pad_ds, "query_id", spec, rng, is_eval=is_eval)

        # Pass 2: filter to selected anchors (filter pushdown where statistics allow)
        table = _scan_filtered(pad_ds, "query_id", selected_set, n_total, _QUERY_RECORDS_COLS)
        logger.info("[%s] filtered to %d rows", spec.name, len(table))

    has_query_text = "query_text" in table.schema.names
    has_doc_id = "doc_id" in table.schema.names

    # Pass 3: sample num_pos rows per anchor

    qid_col = table.column("query_id").to_pylist()
    anchor_to_indices: dict = {}
    for idx, qid in enumerate(qid_col):
        anchor_to_indices.setdefault(qid, []).append(idx)

    sampled_indices = []
    for indices in anchor_to_indices.values():
        if num_pos == "all" or selection_negs is not None:
            sampled_indices.extend(indices)
        elif is_eval:
            sampled_indices.extend(indices[:num_pos])
        else:
            rng.shuffle(indices)
            sampled_indices.extend(indices[:num_pos])

    sampled_table = _cast_to_large(table).take(sampled_indices)
    logger.info("[%s] sampled %d rows across %d anchors", spec.name, len(sampled_table), len(anchor_to_indices))

    # Pass 4: build training rows via Dataset.map then shuffle
    qgroup = bool(getattr(spec, "query_group_label", False))
    def build_rows(batch):
        out = _empty_output(num_neg)
        if selection_labels is not None:
            out["label"] = []
        if qgroup:
            out["qgroup"] = []
        if spec.keep_row_id:
            out["row_id"] = []
        n = len(batch["query_id"])
        for i in range(n):
            anchor_text = None
            if has_query_text:
                anchor_text = batch["query_text"][i] or None
            if not anchor_text and has_doc_id:
                doc_id = batch["doc_id"][i]
                if doc_id:
                    anchor_text = _resolve_text(str(doc_id), None, text_col, doc_index)
            if not anchor_text:
                continue
            anchor_text = _apply_entity_marker_mode(anchor_text, spec.entity_marker_mode)

            cands_raw = batch["candidates"][i]
            if cands_raw is None:
                continue
            cands = _parse_candidates(cands_raw)
            pos_doc_ids = [c["doc_id"] for c in cands if (c.get("label") or 0) > 0]
            neg_doc_ids = [c["doc_id"] for c in cands if not ((c.get("label") or 0) > 0)]
            if not pos_doc_ids:
                continue
            pos_text = _resolve_text(pos_doc_ids[0], None, text_col, doc_index)
            if not pos_text or pos_text == anchor_text:
                continue
            if len(neg_doc_ids) < num_neg:
                continue
            if selection_negs is not None:
                chosen_negs = list(selection_negs[batch["row_id"][i]])
                if not set(chosen_negs) <= set(neg_doc_ids):
                    raise ValueError(f"[{spec.name}] row {batch['row_id'][i]}: selected negatives not in its candidates")
            else:
                chosen_negs = rng.sample(neg_doc_ids, num_neg)
            neg_texts = [_resolve_text(d, None, text_col, doc_index) for d in chosen_negs]
            if any(t is None for t in neg_texts):
                continue
            out["anchor"].append(anchor_text)
            out["positive"].append(pos_text)
            for j, t in enumerate(neg_texts):
                out[f"negative_{j+1}"].append(t)
            if selection_labels is not None:
                out["label"].append([float(x) for x in selection_labels[batch["row_id"][i]]])
            if qgroup:
                out["qgroup"].append(str(batch["query_id"][i]))
            if spec.keep_row_id:
                out["row_id"].append(batch["row_id"][i])
        return out

    return _map_and_shuffle(sampled_table, build_rows, spec.name, seed)


def make_dataset(spec: DatasetConfig, seed: int = 42, is_eval: bool = False) -> Dataset:
    logger.info("[%s] building dataset  seed=%d  num_positives=%s  num_negatives=%d  max_anchors=%s  is_eval=%s",
                spec.name, seed, spec.num_positives, spec.num_negatives, spec.max_anchors, is_eval)
    rng = random.Random(seed)
    return _build_training_dataset_query_records(spec, rng, seed, is_eval=is_eval)


def _read_first(paths: list[str]) -> str | None:
    for p in paths:
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError:
            continue
    return None


def memory_summary() -> str:
    """Process RSS / peak RSS (this rank) and container (cgroup) usage / peak / limit, in GB. Linux only; '?' elsewhere.
    The cgroup numbers cover every rank in the container and are what the OOM killer acts on."""
    gb = lambda b: f"{int(b) / 2**30:.1f}" if b and b.isdigit() else "?"
    status = _read_first(["/proc/self/status"]) or ""
    kb = {k: v.split()[0] for k, v in (l.split(":", 1) for l in status.splitlines() if ":" in l) if k in ("VmRSS", "VmHWM")}
    rss, hwm = (gb(str(int(kb[k]) * 1024)) if k in kb else "?" for k in ("VmRSS", "VmHWM"))
    cur = _read_first(["/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"])
    peak = _read_first(["/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"])
    limit = _read_first(["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"])
    return (f"mem rank{os.environ.get('LOCAL_RANK', '0')} rss={rss}GB peak={hwm}GB | "
            f"container cur={gb(cur)}GB peak={gb(peak)}GB limit={gb(limit) if limit != 'max' else 'none'}GB")


def build_train_datasets(specs: list[DatasetConfig], data_cfg: DataConfig, global_seed: int = 42, is_eval: bool = False) -> dict[str, Dataset]:
    logger.info("building %d dataset(s): %s | %s", len(specs), [s.name for s in specs], memory_summary())
    datasets = {}
    for spec in specs:
        if not os.path.exists(resolve(spec.path)):   # e.g. BELB, which the data tool builds only from a licensed UMLS copy
            logger.warning("[%s] skipped: %s is not in the data folder", spec.name, spec.path)
            continue
        seed = spec.seed if spec.seed is not None else global_seed
        ds = make_dataset(spec, seed=seed, is_eval=is_eval)
        if spec.self_align and not is_eval:   # anchor_doc = the anchor text again, encoded with the document prompt (train.py)
            ds = ds.add_column("anchor_doc", list(ds["anchor"]))
            logger.info("[%s] self_align: anchor_doc column added (%d rows)", spec.name, len(ds))
        logger.info("[%s] ready: %d rows | %s", spec.name, len(ds), memory_summary())
        datasets[spec.name] = ds
    return datasets
