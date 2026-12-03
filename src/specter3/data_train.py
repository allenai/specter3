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


def source_tiers(neg_doc_ids: list[str], src: dict, prio_tiers: list[tuple[str, ...]]) -> list[list[str]]:
    """negative_source_priority tiers: each negative goes to the first tier one of whose prefixes its true source (src[doc_id]) starts
    with, or, without a source, whose prefix appears in the doc_id; unmatched negatives go to a final catch-all tier."""
    tiers = [[] for _ in range(len(prio_tiers) + 1)]
    for d in neg_doc_ids:
        s_ = src.get(d)
        tiers[next((t for t, pres in enumerate(prio_tiers) if (s_.startswith(pres) if s_ else any(p in d for p in pres))), len(prio_tiers))].append(d)
    return tiers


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
    if "group_id" in ds.column_names:
        # factorize query_id -> contiguous int `label` (consumed as group_id by LSEPair + sampler)
        idx: dict = {}
        labels = []
        for g in ds["group_id"]:
            labels.append(idx.setdefault(g, len(idx)))
        ds = ds.remove_columns(["group_id"]).add_column("label", labels)
        logger.info("[%s] emitted %d training rows across %d query groups (group_by_query)", spec_name, len(ds), len(idx))
        # No global shuffle for grouped data: the GroupPreservingBatchSampler re-shuffles whole
        # groups (seeded) every epoch, so a row-level pre-shuffle would only permute within-group
        # order (no effect on the grouped-batch loss) while needlessly scattering group locality.
        return ds
    logger.info("[%s] emitted %d training rows", spec_name, len(ds))
    return ds.shuffle(seed=seed)


def _build_training_dataset_query_records(spec: DatasetConfig, rng: random.Random, seed: int, effective_cache_dir: str | None, is_eval: bool = False) -> Dataset:
    """Build training dataset from query_records format (longform=False)."""
    qr_path, docstore_s3 = _resolve_dataset_paths(spec)
    logger.info("[%s] resolved qr_path=%s docstore=%s", spec.name, qr_path, docstore_s3)

    logger.info("[%s] loading docstore", spec.name)
    docstore, doc_index = _get_docstore(docstore_s3, effective_cache_dir)
    text_col = docstore.column("text")
    logger.info("[%s] docstore loaded: %d docs", spec.name, len(doc_index))

    files = _files_for_path(qr_path, local_cache_dir=effective_cache_dir)
    logger.info("[%s] reading %d parquet file(s)", spec.name, len(files))

    pad_ds = pad.dataset(files, format="parquet")
    num_neg = spec.num_negatives
    num_pos = spec.num_positives

    # Pre-selected rows (offline selection): emit exactly these rows with exactly these negatives.
    selection_negs = None
    selection_labels = None
    if getattr(spec, "row_selection_path", None) and not is_eval:
        import pyarrow.parquet as pq
        sel_cols = ["row_id", "query_id", "neg_doc_ids"]
        has_teacher = "teacher_scores" in pq.read_schema(spec.row_selection_path).names
        sel = pq.read_table(spec.row_selection_path, columns=sel_cols + (["teacher_scores"] if has_teacher else [])).to_pydict()
        selection_negs = dict(zip(sel["row_id"], sel["neg_doc_ids"]))
        # Optional distillation targets: teacher scores [positive, neg_1..neg_K] per row (NaN = no target for that row),
        # emitted as the "label" column that sentence-transformers passes to the loss.
        selection_labels = dict(zip(sel["row_id"], sel["teacher_scores"])) if has_teacher else None
        if selection_labels and any(len(v) != num_neg + 1 for v in selection_labels.values()):
            raise ValueError(f"[{spec.name}] teacher_scores must list positive + num_negatives={num_neg} scores per row")
        if len(selection_negs) != len(sel["row_id"]):
            raise ValueError(f"[{spec.name}] row_selection_path has duplicate row_ids")
        bad = sum(len(v) != num_neg for v in selection_negs.values())
        if bad:
            raise ValueError(f"[{spec.name}] {bad} selected rows do not list exactly num_negatives={num_neg} negatives")
        sel_anchors = set(sel["query_id"])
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

    # Optionally rank each anchor's rows by whether they can actually supply num_neg negatives.
    # Without this, a random row is picked here and then silently dropped in build_rows when it is
    # short (see the `len(neg_doc_ids) < num_neg` guard), which both wastes the anchor and biases
    # the surviving positives toward whichever ones attract many negatives.
    neg_counts = None
    if bool(getattr(spec, "prefer_full_negative_rows", False)) and not is_eval and num_pos != "all":
        cands_col = table.column("candidates")
        if pa.types.is_string(cands_col.type) or pa.types.is_large_string(cands_col.type):
            # candidates is a compact JSON string: '[{"doc_id":"...","label":0},...]'
            neg_counts = pc.count_substring(cands_col, pattern='"label":0').to_pylist()
        else:
            logger.warning("[%s] prefer_full_negative_rows: candidates column is %s, not a string; "
                           "falling back to random row selection", spec.name, cands_col.type)

    sampled_indices = []
    n_anchors_full = 0
    for indices in anchor_to_indices.values():
        if num_pos == "all" or selection_negs is not None:
            sampled_indices.extend(indices)
        elif is_eval:
            sampled_indices.extend(indices[:num_pos])
        elif neg_counts is not None:
            full = [i for i in indices if neg_counts[i] >= num_neg]
            short = [i for i in indices if neg_counts[i] < num_neg]
            rng.shuffle(full)
            rng.shuffle(short)
            if full:
                n_anchors_full += 1
            # short rows only ever fill the tail (num_pos > len(full)); they are dropped downstream
            sampled_indices.extend((full + short)[:num_pos])
        else:
            rng.shuffle(indices)
            sampled_indices.extend(indices[:num_pos])

    if neg_counts is not None:
        logger.info("[%s] prefer_full_negative_rows: %d/%d anchors (%.1f%%) have >=1 row with "
                    ">=%d negatives", spec.name, n_anchors_full, len(anchor_to_indices),
                    100.0 * n_anchors_full / max(len(anchor_to_indices), 1), num_neg)

    sampled_table = _cast_to_large(table).take(sampled_indices)
    logger.info("[%s] sampled %d rows across %d anchors", spec.name, len(sampled_table), len(anchor_to_indices))

    # Pass 4: build training rows via Dataset.map then shuffle
    group_by = getattr(spec, "group_by_query", False)
    prio = list(getattr(spec, "negative_source_priority", None) or [])
    prio_tiers = [tuple(p.strip() for p in str(pre).split(",") if p.strip()) for pre in prio]
    qgroup = bool(getattr(spec, "query_group_label", False))
    def build_rows(batch):
        out = _empty_output(num_neg, group_by=group_by)
        if selection_labels is not None:
            out["label"] = []
        if qgroup:
            out["qgroup"] = []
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
            elif prio:
                # negative_source_priority: draw negatives tier by tier in the given source order (shuffled within a tier).
                # Uses each candidate's "source" field when present; else the doc_id prefix (which records where a paper was first
                # registered, not its role for this anchor, e.g. many synthetic_neg|bm25 negatives carry an easy_neg prefix).
                # A tier may list several comma-separated prefixes, e.g. "synthetic_neg,hard_neg" = one shuffled hard tier.
                src = {c["doc_id"]: c.get("source") for c in cands if not ((c.get("label") or 0) > 0)}
                tiers = source_tiers(neg_doc_ids, src, prio_tiers)
                chosen_negs = []
                for tier in tiers:
                    rng.shuffle(tier); chosen_negs += tier
                chosen_negs = chosen_negs[:num_neg]
            elif bool(getattr(spec, "hard_negatives_first", False)):
                # "hard" = every non-random source: hard_neg|* and synthetic_neg|* (e.g. bm25_jaccard_p20).
                # Identical to the old `"hard_neg" in d` test on data without synthetic_neg sources.
                hard=[d for d in neg_doc_ids if "easy_neg" not in d]; easy=[d for d in neg_doc_ids if "easy_neg" in d]
                rng.shuffle(hard); rng.shuffle(easy); chosen_negs=(hard+easy)[:num_neg]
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
            if group_by:
                out["group_id"].append(str(batch["query_id"][i]))
        return out

    return _map_and_shuffle(sampled_table, build_rows, spec.name, seed)


_LF_SKIP, _LF_POS, _LF_HARD, _LF_EASY = 0, 1, 2, 3  # longform per-row role codes


def _longform_files(pad_ds) -> list:
    """(filesystem, path) per parquet file, in dataset order: row positions below are (file index, row within file)."""
    return [(pad_ds.filesystem, f) for f in pad_ds.files]


def _iter_file_batches(fs_path, columns: list[str]):
    """Yield (offset, batch) over one parquet file in row order; offset is the batch's first row within the file."""
    import pyarrow.parquet as pq
    fs, path = fs_path
    with fs.open_input_file(path) as fh:
        offset = 0
        for batch in pq.ParquetFile(fh).iter_batches(columns=columns, batch_size=65536):
            yield offset, batch
            offset += len(batch)


def _longform_anchor_text(batch: pa.RecordBatch, anchor_col: str, query_fallback: bool):
    a = batch[anchor_col]
    if query_fallback:
        # pairwise queue inputs leave anchor_text empty and carry the query in `query`: fall back per row, as data_eval does
        a = pc.if_else(pc.fill_null(pc.not_equal(a, ""), False), a, batch["query"])
    return a


def _build_training_dataset_longform(spec: DatasetConfig, rng: random.Random, seed: int, effective_cache_dir: str | None, is_eval: bool = False) -> Dataset:
    """Build training dataset from longform format (longform=True): one row per candidate.

    Rows are selected on ids and per-row flags only; texts are read last, for the selected rows alone. Longform rows
    carry their texts inline (anchor text repeated on every candidate row), so materialising them before selection
    holds the whole corpus in memory (twice, with the group-by), only for max_rows to keep a small sample of it.
    """
    files = _files_for_path(spec.path, local_cache_dir=effective_cache_dir)
    logger.info("[%s] reading %d parquet file(s)", spec.name, len(files))

    pad_ds = pad.dataset(files, format="parquet")
    names = pad_ds.schema.names

    # Pass 1: sample anchor IDs (reads only group_id column)
    selected_set, n_total = _sample_anchor_ids(pad_ds, "group_id", spec, rng, is_eval=is_eval)
    logger.info("[%s] selected %d anchors", spec.name, len(selected_set))

    anchor_col = "anchor_text" if "anchor_text" in names else "query"
    query_fallback = anchor_col == "anchor_text" and "query" in names
    hnf = bool(getattr(spec, "hard_negatives_first", False))
    has_source = "source" in names
    if hnf and not has_source:
        logger.warning("[%s] hard_negatives_first=True but no 'source' column; falling back to random negatives", spec.name)
        hnf = False

    # Pass 2: stream the selected anchors' rows, keeping only ids, a role code and text flags (texts dropped per batch)
    file_list = _longform_files(pad_ds)
    text_cols = [anchor_col, "candidate_text"] + (["query"] if query_fallback else [])
    scan_cols = ["group_id", "label"] + (["source"] if has_source else []) + text_cols
    sel_ids = pa.array(list(selected_set), type=pad_ds.schema.field("group_id").type)
    parts = []
    for fi, fs_path in enumerate(file_list):
        for offset, batch in _iter_file_batches(fs_path, scan_cols):
            keep = (pc.is_in(batch["group_id"], value_set=sel_ids) if len(selected_set) < n_total
                    else pc.is_valid(batch["group_id"]))
            anchor = _longform_anchor_text(batch, anchor_col, query_fallback)
            cand = batch["candidate_text"]
            cand_ok = pc.fill_null(pc.not_equal(cand, ""), False)
            is_pos = pc.greater(pc.fill_null(batch["label"], 0), 0)
            if hnf:
                hard = pc.fill_null(pc.starts_with(batch["source"], "hard_neg"), False)
                neg_code = pc.if_else(hard, _LF_HARD, _LF_EASY)
            else:
                neg_code = pa.scalar(_LF_EASY)
            role = pc.if_else(cand_ok, pc.if_else(is_pos, _LF_POS, neg_code), _LF_SKIP)
            parts.append(pa.table({
                "group_id": batch["group_id"],
                "role": pc.cast(role, pa.int8()),
                "anchor_ok": pc.fill_null(pc.not_equal(anchor, ""), False),
                "same_as_anchor": pc.fill_null(pc.equal(cand, anchor), False),
                "file": pa.array([fi] * len(batch), pa.int32()),
                "pos": pa.array(range(offset, offset + len(batch)), pa.int64()),
            }).filter(keep))
    meta = pa.concat_tables(parts)
    meta = meta.append_column("ridx", pa.array(range(len(meta)), pa.int64()))
    del parts
    logger.info("[%s] filtered to %d rows", spec.name, len(meta))

    # Pass 3: group row indices per anchor (single-threaded keeps first-appearance order: deterministic rng draws)
    grouped = meta.group_by("group_id", use_threads=False).aggregate([("ridx", "list"), ("role", "list")])
    logger.info("[%s] grouped into %d anchors", spec.name, len(grouped))
    anchor_ok = meta["anchor_ok"].to_numpy(zero_copy_only=False)
    same_as_anchor = meta["same_as_anchor"].to_numpy(zero_copy_only=False)

    # Pass 4: pick anchor / positive / negative rows as row indices
    num_neg = spec.num_negatives
    num_pos = spec.num_positives
    picked_rows: list[tuple[int, ...]] = []
    for ridxs, roles in zip(grouped["ridx_list"].to_pylist(), grouped["role_list"].to_pylist()):
        anchor_r = next((r for r in ridxs if anchor_ok[r]), None)
        if anchor_r is None:
            continue
        positives = [r for r, k in zip(ridxs, roles) if k == _LF_POS]
        hard_negs = [r for r, k in zip(ridxs, roles) if k == _LF_HARD]
        easy_negs = [r for r, k in zip(ridxs, roles) if k == _LF_EASY]
        negatives = [r for r, k in zip(ridxs, roles) if k in (_LF_HARD, _LF_EASY)]
        if not positives or len(negatives) < num_neg:
            continue
        if num_pos == "all":
            picked = positives
        elif is_eval:
            picked = positives[:min(num_pos, len(positives))]
        elif num_pos == "random":
            rng.shuffle(positives)
            picked = positives[:rng.randint(1, len(positives))]
        else:
            rng.shuffle(positives)
            picked = positives[:min(num_pos, len(positives))]
        for pos_r in picked:
            if same_as_anchor[pos_r]:
                continue
            if hnf:
                h = hard_negs[:]; e = easy_negs[:]; rng.shuffle(h); rng.shuffle(e)
                chosen_negs = (h + e)[:num_neg]
            else:
                chosen_negs = rng.sample(negatives, num_neg)
            picked_rows.append((anchor_r, pos_r, *chosen_negs))
    del grouped
    n_built = len(picked_rows)
    random.Random(seed).shuffle(picked_rows)
    # Uniform instance cap applied here, before any text is read (make_dataset's cap is then a no-op)
    cap = getattr(spec, "max_rows", None)
    if cap and not is_eval and n_built > cap:
        logger.info("[%s] max_rows: keeping a uniform random %d of %d rows", spec.name, cap, n_built)
        picked_rows = picked_rows[:cap]

    # Pass 5: read texts for the selected rows only (anchor text for anchor rows, candidate text for the rest)
    anchor_need = {r[0] for r in picked_rows}
    cand_need = {c for r in picked_rows for c in r[1:]}
    need = sorted(anchor_need | cand_need)
    need_file = meta["file"].take(need).to_pylist() if need else []
    need_pos = meta["pos"].take(need).to_pylist() if need else []
    del meta
    by_file: dict[int, dict[int, int]] = {}
    for r, fi, p in zip(need, need_file, need_pos):
        by_file.setdefault(fi, {})[p] = r
    anchor_text: dict[int, str] = {}
    cand_text: dict[int, str] = {}
    for fi, pos_to_r in by_file.items():
        positions = sorted(pos_to_r)
        j = 0
        for offset, batch in _iter_file_batches(file_list[fi], text_cols):
            end = offset + len(batch)
            local = []
            while j < len(positions) and positions[j] < end:
                local.append(positions[j]); j += 1
            if not local:
                continue
            idx = pa.array([p - offset for p in local], pa.int64())
            anchors = _longform_anchor_text(batch, anchor_col, query_fallback).take(idx).to_pylist()
            cands = batch["candidate_text"].take(idx).to_pylist()
            for p, a, c in zip(local, anchors, cands):
                r = pos_to_r[p]
                if r in anchor_need:
                    anchor_text[r] = a
                if r in cand_need:
                    cand_text[r] = c
            if j == len(positions):
                break

    out = _empty_output(num_neg)
    n_same = 0
    for row in picked_rows:
        anchor, pos = anchor_text[row[0]], cand_text[row[1]]
        if pos == anchor:  # only differs from the per-row flag if a group's anchor text varies across its rows
            n_same += 1
            continue
        out["anchor"].append(anchor)
        out["positive"].append(pos)
        for i, r in enumerate(row[2:]):
            out[f"negative_{i+1}"].append(cand_text[r])
    if n_same:
        logger.warning("[%s] dropped %d rows whose positive equals the group's first anchor text", spec.name, n_same)
    logger.info("[%s] emitted %d training rows (of %d built)", spec.name, len(out["anchor"]), n_built)
    return Dataset.from_dict(out)


def make_dataset(spec: DatasetConfig, seed: int = 42, effective_cache_dir: str | None = None, is_eval: bool = False) -> Dataset:
    fmt = "longform" if spec.longform else "query_records"
    logger.info("[%s] building dataset  format=%s  seed=%d  num_positives=%s  num_negatives=%d  max_anchors=%s  is_eval=%s",
                spec.name, fmt, seed, spec.num_positives, spec.num_negatives, spec.max_anchors, is_eval)
    rng = random.Random(seed)
    if getattr(spec, "rows_path", None):
        ds = Dataset.from_parquet(spec.rows_path)
        n_neg = sum(c.startswith("negative_") for c in ds.column_names)
        if n_neg != spec.num_negatives:
            raise ValueError(f"[{spec.name}] rows_path has {n_neg} negative columns, num_negatives = {spec.num_negatives}")
        if getattr(spec, "query_group_label", False):
            ds = _attach_query_groups(ds, spec.name)
        elif "qgroup" in ds.column_names:
            ds = ds.remove_columns(["qgroup"])
        logger.info("[%s] rows_path %s: %d rows", spec.name, spec.rows_path, len(ds))
        ds = ds.shuffle(seed=seed)
    elif spec.longform:
        ds = _build_training_dataset_longform(spec, rng, seed, effective_cache_dir, is_eval=is_eval)
    else:
        ds = _build_training_dataset_query_records(spec, rng, seed, effective_cache_dir, is_eval=is_eval)
    # Uniform instance cap: rows come out of the builders already seeded-shuffled, so the first max_rows are a uniform random
    # sample of all qualifying rows (unlike max_anchors, which keeps every row of the sampled anchors).
    cap = getattr(spec, "max_rows", None)
    if cap and not is_eval and len(ds) > cap:
        logger.info("[%s] max_rows: keeping a uniform random %d of %d rows", spec.name, cap, len(ds))
        ds = ds.select(range(cap))
    if getattr(spec, "self_align", False) and not is_eval:          # anchor_doc = the anchor text again, encoded with the DOCUMENT prompt (train.py)
        ds = ds.add_column("anchor_doc", list(ds["anchor"]))
        logger.info("[%s] self_align: anchor_doc column added (%d rows)", spec.name, len(ds))
    return ds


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
        seed = spec.seed if spec.seed is not None else global_seed
        cache = spec.local_cache_dir or data_cfg.local_cache_dir
        ds = make_dataset(spec, seed=seed, effective_cache_dir=cache, is_eval=is_eval)
        logger.info("[%s] ready: %d rows | %s", spec.name, len(ds), memory_summary())
        datasets[spec.name] = ds
    return datasets
