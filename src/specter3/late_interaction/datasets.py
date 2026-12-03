"""Dataset selection for the late-interaction eval.

Specs are loaded with `specter3.config.load_config` exactly as train.py does (same caps, seeds
and registry defaults); `configs/late_interaction/dataset_groups.yaml` then places each one in a
query-length group. Kept free of sentence-transformers imports so it works in either venv.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

from omegaconf import OmegaConf

from specter3.config import Config, DatasetConfig, load_config

logger = logging.getLogger(__name__)

COMPONENT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_GROUPS_CONFIG = COMPONENT_DIR / "configs" / "late_interaction" / "dataset_groups.yaml"
DEFAULT_TRAIN_CONFIG = COMPONENT_DIR / "configs" / "base.yaml"
# dev_full lives entirely in dev.yaml. Pointing at the file (not the registry dir) also sidesteps
# the duplicate `claim_evidence_lexical_overlap_difficulty_test` key in test.yaml, which makes the
# directory form fail to load.
DEFAULT_REGISTRY = COMPONENT_DIR / "configs" / "dataset_registry" / "dev.yaml"
GROUPS = ("triplet", "asymmetric")


@dataclass
class EvalDataset:
    spec: DatasetConfig
    group: str              # "triplet" | "asymmetric"
    query_length: int | str  # int, or "native"


def load_groups_config(path: str | Path = DEFAULT_GROUPS_CONFIG):
    return OmegaConf.load(path)


def _family(spec: DatasetConfig, gcfg) -> str:
    fams = [g for g in (spec.groups or []) if g not in set(gcfg.ignore_groups)]
    if len(fams) != 1:
        raise ValueError(f"[{spec.name}] expected exactly one family group label, got {fams}")
    return fams[0]


def assign_group(spec: DatasetConfig, gcfg) -> str | None:
    """Query-length group for `spec`, or None if it is out of scope (excluded family or a
    non-per_query eval mode)."""
    if spec.name in set(gcfg.get("exclude_datasets") or []):
        return None
    family = _family(spec, gcfg)
    # 2026-11-20: list-mode sets (gsrm, s2and) are scored too: eval_samples_list_level yields the same {query, positive[], negative[]} samples.
    if family in set(gcfg.exclude_families) or spec.eval_mode not in ("per_query", "list"):
        return None
    overrides = gcfg.get("group_overrides") or {}
    if family in overrides:
        return overrides[family]
    if spec.task_shape:
        return gcfg.task_shape_to_group[spec.task_shape]
    if family not in gcfg.family_to_group:
        raise ValueError(f"[{spec.name}] no task_shape and family {family!r} is not in "
                         f"family_to_group; add it to the late-interaction dataset_groups config")
    return gcfg.family_to_group[family]


def tag_specs(spec: DatasetConfig, gcfg) -> list[DatasetConfig]:
    """One spec per tag subset to report: the registry's own tag (if any), then the family's
    `extra_tags`. Each is `spec` with its tag fields replaced, ready for `load_tag_query_ids`."""
    out = [spec] if spec.tag_uri else []
    for t in (gcfg.get("extra_tags") or {}).get(_family(spec, gcfg)) or []:
        out.append(replace(spec, tag_uri=t.uri, tag_name=t.name,
                           tag_column=t.get("column", "tag_value"), tag_include=t.get("include")))
    return out


def load_eval_config(config_path: str | Path = DEFAULT_TRAIN_CONFIG,
                     registry: str | Path | None = DEFAULT_REGISTRY,
                     selected: list[str] | None = None,
                     overrides: list[str] | None = None) -> Config:
    """Training config with `data.selected` resolved, as train.py would load it."""
    ov = list(overrides or [])
    if registry:
        ov.append(f"data.dataset_registry={Path(registry).resolve()}")
    if selected:
        ov.append(f"data.selected=[{','.join(selected)}]")
    return load_config(str(config_path), overrides=ov)


def resolve_eval_datasets(cfg: Config, gcfg, group: str | None = None,
                          names: list[str] | None = None) -> list[EvalDataset]:
    """In-scope eval specs of `cfg` (dev*/test* splits, as train.py), each with its group, filtered
    to `group` and/or `names`. Registry order is kept."""
    specs = [d for d in cfg.data.datasets if d.split.startswith("dev") or d.split.startswith("test")]
    by_name = {s.name: s for s in specs}
    if names:
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"datasets not among the loaded eval specs: {missing}")
    out: list[EvalDataset] = []
    for spec in specs:
        if names and spec.name not in names:
            continue
        g = assign_group(spec, gcfg)
        if g is None:
            if names:
                raise ValueError(f"[{spec.name}] is out of scope for the late-interaction eval")
            logger.info("[%s] excluded (family %s / eval_mode %s)", spec.name, _family(spec, gcfg),
                        spec.eval_mode)
            continue
        if group and g != group:
            if names:
                raise ValueError(f"[{spec.name}] is in group {g!r}, not {group!r}")
            continue
        out.append(EvalDataset(spec=spec, group=g, query_length=gcfg.query_length[g]))
    return out
