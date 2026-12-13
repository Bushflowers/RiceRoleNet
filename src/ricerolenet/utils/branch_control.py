from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

import torch


BRANCHES = ("satellite", "image", "station")
OPTIMIZER_GROUPS = ("satellite_branch", "image_branch", "station_branch", "fusion_head")

_BRANCH_LOAD_RULES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "satellite": {
        "body_prefixes": (
            "sat_tab_encoder.",
            "sat_tab_to_context.",
            "sat_state_block.",
        ),
        "head_prefixes": (
            "sat_only_head.",
            "sat_final_head.",
            "base_head.",
            "unified_head.",
        ),
    },
    "image": {
        "body_prefixes": (
            "image_backbone.",
            "image_view_proj.",
            "image_detail_block.",
            "image_proj.",
            "view_embed.",
            "view_angle_fc.",
            "cross_view_encoder.",
            "view_attn.",
            "view_ctx_q.",
            "view_ctx_k.",
            "context_to_img.",
            "film.",
            "resid_prenorm.",
            "global_residual_scale_head.",
            "residual_scale_head.",
            "local_residual_scale_head.",
        ),
        "head_prefixes": ("resid_head.",),
    },
    "station": {
        "body_prefixes": (
            "station_backbone.",
            "station_proj.",
            "station_time_embed.",
            "station_encoder.",
            "g_v2_frame_quality_head.",
            "g_v2_confidence_head.",
            "station_quality_gate.",
            "station_prior_",
            "station_missing_context",
            "station_memory_",
        ),
        "head_prefixes": ("g_aux_head.",),
    },
}


def _extract_section(payload: Dict[str, Any] | None, key: str) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    value = payload.get(key)
    if isinstance(value, dict):
        return value
    return payload


def normalize_pretrained_init_cfg(
    payload: Dict[str, Any] | None,
    *,
    default_task_name: str | None,
) -> Dict[str, Dict[str, Any]]:
    section = _extract_section(payload, "pretrained_init")
    normalized: Dict[str, Dict[str, Any]] = {}
    for branch in BRANCHES:
        raw = section.get(branch, {}) if isinstance(section, dict) else {}
        raw = raw or {}
        normalized[branch] = {
            "enabled": bool(raw.get("enabled", False)),
            "source": str(raw.get("source", "registry")),
            "family": str(raw.get("family", branch)),
            "task_name": str(raw.get("task_name", default_task_name or "")),
            "load_head": bool(raw.get("load_head", False)),
            "strict": bool(raw.get("strict", False)),
            "allow_obsolete": bool(raw.get("allow_obsolete", False)),
        }
    return normalized


def normalize_freeze_schedule_cfg(payload: Dict[str, Any] | None) -> Dict[str, Dict[str, Any]]:
    section = _extract_section(payload, "freeze_schedule")
    normalized: Dict[str, Dict[str, Any]] = {}
    for branch in BRANCHES:
        raw = section.get(branch, {}) if isinstance(section, dict) else {}
        raw = raw or {}
        freeze_epochs = max(int(raw.get("freeze_epochs", 0)), 0)
        lr_multiplier = float(raw.get("lr_multiplier_after_unfreeze", 1.0))
        normalized[branch] = {
            "enabled": bool(raw.get("enabled", False)),
            "freeze_epochs": freeze_epochs,
            "lr_multiplier_after_unfreeze": max(lr_multiplier, 0.0),
        }
    return normalized


def branch_load_rules() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    return {branch: dict(rules) for branch, rules in _BRANCH_LOAD_RULES.items()}


def _matches_any_prefix(name: str, prefixes: Iterable[str]) -> bool:
    return any(name.startswith(prefix) for prefix in prefixes)


def is_branch_body_key(branch: str, key: str) -> bool:
    rules = _BRANCH_LOAD_RULES.get(branch, {})
    return _matches_any_prefix(key, rules.get("body_prefixes", ()))


def is_branch_head_key(branch: str, key: str) -> bool:
    rules = _BRANCH_LOAD_RULES.get(branch, {})
    return _matches_any_prefix(key, rules.get("head_prefixes", ()))


def branch_group_name(branch: str) -> str:
    return f"{branch}_branch"


def classify_parameter_group(param_name: str) -> str:
    for branch in BRANCHES:
        if is_branch_body_key(branch, param_name):
            return branch_group_name(branch)
    return "fusion_head"


def collect_branch_parameters(
    model: torch.nn.Module,
    *,
    trainable_only: bool = False,
) -> Dict[str, List[Tuple[str, torch.nn.Parameter]]]:
    grouped: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = defaultdict(list)
    for name, param in model.named_parameters():
        if trainable_only and not param.requires_grad:
            continue
        grouped[classify_parameter_group(name)].append((name, param))
    for group_name in OPTIMIZER_GROUPS:
        grouped.setdefault(group_name, [])
    return dict(grouped)


def build_branch_optimizer_plan(
    model: torch.nn.Module,
    *,
    trainable_only: bool = False,
) -> Dict[str, Any]:
    grouped = collect_branch_parameters(model, trainable_only=trainable_only)
    groups: Dict[str, Any] = {}
    for group_name in OPTIMIZER_GROUPS:
        items = grouped.get(group_name, [])
        groups[group_name] = {
            "num_tensors": len(items),
            "num_parameters": int(sum(param.numel() for _, param in items)),
            "sample_names": [name for name, _ in items[:16]],
        }
    return {
        "group_order": list(OPTIMIZER_GROUPS),
        "trainable_only": bool(trainable_only),
        "groups": groups,
    }


def compute_branch_schedule_state(
    epoch: int,
    freeze_schedule_cfg: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    state: Dict[str, Dict[str, Any]] = {}
    epoch_i = int(epoch)
    for branch in BRANCHES:
        branch_cfg = freeze_schedule_cfg.get(branch, {}) or {}
        enabled = bool(branch_cfg.get("enabled", False))
        freeze_epochs = max(int(branch_cfg.get("freeze_epochs", 0)), 0)
        lr_multiplier = float(branch_cfg.get("lr_multiplier_after_unfreeze", 1.0))
        frozen = bool(enabled and epoch_i <= freeze_epochs and freeze_epochs > 0)
        state[branch] = {
            "enabled": enabled,
            "freeze_epochs": freeze_epochs,
            "frozen": frozen,
            "lr_multiplier": 0.0 if frozen else max(lr_multiplier, 0.0),
        }
    return state
