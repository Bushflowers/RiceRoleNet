from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import torch

from .baseline_registry import absolutize_record_paths, resolve_baseline_record
from .branch_control import (
    BRANCHES,
    is_branch_body_key,
    is_branch_head_key,
    normalize_pretrained_init_cfg,
)


def _logger_or_default(logger) -> logging.Logger:
    if logger is not None:
        return logger
    return logging.getLogger("ricerolenet.branch_pretrained")


def _extract_state_dict(payload: Any) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        model_state = payload.get("model")
        if isinstance(model_state, dict):
            return model_state
        state_dict = payload.get("state_dict")
        if isinstance(state_dict, dict):
            return state_dict
    if isinstance(payload, dict):
        return payload
    raise TypeError(
        "Unsupported checkpoint payload: expected dict or checkpoint dict with model/state_dict"
    )


def load_checkpoint_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = _extract_state_dict(payload)
    return {str(key): value for key, value in state.items()}


def select_branch_state_dict(
    *,
    branch: str,
    checkpoint_state: Mapping[str, torch.Tensor],
    model_state: Mapping[str, torch.Tensor],
    load_head: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    filtered: Dict[str, torch.Tensor] = {}
    loaded_keys = []
    skipped_missing = []
    skipped_shape = []
    skipped_head = []

    for key, tensor in checkpoint_state.items():
        if is_branch_head_key(branch, key):
            if not load_head:
                skipped_head.append(key)
                continue
        elif not is_branch_body_key(branch, key):
            continue

        if key not in model_state:
            skipped_missing.append(key)
            continue
        if tuple(tensor.shape) != tuple(model_state[key].shape):
            skipped_shape.append(
                {
                    "key": key,
                    "checkpoint_shape": tuple(tensor.shape),
                    "model_shape": tuple(model_state[key].shape),
                }
            )
            continue
        filtered[key] = tensor
        loaded_keys.append(key)

    report = {
        "loaded_keys": loaded_keys,
        "skipped_missing": skipped_missing,
        "skipped_shape": skipped_shape,
        "skipped_head": skipped_head,
    }
    return filtered, report


def apply_pretrained_branch_initialization(
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    *,
    logger=None,
    root: Path | None = None,
) -> Dict[str, Dict[str, Any]]:
    log = _logger_or_default(logger)
    default_task_name = str(cfg.get("baseline_task_name") or cfg.get("task_name") or "")
    init_cfg = normalize_pretrained_init_cfg(cfg, default_task_name=default_task_name)
    model_state = model.state_dict()
    results: Dict[str, Dict[str, Any]] = {}

    for branch in BRANCHES:
        branch_cfg = dict(init_cfg[branch])
        family = str(branch_cfg.get("family", branch))
        task_name = str(branch_cfg.get("task_name", ""))
        result: Dict[str, Any] = {
            **branch_cfg,
            "branch": branch,
            "registry_status": None,
            "status": "disabled",
            "loaded_key_count": 0,
            "loaded_parameter_count": 0,
            "skipped_missing_count": 0,
            "skipped_shape_count": 0,
            "skipped_head_count": 0,
            "fallback": "random_init",
        }

        if not branch_cfg["enabled"]:
            results[branch] = result
            continue

        if branch_cfg["source"] != "registry":
            result["status"] = "unsupported_source"
            log.warning(
                "[BranchInit] branch=%s source=%s is not supported yet; using random initialization",
                branch,
                branch_cfg["source"],
            )
            results[branch] = result
            continue

        if not task_name:
            result["status"] = "missing_task_name"
            log.warning(
                "[BranchInit] branch=%s family=%s has no task_name; using random initialization",
                branch,
                family,
            )
            results[branch] = result
            continue

        record = resolve_baseline_record(family=family, task_name=task_name, root=root)
        result["registry_status"] = str(record.get("status", "missing"))
        result["registry_note"] = record.get("note")
        result["registry_record"] = {
            "baseline_family": record.get("baseline_family"),
            "task_name": record.get("task_name"),
            "status": record.get("status"),
            "source_run_dir": record.get("source_run_dir"),
            "archived_checkpoint_path": record.get("archived_checkpoint_path"),
        }

        allow_obsolete = bool(branch_cfg.get("allow_obsolete", False))
        can_load = result["registry_status"] == "ready" or (
            result["registry_status"] == "obsolete" and allow_obsolete
        )
        if not can_load:
            result["status"] = f"{result['registry_status']}_random_init"
            log.warning(
                "[BranchInit] branch=%s family=%s task=%s registry_status=%s; fallback=random_init",
                branch,
                family,
                task_name,
                result["registry_status"],
            )
            results[branch] = result
            continue
        if result["registry_status"] == "obsolete" and allow_obsolete:
            result["status"] = "obsolete_allowed_pending_load"
            log.warning(
                "[BranchInit] branch=%s family=%s task=%s registry_status=obsolete but allow_obsolete=true; loading archived checkpoint by explicit request",
                branch,
                family,
                task_name,
            )

        record_abs = absolutize_record_paths(record, root=root)
        checkpoint_path = record_abs.get("archived_checkpoint_path")
        if not checkpoint_path:
            result["status"] = "ready_missing_checkpoint"
            log.warning(
                "[BranchInit] branch=%s family=%s task=%s is ready in registry but has no checkpoint path; fallback=random_init",
                branch,
                family,
                task_name,
            )
            results[branch] = result
            continue

        checkpoint_state = load_checkpoint_state_dict(Path(str(checkpoint_path)))
        filtered_state, report = select_branch_state_dict(
            branch=branch,
            checkpoint_state=checkpoint_state,
            model_state=model_state,
            load_head=bool(branch_cfg.get("load_head", False)),
        )

        result["loaded_key_count"] = len(report["loaded_keys"])
        result["loaded_parameter_count"] = int(
            sum(model_state[key].numel() for key in filtered_state)
        )
        result["skipped_missing_count"] = len(report["skipped_missing"])
        result["skipped_shape_count"] = len(report["skipped_shape"])
        result["skipped_head_count"] = len(report["skipped_head"])
        result["loaded_key_examples"] = list(report["loaded_keys"][:8])
        result["skipped_missing_examples"] = list(report["skipped_missing"][:8])
        result["skipped_shape_examples"] = list(report["skipped_shape"][:4])
        result["skipped_head_examples"] = list(report["skipped_head"][:8])

        if not filtered_state:
            result["status"] = "no_compatible_parameters"
            log.warning(
                "[BranchInit] branch=%s family=%s task=%s found no compatible parameters; fallback=random_init",
                branch,
                family,
                task_name,
            )
            if branch_cfg.get("strict", False):
                raise RuntimeError(
                    f"Strict branch preload requested for branch={branch} family={family} task={task_name}, "
                    "but no compatible parameters were found."
                )
            results[branch] = result
            continue

        model.load_state_dict(filtered_state, strict=False)
        result["status"] = "loaded"
        result["fallback"] = "none"
        log.info(
            "[BranchInit] branch=%s family=%s task=%s status=loaded keys=%d skipped_shape=%d skipped_missing=%d skipped_head=%d load_head=%s",
            branch,
            family,
            task_name,
            result["loaded_key_count"],
            result["skipped_shape_count"],
            result["skipped_missing_count"],
            result["skipped_head_count"],
            bool(branch_cfg.get("load_head", False)),
        )
        if (result["skipped_shape_count"] or result["skipped_missing_count"]) and branch_cfg.get(
            "strict", False
        ):
            raise RuntimeError(
                f"Strict branch preload requested for branch={branch} family={family} task={task_name}, "
                f"but skipped_shape={result['skipped_shape_count']} skipped_missing={result['skipped_missing_count']}."
            )
        results[branch] = result

    return results
