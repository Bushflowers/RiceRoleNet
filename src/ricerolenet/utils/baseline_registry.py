from __future__ import annotations

from pathlib import Path
from .paths import project_root
from typing import Any, Dict, Iterable

import yaml


PATH_LIKE_FIELDS = {
    "source_run_dir",
    "archived_dir",
    "archived_checkpoint_path",
    "archived_config_path",
    "archived_split_manifest_path",
    "archived_metrics_summary_path",
    "archived_manifest_path",
}

OBSOLETE_PROTOCOL_STATUS = "obsolete_wrong_group_semantics"
DIAGNOSTIC_GROUP_STATUS = "diagnostic_group_view"
OBSOLETE_FAMILIES = {"satellite", "station", "station_v2_candidate"}


class BaselineRegistryError(RuntimeError):
    """Raised when the formal baseline registry cannot satisfy a lookup."""


def top_level_registry_path(root: Path | None = None) -> Path:
    base = root or project_root()
    return base / "artifacts" / "baselines" / "registry.yaml"


def family_registry_path(family: str, root: Path | None = None) -> Path:
    base = root or project_root()
    return base / "artifacts" / "baselines" / family / "registry.yaml"


def load_registry(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_formal_registry(root: Path | None = None) -> Dict[str, Any]:
    base = root or project_root()
    top_level = top_level_registry_path(base)
    if top_level.exists():
        return load_registry(top_level)
    satellite_only = family_registry_path("satellite", base)
    if satellite_only.exists():
        return load_registry(satellite_only)
    raise FileNotFoundError(f"Baseline registry not found under {base / 'artifacts' / 'baselines'}")


def iter_records(registry: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for record in registry.get("records", []) or []:
        if isinstance(record, dict):
            yield record


def infer_protocol_status(record: Dict[str, Any]) -> str:
    explicit = str(record.get("protocol_status", "")).strip()
    if explicit:
        return explicit
    family = str(record.get("baseline_family", "")).strip().lower()
    supervision_framework = str(record.get("supervision_framework", "")).strip().lower()
    if family in OBSOLETE_FAMILIES and supervision_framework == "mixed_granularity":
        return OBSOLETE_PROTOCOL_STATUS
    metric_view = str(record.get("metric_view", "")).strip().lower()
    primary_metric = str(record.get("primary_metric_name", "")).strip().lower()
    if metric_view == "group" or primary_metric.startswith("group_"):
        return DIAGNOSTIC_GROUP_STATUS
    return "current"


def normalize_registry_record_status(record: Dict[str, Any]) -> Dict[str, Any]:
    resolved = dict(record)
    resolved.setdefault("status", "ready" if record.get("archived_checkpoint_path") else "pending")
    resolved.setdefault("role", "unknown")
    protocol_status = infer_protocol_status(resolved)
    resolved["protocol_status"] = protocol_status
    if protocol_status == OBSOLETE_PROTOCOL_STATUS:
        resolved["status"] = "obsolete"
        existing_note = str(resolved.get("note", "")).strip()
        obsolete_note = (
            "Archived asset retained for inspection only; it uses obsolete wrong group semantics "
            "and must not be treated as a formal baseline."
        )
        if obsolete_note not in existing_note:
            resolved["note"] = f"{existing_note} {obsolete_note}".strip()
    elif protocol_status == DIAGNOSTIC_GROUP_STATUS:
        resolved["status"] = "diagnostic"
        existing_note = str(resolved.get("note", "")).strip()
        diagnostic_note = (
            "Group-view asset retained as optional diagnostic only; formal sample-level "
            "baselines must use sample-level metrics."
        )
        if diagnostic_note not in existing_note:
            resolved["note"] = f"{existing_note} {diagnostic_note}".strip()
    return resolved


def resolve_baseline_record(
    *,
    family: str,
    task_name: str,
    root: Path | None = None,
) -> Dict[str, Any]:
    registry = load_formal_registry(root)
    for record in iter_records(registry):
        if record.get("baseline_family") == family and record.get("task_name") == task_name:
            return normalize_registry_record_status(record)
    return {
        "baseline_family": family,
        "task_name": task_name,
        "status": "missing",
        "role": "unknown",
        "protocol_status": "missing",
        "note": f"No registry entry found for family={family} task_name={task_name}.",
    }


def require_ready_record(
    *,
    family: str,
    task_name: str,
    root: Path | None = None,
) -> Dict[str, Any]:
    record = resolve_baseline_record(family=family, task_name=task_name, root=root)
    status = str(record.get("status", "missing"))
    if status != "ready":
        raise BaselineRegistryError(
            f"Baseline family={family} task_name={task_name} is not ready (status={status})"
        )
    return record


def absolutize_record_paths(record: Dict[str, Any], root: Path | None = None) -> Dict[str, Any]:
    base = root or project_root()
    out: Dict[str, Any] = {}
    for key, value in record.items():
        if key in PATH_LIKE_FIELDS and isinstance(value, str) and value:
            out[key] = str((base / value).resolve())
        else:
            out[key] = value
    return out


def lookup_field(record: Dict[str, Any], field: str) -> Any:
    current: Any = record
    for token in field.split("."):
        if not isinstance(current, dict) or token not in current:
            raise KeyError(f"Field not found in registry record: {field}")
        current = current[token]
    return current
