"""Sample-level protocol runtime helpers.

This module replaces the previous mixed-granularity supervision semantics.
The formal research protocol is now sample-level rice growth estimation:

- `image` is always sample-native and does not expose an input-unit switch.
- `satellite.input_unit` and `station.input_unit` may be `sample` or `group`.
- `group_unit` only defines how plot-date context is keyed. It is not a
  final group-level prediction target in formal runs.
- Satellite/station group inputs are context indexing units; they are
  broadcast to member samples when needed.
- The final formal output unit is `sample`. Legacy group-final behavior is
  available only behind `eval.allow_group_final: true`.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Optional


SUPPORTED_GROUP_UNITS = {"plot_date"}
SUPPORTED_INPUT_UNITS = {"sample", "group"}
SUPPORTED_PRIMARY_VIEWS = {"auto", "sample", "group"}


def _warn(logger, message: str) -> None:
    if logger is None:
        return
    warn_fn = getattr(logger, "warning", None)
    if callable(warn_fn):
        warn_fn(message)


def _normalize_input_unit(section: Dict[str, Any], *, key: str) -> str:
    value = str(section.get("input_unit", "sample")).strip().lower() or "sample"
    if value not in SUPPORTED_INPUT_UNITS:
        raise ValueError(
            f"Unsupported {key}.input_unit: {value}. "
            f"Expected one of {sorted(SUPPORTED_INPUT_UNITS)}."
        )
    return value


def normalize_supervision_cfg(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Normalize the new protocol-only configuration.

    This function intentionally rejects the old `sample_unit` and `supervision.*`
    semantics rather than silently coercing them.
    """

    normalized = deepcopy(cfg)

    if "sample_unit" in normalized:
        raise ValueError(
            "Obsolete config field `sample_unit` is no longer supported. "
            "Use top-level `group_unit` plus `satellite.input_unit` / `station.input_unit`."
        )

    supervision_cfg = normalized.get("supervision")
    if supervision_cfg not in (None, {}, []):
        raise ValueError(
            "Obsolete config field `supervision` is no longer supported. "
            "The protocol is now defined by `group_unit`, modality `input_unit`, "
            "and `eval.primary_view`."
        )
    normalized.pop("supervision", None)

    group_unit = str(normalized.get("group_unit", "plot_date")).strip().lower() or "plot_date"
    if group_unit not in SUPPORTED_GROUP_UNITS:
        raise ValueError(
            f"Unsupported group_unit: {group_unit}. "
            f"Expected one of {sorted(SUPPORTED_GROUP_UNITS)}."
        )
    normalized["group_unit"] = group_unit

    modalities = deepcopy(normalized.get("modalities", {}) or {})
    modalities.setdefault("image", False)
    modalities.setdefault("satellite", False)
    modalities.setdefault("station", False)
    normalized["modalities"] = modalities

    satellite_cfg = deepcopy(normalized.get("satellite", {}) or {})
    station_runtime_cfg = deepcopy(normalized.get("station", {}) or {})
    station_images_cfg = deepcopy(normalized.get("station_images", {}) or {})
    eval_cfg = deepcopy(normalized.get("eval", {}) or {})

    satellite_cfg["input_unit"] = _normalize_input_unit(satellite_cfg, key="satellite")
    station_runtime_cfg["input_unit"] = _normalize_input_unit(station_runtime_cfg, key="station")

    if "input_unit" in station_images_cfg:
        raise ValueError(
            "station_images.input_unit is not supported. Use top-level station.input_unit instead."
        )

    primary_view = str(eval_cfg.get("primary_view", "auto")).strip().lower() or "auto"
    if primary_view not in SUPPORTED_PRIMARY_VIEWS:
        raise ValueError(
            f"Unsupported eval.primary_view: {primary_view}. "
            f"Expected one of {sorted(SUPPORTED_PRIMARY_VIEWS)}."
        )
    eval_cfg["primary_view"] = primary_view
    # Backward compatibility: existing legacy configs that explicitly request
    # primary_view=group remain runnable, but they are outside the formal
    # sample-level protocol and should be reported as legacy.
    eval_cfg["allow_group_final"] = (
        bool(eval_cfg.get("allow_group_final", False)) or primary_view == "group"
    )

    normalized["satellite"] = satellite_cfg
    normalized["station"] = station_runtime_cfg
    normalized["station_images"] = station_images_cfg
    normalized["eval"] = eval_cfg

    if modalities.get("satellite") and modalities.get("station"):
        sat_unit = satellite_cfg["input_unit"]
        sta_unit = station_runtime_cfg["input_unit"]
        if sat_unit != sta_unit:
            raise ValueError(
                "satellite.input_unit and station.input_unit must match when both "
                f"modalities are enabled; got satellite={sat_unit}, station={sta_unit}."
            )

    # image is always sample-native; reject accidental legacy attempts.
    image_cfg = normalized.get("image")
    if isinstance(image_cfg, dict) and "input_unit" in image_cfg:
        raise ValueError("image.input_unit is not supported. Image is always sample-native.")

    return normalized


def supervision_framework(cfg: Dict[str, Any]) -> str:
    """Return a stable protocol tag for logging."""

    _ = normalize_supervision_cfg(cfg)
    return "group_sample_protocol_v1"


def _base_input_unit(normalized: Dict[str, Any]) -> Optional[str]:
    modalities = normalized.get("modalities", {}) or {}
    if modalities.get("satellite"):
        return str((normalized.get("satellite", {}) or {}).get("input_unit", "sample"))
    if modalities.get("station"):
        return str((normalized.get("station", {}) or {}).get("input_unit", "sample"))
    return None


def resolve_protocol_runtime(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    normalized = normalize_supervision_cfg(cfg, logger=logger)
    modalities = normalized.get("modalities", {}) or {}
    has_image = bool(modalities.get("image"))
    has_satellite = bool(modalities.get("satellite"))
    has_station = bool(modalities.get("station"))
    has_base = bool(has_satellite or has_station)
    base_input_unit = _base_input_unit(normalized)
    if has_base and base_input_unit not in SUPPORTED_INPUT_UNITS:
        raise ValueError(f"Unsupported base input unit: {base_input_unit}")

    eval_cfg = normalized.get("eval", {}) or {}
    allow_group_final = bool(eval_cfg.get("allow_group_final", False))

    if allow_group_final and has_base and base_input_unit == "group" and not has_image:
        final_output_unit = "group"
        residual_enabled = False
    elif has_image and has_base:
        final_output_unit = "sample"
        residual_enabled = True
    elif has_image:
        final_output_unit = "sample"
        residual_enabled = False
    else:
        final_output_unit = "sample"
        residual_enabled = False

    primary_view = str(eval_cfg.get("primary_view", "auto")).strip().lower() or "auto"
    if primary_view == "auto":
        primary_view = "group" if final_output_unit == "group" else "sample"

    if final_output_unit == "sample" and primary_view != "sample":
        raise ValueError(
            f"Illegal eval.primary_view={primary_view} for final_output_unit=sample. "
            "Formal sample-level runs must evaluate in sample view only. "
            "Use optional diagnostic group aggregation instead of group primary metrics."
        )
    if final_output_unit == "group" and primary_view != "group":
        raise ValueError(
            f"Illegal eval.primary_view={primary_view} for final_output_unit=group. "
            "Legacy group-final runs must evaluate in group view only."
        )

    # Formal sample-level runs keep sample rows even when satellite/station
    # context is indexed by group. The group key is a context key, not a final
    # group-level prediction target. Legacy group-final mode is opt-in only.
    dataset_row_unit = "plot_date" if final_output_unit == "group" else "sample"
    display_unit = "group" if dataset_row_unit == "plot_date" else "sample"

    runtime = {
        "cfg": normalized,
        "group_unit": normalized["group_unit"],
        "base_input_unit": base_input_unit,
        "final_output_unit": final_output_unit,
        "eval_primary_view": primary_view,
        "dataset_row_unit": dataset_row_unit,
        "display_sample_unit": display_unit,
        "uses_image_residual": residual_enabled,
        "has_base": has_base,
        "has_image": has_image,
        "allow_group_final": allow_group_final,
        "formal_protocol": "sample_context_protocol_v1",
        "modalities": {
            "satellite": has_satellite,
            "station": has_station,
            "image": has_image,
        },
    }

    runtime_cfg = deepcopy(normalized)
    runtime_cfg["_protocol_runtime"] = deepcopy(runtime)
    runtime["dataset_cfg"] = runtime_cfg
    collapse_cfg = deepcopy(normalized)
    collapse_cfg["sample_unit"] = dataset_row_unit
    runtime["collapse_cfg"] = collapse_cfg
    runtime["framework"] = "group_sample_protocol_v1"
    return runtime


def build_supervision_runtime_view(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compatibility wrapper name retained for call sites; semantics are fully new."""

    runtime = resolve_protocol_runtime(cfg, logger=logger)
    runtime["raw_sample_unit"] = runtime["dataset_row_unit"]
    runtime["effective_sample_unit"] = runtime["dataset_row_unit"]
    return runtime


def resolve_effective_loader_unit(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> str:
    runtime = resolve_protocol_runtime(cfg, logger=logger)
    return runtime["dataset_row_unit"]


def apply_supervision_dataset_view(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    runtime = resolve_protocol_runtime(cfg, logger=logger)
    return runtime["dataset_cfg"]


def resolve_mixed_metric_view(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> str:
    runtime = resolve_protocol_runtime(cfg, logger=logger)
    return runtime["eval_primary_view"]


def resolve_primary_val_metric_key(
    cfg: Dict[str, Any],
    *,
    logger: Optional[Any] = None,
) -> str:
    normalized = normalize_supervision_cfg(cfg, logger=logger)
    training_cfg = normalized.get("training", {}) or {}
    explicit_key = str(training_cfg.get("val_score_key", "")).strip()

    task_type = str(normalized.get("task_type", "")).strip().lower()
    metric_view = resolve_mixed_metric_view(normalized, logger=logger)
    if explicit_key.startswith("group_") and metric_view != "group":
        raise ValueError(
            f"Illegal training.val_score_key={explicit_key!r} for sample-level formal runs. "
            "Use a sample_* metric as the primary metric; group_* metrics are diagnostic only."
        )
    if metric_view == "group" and not bool(
        (normalized.get("eval", {}) or {}).get("allow_group_final", False)
    ):
        raise ValueError("group primary metrics require eval.allow_group_final=true legacy mode.")
    if explicit_key:
        return explicit_key
    if task_type == "regression":
        return "group_r2" if metric_view == "group" else "sample_r2"
    if task_type == "hurdle":
        return "group_expected_r2" if metric_view == "group" else "sample_expected_r2"
    if task_type == "classification":
        return "group_macro_f1_present" if metric_view == "group" else "sample_macro_f1_present"
    return "metric"
