from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Sequence

STATION_MODE_G_ONLY = "g_only"
STATION_MODE_MULTI_WITH_G_CTX = "multi_with_g_ctx"
STATION_MODE_MULTI_EQUAL_FUSION = "multi_equal_fusion"
STATION_MODE_MULTI_WITH_G_PARALLEL = "multi_with_g_parallel"
STATION_MODE_NO_G = "no_g"

_DIRECT_STATION_PRED_KEYS: Sequence[str] = (
    "station_pred",
    "station_logits",
    "station_only_pred",
    "station_only_logits",
    "g_pred",
    "g_logits",
)

_STATION_DIRECT_HEAD_ATTRS: Sequence[str] = (
    "station_head",
    "station_only_head",
    "g_head",
    "g_only_head",
    "station_classifier",
    "station_regressor",
)


@dataclass(frozen=True)
class StationRoleContract:
    mode: str
    modalities: Dict[str, bool]
    station_enabled: bool
    station_context_enabled: bool
    station_direct_prediction_allowed: bool
    strategy: str = "provider_only"


def normalize_modalities(payload: Mapping[str, Any] | None) -> Dict[str, bool]:
    data = payload or {}
    return {
        "image": bool(data.get("image", True)),
        "satellite": bool(data.get("satellite", True)),
        "station": bool(data.get("station", True)),
    }


def normalize_fusion_strategy(payload: Mapping[str, Any] | None) -> str:
    model_cfg = (payload or {}).get("model", {}) if isinstance(payload, Mapping) else {}
    if not isinstance(model_cfg, Mapping):
        model_cfg = {}
    raw = model_cfg.get(
        "fusion_strategy",
        model_cfg.get("integration_strategy", model_cfg.get("station_role_strategy", "role_aware")),
    )
    strategy = str(raw or "role_aware").strip().lower().replace("-", "_")
    aliases = {
        "roleaware": "role_aware",
        "provider": "role_aware",
        "provider_only": "role_aware",
        "equal": "symmetric",
        "equal_fusion": "symmetric",
        "parallel": "parallel_g",
    }
    return aliases.get(strategy, strategy)


def resolve_station_role(
    modalities: Mapping[str, Any] | None,
    *,
    fusion_strategy: str = "role_aware",
) -> StationRoleContract:
    mods = normalize_modalities(modalities)
    strategy = str(fusion_strategy or "role_aware").strip().lower().replace("-", "_")
    station_enabled = bool(mods["station"])
    has_non_station = bool(mods["image"] or mods["satellite"])

    if not station_enabled:
        mode = STATION_MODE_NO_G
        role_strategy = "disabled"
        station_direct_prediction_allowed = False
        station_context_enabled = False
    elif has_non_station:
        if strategy in {"concat", "symmetric"}:
            mode = STATION_MODE_MULTI_EQUAL_FUSION
            role_strategy = "equal_fusion"
        elif strategy == "parallel_g":
            mode = STATION_MODE_MULTI_WITH_G_PARALLEL
            role_strategy = "parallel_feature"
        else:
            mode = STATION_MODE_MULTI_WITH_G_CTX
            role_strategy = "provider_only"
        station_direct_prediction_allowed = False
        station_context_enabled = True
    else:
        mode = STATION_MODE_G_ONLY
        role_strategy = "direct_station_primary"
        station_direct_prediction_allowed = True
        station_context_enabled = True

    return StationRoleContract(
        mode=mode,
        modalities=mods,
        station_enabled=station_enabled,
        station_context_enabled=station_context_enabled,
        station_direct_prediction_allowed=station_direct_prediction_allowed,
        strategy=role_strategy,
    )


def station_role_from_cfg(cfg: Mapping[str, Any]) -> StationRoleContract:
    return resolve_station_role(
        cfg.get("modalities", {}),
        fusion_strategy=normalize_fusion_strategy(cfg),
    )


def attach_station_role(cfg: MutableMapping[str, Any]) -> StationRoleContract:
    contract = resolve_station_role(
        cfg.get("modalities", {}),
        fusion_strategy=normalize_fusion_strategy(cfg),
    )
    runtime = cfg.setdefault("runtime", {})
    if not isinstance(runtime, dict):
        runtime = {}
        cfg["runtime"] = runtime
    runtime["station_role"] = {
        "mode": contract.mode,
        "station_enabled": contract.station_enabled,
        "station_context_enabled": contract.station_context_enabled,
        "station_direct_prediction_allowed": contract.station_direct_prediction_allowed,
        "strategy": contract.strategy,
        "modalities": dict(contract.modalities),
    }
    return contract


def assert_model_contract(contract: StationRoleContract, model: Any) -> None:
    station_enabled_in_model = bool(getattr(model, "_enable_station", False))
    if contract.mode == STATION_MODE_NO_G and station_enabled_in_model:
        raise RuntimeError(
            "Station role mismatch: mode=no_g but model still enables station branch."
        )
    if contract.mode == STATION_MODE_G_ONLY and not station_enabled_in_model:
        raise RuntimeError("Station role mismatch: mode=g_only but model disables station branch.")

    if contract.station_direct_prediction_allowed:
        return

    structured_plan = getattr(model, "structured_branch_plan", {}) or {}
    primary_predictor = str(structured_plan.get("primary_predictor", "")).strip().lower()
    if primary_predictor == "station":
        raise RuntimeError(
            "Station role mismatch: multi_with_g_ctx forbids station as primary predictor."
        )

    branch_roles = structured_plan.get("branch_roles", {}) or {}
    station_role = (
        str(branch_roles.get("station", structured_plan.get("station_role", ""))).strip().lower()
    )
    if (
        contract.mode == STATION_MODE_MULTI_WITH_G_CTX
        and station_role
        and station_role != "provider"
    ):
        raise RuntimeError(
            "Station role mismatch: multi_with_g_ctx requires station role=provider, "
            f"got {station_role!r}."
        )

    if getattr(model, "station_main_head", None) is not None:
        raise RuntimeError("Station role mismatch: multi_with_g_ctx forbids station_main_head.")

    bad_heads = [
        name for name in _STATION_DIRECT_HEAD_ATTRS if getattr(model, name, None) is not None
    ]
    if bad_heads:
        raise RuntimeError(
            "Station direct prediction head is forbidden in multi_with_g_ctx mode: "
            + ", ".join(bad_heads)
        )


def assert_outputs_contract(
    contract: StationRoleContract,
    outputs: Mapping[str, Any],
) -> None:
    if "pred" not in outputs:
        raise RuntimeError("Model outputs missing required key: pred")
    if contract.station_direct_prediction_allowed:
        return

    violated = [
        key for key in _DIRECT_STATION_PRED_KEYS if key in outputs and outputs.get(key) is not None
    ]
    if violated:
        raise RuntimeError(
            "Forbidden station direct prediction outputs in multi_with_g_ctx mode: "
            + ", ".join(violated)
        )

    primary_predictor = str(outputs.get("primary_predictor", "")).strip().lower()
    if primary_predictor == "station":
        raise RuntimeError("Forbidden station primary predictor in multi_with_g_ctx mode.")
