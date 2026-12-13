from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch


def build_quantile_tail_profile(
    values: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
    lower_quantile: float = 0.10,
    upper_quantile: float = 0.80,
    low_weight: float = 1.05,
    mid_weight: float = 1.00,
    high_weight: float = 1.45,
    normalize: bool = True,
    min_valid_samples: int = 16,
) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    valid = np.isfinite(arr)
    if valid_mask is not None:
        valid_mask_arr = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if valid_mask_arr.shape == valid.shape:
            valid = valid & valid_mask_arr

    resolved: Dict[str, Any] = {
        "active": False,
        "valid_count": int(valid.sum()),
        "lower_quantile": float(min(max(lower_quantile, 0.0), 1.0)),
        "upper_quantile": float(min(max(upper_quantile, 0.0), 1.0)),
        "low_threshold": None,
        "high_threshold": None,
        "low_frac": 0.0,
        "high_frac": 0.0,
        "low_weight": float(max(low_weight, 0.0)),
        "mid_weight": float(max(mid_weight, 0.0)),
        "high_weight": float(max(high_weight, 0.0)),
        "normalize": bool(normalize),
        "quantile_thresholds": {},
        "reason": None,
    }
    if resolved["upper_quantile"] <= resolved["lower_quantile"]:
        resolved["upper_quantile"] = float(min(max(resolved["lower_quantile"] + 0.05, 0.0), 1.0))

    valid_values = arr[valid]
    if valid_values.size < int(min_valid_samples):
        resolved["reason"] = "insufficient_valid_samples"
        return resolved
    if np.unique(valid_values).size <= 1:
        resolved["reason"] = "degenerate_values"
        return resolved

    quantile_keys = sorted({float(resolved["lower_quantile"]), float(resolved["upper_quantile"])})
    thresholds: Dict[str, float] = {}
    for quantile in quantile_keys:
        try:
            threshold = float(np.quantile(valid_values, quantile, method="linear"))
        except TypeError:
            threshold = float(np.quantile(valid_values, quantile, interpolation="linear"))
        if np.isfinite(threshold):
            thresholds[f"{float(quantile):.6f}"] = threshold
    low_th = thresholds.get(f"{float(resolved['lower_quantile']):.6f}")
    high_th = thresholds.get(f"{float(resolved['upper_quantile']):.6f}")
    if low_th is None or high_th is None:
        resolved["reason"] = "invalid_thresholds"
        return resolved
    if high_th < low_th:
        low_th, high_th = high_th, low_th

    low_mask = valid_values <= float(low_th)
    high_mask = valid_values >= float(high_th)

    resolved_low_weight = float(resolved["low_weight"])
    resolved_mid_weight = float(resolved["mid_weight"])
    resolved_high_weight = float(resolved["high_weight"])
    if bool(normalize):
        sample_weights = np.full(valid_values.shape, resolved_mid_weight, dtype=np.float64)
        sample_weights[low_mask] = resolved_low_weight
        sample_weights[high_mask] = resolved_high_weight
        mean_weight = float(np.mean(sample_weights)) if sample_weights.size > 0 else 1.0
        if np.isfinite(mean_weight) and mean_weight > 1e-12:
            resolved_low_weight /= mean_weight
            resolved_mid_weight /= mean_weight
            resolved_high_weight /= mean_weight

    resolved.update(
        {
            "active": True,
            "low_threshold": float(low_th),
            "high_threshold": float(high_th),
            "low_frac": float(np.mean(low_mask)) if low_mask.size > 0 else 0.0,
            "high_frac": float(np.mean(high_mask)) if high_mask.size > 0 else 0.0,
            "low_weight": float(resolved_low_weight),
            "mid_weight": float(resolved_mid_weight),
            "high_weight": float(resolved_high_weight),
            "quantile_thresholds": thresholds,
            "reason": None,
        }
    )
    return resolved


def compute_quantile_tail_weights(
    values: torch.Tensor,
    *,
    profile: Dict[str, Any],
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    weights = torch.ones_like(values, dtype=torch.float32)
    if not isinstance(profile, dict) or not bool(profile.get("active", False)):
        return weights

    working_mask = torch.isfinite(values)
    if valid_mask is not None:
        working_mask = working_mask & valid_mask.bool()
    if not bool(working_mask.any().item()):
        return weights

    low_threshold = profile.get("low_threshold")
    high_threshold = profile.get("high_threshold")
    low_weight = float(profile.get("low_weight", 1.0))
    mid_weight = float(profile.get("mid_weight", 1.0))
    high_weight = float(profile.get("high_weight", 1.0))

    weights = weights.to(dtype=values.dtype)
    weights = torch.where(
        working_mask,
        torch.full_like(weights, mid_weight, dtype=weights.dtype),
        weights,
    )
    if low_threshold is not None:
        low_mask = working_mask & (values <= float(low_threshold))
        weights = torch.where(
            low_mask,
            torch.full_like(weights, low_weight, dtype=weights.dtype),
            weights,
        )
    if high_threshold is not None:
        high_mask = working_mask & (values >= float(high_threshold))
        weights = torch.where(
            high_mask,
            torch.full_like(weights, high_weight, dtype=weights.dtype),
            weights,
        )
    return weights
