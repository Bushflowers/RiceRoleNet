"""Station domain helpers backed directly by the formal CSV."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import pandas as pd

OBSERVED_ALL_CATEGORIES = frozenset({"low_observed", "usable_observed", "healthy_observed"})
OBSERVED_CLEAN_CATEGORIES = frozenset({"usable_observed", "healthy_observed"})
G_ONLY_HARD_EXCLUDE_CATEGORIES = frozenset({"no_dir", "no_image_in_window", "low_observed"})

MODE_ALLOWED_CATEGORIES = {
    "observed_only": OBSERVED_ALL_CATEGORIES,
    "observed_all": OBSERVED_ALL_CATEGORIES,
    "observed_clean": OBSERVED_CLEAN_CATEGORIES,
}


REQUIRED_STATION_DOMAIN_COLUMNS = [
    "st_quality_tier",
    "station_availability",
    "station_train_eligible",
    "station_eval_eligible",
]


def normalize_station_domain_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    raw = dict(cfg.get("station_domain", {}) or {})
    mode = str(raw.get("mode", "disabled")).strip().lower()
    if mode in {"", "disabled", "off", "false"}:
        mode = "disabled"
    return {
        "enabled": bool(raw.get("enabled", False)),
        "mode": mode,
        "exclude_from_train": [
            str(item).strip().lower() for item in list(raw.get("exclude_from_train") or [])
        ],
        "exclude_from_eval": [
            str(item).strip().lower() for item in list(raw.get("exclude_from_eval") or [])
        ],
    }


def validate_station_domain_columns(df: pd.DataFrame) -> None:
    missing_cols = [
        column for column in REQUIRED_STATION_DOMAIN_COLUMNS if column not in df.columns
    ]
    if missing_cols:
        raise KeyError(
            "Formal station CSV is missing observed-only columns: "
            f"{missing_cols}. Please run the station CSV rewrite first."
        )


def _normalize_station_domain_category(value: Any) -> str:
    if value is None or pd.isna(value):
        return "unknown"
    text = str(value).strip().lower()
    return text if text else "unknown"


def _normalize_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    numeric = pd.to_numeric(series, errors="coerce")
    numeric_mask = numeric.notna()
    out = pd.Series(False, index=series.index, dtype=bool)
    if bool(numeric_mask.any()):
        out.loc[numeric_mask] = numeric.loc[numeric_mask].astype(float).ne(0.0)

    remaining_mask = ~numeric_mask
    if bool(remaining_mask.any()):
        text = series.loc[remaining_mask].astype(str).str.strip().str.lower()
        true_values = {"1", "true", "yes", "y", "t"}
        out.loc[remaining_mask] = text.isin(true_values)
    return out


def _allowed_categories_for_mode(mode: str) -> frozenset[str] | None:
    normalized = str(mode or "disabled").strip().lower()
    if normalized == "disabled":
        return None
    allowed = MODE_ALLOWED_CATEGORIES.get(normalized)
    if allowed is None:
        raise ValueError(f"Unsupported station_domain.mode: {mode}")
    return allowed


def apply_station_observed_filter_to_split(
    split_df: pd.DataFrame,
    *,
    split_name: str,
    use_eval_eligibility: bool,
    mode: str = "observed_only",
    exclude_categories: Mapping[str, Any] | Tuple[str, ...] | list[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if "sample_id" not in split_df.columns:
        raise KeyError(f"Missing sample_id in split_df for split={split_name}")
    validate_station_domain_columns(split_df)

    eligibility_col = "station_eval_eligible" if use_eval_eligibility else "station_train_eligible"
    eligibility_mask = _normalize_bool_series(split_df[eligibility_col])
    category_series = split_df["st_quality_tier"].map(_normalize_station_domain_category)
    allowed_categories = _allowed_categories_for_mode(mode)
    excluded_category_set = {
        str(item).strip().lower() for item in list(exclude_categories or []) if str(item).strip()
    }

    effective_mask = eligibility_mask.copy()
    mode_filtered_mask = pd.Series(False, index=split_df.index, dtype=bool)
    config_excluded_mask = pd.Series(False, index=split_df.index, dtype=bool)

    if allowed_categories is not None:
        mode_filtered_mask = ~category_series.isin(allowed_categories)
        effective_mask = effective_mask & ~mode_filtered_mask
    if excluded_category_set:
        config_excluded_mask = category_series.isin(excluded_category_set)
        effective_mask = effective_mask & ~config_excluded_mask

    kept = split_df.loc[effective_mask].copy()
    excluded = split_df.loc[~effective_mask].copy()

    kept_by_category = {
        str(key): int(value)
        for key, value in category_series.loc[effective_mask].value_counts().sort_index().items()
    }
    excluded_by_category = {
        str(key): int(value)
        for key, value in category_series.loc[~effective_mask].value_counts().sort_index().items()
    }
    summary = {
        "split": str(split_name),
        "mode": str(mode),
        "eligibility_col": eligibility_col,
        "category_col": "st_quality_tier",
        "raw_count": int(len(split_df)),
        "eligible_count": int(eligibility_mask.sum()),
        "kept_count": int(len(kept)),
        "excluded_count": int(len(excluded)),
        "kept_by_category": kept_by_category,
        "excluded_by_category": excluded_by_category,
        "allowed_categories": sorted(allowed_categories)
        if allowed_categories is not None
        else None,
        "applied_exclude_categories": sorted(excluded_category_set),
        "excluded_ineligible_count": int((~eligibility_mask).sum()),
        "excluded_mode_filtered_count": int((eligibility_mask & mode_filtered_mask).sum()),
        "excluded_config_filtered_count": int(
            (eligibility_mask & ~mode_filtered_mask & config_excluded_mask).sum()
        ),
    }
    return kept, summary


def apply_station_quality_tier_exclude_to_split(
    split_df: pd.DataFrame,
    *,
    split_name: str,
    exclude_categories: Mapping[str, Any] | Tuple[str, ...] | list[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if "sample_id" not in split_df.columns:
        raise KeyError(f"Missing sample_id in split_df for split={split_name}")
    if "st_quality_tier" not in split_df.columns:
        raise KeyError(
            f"Missing st_quality_tier in split_df for split={split_name}; "
            "cannot apply station quality-tier exclusion."
        )

    category_series = split_df["st_quality_tier"].map(_normalize_station_domain_category)
    excluded_category_set = {
        str(item).strip().lower() for item in list(exclude_categories or []) if str(item).strip()
    }
    if not excluded_category_set:
        kept = split_df.copy()
        summary = {
            "split": str(split_name),
            "mode": "tier_exclude_only",
            "category_col": "st_quality_tier",
            "raw_count": int(len(split_df)),
            "kept_count": int(len(kept)),
            "excluded_count": 0,
            "kept_by_category": {
                str(key): int(value)
                for key, value in category_series.value_counts().sort_index().items()
            },
            "excluded_by_category": {},
            "applied_exclude_categories": [],
        }
        return kept, summary

    effective_mask = ~category_series.isin(excluded_category_set)
    kept = split_df.loc[effective_mask].copy()
    excluded = split_df.loc[~effective_mask].copy()
    summary = {
        "split": str(split_name),
        "mode": "tier_exclude_only",
        "category_col": "st_quality_tier",
        "raw_count": int(len(split_df)),
        "kept_count": int(len(kept)),
        "excluded_count": int(len(excluded)),
        "kept_by_category": {
            str(key): int(value)
            for key, value in category_series.loc[effective_mask]
            .value_counts()
            .sort_index()
            .items()
        },
        "excluded_by_category": {
            str(key): int(value)
            for key, value in category_series.loc[~effective_mask]
            .value_counts()
            .sort_index()
            .items()
        },
        "applied_exclude_categories": sorted(excluded_category_set),
    }
    return kept, summary
