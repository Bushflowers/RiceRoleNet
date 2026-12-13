"""数据划分工具（按 plot_key 分组）。"""

# 模块说明：数据划分工具（按 plot_key 分组）。
import hashlib
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from .classification_labels import (
    normalize_classification_label_series,
    reduce_group_class_label as _shared_reduce_group_class_label,
)
from .io import save_json, load_json


def _stable_json_dumps(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _build_source_data_signature(df: pd.DataFrame) -> Dict[str, Any]:
    sample_ids = sorted(df["sample_id"].astype(str).tolist())
    plot_keys = sorted(df["plot_key"].astype(str).tolist()) if "plot_key" in df.columns else []
    sample_hash = hashlib.sha1("\n".join(sample_ids).encode("utf-8")).hexdigest()
    plot_hash = hashlib.sha1("\n".join(plot_keys).encode("utf-8")).hexdigest()
    return {
        "row_count": int(len(df)),
        "sample_count": int(len(sample_ids)),
        "plot_count": int(df["plot_key"].astype(str).nunique()) if "plot_key" in df.columns else 0,
        "sample_id_sha1": sample_hash,
        "plot_key_sha1": plot_hash,
    }


def _build_split_signature(
    split_cfg: Dict[str, Any],
    strategy: str,
    stratify_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "strategy": str(strategy),
        "seed": int(split_cfg["seed"]),
        "train_ratio": float(split_cfg["train_ratio"]),
        "val_ratio": float(split_cfg["val_ratio"]),
        "test_ratio": float(split_cfg["test_ratio"]),
    }
    if stratify_cfg is not None:
        payload["stratify_cfg"] = stratify_cfg
    return {
        "sha1": hashlib.sha1(_stable_json_dumps(payload).encode("utf-8")).hexdigest(),
        "payload": payload,
    }


def _manifest_sample_coverage_is_valid(manifest: Dict[str, Any], df: pd.DataFrame) -> bool:
    expected_ids = set(df["sample_id"].astype(str).tolist())
    train_ids = [str(v) for v in manifest.get("train_ids", [])]
    val_ids = [str(v) for v in manifest.get("val_ids", [])]
    test_ids = [str(v) for v in manifest.get("test_ids", [])]
    assigned_ids = train_ids + val_ids + test_ids
    assigned_set = set(assigned_ids)
    if len(assigned_ids) != len(assigned_set):
        return False
    if assigned_set != expected_ids:
        return False
    return True


def _existing_manifest_matches_current_inputs(
    manifest: Dict[str, Any],
    df: pd.DataFrame,
    split_cfg: Dict[str, Any],
    strategy: str,
    stratify_cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    if not _manifest_sample_coverage_is_valid(manifest, df):
        return False

    expected_source_sig = _build_source_data_signature(df)
    expected_split_sig = _build_split_signature(
        split_cfg,
        strategy=strategy,
        stratify_cfg=stratify_cfg,
    )

    source_sig = manifest.get("source_data_signature")
    if not isinstance(source_sig, dict):
        return False
    if source_sig != expected_source_sig:
        return False

    split_sig = manifest.get("split_signature")
    if not isinstance(split_sig, dict):
        return False
    if split_sig != expected_split_sig:
        return False

    if manifest.get("seed") != int(split_cfg["seed"]):
        return False

    if strategy == "balanced" and str(manifest.get("strategy", "")).lower() != "balanced":
        return False

    return True


def _mode(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return "unknown"
    return values.mode().iloc[0]


def _median_datetime(series: pd.Series) -> pd.Timestamp:
    values = pd.to_datetime(series, errors="coerce").dropna()
    if values.empty:
        return pd.NaT
    median_ns = int(np.median(values.astype("int64").to_numpy()))
    return pd.to_datetime(median_ns)


def _deterministic_mode_value(series: pd.Series) -> Any:
    values = series.dropna()
    if values.empty:
        return np.nan
    as_text = values.astype(str)
    counts = as_text.value_counts(sort=False)
    max_count = int(counts.max())
    candidates = sorted(counts[counts == max_count].index.tolist())
    chosen = candidates[0]
    chosen_rows = values.loc[as_text == chosen]
    if chosen_rows.empty:
        return np.nan
    return chosen_rows.iloc[0]


def _group_keys_from_plot_date(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_obs_day"] = pd.to_datetime(out["obs_date"], errors="coerce").dt.normalize()
    out["_obs_day_key"] = (
        out["_obs_day"]
        .dt.strftime("%Y-%m-%d")
        .where(
            out["_obs_day"].notna(),
            "date_unknown",
        )
    )
    out["_plot_key_key"] = (
        out["plot_key"]
        .where(
            out["plot_key"].notna(),
            "plot_unknown",
        )
        .astype(str)
    )
    out["group_id"] = out["_plot_key_key"] + "__" + out["_obs_day_key"]
    return out


def _resolve_group_base_columns(
    df: pd.DataFrame,
    cfg: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    cfg = dict(cfg or {})
    satellite_cfg = dict(cfg.get("satellite", {}) or {})
    station_runtime_cfg = dict(cfg.get("station", {}) or {})
    station_images_cfg = dict(cfg.get("station_images", {}) or {})
    sat_tab_cfg = dict(satellite_cfg.get("tabular", {}) or {})
    station_prior_cfg = dict(station_images_cfg.get("temporal_prior", {}) or {})

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []

    numeric_cols.extend(
        [str(c) for c in sat_tab_cfg.get("numeric_cols") or [] if str(c) in df.columns]
    )
    categorical_cols.extend(
        [str(c) for c in sat_tab_cfg.get("categorical_cols") or [] if str(c) in df.columns]
    )
    numeric_cols.extend(
        [str(c) for c in station_prior_cfg.get("numeric_cols") or [] if str(c) in df.columns]
    )

    site_code_col = str(station_prior_cfg.get("site_code_col", "site_code"))
    if site_code_col in df.columns:
        categorical_cols.append(site_code_col)

    for col in ("station_recent_days_30", "station_last_delta_30", "st_has_station"):
        if col in df.columns:
            numeric_cols.append(col)

    for col in (
        "station_id",
        "station_availability",
        "station_quality_observed",
        "st_quality_tier",
    ):
        if col in df.columns:
            categorical_cols.append(col)

    _ = station_runtime_cfg.get("input_unit", "sample")
    numeric_cols = list(dict.fromkeys(numeric_cols))
    categorical_cols = list(dict.fromkeys(categorical_cols))
    return numeric_cols, categorical_cols


def build_plot_date_group_tables(
    df: pd.DataFrame,
    cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    cfg = dict(cfg or {})
    task_type = str(cfg.get("task_type", "")).strip().lower()
    label_col = cfg.get("label_col")
    if task_type not in ("regression", "hurdle", "classification"):
        raise NotImplementedError(
            f"plot_date group protocol is not implemented for task_type={task_type}"
        )
    if not label_col:
        raise KeyError("Missing label_col in config")

    required_cols = ["plot_key", "obs_date", "sample_id", str(label_col)]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for plot_date grouping: {missing}")

    work_df = _group_keys_from_plot_date(df)
    group_cols = ["_plot_key_key", "_obs_day_key"]
    if task_type == "classification":
        label_numeric = normalize_classification_label_series(work_df[str(label_col)])
    else:
        label_numeric = pd.to_numeric(work_df[str(label_col)], errors="coerce")
    work_df["_label_numeric"] = label_numeric
    grouped = work_df.groupby(group_cols, dropna=False, sort=False)
    group_size = grouped.size().rename("group_size")
    label_valid_count = grouped["_label_numeric"].count().rename("_label_valid_count")

    if task_type == "classification":
        reduced = grouped["_label_numeric"].apply(_reduce_group_class_label)
        reduced_df = pd.DataFrame(
            reduced.tolist(),
            index=reduced.index,
            columns=["group_target", "_label_valid"],
        )
        agg_df = pd.concat([group_size, label_valid_count, reduced_df], axis=1).reset_index()
    elif task_type == "hurdle":
        hurdle_grouped = work_df.groupby(group_cols, dropna=False, sort=False)
        agg_df = pd.concat(
            [
                group_size,
                label_valid_count,
                hurdle_grouped["_label_numeric"].mean().rename("group_target"),
            ],
            axis=1,
        ).reset_index()
        agg_df["_label_valid"] = agg_df["_label_valid_count"] > 0
        agg_df["group_zero_target"] = np.where(
            agg_df["_label_valid"],
            (agg_df["group_target"].astype(np.float64) > 0.0).astype(np.float32),
            np.nan,
        )
        agg_df["group_pos_target_log"] = np.where(
            agg_df["group_zero_target"] > 0.0,
            np.log1p(np.clip(agg_df["group_target"].astype(np.float64), a_min=0.0, a_max=None)),
            np.nan,
        )
        agg_df["group_pos_mask"] = agg_df["group_zero_target"] > 0.0
    else:
        agg_df = pd.concat(
            [
                group_size,
                label_valid_count,
                grouped["_label_numeric"].mean().rename("group_target"),
            ],
            axis=1,
        ).reset_index()
        agg_df["_label_valid"] = agg_df["_label_valid_count"] > 0

    agg_df["group_id"] = agg_df["_plot_key_key"] + "__" + agg_df["_obs_day_key"]
    agg_df["plot_key"] = agg_df["_plot_key_key"]
    agg_df["obs_date"] = pd.to_datetime(agg_df["_obs_day_key"], errors="coerce")
    agg_df["sample_id"] = agg_df["group_id"]
    agg_df["rep_no"] = ""
    agg_df[str(label_col)] = agg_df["group_target"]
    member_indices_lookup = grouped.indices
    agg_df["member_indices"] = [
        list(member_indices_lookup[(plot_key, obs_day_key)])
        for plot_key, obs_day_key in zip(
            agg_df["_plot_key_key"], agg_df["_obs_day_key"], strict=False
        )
    ]

    numeric_cols, categorical_cols = _resolve_group_base_columns(work_df, cfg)
    for col in numeric_cols:
        agg_df[col] = grouped[col].mean().to_numpy()
    for col in categorical_cols:
        agg_df[col] = grouped[col].apply(_deterministic_mode_value).to_numpy()

    member_df = work_df.copy()
    group_index = agg_df.set_index("group_id")
    member_df["group_size"] = member_df["group_id"].map(group_index["group_size"]).astype(np.int32)
    member_df["group_target"] = (
        member_df["group_id"].map(group_index["group_target"]).astype(np.float32)
    )
    member_df["group_mask"] = member_df["group_id"].map(group_index["_label_valid"]).astype(bool)
    if task_type == "hurdle":
        member_df["group_zero_target"] = (
            member_df["group_id"].map(group_index["group_zero_target"]).astype(np.float32)
        )
        member_df["group_pos_target_log"] = (
            member_df["group_id"].map(group_index["group_pos_target_log"]).astype(np.float32)
        )
        member_df["group_pos_mask"] = (
            member_df["group_id"].map(group_index["group_pos_mask"]).astype(bool)
        )

    meta: Dict[str, Any] = {
        "sample_unit": "plot_date",
        "raw_rows": int(len(df)),
        "effective_rows": int(len(agg_df)),
        "collapsed": True,
        "grouped_rows": int(len(agg_df)),
        "max_group_size": int(agg_df["group_size"].max()) if len(agg_df) else 0,
        "mean_group_size": float(agg_df["group_size"].mean()) if len(agg_df) else 0.0,
    }
    return member_df.reset_index(drop=True), agg_df.reset_index(drop=True), meta


def apply_group_base_view(
    df: pd.DataFrame,
    cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    member_df, group_df, _ = build_plot_date_group_tables(df, cfg)
    group_index = group_df.set_index("group_id")
    numeric_cols, categorical_cols = _resolve_group_base_columns(member_df, cfg)
    out = member_df.copy()
    for col in numeric_cols + categorical_cols:
        if col in group_index.columns:
            out[col] = out["group_id"].map(group_index[col])
    meta = {
        "mode": "group_base_on_member_rows",
        "raw_rows": int(len(df)),
        "effective_rows": int(len(out)),
        "group_rows": int(len(group_df)),
        "max_group_size": int(group_df["group_size"].max()) if len(group_df) else 0,
    }
    return out.reset_index(drop=True), meta


def _reduce_group_class_label(series: pd.Series) -> Tuple[float, bool]:
    """按组聚合 classification 标签。

    规则：
    - 仅统计有效标签；
    - 先取众数；
    - 若众数并列，取类别值更大的那个。

    这里显式不用 `mode().iat[0]`，避免把 pandas 默认排序当成业务规则。
    对有序生育期标签，平票时取更大类别也更符合“阶段向前推进”的确定性偏好。
    """
    return _shared_reduce_group_class_label(series)


def _date_bin(dt: pd.Timestamp, mode: str) -> str:
    if pd.isna(dt):
        return "date_unknown"
    if mode == "month":
        return dt.strftime("%Y-%m")
    if mode == "week":
        iso = dt.isocalendar()
        return f"{iso.year}-W{int(iso.week):02d}"
    raise ValueError(f"Unsupported date_bin mode: {mode}")


def _coalesce_rare_strata(labels: np.ndarray, min_count: int) -> np.ndarray:
    counts = pd.Series(labels).value_counts()
    rare = counts[counts < int(min_count)].index
    if len(rare) == 0:
        return labels
    return np.where(np.isin(labels, rare), "rare", labels)


def _normalize_station_quality_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    return text


_STATION_QUALITY_TIER_PRIORITY = {
    "no_dir": 0,
    "no_image_in_window": 1,
    "low_observed": 2,
    "usable_observed": 3,
    "healthy_observed": 4,
    "low": 2,
    "usable": 3,
    "healthy": 4,
}


def _station_quality_mode(series: pd.Series) -> str:
    values = [
        item for item in (_normalize_station_quality_value(v) for v in series) if item is not None
    ]
    if not values:
        return "quality_unknown"
    counts = pd.Series(values).value_counts()
    top_count = int(counts.max())
    tied = [str(label) for label, count in counts.items() if int(count) == top_count]
    tied.sort(key=lambda item: (_STATION_QUALITY_TIER_PRIORITY.get(item, 10_000), item))
    return tied[0]


def _filter_df_by_station_quality(
    df: pd.DataFrame,
    tiers: Optional[Sequence[str]],
    col_name: str = "st_quality_tier",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not tiers:
        return df, {"enabled": False, "column": col_name}

    if col_name not in df.columns:
        raise KeyError(f"Missing station quality column: {col_name}")

    allowed = sorted(
        {
            t_norm
            for t_norm in (_normalize_station_quality_value(v) for v in tiers)
            if t_norm is not None
        }
    )
    if not allowed:
        raise ValueError("station_quality_tiers is set but empty after normalization")

    tier_series = df[col_name].map(_normalize_station_quality_value)
    keep_mask = tier_series.isin(allowed)
    filtered = df.loc[keep_mask].copy()
    if filtered.empty:
        raise ValueError(
            f"No rows left after station quality filter: col={col_name}, allowed={allowed}"
        )

    before_counts = tier_series.value_counts(dropna=False).to_dict()
    after_counts = tier_series.loc[keep_mask].value_counts(dropna=False).to_dict()
    meta = {
        "enabled": True,
        "column": col_name,
        "allowed_tiers": allowed,
        "rows_before": int(len(df)),
        "rows_after": int(len(filtered)),
        "tier_counts_before": {str(k): int(v) for k, v in before_counts.items()},
        "tier_counts_after": {str(k): int(v) for k, v in after_counts.items()},
    }
    return filtered, meta


def _dedup_plot_obs_date(
    df: pd.DataFrame,
    cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """按 plot_key+obs_date(日粒度)去重，每组仅保留一个 sample。"""
    cfg = dict(cfg or {})
    enabled = bool(cfg.get("enabled", False))
    plot_col = str(cfg.get("plot_col", "plot_key"))
    obs_date_col = str(cfg.get("obs_date_col", "obs_date"))
    sample_id_col = str(cfg.get("sample_id_col", "sample_id"))
    keep = str(cfg.get("keep", "first")).strip().lower()

    meta = {
        "enabled": enabled,
        "plot_col": plot_col,
        "obs_date_col": obs_date_col,
        "sample_id_col": sample_id_col,
        "keep": keep,
    }
    if not enabled:
        return df, meta

    for col in (plot_col, obs_date_col, sample_id_col):
        if col not in df.columns:
            raise KeyError(f"Missing dedup column: {col}")

    work_df = df.copy()
    obs_day = pd.to_datetime(work_df[obs_date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    work_df["_dedup_obs_day"] = obs_day.fillna("date_unknown")
    work_df["_dedup_sample_id_num"] = pd.to_numeric(work_df[sample_id_col], errors="coerce")
    work_df["_dedup_sample_id_key"] = work_df[sample_id_col].astype(str)

    group_cols = [plot_col, "_dedup_obs_day"]
    group_sizes = work_df.groupby(group_cols, sort=False).size()
    rows_before = int(len(work_df))
    groups_total = int(len(group_sizes))
    dup_group_count = int((group_sizes > 1).sum())
    max_group_size = int(group_sizes.max()) if groups_total > 0 else 0

    if keep == "first":
        dedup_df = work_df.drop_duplicates(subset=group_cols, keep="first")
    elif keep == "last":
        dedup_df = work_df.drop_duplicates(subset=group_cols, keep="last")
    elif keep == "min_sample_id":
        dedup_df = (
            work_df.sort_values(
                ["_dedup_sample_id_num", "_dedup_sample_id_key"],
                kind="mergesort",
                na_position="last",
            )
            .drop_duplicates(subset=group_cols, keep="first")
            .sort_index()
        )
    elif keep == "max_sample_id":
        dedup_df = (
            work_df.sort_values(
                ["_dedup_sample_id_num", "_dedup_sample_id_key"],
                kind="mergesort",
                na_position="last",
            )
            .drop_duplicates(subset=group_cols, keep="last")
            .sort_index()
        )
    elif keep == "random":
        rand_seed = int(cfg.get("seed", 0))
        dedup_df = (
            work_df.groupby(group_cols, group_keys=False, sort=False)
            .sample(n=1, random_state=rand_seed)
            .sort_index()
        )
        meta["seed"] = rand_seed
    else:
        raise ValueError(f"Unsupported dedup keep strategy: {keep}")

    dedup_df = dedup_df.drop(
        columns=["_dedup_obs_day", "_dedup_sample_id_num", "_dedup_sample_id_key"]
    )
    rows_after = int(len(dedup_df))
    meta.update(
        {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "dropped_rows": int(rows_before - rows_after),
            "groups_total": groups_total,
            "groups_with_duplicates": dup_group_count,
            "max_group_size": max_group_size,
        }
    )
    return dedup_df, meta


def collapse_df_by_sample_unit(
    df: pd.DataFrame,
    cfg: Optional[Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """按 sample_unit 返回训练/评估有效粒度的数据表。

    约定：
    - sample：保持原始 sample 级行，不做聚合；
    - plot_date：按 plot_key + obs_date(日粒度)聚合，返回真正的组级行。
      该模式下不再使用“代表行”承载正式 group 输入。
    """
    cfg = dict(cfg or {})
    sample_unit = str(cfg.get("sample_unit", "sample")).strip().lower()
    task_type = str(cfg.get("task_type", "")).strip().lower()

    meta: Dict[str, Any] = {
        "sample_unit": sample_unit,
        "task_type": task_type,
        "raw_rows": int(len(df)),
        "effective_rows": int(len(df)),
        "collapsed": False,
    }

    if sample_unit == "sample":
        return df.copy(), meta

    if sample_unit != "plot_date":
        raise ValueError(f"Unsupported sample_unit: {sample_unit}")
    _, group_df, group_meta = build_plot_date_group_tables(df, cfg)
    meta.update(group_meta)
    meta["effective_rows"] = int(len(group_df))
    meta["collapsed"] = True
    meta["dropped_rows"] = int(len(df) - len(group_df))
    return group_df, meta


def _bbch_mode(series: pd.Series) -> str:
    """计算 plot_key 内 BBCH 主码众数，缺失则返回 bbch_unknown。"""
    values = series.dropna()
    if values.empty:
        return "bbch_unknown"
    mode_vals = values.astype(int).mode()
    if mode_vals.empty:
        return "bbch_unknown"
    return str(int(mode_vals.iloc[0]))


def _build_group_strata(
    df: pd.DataFrame, stratify_cfg: Dict[str, Any]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """构建 plot_key 层面的分层信息。"""
    date_bin_mode = str(stratify_cfg.get("date_bin", "month"))
    quantiles = stratify_cfg.get("missing_bin_quantiles", [0.0, 0.33, 0.66, 1.0])
    missing_cols = stratify_cfg.get(
        "missing_cols",
        ["s1_missing", "s2_real_missing", "ls_missing", "img_all_missing"],
    )
    quality_col = str(stratify_cfg.get("station_quality_col", "st_quality_tier"))
    task_type = str(stratify_cfg.get("task_type", "")).lower()
    label_col = stratify_cfg.get("label_col")

    gdf = df.groupby("plot_key", sort=False).agg(
        site_code=("site_code", _mode),
        obs_date=("obs_date", _median_datetime),
        n_rows=("plot_key", "size"),
    )
    gdf["date_bin"] = gdf["obs_date"].apply(lambda x: _date_bin(x, date_bin_mode))

    used_missing_cols: List[str] = []
    for col in missing_cols:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            gdf[col] = values.groupby(df["plot_key"]).mean()
            used_missing_cols.append(col)

    if "st_has_station" in df.columns:
        st_vals = pd.to_numeric(df["st_has_station"], errors="coerce")
        st_rate = st_vals.groupby(df["plot_key"]).mean()
        gdf["st_missing_rate"] = 1.0 - st_rate
        used_missing_cols.append("st_missing_rate")

    if used_missing_cols:
        gdf["missing_score"] = gdf[used_missing_cols].mean(axis=1, skipna=True)
    else:
        gdf["missing_score"] = np.nan

    valid_scores = gdf["missing_score"].dropna()
    bin_edges = []
    if len(valid_scores) >= 2:
        raw_edges = np.quantile(valid_scores, quantiles)
        bin_edges = sorted(set(float(x) for x in raw_edges))
    if len(bin_edges) < 2:
        gdf["miss_bin"] = "m0"
    else:
        labels = [f"m{i}" for i in range(len(bin_edges) - 1)]
        gdf["miss_bin"] = pd.cut(
            gdf["missing_score"],
            bins=bin_edges,
            labels=labels,
            include_lowest=True,
        ).astype(object)
        gdf["miss_bin"] = gdf["miss_bin"].where(gdf["miss_bin"].notna(), "m_unknown")

    include_bbch = task_type == "classification" and label_col in df.columns
    include_station_quality = quality_col in df.columns
    if include_station_quality:
        gdf["station_quality_mode"] = df.groupby("plot_key", sort=False)[quality_col].agg(
            _station_quality_mode
        )
    else:
        gdf["station_quality_mode"] = "quality_unknown"
    if include_bbch:
        # 分类任务按 plot_key 汇总 BBCH 主码众数，缺失则标记为未知
        bbch_main = normalize_classification_label_series(df[label_col])
        gdf["bbch_mode"] = bbch_main.groupby(df["plot_key"]).agg(_bbch_mode)

    gdf["site_code"] = gdf["site_code"].fillna("unknown")
    if include_bbch:
        gdf["stratum_key"] = (
            gdf["site_code"].astype(str)
            + "|"
            + gdf["date_bin"].astype(str)
            + "|"
            + gdf["miss_bin"].astype(str)
            + "|"
            + gdf["station_quality_mode"].astype(str)
            + "|"
            + gdf["bbch_mode"].astype(str)
        )
    else:
        gdf["stratum_key"] = (
            gdf["site_code"].astype(str)
            + "|"
            + gdf["date_bin"].astype(str)
            + "|"
            + gdf["miss_bin"].astype(str)
            + "|"
            + gdf["station_quality_mode"].astype(str)
        )

    meta = {
        "date_bin_mode": date_bin_mode,
        "missing_bin_quantiles": quantiles,
        "missing_bin_edges": bin_edges,
        "missing_cols_used": used_missing_cols,
    }
    if include_bbch:
        meta["include_bbch"] = True
        meta["bbch_label_col"] = label_col
        meta["bbch_mode_rule"] = (
            "plot_key 内 bbch_main 众数；bbch_main=raw<=9?floor(raw):floor(raw/10)；空则 bbch_unknown"
        )
        meta["stratum_key"] = "site_code|date_bin|miss_bin|station_quality_mode|bbch_mode"
    else:
        meta["include_bbch"] = False
        meta["stratum_key"] = "site_code|date_bin|miss_bin|station_quality_mode"
    meta["station_quality_col"] = quality_col
    meta["include_station_quality"] = include_station_quality
    if include_station_quality:
        meta["station_quality_mode_rule"] = (
            "plot_key 内 st_quality_tier 众数；平票按 no_dir < no_image_in_window < "
            "low_observed < usable_observed < healthy_observed"
        )
    return gdf.reset_index(), meta


def create_or_load_split_manifest(
    df, split_cfg: Dict[str, Any], output_path: Path
) -> Dict[str, Any]:
    """按 plot_key 分组切分并保存 manifest。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        existing_manifest = load_json(output_path)
        if _existing_manifest_matches_current_inputs(
            existing_manifest,
            df=df,
            split_cfg=split_cfg,
            strategy="group_shuffle",
        ):
            return existing_manifest

    seed = int(split_cfg["seed"])
    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train/val/test 比例之和必须为 1")

    groups = df["plot_key"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(gss.split(df, groups=groups))

    df_train_val = df.iloc[train_val_idx]
    groups_train_val = df_train_val["plot_key"].values
    val_size = val_ratio / (train_ratio + val_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(gss2.split(df_train_val, groups=groups_train_val))

    train_ids = df_train_val.iloc[train_idx]["sample_id"].tolist()
    val_ids = df_train_val.iloc[val_idx]["sample_id"].tolist()
    test_ids = df.iloc[test_idx]["sample_id"].tolist()

    manifest = {
        "seed": seed,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_plot_keys": sorted(
            df[df["sample_id"].isin(train_ids)]["plot_key"].unique().tolist()
        ),
        "val_plot_keys": sorted(df[df["sample_id"].isin(val_ids)]["plot_key"].unique().tolist()),
        "test_plot_keys": sorted(df[df["sample_id"].isin(test_ids)]["plot_key"].unique().tolist()),
        "source_data_signature": _build_source_data_signature(df),
        "split_signature": _build_split_signature(
            split_cfg,
            strategy="group_shuffle",
        ),
    }

    save_json(output_path, manifest)
    return manifest


def create_or_load_balanced_split_manifest(
    df: pd.DataFrame,
    split_cfg: Dict[str, Any],
    output_path: Path,
    stratify_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """在 plot_key 层面按分层信息生成均衡划分清单。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seed = int(split_cfg["seed"])
    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])
    min_stratum_count = int(stratify_cfg.get("min_stratum_count", 3))

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train/val/test ratio must sum to 1.0")

    quality_col = str(stratify_cfg.get("station_quality_col", "st_quality_tier"))
    quality_tiers = stratify_cfg.get("station_quality_tiers")
    split_df, quality_meta = _filter_df_by_station_quality(
        df,
        tiers=quality_tiers,
        col_name=quality_col,
    )
    dedup_cfg = stratify_cfg.get("dedup_plot_obs_date")
    split_df, dedup_meta = _dedup_plot_obs_date(split_df, cfg=dedup_cfg)
    split_signature_stratify_cfg = dict(stratify_cfg)
    split_signature_stratify_cfg["station_quality_tiers"] = quality_tiers
    if output_path.exists():
        existing_manifest = load_json(output_path)
        if _existing_manifest_matches_current_inputs(
            existing_manifest,
            df=split_df,
            split_cfg=split_cfg,
            strategy="balanced",
            stratify_cfg=split_signature_stratify_cfg,
        ):
            return existing_manifest

    gdf, meta = _build_group_strata(split_df, stratify_cfg)
    strata_full = _coalesce_rare_strata(gdf["stratum_key"].to_numpy(), min_stratum_count)
    gss = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(gss.split(gdf, strata_full))

    gdf_train_val = gdf.iloc[train_val_idx].copy()
    strata_tv = _coalesce_rare_strata(gdf_train_val["stratum_key"].to_numpy(), min_stratum_count)
    val_size = val_ratio / (train_ratio + val_ratio)
    gss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(gss2.split(gdf_train_val, strata_tv))

    train_plot_keys = gdf_train_val.iloc[train_idx]["plot_key"].tolist()
    val_plot_keys = gdf_train_val.iloc[val_idx]["plot_key"].tolist()
    test_plot_keys = gdf.iloc[test_idx]["plot_key"].tolist()

    train_ids = split_df[split_df["plot_key"].isin(train_plot_keys)]["sample_id"].tolist()
    val_ids = split_df[split_df["plot_key"].isin(val_plot_keys)]["sample_id"].tolist()
    test_ids = split_df[split_df["plot_key"].isin(test_plot_keys)]["sample_id"].tolist()

    stratify_info = {
        "date_bin": meta["date_bin_mode"],
        "missing_bin_quantiles": meta["missing_bin_quantiles"],
        "missing_bin_edges": meta["missing_bin_edges"],
        "missing_cols_used": meta["missing_cols_used"],
        "min_stratum_count": min_stratum_count,
        "stratum_key": meta["stratum_key"],
        "include_bbch": meta["include_bbch"],
    }
    if meta.get("include_bbch"):
        stratify_info["bbch_label_col"] = meta.get("bbch_label_col")
        stratify_info["bbch_mode_rule"] = meta.get("bbch_mode_rule")
    if quality_meta.get("enabled"):
        stratify_info["station_quality_filter"] = quality_meta
    if dedup_meta.get("enabled"):
        stratify_info["dedup_plot_obs_date"] = dedup_meta

    manifest = {
        "seed": seed,
        "strategy": "balanced",
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_plot_keys": sorted(train_plot_keys),
        "val_plot_keys": sorted(val_plot_keys),
        "test_plot_keys": sorted(test_plot_keys),
        "stratify": stratify_info,
        "stratum_counts": dict(pd.Series(strata_full).value_counts().to_dict()),
        "source_data_signature": _build_source_data_signature(split_df),
        "split_signature": _build_split_signature(
            split_cfg,
            strategy="balanced",
            stratify_cfg=split_signature_stratify_cfg,
        ),
    }

    save_json(output_path, manifest)
    return manifest
