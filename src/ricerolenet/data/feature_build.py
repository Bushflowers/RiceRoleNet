"""Compute optical indices, time features and image availability flags."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


# Inputs used for sensor-specific index selection
S2_REAL_COLS = [
    "s2_real_ndvi",
    "s2_real_evi",
    "s2_real_ndmi",
    "s2_real_ndii",
    "s2_real_ndre",
    "s2_real_lswi",
]

LS_COLS = [
    "ls_ndvi",
    "ls_evi",
    "ls_ndmi",
    "ls_ndii",
]


def parse_missing_flag(value) -> bool:
    """解析缺失标记：兼容 bool/int/float/str。"""
    if pd.isna(value):
        return True
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value) != 0
    if isinstance(value, (float, np.floating)):
        return float(value) > 0.5
    text = str(value).strip().lower()
    if text in ("", "nan", "none", "null"):
        return True
    if text in ("1", "true", "t", "yes", "y"):
        return True
    if text in ("0", "false", "f", "no", "n"):
        return False
    try:
        return float(text) > 0.5
    except ValueError:
        return True


def _validate_columns(df: pd.DataFrame, cols: List[str], hint: str) -> None:
    """检查必要列是否存在；缺失直接报错。"""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"缺少{hint}列: {missing}")


def add_opt_best_features(df: pd.DataFrame) -> pd.DataFrame:
    """按 opt_last_source 生成 opt_best_*。"""
    _validate_columns(df, ["opt_last_source"], "opt_last_source")
    _validate_columns(df, S2_REAL_COLS, "S2 真实值")
    _validate_columns(df, LS_COLS, "LS 光学")

    src = df["opt_last_source"]
    is_s2 = src == "S2"
    is_ls = src == "LS"
    df["opt_best_ndvi"] = np.where(
        is_s2, df["s2_real_ndvi"], np.where(is_ls, df["ls_ndvi"], np.nan)
    )
    df["opt_best_evi"] = np.where(is_s2, df["s2_real_evi"], np.where(is_ls, df["ls_evi"], np.nan))
    df["opt_best_ndmi"] = np.where(
        is_s2, df["s2_real_ndmi"], np.where(is_ls, df["ls_ndmi"], np.nan)
    )
    df["opt_best_ndii"] = np.where(
        is_s2, df["s2_real_ndii"], np.where(is_ls, df["ls_ndii"], np.nan)
    )
    df["opt_best_ndre"] = np.where(is_s2, df["s2_real_ndre"], np.nan)
    df["opt_best_lswi"] = np.where(is_s2, df["s2_real_lswi"], np.nan)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """由 obs_date 生成 sin_doy / cos_doy。"""
    if "obs_date" not in df.columns:
        raise KeyError("缺少 obs_date 列")
    doy = df["obs_date"].dt.dayofyear.astype(float)
    angle = 2 * math.pi * (doy / 365.25)
    df["sin_doy"] = np.sin(angle)
    df["cos_doy"] = np.cos(angle)
    return df


def drop_db_w_cols(df: pd.DataFrame) -> pd.DataFrame:
    """删除所有以 _db_w 结尾的列。"""
    drop_cols = [c for c in df.columns if c.endswith("_db_w")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        print(f"Drop *_db_w cols: {len(drop_cols)}")
    return df


def _resolve_path(path_str: str, csv_dir: Path) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = csv_dir / path
    return path


def add_image_missing_features(
    df: pd.DataFrame,
    image_path_cols: List[str],
    image_missing_cols: List[str],
    csv_path: str,
) -> pd.DataFrame:
    """生成 img_all_missing（四视角均缺失为 1）。"""
    if image_missing_cols and len(image_missing_cols) != len(image_path_cols):
        raise ValueError("image_missing_cols 与 image_path_cols 长度不一致")
    if not image_path_cols:
        df["img_all_missing"] = 1.0
        return df

    csv_dir = Path(csv_path).parent
    use_missing_cols = image_missing_cols and all(col in df.columns for col in image_missing_cols)

    all_missing = []
    for _, row in df.iterrows():
        missing_flags = []
        for i, col in enumerate(image_path_cols):
            if col not in df.columns:
                raise KeyError(f"缺少图像列: {col}")
            if use_missing_cols:
                miss_col = image_missing_cols[i]
                miss_val = row.get(miss_col, np.nan)
                missing = parse_missing_flag(miss_val)
            else:
                path_val = row.get(col, "")
                if pd.isna(path_val) or str(path_val).strip() == "":
                    missing = True
                else:
                    path = _resolve_path(str(path_val), csv_dir)
                    missing = not path.exists()
            missing_flags.append(missing)
        all_missing.append(1.0 if all(missing_flags) else 0.0)

    df["img_all_missing"] = all_missing
    return df


def build_features(
    df: pd.DataFrame,
    image_path_cols: List[str],
    image_missing_cols: List[str],
    csv_path: str,
) -> pd.DataFrame:
    """按固定顺序构建派生特征（最小接入版本）。"""
    df = df.copy()
    df = add_opt_best_features(df)
    df = add_time_features(df)
    df = drop_db_w_cols(df)
    df = add_image_missing_features(df, image_path_cols, image_missing_cols, csv_path)
    return df
