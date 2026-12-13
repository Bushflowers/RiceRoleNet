"""CSV 加载与基础清洗（方案C：CSV 每行是 rep 级样本）。"""

from pathlib import Path

import pandas as pd


def load_csv(csv_path: str) -> pd.DataFrame:
    """读取 CSV 并解析 obs_date，删除坏行。"""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV 不存在: {csv_path}")

    df = pd.read_csv(path)
    if "obs_date" in df.columns:
        df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")

    if "opt_impute_method" in df.columns:
        bad_mask = df["opt_impute_method"] == "missing_bad_values"
        removed = int(bad_mask.sum())
        if removed > 0:
            df = df.loc[~bad_mask].copy()
        print(f"Remove opt_impute_method==missing_bad_values: {removed}, remain: {len(df)}")
    else:
        print("Warning: opt_impute_method 列缺失，未删除 bad rows")

    return df
