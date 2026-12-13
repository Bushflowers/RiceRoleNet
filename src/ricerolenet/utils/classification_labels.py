"""分类任务标签规范化工具。"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def normalize_classification_label_series(series: pd.Series) -> pd.Series:
    """将原始分类标签统一映射为训练实际使用的 1..9 主码口径。

    当前仓库的分类任务使用 BBCH main code：
    - raw<=9 时直接取 floor(raw)
    - raw>9 时取 floor(raw/10)
    - 超出 1..9 或无法解析的值记为 NaN
    """

    raw = pd.to_numeric(series, errors="coerce")
    main = np.where(raw <= 9, np.floor(raw), np.floor(raw / 10.0))
    main_series = pd.Series(main, index=series.index, dtype=np.float64)
    valid = (main_series >= 1) & (main_series <= 9)
    return main_series.where(valid)


def validate_classification_label_series(
    series: pd.Series,
    *,
    sample_ids: Optional[Iterable[str]] = None,
) -> pd.Series:
    """校验分类标签能否被映射到训练口径，非法值直接报错。"""

    normalized = normalize_classification_label_series(series)
    invalid_mask = series.notna() & normalized.isna()
    if bool(invalid_mask.any()):
        if sample_ids is None:
            bad_ids = series.index[invalid_mask].astype(str).tolist()
        else:
            bad_ids = [str(v) for v, bad in zip(sample_ids, invalid_mask.to_numpy()) if bool(bad)]
        raise ValueError(f"BBCH main code out of range 1..9: {bad_ids[:10]}")
    return normalized


def reduce_group_class_label(series: pd.Series) -> tuple[float, bool]:
    """按训练实际使用的分类标签空间聚合组标签。

    规则：
    - 先丢弃 NaN；
    - 取组内众数；
    - 若众数并列，取类别值更大的那个。
    """

    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return float("nan"), False
    counts = valid.value_counts()
    max_count = int(counts.max())
    candidates = pd.to_numeric(counts[counts == max_count].index, errors="coerce").tolist()
    candidates = [float(v) for v in candidates if pd.notna(v)]
    if not candidates:
        return float("nan"), False
    return float(max(candidates)), True
