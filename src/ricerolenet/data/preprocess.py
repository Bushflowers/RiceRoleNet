"""特征预处理：缺失指示、winsorize、标准化与类别编码。

模块说明：
- 仅使用训练集拟合统计量；
- 支持整表 transform 与单行 transform_row；
- 提供 from_stats 用于评估期复现训练统计量。
"""

from __future__ import annotations

from typing import Dict, List, Any, Tuple

import numpy as np
import pandas as pd


class Preprocessor:
    """训练集拟合统计量，应用到 val/test。"""

    def __init__(
        self,
        numeric_cols: List[str],
        categorical_cols: List[str],
        winsorize: bool = True,
        winsorize_p1: float = 1.0,
        winsorize_p99: float = 99.0,
        special_log1p_cols: List[str] | None = None,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.winsorize = bool(winsorize)
        self.winsorize_p1 = float(winsorize_p1)
        self.winsorize_p99 = float(winsorize_p99)
        self.special_log1p_cols = list(special_log1p_cols or [])

        self.clip_stats: Dict[str, Dict[str, float]] = {}
        self.mean: Dict[str, float] = {}
        self.std: Dict[str, float] = {}
        self.cat_maps: Dict[str, Dict[str, int]] = {}
        self.missing_indicator_cols: List[str] = [f"is_missing_{c}" for c in self.numeric_cols]

    @staticmethod
    def _safe_nanpercentile(values: np.ndarray, q: float) -> float:
        if np.isnan(values).all():
            return float("nan")
        return float(np.nanpercentile(values, q))

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        """仅在训练子集上拟合统计量。"""
        for col in self.numeric_cols:
            if col not in df.columns:
                raise KeyError(f"缺少数值特征列: {col}")
            x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            p1 = self._safe_nanpercentile(x, self.winsorize_p1)
            p99 = self._safe_nanpercentile(x, self.winsorize_p99)
            self.clip_stats[col] = {"p1": p1, "p99": p99}

            if col in self.special_log1p_cols:
                if np.isfinite(p1) and np.isfinite(p99):
                    x = np.clip(x, p1, p99)
                x = np.log1p(x)
            else:
                if self.winsorize and np.isfinite(p1) and np.isfinite(p99):
                    x = np.clip(x, p1, p99)

            mean = float(np.nanmean(x)) if not np.isnan(x).all() else 0.0
            std = float(np.nanstd(x)) if not np.isnan(x).all() else 1.0
            if not np.isfinite(std) or std == 0.0:
                mean = 0.0
                std = 1.0
            self.mean[col] = mean
            self.std[col] = std

        for col in self.categorical_cols:
            if col not in df.columns:
                raise KeyError(f"缺少类别特征列: {col}")
            series = df[col].astype("string").fillna("__MISSING__")
            uniques = sorted(set(series.tolist()))
            if "__MISSING__" not in uniques:
                uniques.append("__MISSING__")
            if "__UNK__" not in uniques:
                uniques.append("__UNK__")
            self.cat_maps[col] = {v: i for i, v in enumerate(uniques)}

        return self

    def _transform_numeric_value(self, col: str, raw_value) -> Tuple[float, bool]:
        """单值数值列变换：winsorize/log1p/standardize，返回数值与缺失标记。"""
        x_raw = pd.to_numeric(raw_value, errors="coerce")
        missing = not np.isfinite(x_raw)
        x = float(x_raw) if np.isfinite(x_raw) else float("nan")

        p1 = self.clip_stats[col]["p1"]
        p99 = self.clip_stats[col]["p99"]
        if col in self.special_log1p_cols:
            if np.isfinite(p1) and np.isfinite(p99):
                x = float(np.clip(x, p1, p99))
            x = float(np.log1p(x)) if np.isfinite(x) else float("nan")
        else:
            if self.winsorize and np.isfinite(p1) and np.isfinite(p99):
                x = float(np.clip(x, p1, p99))

        x = (x - self.mean[col]) / self.std[col] if np.isfinite(x) else 0.0
        if not np.isfinite(x):
            x = 0.0
        return float(x), bool(missing)

    def _transform_cat_value(self, col: str, raw_value) -> int:
        """单值类别列变换：映射到索引，缺失/未知用占位。"""
        text = "__MISSING__" if pd.isna(raw_value) else str(raw_value)
        mapping = self.cat_maps[col]
        unk_idx = mapping.get("__UNK__", 0)
        return int(mapping.get(text, unk_idx))

    def transform_row(self, row) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """行级变换：返回数值、缺失指示、类别索引。"""
        num_list = []
        miss_list = []
        for col in self.numeric_cols:
            num, miss = self._transform_numeric_value(col, row.get(col, np.nan))
            num_list.append(num)
            miss_list.append(1.0 if miss else 0.0)

        num_array = np.asarray(num_list, dtype=np.float32)
        miss_array = np.asarray(miss_list, dtype=np.float32)

        cat_list = [
            self._transform_cat_value(col, row.get(col, np.nan)) for col in self.categorical_cols
        ]
        cat_array = np.asarray(cat_list, dtype=np.int64)
        return num_array, miss_array, cat_array

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """应用训练统计量，输出数值、缺失指示与类别索引。"""
        num_list = []
        miss_list = []
        for col in self.numeric_cols:
            if col not in df.columns:
                raise KeyError(f"缺少数值特征列: {col}")
            x_raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            missing = ~np.isfinite(x_raw)
            miss_list.append(missing.astype(np.float32))

            p1 = self.clip_stats[col]["p1"]
            p99 = self.clip_stats[col]["p99"]
            x = x_raw.copy()

            if col in self.special_log1p_cols:
                if np.isfinite(p1) and np.isfinite(p99):
                    x = np.clip(x, p1, p99)
                x = np.log1p(x)
            else:
                if self.winsorize and np.isfinite(p1) and np.isfinite(p99):
                    x = np.clip(x, p1, p99)

            x = (x - self.mean[col]) / self.std[col]
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            num_list.append(x.astype(np.float32))

        if num_list:
            num_array = np.stack(num_list, axis=1)
            miss_array = np.stack(miss_list, axis=1)
        else:
            num_array = np.zeros((len(df), 0), dtype=np.float32)
            miss_array = np.zeros((len(df), 0), dtype=np.float32)

        cat_list = []
        for col in self.categorical_cols:
            if col not in df.columns:
                raise KeyError(f"缺少类别特征列: {col}")
            series = df[col].astype("string").fillna("__MISSING__")
            mapping = self.cat_maps[col]
            unk_idx = mapping.get("__UNK__", 0)
            cat = series.map(lambda v: mapping.get(v, unk_idx)).to_numpy(dtype=np.int64)
            cat_list.append(cat)
        cat_array = (
            np.stack(cat_list, axis=1) if cat_list else np.zeros((len(df), 0), dtype=np.int64)
        )

        return num_array, miss_array, cat_array

    def to_stats(self) -> Dict[str, Any]:
        """导出统计量。"""
        return {
            "numeric_cols": self.numeric_cols,
            "categorical_cols": self.categorical_cols,
            "missing_indicator_cols": self.missing_indicator_cols,
            "winsorize": self.winsorize,
            "winsorize_p1": self.winsorize_p1,
            "winsorize_p99": self.winsorize_p99,
            "clip_stats": self.clip_stats,
            "mean": self.mean,
            "std": self.std,
            "cat_maps": {k: list(v.keys()) for k, v in self.cat_maps.items()},
            "special_log1p_cols": self.special_log1p_cols,
        }

    @classmethod
    def from_stats(cls, stats: Dict[str, Any]) -> "Preprocessor":
        """从持久化统计量恢复 Preprocessor。"""
        proc = cls(
            numeric_cols=list(stats.get("numeric_cols", [])),
            categorical_cols=list(stats.get("categorical_cols", [])),
            winsorize=bool(stats.get("winsorize", True)),
            winsorize_p1=float(stats.get("winsorize_p1", 1.0)),
            winsorize_p99=float(stats.get("winsorize_p99", 99.0)),
            special_log1p_cols=list(stats.get("special_log1p_cols", [])),
        )
        proc.clip_stats = dict(stats.get("clip_stats", {}))
        proc.mean = dict(stats.get("mean", {}))
        proc.std = dict(stats.get("std", {}))

        cat_maps_raw = stats.get("cat_maps", {}) or {}
        proc.cat_maps = {
            col: {v: i for i, v in enumerate(values)} for col, values in cat_maps_raw.items()
        }
        proc.missing_indicator_cols = list(
            stats.get("missing_indicator_cols", proc.missing_indicator_cols)
        )
        return proc
