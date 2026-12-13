"""回归指标与幅度/分布诊断。"""

from typing import Dict

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """计算 R2/RMSE/MAE（线性空间）。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size < 2:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"r2": r2, "rmse": rmse, "mae": mae}


def regression_dispersion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """回归幅度/分布诊断指标（不影响原有 regression_metrics 签名）。

    说明：
    - std_true/std_pred/std_ratio：衡量幅度是否收缩（std_pred/std_true）。
    - P10/P50/P90：对比分位数收缩/偏移。
    - 线性回归：拟合 pred = a * true + b，输出 slope/intercept。
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return {
            "std_true": float("nan"),
            "std_pred": float("nan"),
            "std_ratio": float("nan"),
            "p10_true": float("nan"),
            "p50_true": float("nan"),
            "p90_true": float("nan"),
            "p10_pred": float("nan"),
            "p50_pred": float("nan"),
            "p90_pred": float("nan"),
            "calib_slope": float("nan"),
            "calib_intercept": float("nan"),
        }
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    std_true = float(np.std(y_true)) if y_true.size > 0 else float("nan")
    std_pred = float(np.std(y_pred)) if y_pred.size > 0 else float("nan")
    std_ratio = float(std_pred / std_true) if std_true > 0 else float("nan")

    p_true = np.percentile(y_true, [10, 50, 90]) if y_true.size > 0 else [np.nan, np.nan, np.nan]
    p_pred = np.percentile(y_pred, [10, 50, 90]) if y_pred.size > 0 else [np.nan, np.nan, np.nan]

    if y_true.size >= 2:
        # 线性拟合：pred = a * true + b（最小二乘）
        slope, intercept = np.polyfit(y_true, y_pred, deg=1)
        slope = float(slope)
        intercept = float(intercept)
    else:
        slope, intercept = float("nan"), float("nan")

    return {
        "std_true": std_true,
        "std_pred": std_pred,
        "std_ratio": std_ratio,
        "p10_true": float(p_true[0]),
        "p50_true": float(p_true[1]),
        "p90_true": float(p_true[2]),
        "p10_pred": float(p_pred[0]),
        "p50_pred": float(p_pred[1]),
        "p90_pred": float(p_pred[2]),
        "calib_slope": slope,
        "calib_intercept": intercept,
    }
