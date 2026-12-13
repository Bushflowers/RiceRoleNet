"""分类指标（含 BBCH 相邻期诊断）。"""

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
import pandas as pd


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels_all: Optional[Sequence[int]] = None,
    far_k: int = 2,
) -> Dict[str, float]:
    """计算分类指标（支持 BBCH 相邻期混淆诊断）。

    说明：
    - macro_f1_present：仅对 y_true 中出现过的类别做 macro（避免缺失类拖累）。
    - macro_f1_all：在完整标签集合上做 macro（缺失类计 0，用于覆盖诊断）。
    - stage_mae：把类别当作序数，计算 |pred-true| 的均值。
    - far_error_rate_k：|pred-true|>=k 的比例（k 默认 2）。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    try:
        acc = float(accuracy_score(y_true, y_pred))
    except ValueError:
        acc = float("nan")

    # 仅在出现过的类上做 macro-F1，避免缺失类把宏平均拉到 0
    present_labels = np.unique(y_true) if y_true.size > 0 else []
    try:
        macro_f1_present = float(
            f1_score(
                y_true,
                y_pred,
                labels=list(present_labels),
                average="macro",
                zero_division=0,
            )
        )
    except ValueError:
        macro_f1_present = float("nan")

    if labels_all is not None:
        try:
            macro_f1_all = float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=list(labels_all),
                    average="macro",
                    zero_division=0,
                )
            )
        except ValueError:
            macro_f1_all = float("nan")
    else:
        macro_f1_all = float("nan")

    try:
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    except ValueError:
        weighted_f1 = float("nan")

    try:
        kappa = float(cohen_kappa_score(y_true, y_pred))
    except ValueError:
        kappa = float("nan")
    except Exception:
        kappa = float("nan")

    # 序数距离：衡量“跳期”程度（越小越好）
    if y_true.size > 0:
        diff = np.abs(y_pred.astype(float) - y_true.astype(float))
        stage_mae = float(np.mean(diff))
        far_error_rate_k = float(np.mean(diff >= int(far_k)))
    else:
        stage_mae = float("nan")
        far_error_rate_k = float("nan")

    return {
        "acc": acc,
        # 兼容旧字段：macro_f1 视为 macro_f1_present
        "macro_f1": macro_f1_present,
        "macro_f1_present": macro_f1_present,
        "macro_f1_all": macro_f1_all,
        "weighted_f1": weighted_f1,
        "kappa": kappa,
        "stage_mae": stage_mae,
        "far_error_rate_k": far_error_rate_k,
    }


def confusion_matrix_df(y_true: np.ndarray, y_pred: np.ndarray, labels) -> pd.DataFrame:
    """生成混淆矩阵 DataFrame。"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(
        cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels]
    )
