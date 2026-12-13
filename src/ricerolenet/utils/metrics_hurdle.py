"""Hurdle 任务指标（仅 soft 门控 + z 分类 AUC/F1）。"""

from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score

from .metrics_reg import regression_metrics


def _safe_confusion(z_true: np.ndarray, z_pred: np.ndarray) -> Dict[str, float]:
    """计算二分类混淆矩阵计数（TP/TN/FP/FN）。"""
    z_true = np.asarray(z_true).astype(int)
    z_pred = np.asarray(z_pred).astype(int)
    tp = int(np.sum((z_true == 1) & (z_pred == 1)))
    tn = int(np.sum((z_true == 0) & (z_pred == 0)))
    fp = int(np.sum((z_true == 0) & (z_pred == 1)))
    fn = int(np.sum((z_true == 1) & (z_pred == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _safe_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """由混淆矩阵计数计算 precision/recall/f1。"""
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    if precision + recall > 0:
        f1 = float(2 * precision * recall / (precision + recall))
    else:
        f1 = float("nan")
    return {"precision": precision, "recall": recall, "f1": f1}


def hurdle_metrics(
    y_true: np.ndarray,
    y_pred_soft: np.ndarray,
    z_true: np.ndarray,
    z_prob: np.ndarray,
    *,
    pred_pos: np.ndarray = None,  # 保留参数签名但不使用
    tau: float = 0.5,  # 保留参数签名但仅用于 z 分类阈值
    epsilons=None,  # 保留参数签名但不使用
) -> Dict[str, float]:
    """Hurdle 指标：基于 soft 预测的回归指标 + z 分支分类指标。

    返回：
    - r2, rmse, mae: 基于 y_pred_soft vs y_true 的回归指标
    - auc: z_prob vs z_true 的 ROC AUC
    - f1: z 分支的 F1（阈值 0.5）
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred_soft = np.asarray(y_pred_soft, dtype=float)
    z_true = np.asarray(z_true, dtype=int)
    z_prob = np.asarray(z_prob, dtype=float)

    # 回归指标：基于 soft 预测
    metrics = regression_metrics(y_true, y_pred_soft)

    # z 分类指标（使用固定阈值 0.5）
    z_pred = (z_prob >= 0.5).astype(int)
    conf = _safe_confusion(z_true, z_pred)
    prf = _safe_prf(conf["tp"], conf["fp"], conf["fn"])
    metrics["f1"] = prf["f1"]

    try:
        metrics["auc"] = float(roc_auc_score(z_true, z_prob))
    except ValueError:
        metrics["auc"] = float("nan")

    return metrics
