"""Evaluation plot helpers with legacy style parity."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score


def _to_bool_mask(mask: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(mask).astype(bool).reshape(-1)
    if arr.size != size:
        return np.ones(size, dtype=bool)
    return arr


def _save_confusion_matrix_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
    save_dir: Path,
) -> None:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
    if y_true.size == 0 or y_pred.size == 0:
        return

    labels = sorted(list(set(y_true.tolist()) | set(y_pred.tolist())))
    if not labels:
        return

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix\nAccuracy: {acc:.2%}")
    plt.tight_layout()
    plt.savefig(save_dir / f"{split_name}_confusion_matrix.png")
    plt.close()


def _save_scatter_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
    save_dir: Path,
) -> None:
    y_true = np.asarray(y_true).astype(float).reshape(-1)
    y_pred = np.asarray(y_pred).astype(float).reshape(-1)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[finite]
    y_pred = y_pred[finite]
    if y_true.size == 0 or y_pred.size == 0:
        return

    if y_true.size >= 2:
        r2 = r2_score(y_true, y_pred)
    else:
        r2 = float("nan")
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.6, label="Data points")

    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="1:1 Line")

    plt.xlabel("Observed (y_true)")
    plt.ylabel("Predicted (y_pred)")
    plt.title(f"Observed vs Predicted\n$R^2$={r2:.3f}, RMSE={rmse:.3f}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_dir / f"{split_name}_scatter_plot.png")
    plt.close()


def save_eval_plots(
    task_type: str,
    labels: np.ndarray,
    preds: np.ndarray,
    valid_mask: np.ndarray,
    split_name: str,
    save_dir: Path,
) -> None:
    """Save eval plots in legacy style.

    - classification: confusion matrix png
    - regression/hurdle: observed-vs-predicted scatter png
    """
    task = str(task_type).lower()
    labels_arr = np.asarray(labels).reshape(-1)
    preds_arr = np.asarray(preds).reshape(-1)
    if labels_arr.size == 0 or preds_arr.size == 0:
        return
    n = min(labels_arr.size, preds_arr.size)
    labels_arr = labels_arr[:n]
    preds_arr = preds_arr[:n]
    valid = _to_bool_mask(valid_mask, n)

    y_true = labels_arr[valid]
    y_pred = preds_arr[valid]
    if y_true.size == 0 or y_pred.size == 0:
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    if task == "classification":
        # Keep legacy one-based class labels in the plotted matrix.
        _save_confusion_matrix_png(
            y_true.astype(int) + 1, y_pred.astype(int) + 1, split_name, save_dir
        )
    else:
        _save_scatter_png(y_true.astype(float), y_pred.astype(float), split_name, save_dir)
