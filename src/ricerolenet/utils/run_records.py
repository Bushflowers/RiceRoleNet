"""Run 级结构化记录工具。

本模块只负责两件事：
1. 用稳定列名把训练/验证摘要写入 CSV/JSONL；
2. 把任务指标整理成适合后处理的扁平字典。

这里不参与任何模型语义判断，目的是让 train.py / eval.py
始终输出固定结构、可直接被 pandas/Excel 读取的运行记录。
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np


STRUCTURED_LOSS_FIELDS = [
    "loss_main",
    "loss_station_prior_reg",
    "loss_station_quality_reg",
    "loss_quality_aux",
    "loss_g_aux",
    "loss_residual_reg",
    "loss_context_aux",
    "loss_visual_refinement_aux",
    "loss_base_aux",
    "loss_sat_retention",
    "loss_img_retention",
    "loss_total",
]

STRUCTURED_DIAG_FIELDS = [
    "sat_core_norm",
    "sat_exec_norm",
    "sat_refined_norm",
    "img_core_norm",
    "img_core_ctx_norm",
    "img_exec_norm",
    "station_core_norm",
    "station_pred_ctx_norm",
    "sat_exec_delta_norm",
    "sat_refined_delta_norm",
    "img_exec_delta_norm",
    "img_core_ctx_delta_norm",
    "base_abs_mean",
    "residual_raw_abs_mean",
    "residual_abs_mean",
    "residual_to_base_ratio",
    "residual_global_scale_mean",
    "residual_local_scale_mean",
    "residual_scale_mean",
    "residual_scale_std",
    "station_memory_attn_mean",
    "station_memory_attn_max",
    "station_memory_delta_norm",
    "trend_memory_usage",
    "quality_memory_usage",
    "static_quality_gate_mean",
    "learned_quality_gate_mean",
    "final_quality_gate_mean",
    "station_pred_gate_mean",
    "station_pred_gate_max",
    "station_quality_gate_mean",
    "station_quality_gate_max",
    "station_quality_energy_mean",
    "g_confidence_mean",
    "g_valid_ratio_mean",
    "g_quality_mean",
    "g_recency_mean",
    "g_last_delta_norm_mean",
    "sat_refine_gate_img_mean",
    "sat_refine_gate_img_max",
    "sat_refine_gate_station_trend_mean",
    "sat_refine_gate_station_trend_max",
    "sat_refine_gate_station_quality_mean",
    "sat_refine_gate_station_quality_max",
    "quality_aux_loss",
    "extreme_low_threshold",
    "extreme_high_threshold",
    "extreme_low_frac",
    "extreme_high_frac",
    "extreme_loss_weight_mean",
    "extreme_loss_weight_max",
    "residual_reg_tail_factor_low",
    "residual_reg_tail_factor_high",
    "residual_reg_effective_mean",
    "residual_reg_effective_tail_mean",
    "tail_local_scale_aux_loss",
    "tail_local_scale_aux_low_loss",
    "tail_local_scale_aux_high_loss",
    "tail_local_scale_mean",
    "tail_low_local_scale_mean",
    "tail_high_local_scale_mean",
    "mid_local_scale_mean",
    "tail_low_count",
    "tail_high_count",
    "tail_underpred_penalty_loss",
    "tail_underpred_penalty_weight_eff",
    "tail_underpred_frac",
    "tail_underpred_threshold",
    "tail_underpred_threshold_mode",
    "tail_underpred_mean_gap",
    "station_trend_aux_loss",
    "station_memory_usage_reg_loss",
    "g_aux_loss",
    "trend_memory_usage_sample_mean",
    "quality_memory_usage_sample_mean",
    "hurdle_base_zero_loss",
    "hurdle_base_pos_loss",
    "hurdle_final_zero_loss",
    "hurdle_final_pos_loss",
    "hurdle_resid_pos_loss",
    "hurdle_resid_pos_zero_mean_penalty",
]

SCHEDULE_STATE_FIELDS = [
    "effective_residual_reg_weight",
    "effective_station_quality_aux_weight",
    "effective_station_quality_reg_weight",
    "image_backbone_lr",
    "station_backbone_lr",
    "image_backbone_frozen",
    "station_backbone_frozen",
]

TASK_METRIC_FIELDS = [
    "r2",
    "rmse",
    "mae",
    "acc",
    "f1",
    "auc",
    "macro_f1",
    "macro_f1_present",
    "macro_f1_all",
    "stage_mae",
    "far_error_rate_k",
    "kappa",
]

VIEW_METRIC_FIELDS = [
    "sample_r2",
    "sample_rmse",
    "sample_mae",
    "sample_acc",
    "sample_f1",
    "sample_auc",
    "sample_macro_f1",
    "sample_macro_f1_present",
    "sample_macro_f1_all",
    "sample_stage_mae",
    "sample_far_error_rate_k",
    "sample_kappa",
    "group_r2",
    "group_rmse",
    "group_mae",
    "group_acc",
    "group_macro_f1",
    "group_macro_f1_present",
    "group_macro_f1_all",
    "group_kappa",
    "group_expected_r2",
    "group_expected_rmse",
    "group_expected_mae",
]

TRAIN_WINDOW_FIELDS = [
    "epoch",
    "global_step",
    "step_in_epoch",
    "lr",
    *SCHEDULE_STATE_FIELDS,
    "batch_time",
    "data_time",
    *STRUCTURED_LOSS_FIELDS,
    *STRUCTURED_DIAG_FIELDS,
    "grad_norm",
    "best_metric_so_far",
    "best_epoch_so_far",
]

EPOCH_TRAIN_FIELDS = [
    "epoch",
    "lr",
    "primary_view",
    *SCHEDULE_STATE_FIELDS,
    "epoch_time",
    "best_epoch_so_far",
    "best_metric_so_far",
    *[f"train_{name}" for name in STRUCTURED_LOSS_FIELDS],
    *[f"train_{name}" for name in STRUCTURED_DIAG_FIELDS if name != "quality_aux_loss"],
    *[f"train_{name}" for name in TASK_METRIC_FIELDS],
    *[f"train_{name}" for name in VIEW_METRIC_FIELDS],
]

EPOCH_VAL_FIELDS = [
    "epoch",
    "primary_view",
    *SCHEDULE_STATE_FIELDS,
    "best_epoch",
    "is_best",
    "metric_name",
    "metric_value",
    *[f"val_{name}" for name in STRUCTURED_LOSS_FIELDS],
    *[f"val_{name}" for name in STRUCTURED_DIAG_FIELDS if name != "quality_aux_loss"],
    *[f"val_{name}" for name in TASK_METRIC_FIELDS],
    *[f"val_{name}" for name in VIEW_METRIC_FIELDS],
]


def _stable_scalar(value: Any) -> Any:
    """把任意标量稳定转换成适合 CSV/JSONL 的值。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        scalar = float(value)
        return scalar if math.isfinite(scalar) else ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def append_csv_row(path: Path, fieldnames: Sequence[str], row: Mapping[str, Any]) -> None:
    """以固定列顺序追加一行 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    normalized = {name: _stable_scalar(row.get(name, "")) for name in fieldnames}
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        if not file_exists:
            writer.writeheader()
        writer.writerow(normalized)


def append_jsonl_row(path: Path, row: Mapping[str, Any]) -> None:
    """追加一行 JSONL，便于脚本流式读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = {str(key): _stable_scalar(value) for key, value in row.items()}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(normalized, ensure_ascii=False) + "\n")


def maybe_append_record(
    *,
    csv_path: Path,
    fieldnames: Sequence[str],
    row: Mapping[str, Any],
    save_csv: bool,
    jsonl_path: Path | None = None,
    save_jsonl: bool = False,
) -> None:
    """按配置把同一条记录同时写入 CSV / JSONL。"""
    if save_csv:
        append_csv_row(csv_path, fieldnames, row)
    if save_jsonl and jsonl_path is not None:
        append_jsonl_row(jsonl_path, row)


def prefix_summary(summary: Mapping[str, Any], prefix: str, keys: Iterable[str]) -> Dict[str, Any]:
    """给一组扁平摘要字段统一加前缀。"""
    return {f"{prefix}_{key}": _stable_scalar(summary.get(key, 0.0)) for key in keys}


def extract_task_metric_row(
    task_type: str, metrics: Mapping[str, Any], prefix: str
) -> Dict[str, Any]:
    """把任务指标拉平成稳定字段。

    说明：
    - 分类任务额外把 `macro_f1_present` 同步映射到 `{prefix}_f1`，
      便于后续跨任务比较时统一读取 `*_f1`。
    - 不适用字段统一留空，不在这里抛异常。
    """
    metrics = dict(metrics or {})
    row: Dict[str, Any] = {}
    for name in TASK_METRIC_FIELDS:
        value = metrics.get(name)
        if name == "f1" and str(task_type).lower() == "classification":
            value = metrics.get("macro_f1_present", metrics.get("macro_f1"))
        row[f"{prefix}_{name}"] = _stable_scalar(value)
    for name in VIEW_METRIC_FIELDS:
        row[f"{prefix}_{name}"] = _stable_scalar(metrics.get(name))
    return row


def stable_mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    """对窗口内的同名标量做稳健平均。"""
    values = []
    for row in rows:
        value = row.get(key)
        if value is None or value == "":
            continue
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(scalar):
            values.append(scalar)
    if not values:
        return 0.0
    return float(np.mean(values))
