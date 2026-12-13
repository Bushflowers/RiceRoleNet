"""Training entrypoint for strong multimodal model."""

import argparse
import contextlib
import copy
import functools
import gc
import json
import logging
import math
import random
import subprocess
import sys
import threading
import time
from collections import deque, OrderedDict
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List, Mapping

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler
from rich.console import Console, Group
from rich.live import Live
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from .constants import DEFAULT_CSV_PATH
from .data.load_csv import load_csv
from .data.feature_build import build_features
from .data.sequence_dataset import RiceSequenceDataset
from .data.preprocess import Preprocessor
from .data.station_index import StationImageIndex
from .models.ricerolenet import RiceRoleNet
from .utils.seed import seed_everything
from .utils.logging import setup_logger
from .utils.io import load_yaml, save_yaml, merge_dicts, save_json, load_json
from .utils.run_records import (
    EPOCH_TRAIN_FIELDS,
    EPOCH_VAL_FIELDS,
    SCHEDULE_STATE_FIELDS,
    STRUCTURED_DIAG_FIELDS,
    STRUCTURED_LOSS_FIELDS,
    TASK_METRIC_FIELDS,
    VIEW_METRIC_FIELDS,
    TRAIN_WINDOW_FIELDS,
    extract_task_metric_row,
    maybe_append_record,
    prefix_summary,
    stable_mean,
)
from .utils.splits import (
    apply_group_base_view,
    collapse_df_by_sample_unit,
    create_or_load_balanced_split_manifest,
    create_or_load_split_manifest,
)
from .utils.group_batching import (
    GroupCoherentBatchSampler,
    WeightedGroupBatchSampler,
    validate_group_complete_batch,
)
from .utils.paths import project_root
from .utils.classification_labels import validate_classification_label_series
from .utils.protocol_weighting import (
    build_quantile_tail_profile,
    compute_quantile_tail_weights,
)
from .utils.branch_control import (
    build_branch_optimizer_plan,
    branch_group_name,
    collect_branch_parameters,
    compute_branch_schedule_state,
    normalize_freeze_schedule_cfg,
    normalize_pretrained_init_cfg,
)
from .utils.branch_pretrained import apply_pretrained_branch_initialization
from .utils.mixed_eval import (
    accumulate_prediction_state,
    collect_predictions as collect_shared_predictions,
    finalize_predictions,
    init_prediction_state,
    metric_value_from_key,
)
from .utils.supervision import (
    build_supervision_runtime_view,
    normalize_supervision_cfg,
    resolve_primary_val_metric_key,
    resolve_effective_loader_unit,
    supervision_framework,
)
from .utils.station_observed_only import (
    apply_station_observed_filter_to_split,
    apply_station_quality_tier_exclude_to_split,
    G_ONLY_HARD_EXCLUDE_CATEGORIES,
    normalize_station_domain_cfg,
    validate_station_domain_columns,
)
from .utils.station_role import (
    normalize_modalities,
    station_role_from_cfg,
    attach_station_role,
    assert_model_contract,
    assert_outputs_contract,
)


def _project_root() -> Path:
    return project_root(Path(__file__))


def _log_optional(logger, level: str, message: str, *args) -> None:
    """????? logger ?????? print ????"""

    target = logger if logger is not None else logging.getLogger("ricerolenet.fallback")
    getattr(target, level)(message, *args)


def _station_tier_category_from_codes(
    availability_code: Any,
    observed_code: Any,
    tier_code: Any,
) -> str:
    try:
        availability = int(availability_code)
    except (TypeError, ValueError):
        availability = -1
    try:
        observed = int(observed_code)
    except (TypeError, ValueError):
        observed = -1
    try:
        tier = int(tier_code)
    except (TypeError, ValueError):
        tier = -1

    if availability == 0:
        return "no_dir"
    if availability == 1:
        return "no_image_in_window"
    if observed == 0:
        return "low_observed"
    if observed == 1:
        return "usable_observed"
    if observed == 2:
        return "healthy_observed"
    if tier == 0:
        return "low"
    if tier == 1:
        return "usable"
    if tier == 2:
        return "healthy"
    return "unknown"


def _safe_regression_triplet(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true_f = np.asarray(y_true, dtype=float)
    y_pred_f = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true_f) & np.isfinite(y_pred_f)
    if not bool(valid.any()):
        return {"r2": float("nan"), "rmse": float("nan"), "mae": float("nan")}
    yt = y_true_f[valid]
    yp = y_pred_f[valid]
    diff = yp - yt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    if yt.size < 2:
        r2 = float("nan")
    else:
        sst = float(np.sum(np.square(yt - float(np.mean(yt)))))
        if not np.isfinite(sst) or sst <= 1e-12:
            r2 = float("nan")
        else:
            ssr = float(np.sum(np.square(diff)))
            r2 = float(1.0 - ssr / sst)
    return {"r2": r2, "rmse": rmse, "mae": mae}


def _log_station_tier_monitoring_file_only(
    logger: logging.Logger,
    split_name: str,
    task_type: str,
    raw_payload: Optional[Dict[str, Any]],
) -> None:
    if logger is None or not isinstance(raw_payload, dict):
        return
    frame = raw_payload.get("prediction_frame")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return
    if "y_true" not in frame.columns or "y_pred" not in frame.columns:
        return
    if (
        "station_availability_code" not in frame.columns
        and "station_quality_observed_code" not in frame.columns
        and "station_quality_tier_code" not in frame.columns
    ):
        return

    availability = (
        frame["station_availability_code"]
        if "station_availability_code" in frame.columns
        else pd.Series([-1] * len(frame), index=frame.index, dtype="int64")
    )
    observed = (
        frame["station_quality_observed_code"]
        if "station_quality_observed_code" in frame.columns
        else pd.Series([-1] * len(frame), index=frame.index, dtype="int64")
    )
    tier = (
        frame["station_quality_tier_code"]
        if "station_quality_tier_code" in frame.columns
        else pd.Series([-1] * len(frame), index=frame.index, dtype="int64")
    )
    categories = pd.Series(
        [
            _station_tier_category_from_codes(a, o, t)
            for a, o, t in zip(availability.tolist(), observed.tolist(), tier.tolist())
        ],
        index=frame.index,
        dtype="object",
    )
    frame_local = frame.copy()
    frame_local["station_tier_category"] = categories

    logger.info(
        "[TierMonitor][%s] total=%d categories=%s",
        split_name,
        int(len(frame_local)),
        {
            str(k): int(v)
            for k, v in frame_local["station_tier_category"]
            .value_counts(dropna=False)
            .sort_index()
            .items()
        },
    )

    task_type_norm = str(task_type).strip().lower()
    for category, group in frame_local.groupby("station_tier_category", sort=True):
        n = int(len(group))
        if n <= 0:
            continue
        if task_type_norm in {"regression", "hurdle"}:
            metric_triplet = _safe_regression_triplet(
                group["y_true"].to_numpy(copy=False),
                group["y_pred"].to_numpy(copy=False),
            )
            logger.info(
                "[TierMonitor][%s] category=%s n=%d r2=%s rmse=%s mae=%s",
                split_name,
                str(category),
                n,
                _format_float(metric_triplet["r2"], default="n/a"),
                _format_float(metric_triplet["rmse"], default="n/a"),
                _format_float(metric_triplet["mae"], default="n/a"),
            )
        elif task_type_norm == "classification":
            y_true = group["y_true"].to_numpy(copy=False)
            y_pred = group["y_pred"].to_numpy(copy=False)
            valid = np.isfinite(y_true) & np.isfinite(y_pred)
            acc = (
                float(np.mean(y_true[valid] == y_pred[valid]))
                if bool(valid.any())
                else float("nan")
            )
            logger.info(
                "[TierMonitor][%s] category=%s n=%d acc=%s",
                split_name,
                str(category),
                n,
                _format_float(acc, default="n/a"),
            )


def _resolve_amp_dtype(value: Any) -> Optional[torch.dtype]:
    text = str(value or "bf16").strip().lower()
    if text in {"", "none", "off", "disabled", "false"}:
        return None
    if text in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if text in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype: {value}")


def _resolve_performance_runtime(
    cfg: Dict[str, Any],
    *,
    device: torch.device,
) -> Dict[str, Any]:
    training_cfg = cfg.get("training", {}) or {}
    perf_cfg = training_cfg.get("performance", {}) or {}
    cuda_enabled = device.type == "cuda"
    amp_requested = bool(perf_cfg.get("amp", False))
    amp_dtype = _resolve_amp_dtype(perf_cfg.get("amp_dtype", "bf16"))
    amp_enabled = bool(cuda_enabled and amp_requested and amp_dtype is not None)
    if amp_enabled and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        amp_enabled = False
        amp_dtype = None
    float32_matmul_precision = str(perf_cfg.get("float32_matmul_precision", "high")).strip().lower()
    if float32_matmul_precision not in {"highest", "high", "medium"}:
        float32_matmul_precision = "high"
    return {
        "amp_enabled": amp_enabled,
        "amp_dtype": amp_dtype,
        "amp_dtype_name": (
            "bf16"
            if amp_dtype == torch.bfloat16
            else "fp16"
            if amp_dtype == torch.float16
            else "off"
        ),
        "grad_scaler_enabled": bool(cuda_enabled and amp_enabled and amp_dtype == torch.float16),
        "allow_tf32": bool(cuda_enabled and perf_cfg.get("allow_tf32", True)),
        "cudnn_benchmark": bool(cuda_enabled and perf_cfg.get("cudnn_benchmark", False)),
        "channels_last": bool(cuda_enabled and perf_cfg.get("channels_last", False)),
        "float32_matmul_precision": float32_matmul_precision,
    }


def _apply_performance_runtime(runtime: Dict[str, Any]) -> None:
    try:
        torch.set_float32_matmul_precision(runtime["float32_matmul_precision"])
    except (AttributeError, RuntimeError):
        pass
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(runtime["allow_tf32"])
    torch.backends.cudnn.benchmark = bool(runtime["cudnn_benchmark"])


def _autocast_context(
    runtime: Dict[str, Any],
    *,
    device: torch.device,
):
    if not runtime.get("amp_enabled", False):
        return contextlib.nullcontext()
    amp_dtype = runtime.get("amp_dtype")
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def _configure_model_performance(model: nn.Module, runtime: Dict[str, Any]) -> None:
    channels_last = bool(runtime.get("channels_last", False))
    for backbone_name in ("image_backbone", "station_backbone"):
        backbone = getattr(model, backbone_name, None)
        if backbone is not None and hasattr(backbone, "set_channels_last"):
            backbone.set_channels_last(channels_last)


# ===== 训练过程监控阈值（写死常量，避免配置膨胀） =====
# UNDERDISP：预测幅度偏窄（std_pred/std_true 过小）
UNDERDISP_RATIO = 0.60
UNDERDISP_PATIENCE = 3
# COLLAPSE：预测接近塌缩（std_ratio 极小）
COLLAPSE_RATIO = 0.05
COLLAPSE_PATIENCE = 5


STRUCTURED_LOSS_OUTPUT_TO_LOG = {
    "main_task_loss": "loss_main",
    "station_prior_reg_loss": "loss_station_prior_reg",
    "station_quality_reg_loss": "loss_station_quality_reg",
    "quality_aux_loss": "loss_quality_aux",
    "station_availability_aux_loss": "loss_station_availability_aux",
    "g_aux_loss": "loss_g_aux",
    "residual_reg_loss": "loss_residual_reg",
    "context_aux_loss": "loss_context_aux",
    "visual_refinement_aux_loss": "loss_visual_refinement_aux",
    # legacy alias（兼容旧日志解析）
    "base_aux_loss": "loss_base_aux",
    "sat_retention_loss": "loss_sat_retention",
    "img_retention_loss": "loss_img_retention",
    "loss_total": "loss_total",
}

STRUCTURED_DIAG_OUTPUT_TO_LOG = {
    "sat_core_norm": "sat_core_norm",
    "sat_exec_norm": "sat_exec_norm",
    "sat_refined_norm": "sat_refined_norm",
    "img_core_norm": "img_core_norm",
    "img_core_ctx_norm": "img_core_ctx_norm",
    "img_exec_norm": "img_exec_norm",
    "station_core_norm": "station_core_norm",
    "station_pred_ctx_norm": "station_pred_ctx_norm",
    "sat_exec_delta_norm": "sat_exec_delta_norm",
    "sat_refined_delta_norm": "sat_refined_delta_norm",
    "img_exec_delta_norm": "img_exec_delta_norm",
    "img_core_ctx_delta_norm": "img_core_ctx_delta_norm",
    "base_abs_mean": "base_abs_mean",
    "residual_raw_abs_mean": "residual_raw_abs_mean",
    "residual_abs_mean": "residual_abs_mean",
    "residual_to_base_ratio": "residual_to_base_ratio",
    "residual_global_scale_mean": "residual_global_scale_mean",
    "residual_local_scale_mean": "residual_local_scale_mean",
    "residual_scale_mean": "residual_scale_mean",
    "residual_scale_std": "residual_scale_std",
    "station_memory_attn_mean": "station_memory_attn_mean",
    "station_memory_attn_max": "station_memory_attn_max",
    "station_memory_delta_norm": "station_memory_delta_norm",
    "trend_memory_usage": "trend_memory_usage",
    "quality_memory_usage": "quality_memory_usage",
    "static_quality_gate_mean": "static_quality_gate_mean",
    "learned_quality_gate_mean": "learned_quality_gate_mean",
    "final_quality_gate_mean": "final_quality_gate_mean",
    "station_pred_gate_mean": "station_pred_gate_mean",
    "station_pred_gate_max": "station_pred_gate_max",
    "station_quality_gate_mean": "station_quality_gate_mean",
    "station_quality_gate_max": "station_quality_gate_max",
    "station_quality_energy_mean": "station_quality_energy_mean",
    "g_confidence": "g_confidence_mean",
    "g_valid_ratio": "g_valid_ratio_mean",
    "g_quality_mean": "g_quality_mean",
    "g_recency_mean": "g_recency_mean",
    "g_last_delta_norm": "g_last_delta_norm_mean",
    "sat_refine_gate_img_mean": "sat_refine_gate_img_mean",
    "sat_refine_gate_img_max": "sat_refine_gate_img_max",
    "sat_refine_gate_station_trend_mean": "sat_refine_gate_station_trend_mean",
    "sat_refine_gate_station_trend_max": "sat_refine_gate_station_trend_max",
    "sat_refine_gate_station_quality_mean": "sat_refine_gate_station_quality_mean",
    "sat_refine_gate_station_quality_max": "sat_refine_gate_station_quality_max",
    "quality_aux_loss": "quality_aux_loss",
    "extreme_low_threshold": "extreme_low_threshold",
    "extreme_high_threshold": "extreme_high_threshold",
    "extreme_low_frac": "extreme_low_frac",
    "extreme_high_frac": "extreme_high_frac",
    "extreme_loss_weight_mean": "extreme_loss_weight_mean",
    "extreme_loss_weight_max": "extreme_loss_weight_max",
    "residual_reg_tail_factor_low": "residual_reg_tail_factor_low",
    "residual_reg_tail_factor_high": "residual_reg_tail_factor_high",
    "residual_reg_effective_mean": "residual_reg_effective_mean",
    "residual_reg_effective_tail_mean": "residual_reg_effective_tail_mean",
    "tail_local_scale_aux_loss": "tail_local_scale_aux_loss",
    "tail_local_scale_aux_low_loss": "tail_local_scale_aux_low_loss",
    "tail_local_scale_aux_high_loss": "tail_local_scale_aux_high_loss",
    "tail_local_scale_mean": "tail_local_scale_mean",
    "tail_low_local_scale_mean": "tail_low_local_scale_mean",
    "tail_high_local_scale_mean": "tail_high_local_scale_mean",
    "mid_local_scale_mean": "mid_local_scale_mean",
    "tail_low_count": "tail_low_count",
    "tail_high_count": "tail_high_count",
    "tail_underpred_penalty_loss": "tail_underpred_penalty_loss",
    "tail_underpred_penalty_weight_eff": "tail_underpred_penalty_weight_eff",
    "tail_underpred_frac": "tail_underpred_frac",
    "tail_underpred_threshold": "tail_underpred_threshold",
    "tail_underpred_threshold_mode": "tail_underpred_threshold_mode",
    "tail_underpred_mean_gap": "tail_underpred_mean_gap",
    "station_trend_aux_loss": "station_trend_aux_loss",
    "station_memory_usage_reg_loss": "station_memory_usage_reg_loss",
    "g_aux_loss": "g_aux_loss",
    "trend_memory_usage_sample_mean": "trend_memory_usage_sample_mean",
    "quality_memory_usage_sample_mean": "quality_memory_usage_sample_mean",
    "hurdle_base_zero_loss": "hurdle_base_zero_loss",
    "hurdle_base_pos_loss": "hurdle_base_pos_loss",
    "hurdle_final_zero_loss": "hurdle_final_zero_loss",
    "hurdle_final_pos_loss": "hurdle_final_pos_loss",
    "hurdle_resid_pos_loss": "hurdle_resid_pos_loss",
    "hurdle_resid_pos_zero_mean_penalty": "hurdle_resid_pos_zero_mean_penalty",
}

STRUCTURED_LOSS_LOG_KEYS = list(STRUCTURED_LOSS_FIELDS)
# ?????????????????????????????????
STRUCTURED_DIAG_LOG_KEYS = [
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
    "sat_refine_gate_img_mean",
    "sat_refine_gate_station_trend_mean",
    "sat_refine_gate_station_quality_mean",
    "quality_aux_loss",
    "hurdle_base_zero_loss",
    "hurdle_base_pos_loss",
    "hurdle_final_zero_loss",
    "hurdle_final_pos_loss",
    "hurdle_resid_pos_loss",
    "hurdle_resid_pos_zero_mean_penalty",
    "supervision_residual_available_count",
    "supervision_mixed_sample_count",
]


def _seed_worker(worker_id: int, base_seed: int) -> None:
    """DataLoader worker 统一播种（random/numpy/torch），确保增强可复现。"""
    seed = int(base_seed) + int(worker_id)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_loader_runtime(
    training_cfg: Dict[str, Any],
    *,
    for_eval: bool = False,
) -> Dict[str, Any]:
    loader_cfg = training_cfg.get("dataloader", {}) or {}
    train_num_workers = max(int(training_cfg.get("num_workers", 0)), 0)

    if for_eval:
        eval_num_workers_cfg = loader_cfg.get("eval_num_workers")
        if eval_num_workers_cfg is None:
            # Eval throughput is not the bottleneck here; default to single-process
            # loading to avoid Windows worker hangs in auto val/test subprocesses.
            num_workers = 0
        else:
            num_workers = max(int(eval_num_workers_cfg), 0)
        pin_memory = bool(
            loader_cfg.get(
                "eval_pin_memory", loader_cfg.get("pin_memory", torch.cuda.is_available())
            )
        )
        persistent_workers = (
            bool(
                loader_cfg.get(
                    "eval_persistent_workers",
                    loader_cfg.get("persistent_workers", num_workers > 0),
                )
            )
            if num_workers > 0
            else False
        )
        prefetch_factor_cfg = loader_cfg.get(
            "eval_prefetch_factor",
            loader_cfg.get("prefetch_factor", 2),
        )
    else:
        num_workers = train_num_workers
        pin_memory = bool(loader_cfg.get("pin_memory", torch.cuda.is_available()))
        persistent_workers = (
            bool(loader_cfg.get("persistent_workers", num_workers > 0))
            if num_workers > 0
            else False
        )
        prefetch_factor_cfg = loader_cfg.get("prefetch_factor", 2)

    prefetch_factor = None
    if num_workers > 0 and prefetch_factor_cfg is not None:
        prefetch_factor = max(int(prefetch_factor_cfg), 1)

    return {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
        "prefetch_factor": prefetch_factor,
    }


def _build_loader_common_kwargs(
    *,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: Optional[int],
    base_seed: int,
) -> Dict[str, Any]:
    worker_init_fn = (
        functools.partial(_seed_worker, base_seed=base_seed) if num_workers > 0 else None
    )
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": worker_init_fn,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor
    return kwargs


def _shutdown_loader_workers(loader: Optional[DataLoader]) -> None:
    """Best-effort shutdown for persistent DataLoader workers in current process."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is None:
        return
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        shutdown()
    try:
        setattr(loader, "_iterator", None)
    except Exception:
        pass


def _run_eval_subprocess(
    *,
    run_dir: Path,
    split: str,
    ckpt: str,
    logger=None,
    csv_path: Optional[str] = None,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "ricerolenet.eval",
        "--run_dir",
        str(run_dir),
        "--split",
        str(split),
        "--ckpt",
        str(ckpt),
    ]
    if csv_path:
        cmd.extend(["--csv_path", str(csv_path)])
    _log_optional(
        logger, "info", "[AutoEval] launching subprocess: %s", subprocess.list2cmdline(cmd)
    )
    subprocess.run(cmd, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description="RiceRoleNet train")
    parser.add_argument("--task", default=None, help="task config YAML path")
    parser.add_argument("--config", default=None, help="alias for --task")
    parser.add_argument(
        "--base_config",
        default=None,
        help="override base config YAML path (defaults to configs/base.yaml)",
    )
    parser.add_argument("--csv_path", default=None, help="override CSV path")
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs")
    return parser.parse_args()


def _resolve_config(
    task_path: Path, csv_path_override: str, base_config_override: Optional[str]
) -> Dict[str, Any]:
    if base_config_override:
        base_path = Path(base_config_override)
        if not base_path.is_absolute():
            # Prefer paths relative to current working directory when provided,
            # but fall back to resolving under project root for convenience.
            if not base_path.exists():
                base_path = _project_root() / base_path
    else:
        base_path = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
    base_cfg = load_yaml(base_path)
    task_cfg = load_yaml(task_path)
    cfg = merge_dicts(base_cfg, task_cfg)
    if csv_path_override:
        cfg["csv_path"] = csv_path_override
    if not cfg.get("csv_path"):
        cfg["csv_path"] = DEFAULT_CSV_PATH
    # Split selection is config-driven. Do not override task-specific split manifests here.
    return normalize_supervision_cfg(cfg)


def _resolve_modalities(cfg: Dict[str, Any]) -> Dict[str, bool]:
    return normalize_modalities(cfg.get("modalities", {}))


def _check_required_columns(df: pd.DataFrame) -> None:
    required = ["sample_id", "plot_key", "site_code", "obs_date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def _filter_df_for_task_before_split(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    task_type = str(cfg.get("task_type", "")).lower()
    if task_type != "classification":
        return df

    label_col = cfg.get("label_col")
    if not label_col:
        raise KeyError("Task missing label_col")
    if label_col not in df.columns:
        raise KeyError(f"Missing label column: {label_col}")

    # 分类任务先移除缺失标签，避免 split 与 Dataset 处理不一致
    filtered = df[~df[label_col].isna()].copy()
    validate_classification_label_series(
        filtered[label_col],
        sample_ids=filtered["sample_id"].astype(str).tolist(),
    )
    return filtered


def _split_df(
    df: pd.DataFrame, manifest: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["sample_id"].isin(manifest["train_ids"])].copy()
    val_df = df[df["sample_id"].isin(manifest["val_ids"])].copy()
    test_df = df[df["sample_id"].isin(manifest["test_ids"])].copy()
    return train_df, val_df, test_df


def _resolve_data_path(path_str: str, csv_path: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    csv_dir = Path(csv_path).parent
    candidate = csv_dir / path
    if candidate.exists():
        return candidate
    project_root = _project_root()
    candidate = project_root / path
    if candidate.exists():
        return candidate
    return project_root.parent / path


def _extract_model_state_dict_from_payload(payload: Any) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        model_state = payload.get("model")
        if isinstance(model_state, dict):
            return {str(k): v for k, v in model_state.items() if torch.is_tensor(v)}
        state_dict = payload.get("state_dict")
        if isinstance(state_dict, dict):
            return {str(k): v for k, v in state_dict.items() if torch.is_tensor(v)}
        return {str(k): v for k, v in payload.items() if torch.is_tensor(v)}
    raise TypeError("Unsupported checkpoint payload: expected dict/model/state_dict")


def _apply_station_legacy_warmstart(
    model: RiceRoleNet,
    cfg: Dict[str, Any],
    *,
    logger: logging.Logger,
) -> Dict[str, Any]:
    training_cfg = cfg.get("training", {}) or {}
    warm_cfg = dict(training_cfg.get("station_legacy_warmstart", {}) or {})
    result: Dict[str, Any] = {
        "enabled": bool(warm_cfg.get("enabled", False)),
        "status": "disabled",
        "checkpoint_path": None,
        "loaded_key_count": 0,
        "loaded_parameter_count": 0,
        "eligible_source_key_count": 0,
        "hit_rate": 0.0,
        "strict": bool(warm_cfg.get("strict", False)),
        "min_match_ratio": float(max(warm_cfg.get("min_match_ratio", 0.0), 0.0)),
        "mapped_head_keys": 0,
        "skipped_missing_count": 0,
        "skipped_shape_count": 0,
        "loaded_key_examples": [],
        "mapped_examples": [],
    }
    if not result["enabled"]:
        return result

    ckpt_raw = str(warm_cfg.get("checkpoint_path", "") or "").strip()
    if not ckpt_raw:
        result["status"] = "missing_checkpoint_path"
        if result["strict"]:
            raise RuntimeError(
                "training.station_legacy_warmstart.enabled=true but checkpoint_path is empty."
            )
        logger.warning(
            "[StationWarmstart] enabled=true but checkpoint_path is empty; fallback=random_init"
        )
        return result

    ckpt_path = _resolve_data_path(ckpt_raw, cfg.get("csv_path", ""))
    result["checkpoint_path"] = str(ckpt_path)
    if not ckpt_path.exists():
        result["status"] = "checkpoint_not_found"
        if result["strict"]:
            raise FileNotFoundError(f"Station warmstart checkpoint not found: {ckpt_path}")
        logger.warning(
            "[StationWarmstart] checkpoint not found: %s; fallback=random_init",
            ckpt_path,
        )
        return result

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    source_state = _extract_model_state_dict_from_payload(payload)
    model_state = model.state_dict()

    head_prefix_map = [
        ("unified_head.", "station_main_head."),
        ("station_head.", "station_main_head."),
        ("station_only_head.", "station_main_head."),
        ("g_head.", "station_main_head."),
        ("g_only_head.", "station_main_head."),
    ]
    relevant_prefixes = (
        "station_backbone.",
        "station_proj.",
        "station_time_embed.",
        "station_encoder.",
        "station_quality_encoder.",
        "station_branch_gate.",
        "station_branch_norm.",
        "station_to_context.",
        "station_quality_to_context.",
        "station_prior_",
        "station_missing_context",
        "unified_head.",
        "station_main_head.",
        "station_head.",
        "station_only_head.",
        "g_head.",
        "g_only_head.",
    )

    def _is_relevant_key(key: str) -> bool:
        return key.startswith(relevant_prefixes)

    selected: Dict[str, torch.Tensor] = {}
    mapped_examples: List[Dict[str, str]] = []
    skipped_missing = 0
    skipped_shape = 0
    mapped_head_keys = 0
    eligible_source_keys = 0

    for src_key, src_tensor in source_state.items():
        if not _is_relevant_key(src_key):
            continue
        eligible_source_keys += 1
        target_key = src_key if src_key in model_state else None
        mapped = False
        if target_key is None:
            for src_prefix, dst_prefix in head_prefix_map:
                if not src_key.startswith(src_prefix):
                    continue
                candidate = dst_prefix + src_key[len(src_prefix) :]
                if candidate in model_state:
                    target_key = candidate
                    mapped = True
                    break
        if target_key is None:
            skipped_missing += 1
            continue
        if tuple(src_tensor.shape) != tuple(model_state[target_key].shape):
            skipped_shape += 1
            continue
        if target_key in selected:
            continue
        selected[target_key] = src_tensor
        if mapped:
            mapped_head_keys += 1
            if len(mapped_examples) < 8:
                mapped_examples.append({"source_key": src_key, "target_key": target_key})

    if selected:
        model.load_state_dict(selected, strict=False)

    loaded_key_count = len(selected)
    loaded_parameter_count = int(sum(model_state[key].numel() for key in selected.keys()))
    hit_rate = (
        float(loaded_key_count) / float(eligible_source_keys) if eligible_source_keys > 0 else 0.0
    )
    result.update(
        {
            "status": "loaded" if loaded_key_count > 0 else "no_compatible_parameters",
            "loaded_key_count": loaded_key_count,
            "loaded_parameter_count": loaded_parameter_count,
            "eligible_source_key_count": int(eligible_source_keys),
            "hit_rate": float(hit_rate),
            "mapped_head_keys": int(mapped_head_keys),
            "skipped_missing_count": int(skipped_missing),
            "skipped_shape_count": int(skipped_shape),
            "loaded_key_examples": list(list(selected.keys())[:8]),
            "mapped_examples": mapped_examples,
        }
    )

    strict_fail = result["strict"] and (
        loaded_key_count <= 0 or hit_rate < float(result["min_match_ratio"])
    )
    if strict_fail:
        raise RuntimeError(
            "Station legacy warmstart strict check failed: "
            f"loaded_key_count={loaded_key_count}, "
            f"hit_rate={hit_rate:.4f}, "
            f"min_match_ratio={float(result['min_match_ratio']):.4f}."
        )

    logger.info(
        "[StationWarmstart] status=%s ckpt=%s loaded_keys=%d eligible_keys=%d hit_rate=%.4f mapped_head=%d skipped_missing=%d skipped_shape=%d strict=%s",
        result["status"],
        result["checkpoint_path"],
        result["loaded_key_count"],
        result["eligible_source_key_count"],
        result["hit_rate"],
        result["mapped_head_keys"],
        result["skipped_missing_count"],
        result["skipped_shape_count"],
        result["strict"],
    )
    return result


def _apply_model_warmstart(
    model: RiceRoleNet,
    cfg: Dict[str, Any],
    *,
    logger: logging.Logger,
) -> Dict[str, Any]:
    training_cfg = cfg.get("training", {}) or {}
    warm_cfg = dict(training_cfg.get("model_warmstart", {}) or {})
    result: Dict[str, Any] = {
        "enabled": bool(warm_cfg.get("enabled", False)),
        "status": "disabled",
        "checkpoint_path": None,
        "loaded_key_count": 0,
        "loaded_parameter_count": 0,
        "eligible_source_key_count": 0,
        "hit_rate": 0.0,
        "strict": bool(warm_cfg.get("strict", False)),
        "min_match_ratio": float(max(warm_cfg.get("min_match_ratio", 0.0), 0.0)),
        "skipped_missing_count": 0,
        "skipped_shape_count": 0,
        "loaded_key_examples": [],
        "skipped_missing_examples": [],
        "skipped_shape_examples": [],
    }
    if not result["enabled"]:
        return result

    ckpt_raw = str(warm_cfg.get("checkpoint_path", "") or "").strip()
    if not ckpt_raw:
        result["status"] = "missing_checkpoint_path"
        if result["strict"]:
            raise RuntimeError(
                "training.model_warmstart.enabled=true but checkpoint_path is empty."
            )
        logger.warning(
            "[ModelWarmstart] enabled=true but checkpoint_path is empty; fallback=current initialization"
        )
        return result

    ckpt_path = _resolve_data_path(ckpt_raw, cfg.get("csv_path", ""))
    result["checkpoint_path"] = str(ckpt_path)
    if not ckpt_path.exists():
        result["status"] = "checkpoint_not_found"
        if result["strict"]:
            raise FileNotFoundError(f"Model warmstart checkpoint not found: {ckpt_path}")
        logger.warning(
            "[ModelWarmstart] checkpoint not found: %s; fallback=current initialization",
            ckpt_path,
        )
        return result

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    source_state = _extract_model_state_dict_from_payload(payload)
    model_state = model.state_dict()

    selected: Dict[str, torch.Tensor] = {}
    skipped_missing: List[str] = []
    skipped_shape: List[Dict[str, Any]] = []
    eligible_source_keys = 0
    for key, src_tensor in source_state.items():
        eligible_source_keys += 1
        if key not in model_state:
            skipped_missing.append(key)
            continue
        if tuple(src_tensor.shape) != tuple(model_state[key].shape):
            skipped_shape.append(
                {
                    "key": key,
                    "checkpoint_shape": tuple(src_tensor.shape),
                    "model_shape": tuple(model_state[key].shape),
                }
            )
            continue
        selected[key] = src_tensor

    if selected:
        model.load_state_dict(selected, strict=False)

    loaded_key_count = len(selected)
    loaded_parameter_count = int(sum(model_state[key].numel() for key in selected.keys()))
    hit_rate = (
        float(loaded_key_count) / float(eligible_source_keys) if eligible_source_keys > 0 else 0.0
    )
    result.update(
        {
            "status": "loaded" if loaded_key_count > 0 else "no_compatible_parameters",
            "loaded_key_count": loaded_key_count,
            "loaded_parameter_count": loaded_parameter_count,
            "eligible_source_key_count": int(eligible_source_keys),
            "hit_rate": float(hit_rate),
            "skipped_missing_count": len(skipped_missing),
            "skipped_shape_count": len(skipped_shape),
            "loaded_key_examples": list(selected.keys())[:8],
            "skipped_missing_examples": skipped_missing[:8],
            "skipped_shape_examples": skipped_shape[:4],
        }
    )

    strict_fail = result["strict"] and (
        loaded_key_count <= 0
        or hit_rate < float(result["min_match_ratio"])
        or result["skipped_shape_count"] > 0
    )
    if strict_fail:
        raise RuntimeError(
            "Model warmstart strict check failed: "
            f"loaded_key_count={loaded_key_count}, "
            f"eligible_source_key_count={eligible_source_keys}, "
            f"hit_rate={hit_rate:.4f}, "
            f"min_match_ratio={float(result['min_match_ratio']):.4f}, "
            f"skipped_shape={result['skipped_shape_count']}."
        )

    logger.info(
        "[ModelWarmstart] status=%s ckpt=%s loaded_keys=%d eligible_keys=%d hit_rate=%.4f skipped_missing=%d skipped_shape=%d strict=%s",
        result["status"],
        result["checkpoint_path"],
        result["loaded_key_count"],
        result["eligible_source_key_count"],
        result["hit_rate"],
        result["skipped_missing_count"],
        result["skipped_shape_count"],
        result["strict"],
    )
    return result


def _extract_unique_group_protocol_arrays(
    train_ds: RiceSequenceDataset,
) -> Dict[str, np.ndarray | List[str]]:
    group_ids = [str(g) for g in list(getattr(train_ds, "group_ids", []) or [])]
    group_targets = np.asarray(getattr(train_ds, "group_target", []), dtype=np.float64)
    group_mask = np.asarray(getattr(train_ds, "group_mask", []), dtype=bool)
    group_sizes = np.asarray(getattr(train_ds, "group_sizes", []), dtype=np.int64)
    group_zero_target = np.asarray(
        getattr(train_ds, "group_zero_target", []),
        dtype=np.float64,
    )
    group_pos_target_log = np.asarray(
        getattr(train_ds, "group_pos_target_log", []),
        dtype=np.float64,
    )
    group_pos_mask = np.asarray(
        getattr(train_ds, "group_pos_mask", []),
        dtype=bool,
    )

    grouped: "OrderedDict[str, Dict[str, float | bool | int]]" = OrderedDict()
    for idx, group_id in enumerate(group_ids):
        if group_id in grouped:
            continue
        target_val = float(group_targets[idx]) if idx < group_targets.shape[0] else float("nan")
        mask_val = bool(group_mask[idx]) if idx < group_mask.shape[0] else False
        size_val = int(group_sizes[idx]) if idx < group_sizes.shape[0] else 1
        zero_target_val = (
            float(group_zero_target[idx]) if idx < group_zero_target.shape[0] else float("nan")
        )
        pos_target_log_val = (
            float(group_pos_target_log[idx])
            if idx < group_pos_target_log.shape[0]
            else float("nan")
        )
        pos_mask_val = bool(group_pos_mask[idx]) if idx < group_pos_mask.shape[0] else False
        grouped[group_id] = {
            "target": target_val,
            "mask": bool(mask_val and np.isfinite(target_val)),
            "size": max(size_val, 1),
            "zero_target": zero_target_val,
            "pos_target_log": pos_target_log_val,
            "pos_mask": bool(pos_mask_val and np.isfinite(pos_target_log_val)),
        }

    unique_ids = list(grouped.keys())
    return {
        "group_ids": unique_ids,
        "group_targets": np.asarray(
            [float(item["target"]) for item in grouped.values()], dtype=np.float64
        ),
        "group_mask": np.asarray([bool(item["mask"]) for item in grouped.values()], dtype=bool),
        "group_sizes": np.asarray([int(item["size"]) for item in grouped.values()], dtype=np.int64),
        "group_zero_target": np.asarray(
            [float(item["zero_target"]) for item in grouped.values()],
            dtype=np.float64,
        ),
        "group_pos_target_log": np.asarray(
            [float(item["pos_target_log"]) for item in grouped.values()],
            dtype=np.float64,
        ),
        "group_pos_mask": np.asarray(
            [bool(item["pos_mask"]) for item in grouped.values()],
            dtype=bool,
        ),
    }


def _extract_unique_group_targets(
    train_ds: RiceSequenceDataset,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    unique = _extract_unique_group_protocol_arrays(train_ds)
    return (
        list(unique["group_ids"]),
        np.asarray(unique["group_targets"], dtype=np.float64),
        np.asarray(unique["group_mask"], dtype=bool),
        np.asarray(unique["group_sizes"], dtype=np.int64),
    )


def _build_group_final_hurdle_resample_weights(
    *,
    unique_targets: np.ndarray,
    unique_mask: np.ndarray,
    num_bins: int,
    min_valid_groups: int,
    weight_power: float,
    tail_boost: float,
    tail_power: float,
    tail_mode: str,
    top_bin_count: int,
    normalize_weights: bool,
    max_weight: float,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    info: Dict[str, Any] = {
        "strategy": "hurdle_group_target",
        "positive_group_balance": 1.0,
        "positive_group_count": 0,
        "zero_group_count": 0,
        "effective_bins": 0,
        "bin_counts": [],
        "bin_weights": [],
    }
    valid = np.isfinite(unique_targets) & unique_mask
    pos_valid = valid & (unique_targets > 0.0)
    zero_valid = valid & ~pos_valid
    pos_count = int(pos_valid.sum())
    zero_count = int(zero_valid.sum())
    info["positive_group_count"] = pos_count
    info["zero_group_count"] = zero_count
    if pos_count <= 0:
        info["reason"] = "no_positive_groups"
        return None, info

    weights = np.zeros(unique_targets.shape[0], dtype=np.float64)
    weights[valid] = 1.0

    if zero_count > 0:
        balance = float(zero_count) / float(max(pos_count, 1))
        balance = float(min(max(balance, 1.0), max(max_weight, 1.0)))
        weights[pos_valid] *= balance
        info["positive_group_balance"] = balance

    positive_values = np.log1p(unique_targets[pos_valid].astype(np.float64, copy=False))
    quantiles = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
    try:
        edges = np.quantile(positive_values, quantiles, method="linear")
    except TypeError:
        edges = np.quantile(positive_values, quantiles, interpolation="linear")
    edges = np.unique(edges)
    if edges.size < 2:
        info["reason"] = "degenerate_group_target_edges"
        return weights, info

    bin_ids = np.digitize(positive_values, edges[1:-1], right=False)
    n_bins_eff = int(edges.size - 1)
    counts = np.bincount(bin_ids, minlength=n_bins_eff).astype(np.float64)
    nonzero = counts > 0
    if int(nonzero.sum()) <= 1:
        info["reason"] = "single_effective_group_target_bin"
        return weights, info

    inv = np.ones_like(counts, dtype=np.float64)
    inv[nonzero] = counts[nonzero].max() / counts[nonzero]
    if weight_power != 1.0:
        inv[nonzero] = np.power(inv[nonzero], max(weight_power, 0.0))
    if tail_boost != 0.0 and n_bins_eff > 1:
        if tail_mode == "top_only":
            top_k = min(top_bin_count, n_bins_eff)
            start = n_bins_eff - top_k
            tail_factor = np.ones(n_bins_eff, dtype=np.float64)
            if top_k == 1:
                tail_factor[-1] = 1.0 + tail_boost
            else:
                top_ranks = np.linspace(0.0, 1.0, top_k + 1, dtype=np.float64)[1:]
                tail_factor[start:] = 1.0 + tail_boost * np.power(top_ranks, tail_power)
        else:
            ranks = np.linspace(0.0, 1.0, n_bins_eff, dtype=np.float64)
            tail_factor = 1.0 + tail_boost * np.power(ranks, tail_power)
        inv = inv * tail_factor
    if np.isfinite(max_weight) and max_weight > 0.0:
        inv[nonzero] = np.minimum(inv[nonzero], max_weight)
    if normalize_weights:
        weighted_mean = float(np.average(inv[nonzero], weights=counts[nonzero]))
        if weighted_mean > 0:
            inv[nonzero] = inv[nonzero] / weighted_mean

    weights[pos_valid] *= inv[bin_ids]
    info["effective_bins"] = n_bins_eff
    info["bin_counts"] = [int(c) for c in counts.tolist()]
    info["bin_weights"] = [float(w) for w in inv.tolist()]
    return weights, info


def _build_target_resample_sampler(
    cfg: Dict[str, Any], train_ds: RiceSequenceDataset, logger=None
) -> Tuple[Optional[WeightedRandomSampler], Dict[str, Any]]:
    """按回归目标分桶构建重采样器（默认关闭）。"""
    emit = logger.info if logger is not None else print
    training_cfg = cfg.get("training", {}) or {}
    resample_cfg = dict(training_cfg.get("target_resample", {}) or {})
    info: Dict[str, Any] = {
        "enabled": bool(resample_cfg.get("enabled", False)),
        "active": False,
        "unit": "sample",
    }
    if not info["enabled"]:
        return None, info

    task_type = str(cfg.get("task_type", "")).lower()
    allowed_tasks = [
        str(t).lower() for t in resample_cfg.get("task_types", ["regression", "hurdle"])
    ]
    if task_type not in allowed_tasks:
        emit(f"[TargetResample] skip: task_type={task_type} not in {allowed_tasks}")
        info["reason"] = f"task_type={task_type}"
        return None, info

    labels = np.asarray(getattr(train_ds, "labels", []), dtype=np.float32)
    label_mask = np.asarray(getattr(train_ds, "label_mask", []), dtype=bool)
    if labels.shape[0] == 0 or label_mask.shape[0] != labels.shape[0]:
        emit("[TargetResample] skip: invalid labels/label_mask")
        info["reason"] = "invalid_labels"
        return None, info

    num_bins = max(int(resample_cfg.get("num_bins", 5)), 2)
    min_valid_samples = int(resample_cfg.get("min_valid_samples", max(num_bins * 4, 16)))
    weight_power = float(resample_cfg.get("weight_power", 1.0))
    tail_boost = float(resample_cfg.get("tail_boost", 0.0))
    tail_power = max(float(resample_cfg.get("tail_power", 1.0)), 0.0)
    tail_mode = str(resample_cfg.get("tail_mode", "all_bins")).lower()
    top_bin_count = max(int(resample_cfg.get("top_bin_count", 1)), 1)
    normalize_weights = bool(resample_cfg.get("normalize_weights", True))
    max_weight = float(resample_cfg.get("max_weight", 3.0))
    replacement = bool(resample_cfg.get("replacement", True))
    samples_per_epoch_cfg = resample_cfg.get("samples_per_epoch")
    num_samples = (
        int(samples_per_epoch_cfg) if samples_per_epoch_cfg is not None else int(len(train_ds))
    )
    if num_samples <= 0:
        num_samples = int(len(train_ds))

    valid = np.isfinite(labels) & label_mask
    valid_count = int(valid.sum())
    info["valid_count"] = valid_count
    if valid_count < min_valid_samples:
        emit(
            f"[TargetResample] skip: valid samples={valid_count} < min_valid_samples={min_valid_samples}"
        )
        info["reason"] = "insufficient_valid_samples"
        return None, info

    valid_labels = labels[valid].astype(np.float64, copy=False)
    quantiles = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
    try:
        edges = np.quantile(valid_labels, quantiles, method="linear")
    except TypeError:
        # numpy < 1.22 fallback
        edges = np.quantile(valid_labels, quantiles, interpolation="linear")
    edges = np.unique(edges)
    if edges.size < 2:
        emit("[TargetResample] skip: all valid targets are identical")
        info["reason"] = "degenerate_edges"
        return None, info

    bin_ids = np.digitize(valid_labels, edges[1:-1], right=False)
    n_bins_eff = int(edges.size - 1)
    counts = np.bincount(bin_ids, minlength=n_bins_eff).astype(np.float64)
    nonzero = counts > 0
    if int(nonzero.sum()) <= 1:
        emit("[TargetResample] skip: effective bins <= 1")
        info["reason"] = "single_effective_bin"
        return None, info

    inv = np.ones_like(counts, dtype=np.float64)
    inv[nonzero] = counts[nonzero].max() / counts[nonzero]
    if weight_power != 1.0:
        inv[nonzero] = np.power(inv[nonzero], max(weight_power, 0.0))
    # 在分位分桶下各桶样本数近似相同，纯逆频率常接近 1；追加尾部加权以提升高值段采样占比。
    if tail_boost != 0.0 and n_bins_eff > 1:
        if tail_mode == "top_only":
            top_k = min(top_bin_count, n_bins_eff)
            start = n_bins_eff - top_k
            tail_factor = np.ones(n_bins_eff, dtype=np.float64)
            if top_k == 1:
                tail_factor[-1] = 1.0 + tail_boost
            else:
                # 使用 (0,1] 分位，确保 top_k 内每个桶都获得 >1 的提升，而非只有最后一桶提升。
                top_ranks = np.linspace(0.0, 1.0, top_k + 1, dtype=np.float64)[1:]
                tail_factor[start:] = 1.0 + tail_boost * np.power(top_ranks, tail_power)
        else:
            ranks = np.linspace(0.0, 1.0, n_bins_eff, dtype=np.float64)
            tail_factor = 1.0 + tail_boost * np.power(ranks, tail_power)
        inv = inv * tail_factor
    if np.isfinite(max_weight) and max_weight > 0.0:
        inv[nonzero] = np.minimum(inv[nonzero], max_weight)

    if normalize_weights:
        weighted_mean = float(np.average(inv[nonzero], weights=counts[nonzero]))
        if weighted_mean > 0:
            inv[nonzero] = inv[nonzero] / weighted_mean

    sample_weights = np.zeros(labels.shape[0], dtype=np.float64)
    sample_weights[valid] = inv[bin_ids]
    if float(sample_weights.sum()) <= 0:
        emit("[TargetResample] skip: computed sample weights are all zero")
        info["reason"] = "zero_weights"
        return None, info

    weights_tensor = torch.as_tensor(sample_weights, dtype=torch.double)
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(int(cfg.get("seed", 42)) + 17)
    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=num_samples,
        replacement=replacement,
        generator=sampler_generator,
    )

    info.update(
        {
            "active": True,
            "num_bins": num_bins,
            "effective_bins": n_bins_eff,
            "bin_counts": [int(c) for c in counts.tolist()],
            "bin_weights": [float(w) for w in inv.tolist()],
            "weight_min": float(sample_weights[valid].min()),
            "weight_max": float(sample_weights[valid].max()),
            "num_samples": int(num_samples),
            "replacement": bool(replacement),
            "tail_boost": float(tail_boost),
            "tail_power": float(tail_power),
            "tail_mode": tail_mode,
            "top_bin_count": int(top_bin_count),
            "normalize_weights": bool(normalize_weights),
        }
    )
    emit(
        "[TargetResample] enabled: "
        f"valid={valid_count} bins={n_bins_eff} counts={info['bin_counts']} "
        f"tail_mode={tail_mode} top_bin_count={top_bin_count} normalize_weights={normalize_weights} "
        f"bin_weights={np.round(inv, 3).tolist()} "
        f"w[min/max]={info['weight_min']:.3f}/{info['weight_max']:.3f} "
        f"num_samples={num_samples} replacement={replacement}"
    )
    return sampler, info


def _build_group_target_resample_batch_sampler(
    cfg: Dict[str, Any],
    train_ds: RiceSequenceDataset,
    *,
    batch_size: int,
    logger=None,
) -> Tuple[Optional[WeightedGroupBatchSampler], Dict[str, Any]]:
    """Build a group-aware resample sampler for base(group)+sample-final runs."""

    emit = logger.info if logger is not None else print
    training_cfg = cfg.get("training", {}) or {}
    resample_cfg = dict(training_cfg.get("target_resample", {}) or {})
    info: Dict[str, Any] = {
        "enabled": bool(resample_cfg.get("enabled", False)),
        "active": False,
        "unit": "group",
    }
    if not info["enabled"]:
        return None, info

    task_type = str(cfg.get("task_type", "")).lower()
    runtime = build_supervision_runtime_view(cfg)
    final_output_unit = str(runtime.get("final_output_unit", "sample") or "sample").strip().lower()
    allowed_tasks = [
        str(t).lower() for t in resample_cfg.get("task_types", ["regression", "hurdle"])
    ]
    if task_type not in allowed_tasks:
        emit(f"[TargetResample][group] skip: task_type={task_type} not in {allowed_tasks}")
        info["reason"] = f"task_type={task_type}"
        return None, info

    unique = _extract_unique_group_protocol_arrays(train_ds)
    unique_group_ids = list(unique["group_ids"])
    unique_targets = np.asarray(unique["group_targets"], dtype=np.float64)
    unique_mask = np.asarray(unique["group_mask"], dtype=bool)
    unique_sizes = np.asarray(unique["group_sizes"], dtype=np.int64)
    if not unique_group_ids:
        info["reason"] = "empty_groups"
        emit("[TargetResample][group] skip: empty group set")
        return None, info

    num_bins = max(int(resample_cfg.get("num_bins", 5)), 2)
    min_valid_groups = int(resample_cfg.get("min_valid_samples", max(num_bins * 4, 16)))
    weight_power = float(resample_cfg.get("weight_power", 1.0))
    tail_boost = float(resample_cfg.get("tail_boost", 0.0))
    tail_power = max(float(resample_cfg.get("tail_power", 1.0)), 0.0)
    tail_mode = str(resample_cfg.get("tail_mode", "all_bins")).lower()
    top_bin_count = max(int(resample_cfg.get("top_bin_count", 1)), 1)
    normalize_weights = bool(resample_cfg.get("normalize_weights", True))
    max_weight = float(resample_cfg.get("max_weight", 3.0))
    replacement = bool(resample_cfg.get("replacement", True))
    groups_per_epoch_cfg = resample_cfg.get("groups_per_epoch")
    samples_per_epoch_cfg = resample_cfg.get("samples_per_epoch")

    valid = np.isfinite(unique_targets) & unique_mask
    valid_count = int(valid.sum())
    info["valid_count"] = valid_count
    info["group_count"] = int(len(unique_group_ids))
    if valid_count < min_valid_groups:
        emit(
            f"[TargetResample][group] skip: valid groups={valid_count} < min_valid_samples={min_valid_groups}"
        )
        info["reason"] = "insufficient_valid_groups"
        return None, info

    group_weights: Optional[np.ndarray] = None
    counts = np.asarray([], dtype=np.float64)
    inv = np.asarray([], dtype=np.float64)
    n_bins_eff = 0
    if task_type == "hurdle":
        group_weights, hurdle_info = _build_group_final_hurdle_resample_weights(
            unique_targets=unique_targets,
            unique_mask=unique_mask,
            num_bins=num_bins,
            min_valid_groups=min_valid_groups,
            weight_power=weight_power,
            tail_boost=tail_boost,
            tail_power=tail_power,
            tail_mode=tail_mode,
            top_bin_count=top_bin_count,
            normalize_weights=normalize_weights,
            max_weight=max_weight,
        )
        info.update(hurdle_info)
        n_bins_eff = int(info.get("effective_bins", 0) or 0)
        counts = np.asarray(info.get("bin_counts", []), dtype=np.float64)
        inv = np.asarray(info.get("bin_weights", []), dtype=np.float64)
    else:
        valid_targets = unique_targets[valid].astype(np.float64, copy=False)
        quantiles = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
        try:
            edges = np.quantile(valid_targets, quantiles, method="linear")
        except TypeError:
            edges = np.quantile(valid_targets, quantiles, interpolation="linear")
        edges = np.unique(edges)
        if edges.size < 2:
            emit("[TargetResample][group] skip: all valid group targets are identical")
            info["reason"] = "degenerate_edges"
            return None, info

        bin_ids = np.digitize(valid_targets, edges[1:-1], right=False)
        n_bins_eff = int(edges.size - 1)
        counts = np.bincount(bin_ids, minlength=n_bins_eff).astype(np.float64)
        nonzero = counts > 0
        if int(nonzero.sum()) <= 1:
            emit("[TargetResample][group] skip: effective bins <= 1")
            info["reason"] = "single_effective_bin"
            return None, info

        inv = np.ones_like(counts, dtype=np.float64)
        inv[nonzero] = counts[nonzero].max() / counts[nonzero]
        if weight_power != 1.0:
            inv[nonzero] = np.power(inv[nonzero], max(weight_power, 0.0))
        if tail_boost != 0.0 and n_bins_eff > 1:
            if tail_mode == "top_only":
                top_k = min(top_bin_count, n_bins_eff)
                start = n_bins_eff - top_k
                tail_factor = np.ones(n_bins_eff, dtype=np.float64)
                if top_k == 1:
                    tail_factor[-1] = 1.0 + tail_boost
                else:
                    top_ranks = np.linspace(0.0, 1.0, top_k + 1, dtype=np.float64)[1:]
                    tail_factor[start:] = 1.0 + tail_boost * np.power(top_ranks, tail_power)
            else:
                ranks = np.linspace(0.0, 1.0, n_bins_eff, dtype=np.float64)
                tail_factor = 1.0 + tail_boost * np.power(ranks, tail_power)
            inv = inv * tail_factor
        if np.isfinite(max_weight) and max_weight > 0.0:
            inv[nonzero] = np.minimum(inv[nonzero], max_weight)

        if normalize_weights:
            weighted_mean = float(np.average(inv[nonzero], weights=counts[nonzero]))
            if weighted_mean > 0:
                inv[nonzero] = inv[nonzero] / weighted_mean

        group_weights = np.zeros(unique_targets.shape[0], dtype=np.float64)
        group_weights[valid] = inv[bin_ids]

    if group_weights is None:
        emit("[TargetResample][group] skip: unable to construct hurdle-aware group weights")
        info["reason"] = info.get("reason", "unresolved_hurdle_group_weights")
        return None, info
    positive_group_count = int((group_weights > 0).sum())
    if positive_group_count <= 0:
        emit("[TargetResample][group] skip: computed group weights are all zero")
        info["reason"] = "zero_weights"
        return None, info

    if groups_per_epoch_cfg is not None:
        groups_per_epoch = max(int(groups_per_epoch_cfg), 1)
    elif samples_per_epoch_cfg is not None:
        mean_group_size = float(np.mean(unique_sizes[valid])) if valid_count > 0 else 1.0
        groups_per_epoch = max(
            int(math.ceil(float(samples_per_epoch_cfg) / max(mean_group_size, 1.0))),
            1,
        )
    else:
        groups_per_epoch = int(len(unique_group_ids))
    if not replacement:
        groups_per_epoch = min(groups_per_epoch, positive_group_count)

    sampler = WeightedGroupBatchSampler(
        train_ds.group_ids,
        group_weights=group_weights.tolist(),
        batch_size=batch_size,
        replacement=replacement,
        groups_per_epoch=groups_per_epoch,
        seed=int(cfg.get("seed", 42)) + 17,
        drop_last=False,
    )

    info.update(
        {
            "active": True,
            "effective_bins": n_bins_eff,
            "num_bins": int(num_bins),
            "bin_counts": [int(c) for c in counts.tolist()] if counts.size > 0 else [],
            "bin_weights": [float(w) for w in inv.tolist()] if inv.size > 0 else [],
            "weight_min": float(group_weights[valid].min()),
            "weight_max": float(group_weights[valid].max()),
            "groups_per_epoch": int(groups_per_epoch),
            "replacement": bool(replacement),
            "tail_boost": float(tail_boost),
            "tail_power": float(tail_power),
            "tail_mode": tail_mode,
            "top_bin_count": int(top_bin_count),
            "normalize_weights": bool(normalize_weights),
            "avg_group_size": float(np.mean(unique_sizes)) if unique_sizes.size > 0 else 0.0,
        }
    )
    emit(
        "[TargetResample][group] enabled: "
        f"valid_groups={valid_count} bins={n_bins_eff} counts={info['bin_counts']} "
        f"tail_mode={tail_mode} top_bin_count={top_bin_count} normalize_weights={normalize_weights} "
        f"bin_weights={np.round(inv, 3).tolist()} "
        f"w[min/max]={info['weight_min']:.3f}/{info['weight_max']:.3f} "
        f"groups_per_epoch={groups_per_epoch} replacement={replacement} "
        f"strategy={info.get('strategy', 'default')}"
    )
    return sampler, info


def _normalize_task_set(raw_value: Any, default: List[str]) -> List[str]:
    """? apply_to ??????????????"""
    if isinstance(raw_value, str):
        values = [raw_value]
    elif isinstance(raw_value, (list, tuple, set)):
        values = list(raw_value)
    else:
        values = list(default)
    normalized = []
    for value in values:
        text = str(value).strip().lower()
        if text and text not in normalized:
            normalized.append(text)
    if not normalized:
        normalized = [str(v).strip().lower() for v in default if str(v).strip()]
    return normalized


def _normalize_tail_underpred_threshold_mode(raw_value: Any) -> str:
    text = str(raw_value).strip().lower()
    if text in {"extreme_tail", "extreme", "right_tail", "upper_tail"}:
        return "extreme_tail"
    return "high_tail"


def _tail_underpred_threshold_mode_code(mode: str) -> float:
    return 1.0 if str(mode).strip().lower() == "extreme_tail" else 0.0


def _resolve_extreme_sample_weighting_cfg(
    cfg: Dict[str, Any],
    train_ds: RiceSequenceDataset,
    logger=None,
) -> Dict[str, Any]:
    """?? train split ??????????????"""
    training_cfg = cfg.setdefault("training", {})
    raw_cfg = dict(training_cfg.get("extreme_sample_weighting", {}) or {})
    runtime = build_supervision_runtime_view(cfg)
    task_type = str(cfg.get("task_type", "")).strip().lower()
    final_output_unit = str(runtime.get("final_output_unit", "sample") or "sample").strip().lower()

    if task_type == "hurdle":
        unsupported_group_profiles = [
            str(key)
            for key in raw_cfg.keys()
            if str(key).endswith("_profile") and str(key) not in {"sample_profile", "group_profile"}
        ]
        if unsupported_group_profiles:
            raise ValueError(
                "Current hurdle extreme_sample_weighting only supports sample_profile/group_profile; "
                f"got unsupported profile keys: {unsupported_group_profiles}."
            )

    resolved: Dict[str, Any] = {
        "enabled": bool(raw_cfg.get("enabled", True)),
        "apply_to": _normalize_task_set(
            raw_cfg.get("apply_to", ["regression", "hurdle"]), ["regression", "hurdle"]
        ),
        "mode": str(raw_cfg.get("mode", "quantile_tail")).strip().lower() or "quantile_tail",
        "lower_quantile": float(raw_cfg.get("lower_quantile", 0.10)),
        "upper_quantile": float(raw_cfg.get("upper_quantile", 0.80)),
        # ??????????????????????
        "low_weight": float(raw_cfg.get("low_weight", 1.05)),
        "mid_weight": float(raw_cfg.get("mid_weight", 1.00)),
        "high_weight": float(raw_cfg.get("high_weight", 1.45)),
        "normalize": bool(raw_cfg.get("normalize", True)),
        "use_trainset_thresholds": bool(raw_cfg.get("use_trainset_thresholds", True)),
        "note": str(raw_cfg.get("note", "compatible_with_target_resample")),
    }
    if resolved["mode"] != "quantile_tail":
        resolved["mode"] = "quantile_tail"
    resolved["lower_quantile"] = float(min(max(resolved["lower_quantile"], 0.0), 1.0))
    resolved["upper_quantile"] = float(min(max(resolved["upper_quantile"], 0.0), 1.0))
    if resolved["upper_quantile"] <= resolved["lower_quantile"]:
        resolved["upper_quantile"] = float(min(max(resolved["lower_quantile"] + 0.05, 0.0), 1.0))
    resolved["low_weight"] = float(max(resolved["low_weight"], 0.0))
    resolved["mid_weight"] = float(max(resolved["mid_weight"], 0.0))
    resolved["high_weight"] = float(max(resolved["high_weight"], 0.0))

    regression_cfg = dict(training_cfg.get("regression", {}) or {})
    tail_penalty_cfg = dict(regression_cfg.get("tail_underpred_penalty", {}) or {})
    tail_penalty_mode = _normalize_tail_underpred_threshold_mode(
        tail_penalty_cfg.get("threshold_mode", "high_tail")
    )
    tail_penalty_upper_default = (
        0.90 if tail_penalty_mode == "extreme_tail" else resolved["upper_quantile"]
    )
    tail_penalty_upper_q = float(tail_penalty_cfg.get("upper_quantile", tail_penalty_upper_default))
    tail_penalty_upper_q = float(min(max(tail_penalty_upper_q, 0.0), 1.0))

    labels = np.asarray(getattr(train_ds, "labels", []), dtype=np.float64)
    label_mask = np.asarray(getattr(train_ds, "label_mask", []), dtype=bool)
    sample_profile = build_quantile_tail_profile(
        labels,
        valid_mask=label_mask if label_mask.shape == labels.shape else None,
        lower_quantile=resolved["lower_quantile"],
        upper_quantile=resolved["upper_quantile"],
        low_weight=resolved["low_weight"],
        mid_weight=resolved["mid_weight"],
        high_weight=resolved["high_weight"],
        normalize=resolved["normalize"],
        min_valid_samples=max(int(raw_cfg.get("min_valid_samples", 16)), 4),
    )
    unique_group = _extract_unique_group_protocol_arrays(train_ds)
    unique_group_targets = np.asarray(unique_group["group_targets"], dtype=np.float64)
    unique_group_mask = np.asarray(unique_group["group_mask"], dtype=bool)
    group_profile = build_quantile_tail_profile(
        unique_group_targets,
        valid_mask=unique_group_mask,
        lower_quantile=resolved["lower_quantile"],
        upper_quantile=resolved["upper_quantile"],
        low_weight=resolved["low_weight"],
        mid_weight=resolved["mid_weight"],
        high_weight=resolved["high_weight"],
        normalize=resolved["normalize"],
        min_valid_samples=max(int(raw_cfg.get("min_valid_samples", 16)), 4),
    )
    active = bool(
        resolved["enabled"]
        and (sample_profile.get("active", False) or group_profile.get("active", False))
    )
    quantile_thresholds: Dict[str, float] = dict(
        sample_profile.get("quantile_thresholds", {}) or {}
    )
    low_th = sample_profile.get("low_threshold")
    high_th = sample_profile.get("high_threshold")

    if tail_penalty_cfg:
        tail_penalty_cfg["threshold_mode"] = tail_penalty_mode
        tail_penalty_cfg["upper_quantile"] = tail_penalty_upper_q
        tail_penalty_cfg["resolved_upper_quantile"] = tail_penalty_upper_q
        resolved_trainset_threshold: Optional[float] = None
        if bool(tail_penalty_cfg.get("use_trainset_high_threshold", True)):
            if tail_penalty_mode == "extreme_tail":
                resolved_trainset_threshold = quantile_thresholds.get(
                    f"{float(tail_penalty_upper_q):.6f}"
                )
            elif np.isfinite(high_th):
                resolved_trainset_threshold = float(high_th)
        tail_penalty_cfg["resolved_trainset_threshold"] = (
            float(resolved_trainset_threshold)
            if resolved_trainset_threshold is not None
            and np.isfinite(float(resolved_trainset_threshold))
            else None
        )
        regression_cfg["tail_underpred_penalty"] = tail_penalty_cfg
        training_cfg["regression"] = regression_cfg

    resolved["active"] = bool(active)
    resolved["sample_profile"] = sample_profile
    resolved["group_profile"] = group_profile
    resolved["low_threshold"] = (
        float(low_th) if low_th is not None and np.isfinite(float(low_th)) else None
    )
    resolved["high_threshold"] = (
        float(high_th) if high_th is not None and np.isfinite(float(high_th)) else None
    )
    resolved["trainset_quantile_thresholds"] = dict(quantile_thresholds)
    resolved["train_low_frac"] = float(sample_profile.get("low_frac", 0.0) or 0.0)
    resolved["train_high_frac"] = float(sample_profile.get("high_frac", 0.0) or 0.0)
    resolved["low_weight"] = float(sample_profile.get("low_weight", resolved["low_weight"]))
    resolved["mid_weight"] = float(sample_profile.get("mid_weight", resolved["mid_weight"]))
    resolved["high_weight"] = float(sample_profile.get("high_weight", resolved["high_weight"]))
    resolved["group_low_threshold"] = group_profile.get("low_threshold")
    resolved["group_high_threshold"] = group_profile.get("high_threshold")
    resolved["group_train_low_frac"] = float(group_profile.get("low_frac", 0.0) or 0.0)
    resolved["group_train_high_frac"] = float(group_profile.get("high_frac", 0.0) or 0.0)
    training_cfg["extreme_sample_weighting"] = resolved

    if logger is not None:
        logger.info(
            "ExtremeWeighting: enabled=%s active=%s mode=%s low_q=%.3f high_q=%.3f "
            "sample(low/mid/high)=%s/%s/%s sample_th=%s/%s sample_frac=%.4f/%.4f "
            "group(low/mid/high)=%s/%s/%s group_th=%s/%s group_frac=%.4f/%.4f note=%s",
            resolved["enabled"],
            resolved["active"],
            resolved["mode"],
            resolved["lower_quantile"],
            resolved["upper_quantile"],
            _format_float(sample_profile.get("low_weight"), default="n/a"),
            _format_float(sample_profile.get("mid_weight"), default="n/a"),
            _format_float(sample_profile.get("high_weight"), default="n/a"),
            _format_float(resolved["low_threshold"], default="n/a"),
            _format_float(resolved["high_threshold"], default="n/a"),
            resolved["train_low_frac"],
            resolved["train_high_frac"],
            _format_float(group_profile.get("low_weight"), default="n/a"),
            _format_float(group_profile.get("mid_weight"), default="n/a"),
            _format_float(group_profile.get("high_weight"), default="n/a"),
            _format_float(group_profile.get("low_threshold"), default="n/a"),
            _format_float(group_profile.get("high_threshold"), default="n/a"),
            float(group_profile.get("low_frac", 0.0) or 0.0),
            float(group_profile.get("high_frac", 0.0) or 0.0),
            resolved["note"],
        )
    return resolved


def _build_station_prior_num_index_map(train_ds: RiceSequenceDataset) -> Dict[str, int]:
    """???????????? station_prior_num ????????"""
    cols = [str(c) for c in list(getattr(train_ds, "station_prior_num_cols", []) or [])]
    delta_col = str(getattr(train_ds, "station_prior_delta_col", "st_delta_days"))
    add_missing_flag = bool(getattr(train_ds, "station_prior_delta_add_missing_flag", True))
    num_dim = int(getattr(train_ds, "station_prior_num_dim", len(cols)))

    mapping: Dict[str, int] = {}
    write_idx = 0
    for col in cols:
        if write_idx >= num_dim:
            break
        mapping[col] = int(write_idx)
        write_idx += 1
        if col == delta_col and add_missing_flag and write_idx < num_dim:
            write_idx += 1
    return mapping


def _resolve_station_trend_aux_targets(
    cfg: Dict[str, Any],
    train_ds: RiceSequenceDataset,
    logger=None,
) -> Dict[str, Any]:
    """????? station trend aux ???????"""
    training_cfg = cfg.setdefault("training", {})
    raw_cfg = dict(training_cfg.get("station_trend_aux", {}) or {})
    target_cols_raw = raw_cfg.get("target_cols", ["sin_doy", "cos_doy"])
    if isinstance(target_cols_raw, str):
        target_cols = [target_cols_raw]
    else:
        target_cols = [str(c) for c in list(target_cols_raw or [])]

    mapping = _build_station_prior_num_index_map(train_ds)
    resolved_cols: List[str] = []
    resolved_indices: List[int] = []
    for col in target_cols:
        if col in mapping:
            resolved_cols.append(col)
            resolved_indices.append(int(mapping[col]))

    raw_cfg.setdefault("enabled", True)
    raw_cfg.setdefault("weight", 0.05)
    raw_cfg.setdefault("loss", "smooth_l1")
    raw_cfg["target_cols"] = target_cols
    raw_cfg["resolved_target_cols"] = resolved_cols
    raw_cfg["resolved_target_indices"] = resolved_indices
    training_cfg["station_trend_aux"] = raw_cfg

    if logger is not None:
        logger.info(
            "StationTrendAux targets: requested=%s resolved_cols=%s resolved_indices=%s",
            target_cols,
            resolved_cols,
            resolved_indices,
        )
    return raw_cfg


def _prepare_dataloaders(cfg: Dict[str, Any], df: pd.DataFrame, logger=None):
    modalities = _resolve_modalities(cfg)
    model_cfg = cfg["model"]
    image_cfg = dict(model_cfg.get("image", {}))
    use_images = bool(model_cfg.get("enable_images", True)) and modalities.get("image", True)
    if not use_images:
        image_cfg["path_cols"] = []
        image_cfg["missing_cols"] = []

    _check_required_columns(df)
    # 按好版本顺序构建卫星派生特征
    df = build_features(
        df,
        image_cfg.get("path_cols", []),
        image_cfg.get("missing_cols", []),
        cfg.get("csv_path", ""),
    )
    df = _filter_df_for_task_before_split(df, cfg)

    split_cfg = cfg["split"]
    split_strategy = str(split_cfg.get("strategy", "group_shuffle")).lower()
    strict_manifest = bool((cfg.get("eval") or {}).get("strict_manifest", False))
    if split_strategy == "balanced":
        balanced_cfg = split_cfg.get("balanced", {})
        stratify_cfg = dict(balanced_cfg)
        stratify_cfg["task_type"] = cfg.get("task_type")
        stratify_cfg["label_col"] = cfg.get("label_col")
        filename = balanced_cfg.get("filename")
        if filename:
            manifest_name = str(filename).format(seed=split_cfg["seed"])
        else:
            suffix = balanced_cfg.get("suffix", "balanced")
            manifest_name = f"split_manifest_seed{split_cfg['seed']}_{suffix}.json"
        split_path = _project_root() / "artifacts" / "splits" / manifest_name
        if strict_manifest:
            if not split_path.exists():
                raise FileNotFoundError(f"Strict split manifest not found: {split_path}")
            manifest = load_json(split_path)
        else:
            manifest = create_or_load_balanced_split_manifest(
                df, split_cfg, split_path, stratify_cfg
            )
    else:
        split_path = (
            _project_root()
            / "artifacts"
            / "splits"
            / f"split_manifest_seed{split_cfg['seed']}.json"
        )
        if strict_manifest:
            if not split_path.exists():
                raise FileNotFoundError(f"Strict split manifest not found: {split_path}")
            manifest = load_json(split_path)
        else:
            manifest = create_or_load_split_manifest(df, split_cfg, split_path)
    train_df_raw, val_df_raw, test_df_raw = _split_df(df, manifest)

    station_domain_cfg = normalize_station_domain_cfg(cfg)
    role_contract = station_role_from_cfg(cfg)
    g_only_hard_exclude = (
        set(G_ONLY_HARD_EXCLUDE_CATEGORIES) if role_contract.mode == "g_only" else set()
    )
    domain_filter_summary = None
    if station_domain_cfg.get("enabled"):
        csv_source_path = _resolve_data_path(str(cfg["csv_path"]), str(cfg["csv_path"]))
        validate_station_domain_columns(df)
        train_excludes = {
            str(item).strip().lower()
            for item in list(station_domain_cfg.get("exclude_from_train") or [])
            if str(item).strip()
        }
        eval_excludes = {
            str(item).strip().lower()
            for item in list(station_domain_cfg.get("exclude_from_eval") or [])
            if str(item).strip()
        }
        train_excludes.update(g_only_hard_exclude)
        eval_excludes.update(g_only_hard_exclude)
        train_df_raw, train_domain_summary = apply_station_observed_filter_to_split(
            train_df_raw,
            split_name="train",
            use_eval_eligibility=False,
            mode=str(station_domain_cfg.get("mode")),
            exclude_categories=sorted(train_excludes),
        )
        val_df_raw, val_domain_summary = apply_station_observed_filter_to_split(
            val_df_raw,
            split_name="val",
            use_eval_eligibility=True,
            mode=str(station_domain_cfg.get("mode")),
            exclude_categories=sorted(eval_excludes),
        )
        test_df_raw, test_domain_summary = apply_station_observed_filter_to_split(
            test_df_raw,
            split_name="test",
            use_eval_eligibility=True,
            mode=str(station_domain_cfg.get("mode")),
            exclude_categories=sorted(eval_excludes),
        )
        domain_filter_summary = {
            "enabled": True,
            "mode": str(station_domain_cfg.get("mode")),
            "csv_path": str(csv_source_path),
            "g_only_hard_exclude_applied": bool(g_only_hard_exclude),
            "exclude_from_train": sorted(train_excludes),
            "exclude_from_eval": sorted(eval_excludes),
            "splits": {
                "train": train_domain_summary,
                "val": val_domain_summary,
                "test": test_domain_summary,
            },
        }
        _log_optional(
            logger,
            "info",
            "[StationDomain] mode=%s csv=%s raw(train/val/test)=%d/%d/%d kept(train/val/test)=%d/%d/%d excluded(train/val/test)=%d/%d/%d",
            station_domain_cfg.get("mode"),
            cfg["csv_path"],
            train_domain_summary["raw_count"],
            val_domain_summary["raw_count"],
            test_domain_summary["raw_count"],
            train_domain_summary["kept_count"],
            val_domain_summary["kept_count"],
            test_domain_summary["kept_count"],
            train_domain_summary["excluded_count"],
            val_domain_summary["excluded_count"],
            test_domain_summary["excluded_count"],
        )
    elif g_only_hard_exclude:
        csv_source_path = _resolve_data_path(str(cfg["csv_path"]), str(cfg["csv_path"]))
        train_df_raw, train_domain_summary = apply_station_quality_tier_exclude_to_split(
            train_df_raw,
            split_name="train",
            exclude_categories=sorted(g_only_hard_exclude),
        )
        val_df_raw, val_domain_summary = apply_station_quality_tier_exclude_to_split(
            val_df_raw,
            split_name="val",
            exclude_categories=sorted(g_only_hard_exclude),
        )
        test_df_raw, test_domain_summary = apply_station_quality_tier_exclude_to_split(
            test_df_raw,
            split_name="test",
            exclude_categories=sorted(g_only_hard_exclude),
        )
        domain_filter_summary = {
            "enabled": True,
            "mode": "g_only_hard_exclude",
            "csv_path": str(csv_source_path),
            "g_only_hard_exclude_applied": True,
            "exclude_from_train": sorted(g_only_hard_exclude),
            "exclude_from_eval": sorted(g_only_hard_exclude),
            "splits": {
                "train": train_domain_summary,
                "val": val_domain_summary,
                "test": test_domain_summary,
            },
        }
        _log_optional(
            logger,
            "info",
            "[StationDomain][GOnlyHardExclude] csv=%s raw(train/val/test)=%d/%d/%d kept(train/val/test)=%d/%d/%d excluded(train/val/test)=%d/%d/%d",
            cfg["csv_path"],
            train_domain_summary["raw_count"],
            val_domain_summary["raw_count"],
            test_domain_summary["raw_count"],
            train_domain_summary["kept_count"],
            val_domain_summary["kept_count"],
            test_domain_summary["kept_count"],
            train_domain_summary["excluded_count"],
            val_domain_summary["excluded_count"],
            test_domain_summary["excluded_count"],
        )

    supervision_view = build_supervision_runtime_view(cfg, logger=logger)
    cfg = supervision_view["cfg"]
    framework = supervision_view["framework"]
    group_unit = supervision_view["group_unit"]
    dataset_cfg = supervision_view["dataset_cfg"]
    sample_unit = supervision_view["display_sample_unit"]
    base_input_unit = str(supervision_view["base_input_unit"] or "sample")
    final_output_unit = str(supervision_view["final_output_unit"])
    has_base = bool(supervision_view["has_base"])
    eval_cfg = cfg.get("eval", {}) or {}
    data_checks_cfg = cfg.get("data_checks", {}) or {}
    training_cfg = cfg.get("training", {}) or {}
    legacy_cfg = cfg.get("legacy", {}) or {}
    primary_view = (
        str(supervision_view.get("eval_primary_view", eval_cfg.get("primary_view", "auto")))
        .strip()
        .lower()
        or "auto"
    )
    require_unique_plot_date = bool(data_checks_cfg.get("require_unique_plot_date", False))
    legacy_allow_group_aux = bool(
        cfg.get("legacy_allow_group_aux", False) or legacy_cfg.get("allow_group_aux", False)
    )
    context_aux_target_mode = (
        str(
            training_cfg.get(
                "context_aux_target_mode", training_cfg.get("context_aux_target", "sample")
            )
        )
        .strip()
        .lower()
        or "sample"
    )
    context_aux_use_group_target = bool(training_cfg.get("context_aux_use_group_target", False))
    group_aux_requested = bool(
        base_input_unit == "group"
        or context_aux_target_mode == "group"
        or context_aux_use_group_target
    )
    if (
        require_unique_plot_date
        and final_output_unit == "sample"
        and primary_view == "sample"
        and group_aux_requested
        and not legacy_allow_group_aux
    ):
        raise ValueError(
            "[DataCheck] group auxiliary target is legacy and not allowed in the main sample-level workflow. "
            "Detected base_input_unit=group or group auxiliary target settings while "
            "eval.primary_view=sample and data_checks.require_unique_plot_date=true. "
            "Set legacy_allow_group_aux=true only for legacy replay runs."
        )

    if final_output_unit == "group":
        collapse_cfg = dict(supervision_view.get("collapse_cfg") or {})
        train_df, train_unit_meta = collapse_df_by_sample_unit(train_df_raw, collapse_cfg)
        val_df, val_unit_meta = collapse_df_by_sample_unit(val_df_raw, collapse_cfg)
        test_df, test_unit_meta = collapse_df_by_sample_unit(test_df_raw, collapse_cfg)
    elif has_base and base_input_unit == "group":
        train_df, train_unit_meta = apply_group_base_view(train_df_raw, cfg)
        val_df, val_unit_meta = apply_group_base_view(val_df_raw, cfg)
        test_df, test_unit_meta = apply_group_base_view(test_df_raw, cfg)
    else:
        train_df, val_df, test_df = train_df_raw.copy(), val_df_raw.copy(), test_df_raw.copy()
        train_unit_meta = {
            "sample_unit": "sample",
            "raw_rows": int(len(train_df_raw)),
            "effective_rows": int(len(train_df_raw)),
            "mode": "raw_sample_rows",
        }
        val_unit_meta = {
            "sample_unit": "sample",
            "raw_rows": int(len(val_df_raw)),
            "effective_rows": int(len(val_df_raw)),
            "mode": "raw_sample_rows",
        }
        test_unit_meta = {
            "sample_unit": "sample",
            "raw_rows": int(len(test_df_raw)),
            "effective_rows": int(len(test_df_raw)),
            "mode": "raw_sample_rows",
        }
    if require_unique_plot_date and final_output_unit == "sample":

        def _assert_unique_plot_date_rows(split_df: pd.DataFrame, split_name: str) -> None:
            if not {"plot_key", "obs_date"}.issubset(split_df.columns):
                return
            obs_day = pd.to_datetime(split_df["obs_date"], errors="coerce").dt.strftime("%Y-%m-%d")
            keys = (
                split_df["plot_key"].astype(str).fillna("plot_unknown")
                + "__"
                + obs_day.fillna("date_unknown")
            )
            counts = keys.value_counts(dropna=False)
            duplicated = counts[counts > 1]
            if duplicated.empty:
                return
            preview = ", ".join([f"{idx}({int(cnt)})" for idx, cnt in duplicated.head(5).items()])
            raise ValueError(
                "[DataCheck] require_unique_plot_date=true 但发现重复 plot_key+obs_date。"
                f" split={split_name}, duplicated_groups={int(len(duplicated))}, examples={preview}. "
                "当前 CSV 不是 representative sample-level dataset，不能作为正式 sample-level 主实验数据。"
            )

        _assert_unique_plot_date_rows(train_df, "train")
        _assert_unique_plot_date_rows(val_df, "val")
        _assert_unique_plot_date_rows(test_df, "test")
    _log_optional(
        logger,
        "info",
        "[Protocol] dataset_unit=%s base_input_unit=%s final_output_unit=%s framework=%s group_unit=%s(context key, not final group prediction) raw_rows(train/val/test)=%d/%d/%d effective_units(train/val/test)=%d/%d/%d",
        sample_unit,
        base_input_unit,
        final_output_unit,
        framework,
        group_unit,
        len(train_df_raw),
        len(val_df_raw),
        len(test_df_raw),
        len(train_df),
        len(val_df),
        len(test_df),
    )
    hurdle_mode_info = _describe_hurdle_main_supervision_mode(
        task_type=str(cfg.get("task_type", "")).strip().lower(),
        final_output_unit=final_output_unit,
        loader_unit=sample_unit,
        mixed_granularity_active=False,
    )
    if hurdle_mode_info is not None:
        _log_optional(
            logger,
            "info",
            "[HurdleSupervision] mode=%s zero_target_field=%s pos_target_field=%s",
            hurdle_mode_info["mode"],
            hurdle_mode_info["zero_target_field"],
            hurdle_mode_info["pos_target_field"],
        )

    # 卫星 tabular 预处理（与好版本一致）
    sat_cfg = cfg.get("satellite", {}) or {}
    tab_cfg = sat_cfg.get("tabular", {}) or {}
    if modalities.get("satellite", True):
        numeric_cols = list(tab_cfg.get("numeric_cols") or [])
        categorical_cols = list(tab_cfg.get("categorical_cols") or [])
        pre_cfg = cfg.get("preprocess", {}) or {}
        winsorize = bool(pre_cfg.get("winsorize", True))
        winsorize_p1 = float(pre_cfg.get("winsorize_p1", 1.0))
        winsorize_p99 = float(pre_cfg.get("winsorize_p99", 99.0))
        special_log1p_cols = ["s1_vv_vh_ratio_lin"]
    else:
        numeric_cols = []
        categorical_cols = []
        winsorize = True
        winsorize_p1 = 1.0
        winsorize_p99 = 99.0
        special_log1p_cols = []

    sat_tab_preprocessor = Preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        winsorize=winsorize,
        winsorize_p1=winsorize_p1,
        winsorize_p99=winsorize_p99,
        special_log1p_cols=special_log1p_cols,
    ).fit(train_df)

    num_dim = len(numeric_cols) + len(sat_tab_preprocessor.missing_indicator_cols)
    cat_dim = len(categorical_cols)
    cat_cardinalities = [len(sat_tab_preprocessor.cat_maps[c]) for c in categorical_cols]
    tab_cfg["num_dim"] = int(num_dim)
    tab_cfg["cat_dim"] = int(cat_dim)
    tab_cfg["cat_cardinalities"] = cat_cardinalities
    if logger is not None:
        logger.info(
            "[SatTab] num_dim=%s cat_dim=%s cat_cardinalities=%s",
            num_dim,
            cat_dim,
            cat_cardinalities,
        )
    else:
        _log_optional(
            logger,
            "info",
            "[SatTab] num_dim=%s cat_dim=%s cat_cardinalities=%s",
            num_dim,
            cat_dim,
            cat_cardinalities,
        )

    station_cfg = cfg.get("station_images", {})
    station_index = None
    if modalities["station"]:
        station_root = station_cfg.get("root")
        if station_root:
            station_index = StationImageIndex(_resolve_data_path(station_root, cfg["csv_path"]))

    train_ds = RiceSequenceDataset(
        train_df,
        dataset_cfg,
        image_cfg,
        dataset_cfg["csv_path"],
        dataset_cfg["rep_weighting"],
        is_train=True,
        modalities=modalities,
        satellite_cfg=dataset_cfg.get("satellite", {}),
        station_cfg=station_cfg,
        station_index=station_index,
        sat_tab_preprocessor=sat_tab_preprocessor,
    )
    station_prior_stats = getattr(train_ds, "station_prior_stats", None)
    train_ds.sample_unit_meta = dict(train_unit_meta)
    val_ds = RiceSequenceDataset(
        val_df,
        dataset_cfg,
        image_cfg,
        dataset_cfg["csv_path"],
        dataset_cfg["rep_weighting"],
        is_train=False,
        modalities=modalities,
        satellite_cfg=dataset_cfg.get("satellite", {}),
        station_cfg=station_cfg,
        station_index=station_index,
        sat_tab_preprocessor=sat_tab_preprocessor,
        station_prior_stats=station_prior_stats,
    )
    val_ds.sample_unit_meta = dict(val_unit_meta)
    test_ds = RiceSequenceDataset(
        test_df,
        dataset_cfg,
        image_cfg,
        dataset_cfg["csv_path"],
        dataset_cfg["rep_weighting"],
        is_train=False,
        modalities=modalities,
        satellite_cfg=dataset_cfg.get("satellite", {}),
        station_cfg=station_cfg,
        station_index=station_index,
        sat_tab_preprocessor=sat_tab_preprocessor,
        station_prior_stats=station_prior_stats,
    )
    test_ds.sample_unit_meta = dict(test_unit_meta)

    if train_ds.label_mask.sum() == 0:
        raise ValueError("Training split has no valid labels")

    training_cfg = cfg.get("training", {}) or {}
    batch_size = int(training_cfg["batch_size"])
    base_seed = int(cfg.get("seed", 42))
    train_loader_runtime = _resolve_loader_runtime(training_cfg, for_eval=False)
    eval_loader_runtime = _resolve_loader_runtime(training_cfg, for_eval=True)

    # DataLoader worker ?????random/numpy/torch??????????
    loader_common_kwargs = _build_loader_common_kwargs(
        num_workers=int(train_loader_runtime["num_workers"]),
        pin_memory=bool(train_loader_runtime["pin_memory"]),
        persistent_workers=bool(train_loader_runtime["persistent_workers"]),
        prefetch_factor=train_loader_runtime["prefetch_factor"],
        base_seed=base_seed,
    )
    eval_loader_common_kwargs = _build_loader_common_kwargs(
        num_workers=int(eval_loader_runtime["num_workers"]),
        pin_memory=bool(eval_loader_runtime["pin_memory"]),
        persistent_workers=bool(eval_loader_runtime["persistent_workers"]),
        prefetch_factor=eval_loader_runtime["prefetch_factor"],
        base_seed=base_seed,
    )
    group_batch_mode = bool(has_base and base_input_unit == "group")
    target_sampler = None
    target_batch_sampler = None
    if group_batch_mode:
        # 恢复 group 路径重采样：当 base_input_unit=group 时统一走 group-aware sampler。
        # 这样穗任务 group 训练可与旧仓库的分桶重采样策略对齐，而不触碰共享主干。
        target_batch_sampler, target_resample_info = _build_group_target_resample_batch_sampler(
            cfg,
            train_ds,
            batch_size=batch_size,
            logger=logger,
        )
    else:
        target_sampler, target_resample_info = _build_target_resample_sampler(
            cfg, train_ds, logger=logger
        )
    train_ds.target_resample_info = target_resample_info

    bucket_cfg = (cfg.get("training", {}) or {}).get("bucket_sampler", {}) or {}
    use_bucket = bool(bucket_cfg.get("enabled", False)) and modalities.get("station", False)
    if (target_sampler is not None or target_batch_sampler is not None) and use_bucket:
        if logger is not None:
            logger.info(
                "[TargetResample] bucket_sampler disabled because target_resample is active"
            )
        else:
            _log_optional(
                logger,
                "info",
                "[TargetResample] bucket_sampler disabled because target_resample is active",
            )
        use_bucket = False
        target_resample_info["bucket_sampler_disabled"] = True

    if group_batch_mode and use_bucket:
        raise ValueError(
            "training.bucket_sampler is not supported when the base modality runs in group mode. "
            "Group-aware batching must keep full groups intact."
        )

    if group_batch_mode:
        train_batch_sampler = target_batch_sampler or GroupCoherentBatchSampler(
            train_ds.group_ids,
            batch_size=batch_size,
            shuffle=True,
            seed=base_seed,
            drop_last=False,
        )
        val_batch_sampler = GroupCoherentBatchSampler(
            val_ds.group_ids,
            batch_size=batch_size,
            shuffle=False,
            seed=base_seed,
            drop_last=False,
        )
        test_batch_sampler = GroupCoherentBatchSampler(
            test_ds.group_ids,
            batch_size=batch_size,
            shuffle=False,
            seed=base_seed,
            drop_last=False,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_batch_sampler,
            **loader_common_kwargs,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_batch_sampler,
            **eval_loader_common_kwargs,
        )
        test_loader = DataLoader(
            test_ds,
            batch_sampler=test_batch_sampler,
            **eval_loader_common_kwargs,
        )
    elif target_sampler is not None:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=False,
            sampler=target_sampler,
            **loader_common_kwargs,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )
    elif use_bucket and station_index is not None:
        hour_filter_cfg = _resolve_hour_filter_cfg(station_cfg, cfg["csv_path"])
        lengths = _compute_station_lengths(train_df, station_index, station_cfg, hour_filter_cfg)
        train_sampler = BucketBatchSampler(
            lengths,
            batch_size=batch_size,
            num_buckets=int(bucket_cfg.get("num_buckets", 10)),
            shuffle=True,
            drop_last=False,
            min_len_for_bucket=bucket_cfg.get("min_len_for_bucket"),
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            **loader_common_kwargs,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            **loader_common_kwargs,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )

    return train_loader, val_loader, test_loader, manifest, domain_filter_summary


def _build_model(cfg: Dict[str, Any]) -> RiceRoleNet:
    attach_station_role(cfg)
    return RiceRoleNet(cfg)


def _sync_sat_tab_model_dims_from_preprocessor(
    cfg: Dict[str, Any],
    sat_tab_preprocessor: Optional[Preprocessor],
) -> Dict[str, Any]:
    """把 sat-tab 预处理后的真实维度写回模型配置，避免 embedding/cardinality 漂移。"""
    if not bool((cfg.get("modalities", {}) or {}).get("satellite", True)):
        sat_cfg = cfg.setdefault("satellite", {})
        tab_cfg = sat_cfg.setdefault("tabular", {})
        tab_cfg["num_dim"] = 0
        tab_cfg["cat_dim"] = 0
        tab_cfg["cat_cardinalities"] = []
        return cfg
    if sat_tab_preprocessor is None:
        return cfg
    sat_cfg = cfg.setdefault("satellite", {})
    tab_cfg = sat_cfg.setdefault("tabular", {})
    numeric_cols = list(tab_cfg.get("numeric_cols") or [])
    categorical_cols = list(tab_cfg.get("categorical_cols") or [])
    tab_cfg["num_dim"] = int(len(numeric_cols) + len(sat_tab_preprocessor.missing_indicator_cols))
    tab_cfg["cat_dim"] = int(len(categorical_cols))
    tab_cfg["cat_cardinalities"] = [
        int(len(sat_tab_preprocessor.cat_maps[col])) for col in categorical_cols
    ]
    return cfg


def _collect_run_meta(cfg: Dict[str, Any], model: RiceRoleNet) -> Dict[str, Any]:
    """收集训练口径关键元数据（用于跨机器复现对照）。"""
    model_cfg = cfg.get("model", {}) or {}
    image_cfg = model_cfg.get("image", {}) or {}
    station_cfg = model_cfg.get("station", {}) or {}
    station_hier_cfg = model_cfg.get("station_hier", {}) or {}
    station_quality_cfg = model_cfg.get("station_quality", {}) or {}
    station_prediction_gate_cfg = model_cfg.get("station_prediction_gate", {}) or {}
    residual_cfg = model_cfg.get("residual", {}) or {}
    rep_completion_cfg = model_cfg.get("multimodal_rep_completion", {}) or {}
    image_to_sat_cfg = rep_completion_cfg.get("image_to_sat", {}) or {}
    station_to_sat_cfg = rep_completion_cfg.get("station_to_sat", {}) or {}
    station_to_image_cfg = rep_completion_cfg.get("station_to_image", {}) or {}
    residual_scale_context_cfg = rep_completion_cfg.get("residual_scale_context", {}) or {}
    training_cfg = cfg.get("training", {}) or {}
    logging_cfg = cfg.get("logging", {}) or {}
    base_aux_cfg = training_cfg.get("base_aux", {}) or {}
    context_aux_enabled = bool(
        training_cfg.get(
            "context_aux_enabled",
            training_cfg.get("base_aux_enabled", base_aux_cfg.get("enabled", True)),
        )
    )
    context_aux_loss_weight = max(
        float(
            training_cfg.get(
                "context_aux_loss_weight",
                training_cfg.get("base_loss_weight", base_aux_cfg.get("weight", 0.0)),
            )
        ),
        0.0,
    )
    visual_refinement_aux_enabled = bool(training_cfg.get("visual_refinement_aux_enabled", False))
    visual_refinement_aux_loss_weight = max(
        float(training_cfg.get("visual_refinement_aux_loss_weight", 0.0)),
        0.0,
    )
    station_quality_aux_cfg = training_cfg.get("station_quality_aux", {}) or {}
    station_quality_reg_cfg = training_cfg.get("station_quality_reg", {}) or {}
    residual_reg_cfg = training_cfg.get("residual_reg", {}) or {}
    image_conditioning_cfg = cfg.get("model", {}).get("image_conditioning", {}) or {}
    station_memory_cfg = cfg.get("model", {}).get("station_memory", {}) or {}
    modalities = cfg.get("modalities", {})
    station_role_cfg = (cfg.get("runtime", {}) or {}).get("station_role", {}) or {}
    structured_plan = getattr(model, "structured_branch_plan", {}) or {}
    station_role_mode = str(station_role_cfg.get("mode", "")).strip().lower()
    fusion_strategy = (
        str(
            structured_plan.get(
                "fusion_strategy",
                (cfg.get("model", {}) or {}).get("fusion_strategy", "role_aware"),
            )
        )
        .strip()
        .lower()
    )
    if station_role_mode == "multi_with_g_ctx":
        station_role_strategy = "provider_only"
        station_role_notes = (
            "station branch provides detached context to non-station primary branches; "
            "station direct prediction and station primary predictor are forbidden"
        )
    elif station_role_mode == "multi_equal_fusion":
        station_role_strategy = "equal_fusion"
        station_role_notes = (
            "station branch is an ordinary equal fusion input; provider channels and "
            "station direct prediction are disabled"
        )
    elif station_role_mode == "multi_with_g_parallel":
        station_role_strategy = "parallel_feature"
        station_role_notes = (
            "station branch is an ordinary parallel feature in the contextual head; "
            "station-to-satellite provider completion is disabled"
        )
    elif station_role_mode == "g_only":
        station_role_strategy = "direct_station_primary"
        station_role_notes = "station branch is the primary predictor for G-only runs"
    elif station_role_mode == "no_g":
        station_role_strategy = "disabled"
        station_role_notes = "station branch is disabled"
    else:
        station_role_strategy = "unknown"
        station_role_notes = "runtime station role was not resolved"
    default_baseline_task = str(cfg.get("baseline_task_name") or cfg.get("task_name") or "")
    branch_pretrained_cfg = normalize_pretrained_init_cfg(
        cfg, default_task_name=default_baseline_task
    )
    branch_freeze_schedule = normalize_freeze_schedule_cfg(cfg)
    branch_pretrained_resolution = getattr(model, "_branch_pretrained_init_meta", {}) or {}
    station_legacy_warmstart_cfg = dict((training_cfg.get("station_legacy_warmstart", {}) or {}))
    station_legacy_warmstart_resolution = getattr(model, "_station_legacy_warmstart_meta", {}) or {}
    model_warmstart_cfg = dict((training_cfg.get("model_warmstart", {}) or {}))
    model_warmstart_resolution = getattr(model, "_model_warmstart_meta", {}) or {}
    branch_optimizer_plan = getattr(
        model, "_branch_optimizer_plan", {}
    ) or build_branch_optimizer_plan(
        model,
        trainable_only=False,
    )
    # 处理可能为 None 的 backbone
    image_backbone = getattr(model, "image_backbone", None)
    station_backbone = getattr(model, "station_backbone", None)

    schedule_meta = {
        "freeze_backbone_epochs": int(training_cfg.get("freeze_backbone_epochs", 0)),
        "station_freeze_backbone_epochs": int(
            training_cfg.get(
                "station_freeze_backbone_epochs", training_cfg.get("freeze_backbone_epochs", 0)
            )
        ),
        "station_prior_warmup_epochs": int(training_cfg.get("station_prior_warmup_epochs", 10)),
        "residual_reg_start_epoch": int(residual_reg_cfg.get("start_epoch", 1)),
        "residual_reg_warmup_epochs": int(residual_reg_cfg.get("warmup_epochs", 0)),
        "station_quality_aux_start_epoch": int(station_quality_aux_cfg.get("start_epoch", 1)),
        "station_quality_aux_warmup_epochs": int(station_quality_aux_cfg.get("warmup_epochs", 0)),
        "station_quality_reg_start_epoch": int(station_quality_reg_cfg.get("start_epoch", 1)),
        "station_quality_reg_warmup_epochs": int(station_quality_reg_cfg.get("warmup_epochs", 0)),
        "image_backbone_lr_ramp_epochs": int(training_cfg.get("image_backbone_lr_ramp_epochs", 0)),
        "station_backbone_lr_ramp_epochs": int(
            training_cfg.get(
                "station_backbone_lr_ramp_epochs",
                training_cfg.get("image_backbone_lr_ramp_epochs", 0),
            )
        ),
    }

    meta = {
        "task_name": str(cfg.get("task_name", "")),
        "task_type": str(cfg.get("task_type", "")),
        "label_col": str(cfg.get("label_col", "")),
        "research_protocol": "sample_context_protocol_v1",
        "primary_prediction_unit": "sample",
        "group_usage": "context_key_split_key_optional_diagnostic_only",
        "forward_mode": str(getattr(model, "forward_mode", "structured_base_residual")),
        "legacy_forward_enabled": bool(getattr(model, "legacy_forward_enabled", False)),
        "context_aux_enabled": bool(context_aux_enabled),
        "base_aux_enabled": bool(context_aux_enabled),  # legacy alias
        "use_film": bool(getattr(model, "use_film", image_conditioning_cfg.get("use_film", False))),
        "station_memory_enabled": bool(
            getattr(model, "station_memory_enabled", station_memory_cfg.get("enabled", True))
        ),
        "station_quality_aux_enabled": bool(station_quality_aux_cfg.get("enabled", True)),
        "residual_local_scale_enabled": bool(
            getattr(
                model,
                "use_local_scale",
                (cfg.get("model", {}).get("residual_scale", {}) or {}).get("use_local_scale", True),
            )
        ),
        "architecture": {
            "forward_mode": str(getattr(model, "forward_mode", "structured_base_residual")),
            "legacy_forward_enabled": bool(getattr(model, "legacy_forward_enabled", False)),
            "fusion_strategy": fusion_strategy,
            "prediction_form": str(
                structured_plan.get("prediction_form", "pred = active_head(exec_context)")
            ),
            "primary_predictor": str(structured_plan.get("primary_predictor", "satellite")),
            "branch_roles": dict(structured_plan.get("branch_roles", {})),
            "station_provider_channels": dict(structured_plan.get("station_provider_channels", {})),
            "station_role": str(structured_plan.get("station_role", "provider")),
            "station_quality_gate_trainable": False,
            "station_memory_enabled": bool(
                getattr(model, "station_memory_enabled", station_memory_cfg.get("enabled", True))
            ),
            "station_prediction_gate_mode": str(
                getattr(
                    model,
                    "station_prediction_gate_mode",
                    station_prediction_gate_cfg.get("mode", "dynamic"),
                )
            ),
        },
        "station_role": {
            "mode": station_role_mode,
            "station_enabled": bool(
                station_role_cfg.get("station_enabled", modalities.get("station", True))
            ),
            "station_context_enabled": bool(
                station_role_cfg.get(
                    "station_context_enabled",
                    modalities.get("station", True),
                )
            ),
            "station_direct_prediction_allowed": bool(
                station_role_cfg.get("station_direct_prediction_allowed", True)
            ),
            "strategy": station_role_strategy,
            "parallel_g_supported": bool(station_role_mode == "multi_with_g_parallel"),
            "provider_mapping": "multi_with_g_ctx -> provider_only",
            "parallel_mapping": "multi_with_g_parallel -> ordinary_parallel_feature",
            "equal_fusion_mapping": "multi_equal_fusion -> concat_or_symmetric_unified_head",
            "semantic_notes": station_role_notes,
        },
        "image_backbone": {
            "enabled": modalities.get("image", True),
            "name": getattr(image_backbone, "name", "none") if image_backbone else "none",
            "pretrained": bool(image_cfg.get("pretrained", False)),
            "pretrained_required": bool(image_cfg.get("pretrained_required", False)),
            "pretrained_loaded": bool(getattr(image_backbone, "pretrained_loaded", False))
            if image_backbone
            else False,
            "freeze_config": bool(image_cfg.get("freeze_backbone", True)),
            "freeze_effective": bool(getattr(image_backbone, "freeze", False))
            if image_backbone
            else False,
        },
        "station_backbone": {
            "enabled": modalities.get("station", True),
            "name": getattr(station_backbone, "name", "none") if station_backbone else "none",
            "pretrained": bool(station_cfg.get("pretrained", False)),
            "pretrained_required": bool(station_cfg.get("pretrained_required", False)),
            "pretrained_loaded": bool(getattr(station_backbone, "pretrained_loaded", False))
            if station_backbone
            else False,
            "freeze_config": bool(station_cfg.get("freeze_backbone", True)),
            "freeze_effective": bool(getattr(station_backbone, "freeze", False))
            if station_backbone
            else False,
            "temporal_encoder": str(
                getattr(
                    model,
                    "station_temporal_encoder",
                    station_cfg.get("temporal_encoder", "transformer"),
                )
            ),
            "quality_temporal_encoder": str(
                getattr(
                    model,
                    "station_quality_temporal_encoder",
                    station_hier_cfg.get(
                        "quality_temporal_encoder",
                        station_hier_cfg.get(
                            "resid_temporal_encoder",
                            station_cfg.get("temporal_encoder", "transformer"),
                        ),
                    ),
                )
            ),
        },
        "branch_pretrained_init": branch_pretrained_cfg,
        "branch_pretrained_resolution": branch_pretrained_resolution,
        "station_legacy_warmstart": station_legacy_warmstart_cfg,
        "station_legacy_warmstart_resolution": station_legacy_warmstart_resolution,
        "model_warmstart": model_warmstart_cfg,
        "model_warmstart_resolution": model_warmstart_resolution,
        "branch_freeze_schedule": branch_freeze_schedule,
        "branch_optimizer_groups_plan": branch_optimizer_plan,
        "view": {
            "view_encoding": getattr(model, "view_encoding", "none"),
            "view_pooling": getattr(model, "view_pooling", "mean"),
            "view_angles_source": getattr(model, "view_angles_source", "path_cols"),
            "view_angles_deg": getattr(model, "view_angles_deg", []),
            "use_cross_view": bool(getattr(model, "use_cross_view", False)),
            "cross_view_layers": int(getattr(model, "cross_view_layers", 0)),
            "cross_view_heads": int(getattr(model, "cross_view_heads", 0)),
        },
        "visual_refinement": {
            "mode_config": str(getattr(model, "visual_refinement_mode", "legacy")),
            "mode_effective_for_primary": str(
                model._effective_visual_refinement_mode(  # type: ignore[attr-defined]
                    str(structured_plan.get("primary_predictor", "satellite"))
                )
            ),
            "requires_explicit_raw_or_scaled_for_formal_runs": True,
        },
        "representation_completion": {
            "enabled": bool(rep_completion_cfg.get("enabled", False)),
            "use_sat_context_for_view_pool": bool(
                rep_completion_cfg.get("use_sat_context_for_view_pool", False)
            ),
            "sat_context_detach_for_view_pool": bool(
                rep_completion_cfg.get("sat_context_detach_for_view_pool", True)
            ),
            "residual_scale_context_source": str(residual_scale_context_cfg.get("source", "")),
            "image_to_sat": {
                "enabled": bool(image_to_sat_cfg.get("enabled", False)),
                "use_view_tokens": bool(image_to_sat_cfg.get("use_view_tokens", False)),
                "detach_view_tokens": bool(image_to_sat_cfg.get("detach_view_tokens", True)),
            },
            "station_to_sat": {
                "enabled": bool(station_to_sat_cfg.get("enabled", False)),
                "use_pooled_conditioning": bool(
                    station_to_sat_cfg.get("use_pooled_conditioning", False)
                ),
                "use_token_refinement": bool(station_to_sat_cfg.get("use_token_refinement", False)),
                "use_trend_tokens": bool(station_to_sat_cfg.get("use_trend_tokens", False)),
                "use_quality_tokens": bool(station_to_sat_cfg.get("use_quality_tokens", False)),
                "detach_tokens": bool(station_to_sat_cfg.get("detach_tokens", True)),
            },
            "station_to_image": {
                "enabled": bool(station_to_image_cfg.get("enabled", False)),
                "read_stage": str(station_to_image_cfg.get("read_stage", "")),
            },
        },
        "residual_scale": {
            "mode": str(getattr(model, "resid_scale_mode", residual_cfg.get("scale_mode", "none"))),
            "enabled": str(getattr(model, "resid_scale_mode", "none")) != "none",
            "scale_init": float(
                getattr(model, "resid_scale_init", residual_cfg.get("scale_init", 0.0) or 0.0)
            ),
            "scale_max": float(
                getattr(model, "resid_scale_max", residual_cfg.get("scale_max", 0.0) or 0.0)
            ),
            "head": str(getattr(model, "resid_head_type", residual_cfg.get("head", "linear"))),
            "prenorm": bool(
                getattr(model, "resid_prenorm_enabled", residual_cfg.get("prenorm", False))
            ),
            "dropout": float(residual_cfg.get("dropout", 0.0)),
            "use_local_scale": bool(
                getattr(
                    model,
                    "use_local_scale",
                    (cfg.get("model", {}).get("residual_scale", {}) or {}).get(
                        "use_local_scale", True
                    ),
                )
            ),
            "global_scale_use_station_quality": bool(
                getattr(
                    model,
                    "global_scale_use_station_quality",
                    (cfg.get("model", {}).get("residual_scale", {}) or {}).get(
                        "global_scale_use_station_quality", True
                    ),
                )
            ),
            "global_scale_use_station_trend": bool(
                getattr(
                    model,
                    "global_scale_use_station_trend",
                    (cfg.get("model", {}).get("residual_scale", {}) or {}).get(
                        "global_scale_use_station_trend", False
                    ),
                )
            ),
            "local_scale_activation": str(
                getattr(
                    model,
                    "local_scale_activation",
                    (cfg.get("model", {}).get("residual_scale", {}) or {}).get(
                        "local_scale_activation", "sigmoid"
                    ),
                )
            ),
        },
        "image_conditioning": {
            "use_film": bool(
                getattr(model, "use_film", image_conditioning_cfg.get("use_film", False))
            ),
            "use_sat_context_in_detail_block": bool(
                getattr(
                    model,
                    "use_sat_context_in_detail_block",
                    image_conditioning_cfg.get("use_sat_context_in_detail_block", True),
                )
            ),
        },
        "station_memory": {
            "enabled": bool(
                getattr(model, "station_memory_enabled", station_memory_cfg.get("enabled", True))
            ),
            "use_trend_tokens": bool(station_memory_cfg.get("use_trend_tokens", True)),
            "use_quality_tokens": bool(station_memory_cfg.get("use_quality_tokens", True)),
            "max_tokens": int(station_memory_cfg.get("max_tokens", 0) or 0),
        },
        "regularization": {
            "station_quality_reg_weight": float(
                station_quality_reg_cfg.get(
                    "weight",
                    getattr(
                        model,
                        "station_quality_reg_weight",
                        station_quality_cfg.get("reg_weight", 0.0),
                    ),
                )
            ),
            "residual_reg_enabled": bool(residual_reg_cfg.get("enabled", False)),
            "residual_reg_weight": float(residual_reg_cfg.get("weight", 0.0)),
            "residual_reg_type": str(residual_reg_cfg.get("type", "auto")),
            "quality_aux_enabled": bool(station_quality_aux_cfg.get("enabled", True)),
            "quality_aux_weight": float(station_quality_aux_cfg.get("weight", 0.0)),
            "quality_aux_type": str(station_quality_aux_cfg.get("type", "hybrid")),
            "context_aux_enabled": bool(context_aux_enabled),
            "context_aux_loss_weight": float(context_aux_loss_weight),
            "base_aux_enabled": bool(context_aux_enabled),  # legacy alias
            "base_aux_weight": float(context_aux_loss_weight),  # legacy alias
            "visual_refinement_aux_enabled": bool(visual_refinement_aux_enabled),
            "visual_refinement_aux_loss_weight": float(visual_refinement_aux_loss_weight),
        },
        "station_prediction_gate": {
            "enabled": bool(
                getattr(
                    model,
                    "enable_station_prediction_gate",
                    station_prediction_gate_cfg.get("enabled", True),
                )
            ),
            "mode": str(
                getattr(
                    model,
                    "station_prediction_gate_mode",
                    station_prediction_gate_cfg.get("mode", "dynamic"),
                )
            ),
            "blend_alpha": float(
                getattr(
                    model,
                    "station_prediction_gate_blend_alpha",
                    station_prediction_gate_cfg.get("blend_alpha", 0.5),
                )
            ),
            "supervise_observed_only": bool(
                getattr(
                    model,
                    "station_prediction_gate_supervise_observed_only",
                    station_prediction_gate_cfg.get("supervise_observed_only", True),
                )
            ),
        },
        "logging": {
            "log_interval": int(logging_cfg.get("log_interval", 50)),
            "window_size": int(logging_cfg.get("window_size", 50)),
            "save_csv": bool(logging_cfg.get("save_csv", True)),
            "save_jsonl": bool(logging_cfg.get("save_jsonl", False)),
            "save_predictions_every_n_epoch": int(
                logging_cfg.get("save_predictions_every_n_epoch", 0)
            ),
            "print_structure_diagnostics": bool(
                logging_cfg.get("print_structure_diagnostics", True)
            ),
        },
    }
    meta["training_schedule"] = dict(schedule_meta)
    meta.update(schedule_meta)
    return meta


def _compute_class_weights(
    train_ds: RiceSequenceDataset,
    num_classes: int,
    device: torch.device,
    *,
    mode: str = "inv_freq",
    effective_num_beta: float = 0.999,
) -> Optional[torch.Tensor]:
    """按配置计算分类权重（支持 inv_freq / effective_num / none）。"""
    if num_classes <= 1:
        return None
    mode = str(mode).lower()
    if mode == "none":
        return None
    labels = np.asarray(train_ds.labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    total = float(counts.sum())
    if total <= 0:
        return None
    if mode == "inv_freq":
        weights = total / (num_classes * np.maximum(counts, 1.0))
    elif mode == "effective_num":
        beta = float(effective_num_beta)
        beta = min(max(beta, 0.0), 0.999999)
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-12)
    else:
        raise ValueError(f"Unknown classification.class_weighting: {mode}")
    weights[counts == 0] = 0.0
    # 归一化到均值 1，避免整体 loss 缩放过大/过小
    nonzero = weights[counts > 0]
    if nonzero.size > 0:
        weights = weights / float(np.mean(nonzero))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _select_val_score(cfg: Dict[str, Any], metrics: Dict[str, float]) -> float:
    val_score_key = resolve_primary_val_metric_key(cfg)
    score = metric_value_from_key(metrics, val_score_key, task_type=str(cfg.get("task_type", "")))
    return float(score) if score is not None and np.isfinite(score) else -np.inf


def _format_float(value, default: str = "nan") -> str:
    if value is None or not np.isfinite(value):
        return default
    return f"{float(value):.4f}"


def _format_lr(value, default: str = "nan") -> str:
    if value is None or not np.isfinite(value):
        return default
    return f"{float(value):.8f}"


def _format_lr_compact(value, default: str = "n/a") -> str:
    if value is None or not np.isfinite(value):
        return default
    text = f"{float(value):.0e}"
    text = text.replace("e-0", "e-").replace("e+0", "e+")
    return text


def _format_eta_short(seconds: Optional[float], default: str = "--:--") -> str:
    if seconds is None:
        return default
    try:
        total_seconds = int(round(float(seconds)))
    except (TypeError, ValueError):
        return default
    if total_seconds < 0:
        return default
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _render_progress_bar(fraction: float, width: int = 16) -> str:
    frac = min(max(float(fraction), 0.0), 1.0)
    filled = int(round(frac * width))
    filled = min(max(filled, 0), width)
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def _format_task_title(task_name: str) -> str:
    parts: List[str] = []
    for token in str(task_name).replace("-", "_").split("_"):
        token = token.strip()
        if not token:
            continue
        if len(token) <= 3 and token.isalpha():
            parts.append(token.upper())
        else:
            parts.append(token.capitalize())
    return " ".join(parts) if parts else "Training"


class _TrainingConsoleWindow:
    """Render a strict three-line live training window in the terminal."""

    def __init__(self, console: Console, task_name: str, total_epochs: int) -> None:
        self._console = console
        self._task_title = _format_task_title(task_name)
        self._total_epochs = max(int(total_epochs), 1)
        self._epoch = 1
        self._total_steps = 1
        self._completed_steps = 0
        self._loss_text = "n/a"
        self._main_lr_text = "n/a"
        self._img_lr_text = "n/a"
        self._station_lr_text = "n/a"
        self._image_state = "thawed"
        self._station_state = "thawed"
        self._epoch_start_time = time.monotonic()
        self._enabled = bool(getattr(console, "is_terminal", False))
        self._live = (
            Live(
                self._build_renderable(),
                console=console,
                auto_refresh=False,
                refresh_per_second=4,
                transient=False,
                vertical_overflow="visible",
            )
            if self._enabled
            else None
        )

    def __enter__(self) -> "_TrainingConsoleWindow":
        if self._live is not None:
            self._live.start(refresh=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._live is not None:
            self._live.stop()

    def start_epoch(
        self,
        *,
        epoch: int,
        total_epochs: int,
        total_steps: int,
        main_lr: Optional[float],
        img_lr: Optional[float],
        station_lr: Optional[float],
        freeze_image: bool,
        freeze_station: bool,
    ) -> None:
        self._epoch = max(int(epoch), 1)
        self._total_epochs = max(int(total_epochs), 1)
        self._total_steps = max(int(total_steps), 1)
        self._completed_steps = 0
        self._loss_text = "n/a"
        self._main_lr_text = _format_lr_compact(main_lr, default="n/a")
        self._img_lr_text = _format_lr_compact(img_lr, default="n/a")
        self._station_lr_text = _format_lr_compact(station_lr, default="n/a")
        self._image_state = "frozen" if freeze_image else "thawed"
        self._station_state = "frozen" if freeze_station else "thawed"
        self._epoch_start_time = time.monotonic()
        self._refresh()

    def advance(self, *, step: int, loss: Optional[float]) -> None:
        self._completed_steps = min(max(int(step), 0), self._total_steps)
        self._loss_text = _format_float(loss, default="n/a") if loss is not None else "n/a"
        self._refresh()

    def _estimate_eta_seconds(self) -> Optional[float]:
        if self._completed_steps <= 0:
            return None
        elapsed = time.monotonic() - self._epoch_start_time
        avg_step = elapsed / float(self._completed_steps)
        remaining_steps = max(self._total_steps - self._completed_steps, 0)
        return avg_step * float(remaining_steps)

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._build_renderable(), refresh=True)

    def _build_renderable(self):
        fraction = float(self._completed_steps) / float(max(self._total_steps, 1))
        percent = int(round(fraction * 100.0))
        title = Text()
        title.append(self._task_title, style="bold white")
        title.append("  ")
        title.append(f"Epoch {self._epoch}/{self._total_epochs}", style="bold cyan")

        train_line = Text()
        train_line.append("Train", style="bold cyan")
        train_line.append("  ")
        train_line.append(_render_progress_bar(fraction), style="white")
        train_line.append(
            f"  {percent:>3d}%   loss {self._loss_text}   eta {_format_eta_short(self._estimate_eta_seconds())}",
            style="white",
        )

        lr_line = Text()
        lr_line.append("LR", style="bold cyan")
        lr_line.append("     ")
        lr_line.append(
            (
                f"main {self._main_lr_text}   img {self._img_lr_text}   station {self._station_lr_text}   "
                f"IMG {self._image_state}   STA {self._station_state}"
            ),
            style="white",
        )
        return Group(title, train_line, lr_line)


def _resolve_val_metric_name(cfg: Dict[str, Any]) -> str:
    """返回当前 run 真正用于选模的验证指标名。"""
    return resolve_primary_val_metric_key(cfg)


def _resolve_console_metric_value(
    task_type: str,
    metrics: Optional[Dict[str, Any]],
    key: str,
) -> Optional[float]:
    """为终端摘要提取稳定主指标。"""
    if not metrics:
        return None
    value = metrics.get(key)
    if key == "f1" and str(task_type).lower() == "classification":
        value = metrics.get("macro_f1_present", metrics.get("macro_f1", value))
    if value is None:
        return None
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    return scalar if np.isfinite(scalar) else None


def _format_console_metric_summary(task_type: str, metrics: Optional[Dict[str, Any]]) -> str:
    """把终端最值得盯的任务指标压成短摘要。"""
    if not metrics:
        return "metric=n/a"
    task_type = str(task_type).lower()
    parts: List[str] = []
    primary_name = str(metrics.get("primary_metric_name", "")).strip()
    primary_value = metric_value_from_key(metrics, primary_name, task_type=task_type)
    if primary_name and primary_value is not None:
        parts.append(f"{primary_name}={_format_float(primary_value, default='n/a')}")

    primary_view = str(metrics.get("primary_view", "")).strip().lower()
    if task_type == "regression":
        secondary_key = "" if primary_view == "sample" else "sample_r2"
        keys = ("r2", "rmse", "mae")
    elif task_type == "hurdle":
        secondary_key = "" if primary_view == "sample" else "sample_expected_r2"
        keys = ("r2", "rmse", "mae")
    elif task_type == "classification":
        secondary_key = "" if primary_view == "sample" else "sample_acc"
        keys = ("acc", "f1", "kappa")
    else:
        secondary_key = ""
        keys = tuple(TASK_METRIC_FIELDS[:3])
    if secondary_key and secondary_key != primary_name:
        secondary_value = metric_value_from_key(metrics, secondary_key, task_type=task_type)
        if secondary_value is not None:
            parts.append(f"{secondary_key}={_format_float(secondary_value, default='n/a')}")
    for key in keys:
        if key == primary_name or key == secondary_key:
            continue
        value = _resolve_console_metric_value(task_type, metrics, key)
        if value is None:
            continue
        parts.append(f"{key}={_format_float(value, default='n/a')}")
    return " ".join(parts) if parts else "metric=n/a"


def _save_resolved_config(run_dir: Path, cfg: Dict[str, Any]) -> None:
    """同时保存新旧两个 resolved config 文件名，避免旧脚本失效。"""
    save_yaml(run_dir / "resolved_config.yaml", cfg)
    save_yaml(run_dir / "config_resolved.yaml", cfg)


def _safe_float_tensor(value: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    """把任意标量安全转换成 0-d float tensor，便于统一统计。"""
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.numel() == 0:
            target_device = device if device is not None else torch.device("cpu")
            return torch.zeros((), device=target_device, dtype=torch.float32)
        tensor = tensor.float().mean()
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor
    if value is None:
        target_device = device if device is not None else torch.device("cpu")
        return torch.zeros((), device=target_device, dtype=torch.float32)
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        scalar = 0.0
    if not np.isfinite(scalar):
        scalar = 0.0
    target_device = device if device is not None else torch.device("cpu")
    return torch.tensor(scalar, device=target_device, dtype=torch.float32)


def _extract_loss_breakdown(
    outputs: Dict[str, Any], loss_value: float, device: torch.device
) -> Dict[str, float]:
    """从当前输出里整理稳定的损失拆分。

    说明：
    - 本函数只负责日志拆分，不改变训练公式。
    - 若某项辅助损失当前主流程没有启用，则记录为 0。
    """
    station_prior = _safe_float_tensor(outputs.get("station_prior_reg_loss"), device=device)
    station_quality = _safe_float_tensor(outputs.get("station_quality_reg_loss"), device=device)
    quality_aux = _safe_float_tensor(outputs.get("quality_aux_loss"), device=device)
    availability_aux = _safe_float_tensor(
        outputs.get("station_availability_aux_loss"), device=device
    )
    g_aux = _safe_float_tensor(outputs.get("g_aux_loss"), device=device)
    residual_reg = _safe_float_tensor(outputs.get("residual_reg_loss"), device=device)
    context_aux = _safe_float_tensor(
        outputs.get("context_aux_loss", outputs.get("base_aux_loss")),
        device=device,
    )
    visual_refinement_aux = _safe_float_tensor(
        outputs.get("visual_refinement_aux_loss", outputs.get("supervision_residual_loss")),
        device=device,
    )
    tail_local_scale_aux = _safe_float_tensor(
        outputs.get("tail_local_scale_aux_loss"), device=device
    )
    tail_underpred_penalty = _safe_float_tensor(
        outputs.get("tail_underpred_penalty_loss"), device=device
    )
    station_trend_aux = _safe_float_tensor(outputs.get("station_trend_aux_loss"), device=device)
    station_memory_usage_reg = _safe_float_tensor(
        outputs.get("station_memory_usage_reg_loss"), device=device
    )
    sat_retention = _safe_float_tensor(outputs.get("sat_retention_loss"), device=device)
    img_retention = _safe_float_tensor(outputs.get("img_retention_loss"), device=device)
    total = _safe_float_tensor(loss_value, device=device)
    main = (
        total
        - station_prior
        - station_quality
        - quality_aux
        - availability_aux
        - g_aux
        - residual_reg
        - context_aux
        - visual_refinement_aux
        - tail_local_scale_aux
        - tail_underpred_penalty
        - station_trend_aux
        - station_memory_usage_reg
        - sat_retention
        - img_retention
    )
    return {
        "loss_main": float(main.item()) if np.isfinite(float(main.item())) else 0.0,
        "loss_station_prior_reg": float(station_prior.item()),
        "loss_station_quality_reg": float(station_quality.item()),
        "loss_quality_aux": float(quality_aux.item()),
        "loss_station_availability_aux": float(availability_aux.item()),
        "loss_g_aux": float(g_aux.item()),
        "loss_residual_reg": float(residual_reg.item()),
        "loss_context_aux": float(context_aux.item()),
        "loss_visual_refinement_aux": float(visual_refinement_aux.item()),
        "loss_base_aux": float(context_aux.item()),  # legacy alias
        "loss_sat_retention": float(sat_retention.item()),
        "loss_img_retention": float(img_retention.item()),
        "loss_total": float(total.item()),
    }


def _build_single_batch_summary(
    outputs: Dict[str, Any],
    batch_size: int,
    *,
    loss_value: float,
    device: torch.device,
) -> Dict[str, float]:
    """把单个 batch 的结构统计压成稳定标量摘要。"""
    summary: Dict[str, float] = {}
    summary.update(_extract_loss_breakdown(outputs, loss_value, device))
    for output_key, log_key in STRUCTURED_DIAG_OUTPUT_TO_LOG.items():
        value = outputs.get(output_key, 0.0)
        tensor = _safe_float_tensor(value, device=device)
        summary[log_key] = float(tensor.item()) if np.isfinite(float(tensor.item())) else 0.0
    for key in STRUCTURED_LOSS_FIELDS + STRUCTURED_DIAG_FIELDS:
        summary.setdefault(key, 0.0)
    return summary


def _init_structured_meter() -> Dict[str, Dict[str, float]]:
    """初始化结构化统计聚合器。"""
    return {
        key: {"sum": 0.0, "weight": 0.0} for key in STRUCTURED_LOSS_FIELDS + STRUCTURED_DIAG_FIELDS
    }


def _update_structured_meter(
    meter: Dict[str, Dict[str, float]],
    summary: Dict[str, Any],
    batch_size: int,
) -> None:
    """把单 batch 摘要累计到 epoch/eval 级聚合器。"""
    weight = float(max(int(batch_size), 1))
    for key in STRUCTURED_LOSS_FIELDS + STRUCTURED_DIAG_FIELDS:
        payload = meter.setdefault(key, {"sum": 0.0, "weight": 0.0})
        value = summary.get(key, 0.0)
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            scalar = 0.0
        if not np.isfinite(scalar):
            scalar = 0.0
        payload["sum"] += scalar * weight
        payload["weight"] += weight


def _finalize_structured_meter(meter: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """把累计器转成可直接落盘/打印的摘要。"""
    summary: Dict[str, float] = {}
    for key in STRUCTURED_LOSS_FIELDS + STRUCTURED_DIAG_FIELDS:
        payload = meter.get(key, {})
        weight = float(payload.get("weight", 0.0))
        if weight > 0:
            summary[key] = float(payload.get("sum", 0.0) / weight)
        else:
            summary[key] = 0.0
    return summary


def _format_structured_summary_line(summary: Dict[str, float], keys: List[str]) -> str:
    """把结构化摘要压成稳定、便于文件日志检索的一行。"""
    parts = []
    for key in keys:
        parts.append(f"{key}={_format_float(summary.get(key, 0.0), default='0.0000')}")
    return " ".join(parts)


def _compute_grad_norm(model: nn.Module) -> float:
    """稳定计算当前梯度范数，便于写入 train_window.csv。"""
    total_sq = 0.0
    has_grad = False
    for param in model.parameters():
        if param.grad is None:
            continue
        grad = param.grad.detach()
        if grad.numel() == 0:
            continue
        norm = torch.norm(grad.float(), p=2).item()
        if np.isfinite(norm):
            total_sq += float(norm) ** 2
            has_grad = True
    if not has_grad:
        return 0.0
    return float(total_sq**0.5)


def _build_window_row(
    *,
    epoch: int,
    global_step: int,
    step_in_epoch: int,
    lr: Optional[float],
    recent_rows: List[Dict[str, Any]],
    best_score: float,
    best_epoch: Optional[int],
    schedule_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构造窗口级 CSV 行。"""
    row: Dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "step_in_epoch": step_in_epoch,
        "lr": lr,
        "batch_time": stable_mean(recent_rows, "batch_time"),
        "data_time": stable_mean(recent_rows, "data_time"),
        "grad_norm": stable_mean(recent_rows, "grad_norm"),
        "best_metric_so_far": float(best_score) if np.isfinite(best_score) else "",
        "best_epoch_so_far": best_epoch if best_epoch is not None else "",
    }
    row.update(_merge_schedule_state(schedule_state))
    for key in STRUCTURED_LOSS_FIELDS + STRUCTURED_DIAG_FIELDS:
        row[key] = stable_mean(recent_rows, key)
    return row


def _build_epoch_record(
    *,
    task_type: str,
    prefix: str,
    epoch: int,
    lr: Optional[float],
    epoch_time: Optional[float],
    best_epoch: Optional[int],
    best_metric: float,
    structured_summary: Dict[str, Any],
    metrics: Dict[str, Any],
    schedule_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构造 epoch 级 CSV 行。"""
    row: Dict[str, Any] = {
        "epoch": epoch,
        "lr": lr,
        "primary_view": metrics.get("primary_view", "") if isinstance(metrics, dict) else "",
        "best_epoch_so_far": best_epoch if prefix == "train" and best_epoch is not None else "",
        "best_metric_so_far": float(best_metric)
        if prefix == "train" and np.isfinite(best_metric)
        else "",
        "epoch_time": epoch_time if prefix == "train" else "",
    }
    row.update(_merge_schedule_state(schedule_state))
    row.update(prefix_summary(structured_summary, prefix, STRUCTURED_LOSS_FIELDS))
    row.update(
        prefix_summary(
            structured_summary,
            prefix,
            [name for name in STRUCTURED_DIAG_FIELDS if name != "quality_aux_loss"],
        )
    )
    row.update(extract_task_metric_row(task_type, metrics, prefix))
    return row


def _build_best_summary(
    *,
    cfg: Dict[str, Any],
    run_meta: Dict[str, Any],
    best_epoch: Optional[int],
    best_metric_name: str,
    best_metric_value: float,
    best_val_row: Dict[str, Any],
    best_train_row: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """整理最佳 epoch 摘要。"""
    summary = {
        "task": cfg.get("task_name", cfg.get("task_type")),
        "task_type": cfg.get("task_type"),
        "best_epoch": best_epoch,
        "primary_view": best_val_row.get("primary_view", ""),
        "best_metric_name": best_metric_name,
        "best_metric_value": float(best_metric_value) if np.isfinite(best_metric_value) else None,
        "forward_mode": run_meta.get("forward_mode"),
        "legacy_forward_enabled": run_meta.get("legacy_forward_enabled"),
        "context_aux_enabled": run_meta.get(
            "context_aux_enabled", run_meta.get("base_aux_enabled")
        ),
        "base_aux_enabled": run_meta.get("base_aux_enabled"),
        "use_film": run_meta.get("use_film"),
        "station_memory_enabled": run_meta.get("station_memory_enabled"),
        "station_quality_aux_enabled": run_meta.get("station_quality_aux_enabled"),
        "residual_local_scale_enabled": run_meta.get("residual_local_scale_enabled"),
    }
    # ? best_summary ????????????????????????
    summary["extreme_sample_weighting"] = run_meta.get("extreme_sample_weighting", {})
    summary["tail_local_scale_aux"] = run_meta.get("tail_local_scale_aux", {})
    summary["tail_underpred_penalty"] = run_meta.get("tail_underpred_penalty", {})
    summary["station_trend_aux"] = run_meta.get("station_trend_aux", {})
    summary["station_memory_usage_reg"] = run_meta.get("station_memory_usage_reg", {})
    residual_scale_meta = run_meta.get("residual_scale", {}) or {}
    summary["residual_scale_global_use_station_trend"] = bool(
        residual_scale_meta.get("global_scale_use_station_trend", False)
    )
    summary["global_scale_input_has_trend"] = bool(
        residual_scale_meta.get("global_scale_use_station_trend", False)
    )
    for key in TASK_METRIC_FIELDS:
        summary[key] = best_val_row.get(f"val_{key}", "")
    for key in VIEW_METRIC_FIELDS:
        summary[key] = best_val_row.get(f"val_{key}", "")
    summary["sample_metrics"] = {
        key: best_val_row.get(f"val_{key}", "")
        for key in VIEW_METRIC_FIELDS
        if key.startswith("sample_")
    }
    summary["group_metrics"] = {
        key: best_val_row.get(f"val_{key}", "")
        for key in VIEW_METRIC_FIELDS
        if key.startswith("group_")
    }
    penalty_summary_keys = [
        "tail_underpred_penalty_loss",
        "tail_underpred_penalty_weight_eff",
        "tail_underpred_frac",
        "tail_underpred_threshold",
        "tail_underpred_threshold_mode",
        "tail_underpred_mean_gap",
    ]
    for key in [
        "residual_to_base_ratio",
        "residual_global_scale_mean",
        "residual_local_scale_mean",
        *penalty_summary_keys,
        "station_memory_attn_mean",
        "trend_memory_usage",
        "quality_memory_usage",
        "final_quality_gate_mean",
    ]:
        summary[key] = best_val_row.get(f"val_{key}", "")
    for key in penalty_summary_keys:
        summary[f"val_{key}"] = best_val_row.get(f"val_{key}", "")
    if isinstance(best_train_row, dict):
        for key in penalty_summary_keys:
            train_value = best_train_row.get(f"train_{key}", "")
            summary[f"train_{key}"] = train_value
            if train_value not in ("", None):
                summary[key] = train_value
    else:
        for key in penalty_summary_keys:
            summary[f"train_{key}"] = ""
    summary["tail_underpred_threshold_mode_name"] = _normalize_tail_underpred_threshold_mode(
        (summary.get("tail_underpred_penalty") or {}).get("threshold_mode", "high_tail")
    )
    for key in [
        "freeze_backbone_epochs",
        "station_freeze_backbone_epochs",
        "station_prior_warmup_epochs",
        "residual_reg_start_epoch",
        "residual_reg_warmup_epochs",
        "station_quality_aux_start_epoch",
        "station_quality_aux_warmup_epochs",
        "station_quality_reg_start_epoch",
        "station_quality_reg_warmup_epochs",
        "image_backbone_lr_ramp_epochs",
        "station_backbone_lr_ramp_epochs",
    ]:
        summary[key] = run_meta.get(key, (run_meta.get("training_schedule", {}) or {}).get(key))
    return summary


def _get_station_quality_gate_values(model: nn.Module) -> Optional[Dict[str, float]]:
    gate = getattr(model, "station_quality_gate", None)
    if gate is None:
        return None
    try:
        device = next(gate.parameters()).device
    except StopIteration:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    with torch.no_grad():
        tiers = torch.tensor([0, 1, 2], device=device, dtype=torch.long)
        values = gate(tiers).detach().cpu().tolist()
    if not isinstance(values, list) or len(values) != 3:
        return None
    return {
        "low": float(values[0]),
        "usable": float(values[1]),
        "healthy": float(values[2]),
    }


def _get_station_prior_alpha_values(model: nn.Module) -> Optional[Dict[str, float]]:
    model_ref = model.module if hasattr(model, "module") else model
    frame_raw_t = getattr(model_ref, "station_prior_alpha_frame", None)
    day_raw_t = getattr(model_ref, "station_prior_alpha_day", None)
    if frame_raw_t is None or day_raw_t is None:
        return None
    if not torch.is_tensor(frame_raw_t) or not torch.is_tensor(day_raw_t):
        return None
    with torch.no_grad():
        frame_raw = float(frame_raw_t.detach().cpu().item())
        day_raw = float(day_raw_t.detach().cpu().item())
        alpha_eff_fn = getattr(model_ref, "_effective_station_prior_alphas", None)
        if callable(alpha_eff_fn):
            frame_eff_t, day_eff_t = alpha_eff_fn()
        else:
            frame_eff_t, day_eff_t = frame_raw_t, day_raw_t
        frame_eff = float(frame_eff_t.detach().cpu().item())
        day_eff = float(day_eff_t.detach().cpu().item())
    ratio_raw = day_raw / max(frame_raw, 1e-8)
    ratio_eff = day_eff / max(frame_eff, 1e-8)
    return {
        "frame_raw": frame_raw,
        "day_raw": day_raw,
        "frame_eff": frame_eff,
        "day_eff": day_eff,
        "ratio_raw": ratio_raw,
        "ratio_eff": ratio_eff,
    }


def _set_station_prior_global_scale(model: nn.Module, scale: float) -> None:
    model_ref = model.module if hasattr(model, "module") else model
    scale_clamped = float(min(max(float(scale), 0.0), 1.0))
    setter = getattr(model_ref, "set_station_prior_global_scale", None)
    if callable(setter):
        setter(scale_clamped)
        return
    setattr(model_ref, "station_prior_global_scale", scale_clamped)


def compute_warmup_weight(
    epoch: int,
    start_epoch: int,
    warmup_epochs: int,
    target_weight: float,
    init_weight: float = 0.0,
) -> float:
    """按 epoch 计算线性 warmup 后的有效权重/倍率。

    说明：
    - epoch < start_epoch：保持 init_weight；
    - start_epoch 起开始线性抬升；
    - warmup 结束后稳定在 target_weight。
    这样可以把 residual_reg、quality 相关约束从“同时硬切换”改成“错峰渐进进入”。
    """
    epoch_i = int(epoch)
    start_i = int(start_epoch)
    warmup_i = max(int(warmup_epochs), 0)
    target = float(target_weight)
    init = float(init_weight)
    if epoch_i < start_i:
        return init
    if warmup_i <= 0:
        return target
    progress = min(max(float(epoch_i - start_i + 1) / float(warmup_i), 0.0), 1.0)
    return init + (target - init) * progress


def _compute_backbone_lr_multiplier(
    epoch: int,
    *,
    freeze_epochs: int,
    ramp_epochs: int,
    use_schedule: bool,
) -> Tuple[float, bool]:
    """为 backbone 解冻后的短程 lr ramp 计算倍率。

    说明：
    - image backbone 先解冻，station backbone 后解冻；
    - 刚解冻时不给满 lr，而是用 3 个 epoch 线性恢复，
      避免中后期优化轨迹被突然打断。
    """
    if not use_schedule:
        return 1.0, False
    freeze_epochs_i = max(int(freeze_epochs), 0)
    if int(epoch) <= freeze_epochs_i:
        return 0.0, True
    unfreeze_epoch = freeze_epochs_i + 1
    multiplier = compute_warmup_weight(
        epoch=int(epoch),
        start_epoch=unfreeze_epoch,
        warmup_epochs=max(int(ramp_epochs), 0),
        target_weight=1.0,
        init_weight=0.0,
    )
    return float(min(max(multiplier, 0.0), 1.0)), False


def _resolve_branch_optimizer_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    training_cfg = cfg.get("training", {}) or {}
    raw = dict(training_cfg.get("branch_optimizer", {}) or {})
    return {
        "enabled": bool(raw.get("enabled", False)),
        "satellite_lr_multiplier": float(max(raw.get("satellite_lr_multiplier", 1.0), 0.0)),
        "image_lr_multiplier": float(max(raw.get("image_lr_multiplier", 1.0), 0.0)),
        "station_lr_multiplier": float(max(raw.get("station_lr_multiplier", 1.0), 0.0)),
        "fusion_head_lr_multiplier": float(max(raw.get("fusion_head_lr_multiplier", 1.0), 0.0)),
    }


def _apply_effective_group_lrs(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_scale: float,
    group_scales: Dict[str, float],
) -> Dict[str, float]:
    """把 scheduler target lr 映射成当前 epoch 真正使用的 effective lr。

    说明：
    - lr_target 保存 scheduler 视角下的目标 lr；
    - lr 仅表示当前 epoch 真正跑训练时的 effective lr；
    - group_scales 只影响当前 epoch 的 effective lr，不改各组 target lr。
    """
    effective_lrs: Dict[str, float] = {}
    warmup_scale_f = float(max(warmup_scale, 0.0))
    for group in optimizer.param_groups:
        name = str(group.get("name", ""))
        target_lr = float(group.get("lr_target", group.get("lr_base", group.get("lr", 0.0))))
        group["lr_target"] = target_lr
        group["lr_base"] = target_lr
        group_scale = float(group_scales.get(name, 1.0))
        effective_lr = target_lr * warmup_scale_f * max(group_scale, 0.0)
        group["lr_effective"] = effective_lr
        group["lr"] = effective_lr
        effective_lrs[name] = effective_lr
    return effective_lrs


def _prepare_optimizer_for_scheduler_step(optimizer: torch.optim.Optimizer) -> Dict[str, float]:
    """scheduler.step 前临时恢复 target lr，避免把 ramp 后的 lr 当成新基线。"""
    effective_lrs: Dict[str, float] = {}
    for group in optimizer.param_groups:
        name = str(group.get("name", ""))
        effective_lrs[name] = float(group.get("lr_effective", group.get("lr", 0.0)))
        target_lr = float(group.get("lr_target", group.get("lr_base", group.get("lr", 0.0))))
        group["lr_target"] = target_lr
        group["lr_base"] = target_lr
        group["lr"] = target_lr
    return effective_lrs


def _sync_optimizer_targets_after_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    effective_lrs: Dict[str, float],
) -> None:
    """把 scheduler 更新后的 target lr 写回 optimizer，并恢复当前 epoch 的 effective lr。"""
    for group in optimizer.param_groups:
        name = str(group.get("name", ""))
        target_lr = float(group.get("lr", group.get("lr_target", group.get("lr_base", 0.0))))
        group["lr_target"] = target_lr
        group["lr_base"] = target_lr
        effective_lr = float(effective_lrs.get(name, target_lr))
        group["lr_effective"] = effective_lr
        group["lr"] = effective_lr


def _merge_schedule_state(schedule_state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for key in SCHEDULE_STATE_FIELDS:
        merged[key] = "" if schedule_state is None else schedule_state.get(key, "")
    return merged


def _has_non_finite_grad(model: torch.nn.Module) -> Tuple[bool, List[str]]:
    """检查模型是否有非有限梯度，返回 (有问题, 问题参数名列表)"""
    bad_params = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if not torch.isfinite(param.grad).all():
            grad_max = (
                param.grad.abs().max().item() if torch.isfinite(param.grad).any() else float("inf")
            )
            bad_params.append(f"{name} (grad_max={grad_max:.2e})")
    return len(bad_params) > 0, bad_params


def _ensure_optimizer_group_names(
    optimizer: torch.optim.Optimizer,
    *,
    image_backbone_params: List[torch.nn.Parameter],
    station_backbone_params: List[torch.nn.Parameter],
) -> None:
    """确保 optimizer.param_groups 都带有 name 字段（写入 train.log 用）。

    说明：
    - 新版代码创建 param_groups 时已显式写入 name；
    - 旧 checkpoint/第三方脚本可能没有 name，这里按“现有创建逻辑”补齐：
      - 若 group 参数与 image_backbone/station_backbone 有交集 -> 对应命名；
      - 否则视为 main。
    """
    img_ids = {id(p) for p in image_backbone_params}
    st_ids = {id(p) for p in station_backbone_params}
    for group in optimizer.param_groups:
        if group.get("name"):
            continue
        params = group.get("params") or []
        ids = {id(p) for p in params}
        if img_ids and (ids & img_ids):
            group["name"] = "image_backbone"
        elif st_ids and (ids & st_ids):
            group["name"] = "station_backbone"
        else:
            group["name"] = "main"


def _get_group_lr(optimizer: torch.optim.Optimizer, name: str) -> Optional[float]:
    for group in optimizer.param_groups:
        if group.get("name") == name:
            lr = group.get("lr")
            return float(lr) if lr is not None else None
    return None


def _format_epoch_lr_line(
    optimizer: torch.optim.Optimizer,
    *,
    freeze_image: bool,
    freeze_station: bool,
) -> str:
    """epoch end 输出学习率一行（写入 train.log）。"""
    main_lr = _get_group_lr(optimizer, "main")
    img_lr = _get_group_lr(optimizer, "image_backbone")
    st_lr = _get_group_lr(optimizer, "station_backbone")

    main_str = _format_lr(main_lr, default="n/a")
    if img_lr is None:
        img_str = "n/a"
    elif freeze_image and float(img_lr) == 0.0:
        img_str = "frozen"
    else:
        img_str = _format_lr(img_lr, default="n/a")
    if st_lr is None:
        st_str = "n/a"
    elif freeze_station and float(st_lr) == 0.0:
        st_str = "frozen"
    else:
        st_str = _format_lr(st_lr, default="n/a")
    return f"lr: main={main_str} img={img_str} station={st_str}"


class _ModelEMA:
    """Exponential moving average for model parameters."""

    def __init__(self, model: nn.Module, *, decay: float, update_after_step: int = 0) -> None:
        self.decay = float(min(max(float(decay), 0.0), 0.999999))
        self.update_after_step = max(int(update_after_step), 0)
        self.num_updates = 0
        self.params = [p for p in model.parameters() if p.is_floating_point()]
        self.shadow = [p.detach().clone() for p in self.params]
        self._backup: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def update(self) -> None:
        if not self.params:
            return
        self.num_updates += 1
        if self.num_updates <= self.update_after_step:
            for shadow_param, model_param in zip(self.shadow, self.params):
                shadow_param.copy_(model_param.detach())
            return
        one_minus_decay = 1.0 - self.decay
        for shadow_param, model_param in zip(self.shadow, self.params):
            shadow_param.mul_(self.decay).add_(model_param.detach(), alpha=one_minus_decay)

    @torch.no_grad()
    def store(self) -> None:
        self._backup = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def apply_to(self) -> None:
        for model_param, shadow_param in zip(self.params, self.shadow):
            model_param.copy_(shadow_param)

    @torch.no_grad()
    def restore(self) -> None:
        if self._backup is None:
            return
        for model_param, backup_param in zip(self.params, self._backup):
            model_param.copy_(backup_param)
        self._backup = None


def _describe_counts(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {
            "mean": float("nan"),
            "p10": float("nan"),
            "p50": float("nan"),
            "p90": float("nan"),
            "empty_rate": float("nan"),
        }
    qs = np.percentile(values, [10, 50, 90]).astype(float)
    empty_rate = float(np.mean(values <= 0))
    return {
        "mean": float(np.mean(values)),
        "p10": float(qs[0]),
        "p50": float(qs[1]),
        "p90": float(qs[2]),
        "empty_rate": empty_rate,
    }


def _log_data_window_summary(
    logger,
    train_ds: RiceSequenceDataset,
) -> None:
    """训练开始打印一次“窗口供给统计”（不扰动训练随机性）。

    统计口径（均为“每个样本”）：
    - sat_present_per_sample = sat_present (0/1)
    - station_frames_per_sample = station_mask.sum()
    - image_views_per_sample = img_mask.sum()

    注意：
    - 该函数不加载图像像素（不触发随机增强），只统计 mask 数量；
    - 仅做一次性日志打印，不参与训练/评估逻辑。
    """
    t0 = time.monotonic()
    df = train_ds.df

    sat_counts: List[float] = []
    st_counts: List[float] = []
    img_counts: List[float] = []

    # station 固定槽位数（与 dataset 返回 mask 形状一致）
    max_days = int(train_ds.station_cfg.get("max_days", 60))
    frames_per_day = int(train_ds.station_cfg.get("frames_per_day", 1))
    total_slots = max_days * max(frames_per_day, 1) if max_days > 0 else 0
    window_days_station = int(train_ds.station_cfg.get("window_days", 60))

    use_image = bool(train_ds.modalities.get("image", True)) and bool(train_ds.image_path_cols)
    use_sat = bool(train_ds.modalities.get("satellite", True))
    use_station = (
        bool(train_ds.modalities.get("station", True)) and train_ds.station_index is not None
    )

    for idx, row in enumerate(df.itertuples(index=False)):
        row = row._asdict()
        plot_val = "" if pd.isna(row.get("plot_key")) else str(row.get("plot_key"))
        obs_val = row.get("obs_date")
        if pd.isna(obs_val):
            obs_ts = pd.Timestamp("1970-01-01")
        else:
            obs_ts = obs_val if isinstance(obs_val, pd.Timestamp) else pd.Timestamp(obs_val)

        # sat_present（0/1）
        if use_sat and train_ds.sat_present_array is not None:
            sat_counts.append(float(train_ds.sat_present_array[idx][0]))
        else:
            sat_counts.append(0.0)

        # station_mask.sum()
        if use_station and total_slots > 0:
            station_id = row.get("station_id")
            if pd.isna(station_id) or station_id is None or str(station_id).strip() == "":
                station_id = plot_val
            else:
                station_id = str(station_id).strip()
            paths, _, _ = train_ds.station_index.get_day_tokens(
                station_id,
                obs_ts,
                window_days_station,
                max_days,
                frames_per_day,
                train_ds.is_train,
                hour_filter=train_ds.station_hour_filter,
            )
            st_counts.append(float(min(len(paths), total_slots)))
        else:
            st_counts.append(0.0)

        # img_mask.sum()
        if use_image:
            missing_flags = train_ds._image_missing_flags(row)
            img_counts.append(float(sum(0.0 if m else 1.0 for m in missing_flags)))
        else:
            img_counts.append(0.0)

    sat_desc = _describe_counts(np.asarray(sat_counts))
    st_desc = _describe_counts(np.asarray(st_counts))
    img_desc = _describe_counts(np.asarray(img_counts))
    dt = time.monotonic() - t0

    logger.info(
        "[DataWindow] Summary(train): sat_present_per_sample "
        "mean=%.2f p10=%.2f p50=%.2f p90=%.2f empty_rate=%.3f",
        sat_desc["mean"],
        sat_desc["p10"],
        sat_desc["p50"],
        sat_desc["p90"],
        sat_desc["empty_rate"],
    )
    logger.info(
        "[DataWindow] Summary(train): station_frames_per_sample "
        "mean=%.2f p10=%.2f p50=%.2f p90=%.2f empty_rate=%.3f",
        st_desc["mean"],
        st_desc["p10"],
        st_desc["p50"],
        st_desc["p90"],
        st_desc["empty_rate"],
    )
    logger.info(
        "[DataWindow] Summary(train): image_views_per_sample "
        "mean=%.2f p10=%.2f p50=%.2f p90=%.2f empty_rate=%.3f",
        img_desc["mean"],
        img_desc["p10"],
        img_desc["p50"],
        img_desc["p90"],
        img_desc["empty_rate"],
    )
    logger.info("[DataWindow] Summary done in %.2fs", dt)


def _log_sat_present_ratio(logger, name: str, dataset: RiceSequenceDataset) -> None:
    """打印 sat_present 非零比例（用于 train/val/test 至少一次日志记录）。"""
    present = getattr(dataset, "sat_present_array", None)
    if present is None:
        return
    ratio = float(np.mean(present > 0))
    logger.info("[SatTab] %s sat_present_ratio=%.4f", name, ratio)


def _maybe_log_sat_present_ratio_once(
    logger,
    epoch: int,
    sat_present_logged: bool,
    batch: Mapping[str, torch.Tensor],
) -> bool:
    """在单个 epoch 内最多记录一次 batch 级 sat_present 比例。"""
    if sat_present_logged:
        return True
    sat_present_for_log = batch.get("sat_present")
    if sat_present_for_log is None or sat_present_for_log.numel() == 0:
        return False
    ratio = float((sat_present_for_log > 0).float().mean().item())
    logger.info("[SatTab] epoch=%d sat_present_ratio=%.4f", epoch, ratio)
    return True


class BucketBatchSampler:
    """按序列长度分桶的 batch sampler，用于降低 padding 噪声。"""

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        num_buckets: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        min_len_for_bucket: Optional[int] = None,
    ) -> None:
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.num_buckets = max(int(num_buckets), 1)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.min_len_for_bucket = (
            int(min_len_for_bucket) if min_len_for_bucket is not None else None
        )

    def _make_buckets(self) -> List[List[int]]:
        indices = list(range(len(self.lengths)))
        indices.sort(key=lambda i: self.lengths[i])
        buckets: List[List[int]] = []
        if self.min_len_for_bucket is not None:
            short = [i for i in indices if self.lengths[i] < self.min_len_for_bucket]
            indices = [i for i in indices if self.lengths[i] >= self.min_len_for_bucket]
            if short:
                buckets.append(short)
        if not indices:
            return buckets
        if self.num_buckets <= 1:
            buckets.append(indices)
            return buckets
        bucket_size = int(math.ceil(len(indices) / float(self.num_buckets)))
        for i in range(0, len(indices), bucket_size):
            buckets.append(indices[i : i + bucket_size])
        return buckets

    def __iter__(self):
        buckets = self._make_buckets()
        if self.shuffle:
            random.shuffle(buckets)
        for bucket in buckets:
            if self.shuffle:
                random.shuffle(bucket)
            for i in range(0, len(bucket), self.batch_size):
                batch = bucket[i : i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        count = 0
        for bucket in self._make_buckets():
            full = len(bucket) // self.batch_size
            if not self.drop_last and len(bucket) % self.batch_size != 0:
                full += 1
            count += full
        return count


def _resolve_station_id_from_row(row: pd.Series) -> str:
    """与 Dataset 对齐的 station_id 解析逻辑（缺失则回退到 plot_key）。"""
    station_id = row.get("station_id")
    plot_val = row.get("plot_key", "")
    if pd.isna(station_id) or station_id is None or str(station_id).strip() == "":
        return str(plot_val).strip()
    return str(station_id).strip()


def _resolve_hour_filter_cfg(station_cfg: Dict[str, Any], csv_path: str) -> Dict[str, Any]:
    """解析 hour_filter 配置并补全 per_station_csv 绝对路径。"""
    hour_filter = dict(station_cfg.get("hour_filter", {}) or {})
    per_station_csv = hour_filter.get("per_station_csv")
    if per_station_csv:
        hour_filter["per_station_csv"] = str(_resolve_data_path(str(per_station_csv), csv_path))
    return hour_filter


def _compute_station_lengths(
    df: pd.DataFrame,
    station_index: Optional[StationImageIndex],
    station_cfg: Dict[str, Any],
    hour_filter: Dict[str, Any],
) -> List[int]:
    """预计算每个样本的 station 有效帧长度（不读图像像素）。"""
    max_days = int(station_cfg.get("max_days", 60))
    window_days = int(station_cfg.get("window_days", 60))
    frames_per_day = int(station_cfg.get("frames_per_day", 1))
    lengths: List[int] = []
    if station_index is None:
        return [0 for _ in range(len(df))]
    for _, row in df.iterrows():
        obs_val = row.get("obs_date")
        if pd.isna(obs_val):
            obs_ts = pd.Timestamp("1970-01-01")
        else:
            obs_ts = pd.Timestamp(obs_val)
        station_id = _resolve_station_id_from_row(row)
        paths, _, _ = station_index.get_day_tokens(
            station_id,
            obs_ts,
            window_days,
            max_days,
            frames_per_day,
            is_train=False,
            hour_filter=hour_filter,
        )
        lengths.append(int(len(paths)))
    return lengths


def _format_epoch_table(
    train_loss: float,
    val_loss: float,
    train_metrics: Optional[Dict[str, float]],
    val_metrics: Optional[Dict[str, float]],
) -> str:
    label_w = 8
    val_w = 12
    train_r2 = train_metrics.get("r2") if train_metrics else None
    val_r2 = val_metrics.get("r2") if val_metrics else None
    train_rmse = train_metrics.get("rmse") if train_metrics else None
    val_rmse = val_metrics.get("rmse") if val_metrics else None

    lines = []
    lines.append(" " * 12 + "epoch")
    lines.append("")
    lines.append("-" * (label_w + val_w * 2))
    lines.append(f"{'':<{label_w}}{'train':>{val_w}}{'val':>{val_w}}")
    lines.append(
        f"{'loss':<{label_w}}{_format_float(train_loss):>{val_w}}{_format_float(val_loss):>{val_w}}"
    )
    lines.append(
        f"{'R2':<{label_w}}{_format_float(train_r2):>{val_w}}{_format_float(val_r2):>{val_w}}"
    )
    lines.append(
        f"{'RMSE':<{label_w}}{_format_float(train_rmse):>{val_w}}{_format_float(val_rmse):>{val_w}}"
    )
    return "\n".join(lines)


class _TimeProgress:
    def __init__(
        self,
        progress: Progress,
        overall_task: int,
        epoch_task: int,
        total_epochs: int,
        phase_tasks: Optional[Dict[str, int]] = None,
        epoch_phases: Optional[List[str]] = None,
    ) -> None:
        self._progress = progress
        self._overall_task = overall_task
        self._epoch_task = epoch_task
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._overall_start = time.monotonic()
        self._epoch_start = self._overall_start
        self._avg_epoch_seconds: Optional[float] = None
        self._completed_epochs = 0
        self._total_epochs = int(total_epochs)
        self._final_eval_estimate = 0.0
        self._epoch_finished = False
        self._epoch_finished_total = 0.0
        self._phase_tasks = phase_tasks or {}
        self._phase_durations = {name: 0.0 for name in self._phase_tasks}
        self._epoch_phase_names = set(epoch_phases or list(self._phase_tasks.keys()))
        self._phase_active: Optional[str] = None
        self._phase_start: Optional[float] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def start_epoch(self) -> None:
        with self._lock:
            self._epoch_start = time.monotonic()
            self._epoch_finished = False
            self._epoch_finished_total = 0.0

    def reset_epoch_phases(self) -> None:
        with self._lock:
            for name in self._epoch_phase_names:
                if name in self._phase_durations:
                    self._phase_durations[name] = 0.0
            if self._phase_active in self._epoch_phase_names:
                self._phase_active = None
                self._phase_start = None

    def start_phase(self, name: str) -> None:
        with self._lock:
            self._accumulate_phase_locked()
            self._phase_active = name
            self._phase_start = time.monotonic()

    def finish_phase(self) -> None:
        with self._lock:
            self._accumulate_phase_locked()
            self._phase_active = None
            self._phase_start = None

    def finish_epoch(self) -> None:
        duration = time.monotonic() - self._epoch_start
        with self._lock:
            self._completed_epochs += 1
            if self._avg_epoch_seconds is None:
                self._avg_epoch_seconds = duration
            else:
                # Exponential moving average to stabilize estimate.
                self._avg_epoch_seconds = 0.8 * self._avg_epoch_seconds + 0.2 * duration
            self._epoch_finished = True
            self._epoch_finished_total = duration
        self._progress.update(self._epoch_task, completed=duration, total=max(duration, 1e-6))

    def set_final_eval_estimate(self, seconds: float) -> None:
        with self._lock:
            self._final_eval_estimate = max(self._final_eval_estimate, float(seconds))

    def set_total_epochs(self, total_epochs: int) -> None:
        with self._lock:
            self._total_epochs = int(total_epochs)

    def stop(self) -> None:
        self._stop.set()
        now = time.monotonic()
        overall_elapsed = now - self._overall_start
        self._progress.update(
            self._overall_task, completed=overall_elapsed, total=max(overall_elapsed, 1e-6)
        )
        self._thread.join(timeout=1.0)

    def _accumulate_phase_locked(self) -> None:
        if self._phase_active and self._phase_start is not None:
            now = time.monotonic()
            duration = now - self._phase_start
            self._phase_durations[self._phase_active] = (
                self._phase_durations.get(self._phase_active, 0.0) + duration
            )
            self._phase_start = now

    def _estimate_totals(
        self, overall_elapsed: float, epoch_elapsed: float
    ) -> Tuple[float, float, float]:
        with self._lock:
            avg_epoch = self._avg_epoch_seconds
            total_epochs = self._total_epochs
            final_eval = self._final_eval_estimate
            epoch_finished = self._epoch_finished
            epoch_finished_total = self._epoch_finished_total
        if avg_epoch and avg_epoch > 0:
            overall_total = avg_epoch * total_epochs + final_eval
            epoch_total = avg_epoch
        else:
            overall_total = max(overall_elapsed, 1.0)
            epoch_total = max(epoch_elapsed, 1.0)
        if overall_total < overall_elapsed:
            overall_total = overall_elapsed
        if epoch_finished:
            epoch_total = max(epoch_finished_total, 1e-6)
            epoch_elapsed = epoch_total
        elif epoch_total < epoch_elapsed:
            epoch_total = epoch_elapsed
        return overall_total, epoch_total, epoch_elapsed

    def _phase_elapsed(self, now: float) -> Dict[str, float]:
        with self._lock:
            elapsed = dict(self._phase_durations)
            active = self._phase_active
            start = self._phase_start
        if active and start is not None:
            elapsed[active] = elapsed.get(active, 0.0) + (now - start)
        return elapsed

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            overall_elapsed = now - self._overall_start
            epoch_elapsed = now - self._epoch_start
            overall_total, epoch_total, epoch_completed = self._estimate_totals(
                overall_elapsed, epoch_elapsed
            )
            self._progress.update(
                self._overall_task, completed=overall_elapsed, total=overall_total
            )
            self._progress.update(self._epoch_task, completed=epoch_completed, total=epoch_total)
            if self._phase_tasks:
                phase_elapsed = self._phase_elapsed(now)
                for name, task_id in self._phase_tasks.items():
                    duration = phase_elapsed.get(name, 0.0)
                    self._progress.update(task_id, completed=duration, total=max(duration, 1e-6))
            time.sleep(0.2)


def _zeros_like_scalar(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.zeros((), device=device, dtype=dtype)


def _flatten_batch_tensor(
    value: Any,
    *,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    if not torch.is_tensor(value):
        return None
    tensor = value.to(device, non_blocking=True)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    if tensor.dim() > 1:
        tensor = tensor.view(tensor.shape[0], -1)[:, 0]
    return tensor


def _group_mean_tensor(
    value: torch.Tensor, group_index: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    unique_groups, inverse = torch.unique(group_index, sorted=True, return_inverse=True)
    out_shape = (int(unique_groups.shape[0]),) + tuple(value.shape[1:])
    out = value.new_zeros(out_shape)
    counts = value.new_zeros((int(unique_groups.shape[0]),), dtype=value.dtype)
    out.index_add_(0, inverse, value)
    counts.index_add_(0, inverse, value.new_ones((value.shape[0],), dtype=value.dtype))
    view_shape = (int(unique_groups.shape[0]),) + (1,) * max(value.dim() - 1, 0)
    out = out / counts.clamp(min=1.0).view(view_shape)
    return out, inverse


def _weighted_mean_loss(loss_vec: torch.Tensor, weight_vec: torch.Tensor) -> torch.Tensor:
    if loss_vec.numel() == 0:
        return _zeros_like_scalar(loss_vec.device, loss_vec.dtype)
    denom = weight_vec.sum()
    if bool((denom <= 0).item()):
        return _zeros_like_scalar(loss_vec.device, loss_vec.dtype)
    return (loss_vec * weight_vec).sum() / denom


def _resolve_protocol_dynamic_weight_context(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """读取 active protocol 使用的 dynamic_loss 权重上下文。"""
    training_cfg = cfg.get("training", {}) or {}
    dynamic_cfg = dict(training_cfg.get("dynamic_loss", {}) or {})
    min_factor = max(float(dynamic_cfg.get("min_factor", 0.5)), 0.0)
    max_factor = max(float(dynamic_cfg.get("max_factor", 3.0)), min_factor)
    dynamic_apply_to_raw = dynamic_cfg.get("apply_to", ["regression", "hurdle", "classification"])
    if isinstance(dynamic_apply_to_raw, str):
        dynamic_apply_to = {dynamic_apply_to_raw.strip().lower()}
    else:
        dynamic_apply_to = {str(v).strip().lower() for v in dynamic_apply_to_raw}
    if not dynamic_apply_to:
        dynamic_apply_to = {"regression", "hurdle", "classification"}
    return {
        "enabled": bool(dynamic_cfg.get("enabled", False)) and bool(torch.is_grad_enabled()),
        "alpha": max(float(dynamic_cfg.get("alpha", 0.0)), 0.0),
        "min_factor": min_factor,
        "max_factor": max_factor,
        "eps": max(float(dynamic_cfg.get("eps", 1e-6)), 1e-12),
        "norm": str(dynamic_cfg.get("loss_norm", "mean")).strip().lower(),
        "apply_to": dynamic_apply_to,
    }


def _apply_protocol_dynamic_weight(
    weight_vec: torch.Tensor,
    loss_vec: torch.Tensor,
    *,
    task_name: str,
    dynamic_ctx: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """active protocol 下对齐旧仓库的 dynamic_loss 权重放大逻辑。"""
    if (
        dynamic_ctx is None
        or not bool(dynamic_ctx.get("enabled", False))
        or float(dynamic_ctx.get("alpha", 0.0)) <= 0.0
        or str(task_name).strip().lower() not in set(dynamic_ctx.get("apply_to", set()))
        or loss_vec.numel() == 0
        or weight_vec.numel() == 0
    ):
        return weight_vec

    dynamic_eps = float(dynamic_ctx.get("eps", 1e-6))
    dynamic_norm = str(dynamic_ctx.get("norm", "mean")).strip().lower()
    dynamic_alpha = float(dynamic_ctx.get("alpha", 0.0))
    dynamic_min_factor = float(dynamic_ctx.get("min_factor", 0.5))
    dynamic_max_factor = float(dynamic_ctx.get("max_factor", 3.0))

    difficulty = torch.nan_to_num(loss_vec.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    center = difficulty.median() if dynamic_norm == "median" else difficulty.mean()
    center = center.clamp(min=dynamic_eps)

    factor = torch.pow((difficulty / center).clamp(min=dynamic_eps), dynamic_alpha)
    factor = factor.clamp(min=dynamic_min_factor, max=dynamic_max_factor)

    base_sum = weight_vec.sum()
    if bool((base_sum <= 0).item()):
        return weight_vec
    avg_factor = (weight_vec * factor).sum() / base_sum.clamp(min=dynamic_eps)
    factor = factor / avg_factor.clamp(min=dynamic_eps)
    return weight_vec * factor


def _describe_hurdle_main_supervision_mode(
    *,
    task_type: str,
    final_output_unit: str,
    loader_unit: str,
    mixed_granularity_active: bool = False,
) -> Optional[Dict[str, str]]:
    if str(task_type).strip().lower() != "hurdle":
        return None

    if mixed_granularity_active:
        raise ValueError(
            "Legacy mixed hurdle supervision has been removed; "
            "active hurdle main supervision only supports sample_standard/direct_group_standard."
        )

    if str(final_output_unit).strip().lower() == "group":
        # group-final 主路径固定使用 direct-group 监督字段。
        return {
            "mode": "direct_group_standard",
            "zero_target_field": "group_zero_target",
            "pos_target_field": "group_pos_target_log",
        }

    return {
        "mode": "sample_standard",
        "zero_target_field": "zero_target",
        "pos_target_field": "pos_target_log",
    }


def _select_hurdle_main_supervision_targets(
    *,
    task_type: str,
    final_output_unit: str,
    loader_unit: str,
    mixed_granularity_active: bool,
    batch: Dict[str, Any],
    group_meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    mode_info = _describe_hurdle_main_supervision_mode(
        task_type=task_type,
        final_output_unit=final_output_unit,
        loader_unit=loader_unit,
        mixed_granularity_active=mixed_granularity_active,
    )
    if mode_info is None:
        raise ValueError("hurdle supervision selector only supports hurdle tasks")

    mode = mode_info["mode"]
    if mode == "direct_group_standard":
        group_target = group_meta.get("group_target")
        group_zero_target = group_meta.get("group_zero_target")
        group_pos_target_log = group_meta.get("group_pos_target_log")
        group_pos_mask = group_meta.get("group_pos_mask")
        if (
            group_target is None
            or group_zero_target is None
            or group_pos_target_log is None
            or group_pos_mask is None
        ):
            raise ValueError(
                "group-final hurdle active main loss must use direct-group targets "
                "(group_zero_target/group_pos_target_log/group_pos_mask)."
            )
        return {
            **mode_info,
            "y_row": group_target,
            "zero_target": group_zero_target,
            "pos_target_log": group_pos_target_log,
            "pos_mask": group_pos_mask,
        }

    if mode == "sample_standard":
        zero_target = _flatten_batch_tensor(
            batch.get("zero_target"), device=device, dtype=torch.float32
        )
        pos_target_log = _flatten_batch_tensor(
            batch.get("pos_target_log"), device=device, dtype=torch.float32
        )
        pos_mask = _flatten_batch_tensor(batch.get("pos_mask"), device=device, dtype=torch.bool)
        if zero_target is None or pos_target_log is None or pos_mask is None:
            raise ValueError("Missing hurdle sample targets")
        return {
            **mode_info,
            "y_row": _flatten_batch_tensor(batch.get("label"), device=device, dtype=torch.float32),
            "zero_target": zero_target,
            "pos_target_log": pos_target_log,
            "pos_mask": pos_mask,
        }

    raise ValueError("Unsupported hurdle main supervision mode")


def _compute_hurdle_positive_loss_bundle(
    *,
    u_pred: Optional[torch.Tensor],
    pos_target_log: Optional[torch.Tensor],
    pos_mask: Optional[torch.Tensor],
    sample_weights: Optional[torch.Tensor],
    dynamic_ctx: Optional[Dict[str, Any]],
    dynamic_task_name: str = "hurdle",
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    zero = _zeros_like_scalar(device, dtype)
    empty_stats = {
        "positive_count": 0,
        "nonempty_bins": 0,
        "bin_ids": [],
        "bin_counts": [],
        "bin_mean_losses": [],
    }
    if (
        u_pred is None
        or pos_target_log is None
        or pos_mask is None
        or not torch.is_tensor(u_pred)
        or not torch.is_tensor(pos_target_log)
        or not torch.is_tensor(pos_mask)
    ):
        return {
            "loss_total": zero,
            "loss_log": zero,
            "loss_rel": zero,
            "loss_under": zero,
            "positive_count": 0,
            "stats": empty_stats,
        }

    # 穗任务头回归旧仓库简洁语义：
    # 正样本监督固定为 SmoothL1(u_pred, log1p(target))，不再做分桶均衡聚合。
    valid = pos_mask.bool() & torch.isfinite(u_pred) & torch.isfinite(pos_target_log)
    pos_count = int(valid.sum().item())
    if pos_count <= 0:
        return {
            "loss_total": zero,
            "loss_log": zero,
            "loss_rel": zero,
            "loss_under": zero,
            "positive_count": 0,
            "stats": empty_stats,
        }
    reg = F.smooth_l1_loss(
        u_pred[valid],
        pos_target_log[valid].to(dtype=u_pred.dtype),
        reduction="none",
    )
    if sample_weights is None:
        reg_weights = torch.ones_like(reg, dtype=reg.dtype)
    else:
        if not torch.is_tensor(sample_weights):
            raise ValueError("hurdle positive sample_weights must be a tensor when provided")
        sample_weights = sample_weights.to(device=u_pred.device)
        if sample_weights.dim() > 1:
            sample_weights = sample_weights.view(sample_weights.shape[0], -1)[:, 0]
        if sample_weights.shape[0] != valid.shape[0]:
            raise ValueError(
                "hurdle positive sample_weights shape mismatch: "
                f"len(weights)={sample_weights.shape[0]} len(valid)={valid.shape[0]}"
            )
        reg_weights = sample_weights[valid].to(dtype=reg.dtype)
    reg_weights = _apply_protocol_dynamic_weight(
        reg_weights,
        reg,
        task_name=dynamic_task_name,
        dynamic_ctx=dynamic_ctx,
    )
    loss = _weighted_mean_loss(reg, reg_weights)
    return {
        "loss_total": loss,
        "loss_log": loss,
        "loss_rel": zero,
        "loss_under": zero,
        "positive_count": pos_count,
        "stats": {
            "positive_count": pos_count,
            "nonempty_bins": 0,
            "bin_ids": [],
            "bin_counts": [],
            "bin_mean_losses": [],
        },
    }


def _regression_target_in_loss_space(
    values: torch.Tensor,
    *,
    target_transform: str,
) -> torch.Tensor:
    if str(target_transform).strip().lower() == "log1p":
        return torch.log1p(values.clamp(min=0.0))
    return values


def _classification_loss_vec(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    class_weights: Optional[torch.Tensor],
    label_smoothing: float,
) -> torch.Tensor:
    if label_smoothing > 0.0:
        log_probs = F.log_softmax(logits, dim=1)
        num_classes = log_probs.size(1)
        smooth = min(max(float(label_smoothing), 0.0), 1.0)
        true_dist = torch.full_like(log_probs, smooth / max(num_classes - 1, 1))
        true_dist.scatter_(1, labels.unsqueeze(1), 1.0 - smooth)
        if class_weights is not None:
            return -(true_dist * log_probs * class_weights.unsqueeze(0)).sum(dim=1)
        return -(true_dist * log_probs).sum(dim=1)
    return F.cross_entropy(logits, labels, weight=class_weights, reduction="none")


def _classification_expected_distance_vec(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    num_classes = probs.size(1)
    class_idx = torch.arange(num_classes, device=logits.device).unsqueeze(0)
    dist = torch.abs(class_idx - labels.unsqueeze(1)).to(dtype=probs.dtype)
    return (probs * dist).sum(dim=1)


def _classification_objective(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    class_weights: Optional[torch.Tensor],
    label_smoothing: float,
    focal_gamma: float,
    ordinal_lambda: float,
    weight_vec: torch.Tensor,
) -> torch.Tensor:
    if logits.numel() == 0 or labels.numel() == 0:
        return _zeros_like_scalar(logits.device, logits.dtype)

    loss_vec = _classification_loss_vec(
        logits,
        labels,
        class_weights=class_weights,
        label_smoothing=label_smoothing,
    )
    if focal_gamma > 0.0:
        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        loss_vec = loss_vec * torch.pow(1.0 - pt, focal_gamma)
    loss = _weighted_mean_loss(loss_vec, weight_vec.to(dtype=loss_vec.dtype))

    if ordinal_lambda > 0.0:
        ordinal_vec = _classification_expected_distance_vec(logits, labels)
        ordinal_loss = _weighted_mean_loss(ordinal_vec, weight_vec.to(dtype=ordinal_vec.dtype))
        loss = loss + ordinal_lambda * ordinal_loss
    return loss


def _compute_group_targets_for_batch(
    batch: Dict[str, Any],
    *,
    task_type: str,
    final_output_unit: str,
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    group_index = _flatten_batch_tensor(
        batch.get("base_group_index"), device=device, dtype=torch.long
    )
    if group_index is None:
        return {
            "group_index": None,
            "group_target": None,
            "group_zero_target": None,
            "group_pos_target_log": None,
            "group_pos_mask": None,
        }

    out: Dict[str, Optional[torch.Tensor]] = {"group_index": group_index}

    def _masked_group_mean(
        value: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        unique_groups, inverse = torch.unique(group_index, sorted=True, return_inverse=True)
        n_groups = int(unique_groups.shape[0])
        sum_vec = value.new_zeros((n_groups,))
        cnt_vec = value.new_zeros((n_groups,))
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).view(-1)
        if valid_idx.numel() > 0:
            inv_valid = inverse.index_select(0, valid_idx)
            sum_vec.index_add_(0, inv_valid, value.index_select(0, valid_idx))
            cnt_vec.index_add_(0, inv_valid, value.new_ones((int(valid_idx.numel()),)))
        mean_vec = sum_vec / cnt_vec.clamp(min=1.0)
        mean_vec = torch.where(
            cnt_vec > 0,
            mean_vec,
            mean_vec.new_full(mean_vec.shape, float("nan")),
        )
        return mean_vec, cnt_vec > 0

    def _masked_group_mode(
        value: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        unique_groups, inverse = torch.unique(group_index, sorted=True, return_inverse=True)
        n_groups = int(unique_groups.shape[0])
        mode_vec = value.new_full((n_groups,), float("nan"))
        valid_vec = torch.zeros((n_groups,), dtype=torch.bool, device=value.device)
        value_long = value.long()
        for gid in range(n_groups):
            member_mask = (inverse == gid) & valid_mask
            if not bool(member_mask.any().item()):
                continue
            vals = value_long[member_mask]
            if vals.numel() == 0:
                continue
            max_label = int(torch.max(vals).item())
            if max_label < 0:
                continue
            counts = torch.bincount(vals.clamp(min=0), minlength=max_label + 1)
            top = torch.nonzero(counts == counts.max(), as_tuple=False).view(-1)
            if top.numel() == 0:
                continue
            mode_vec[gid] = float(torch.max(top).item())
            valid_vec[gid] = True
        return mode_vec, valid_vec

    # sample-level 主语义下，context aux target 默认取 sample label；
    # 若 batch 显式给出 context_aux_target，则优先使用该字段。
    context_aux_target = _flatten_batch_tensor(
        batch.get("context_aux_target"),
        device=device,
        dtype=torch.float32,
    )
    if context_aux_target is None:
        context_aux_target = _flatten_batch_tensor(
            batch.get("label"),
            device=device,
            dtype=torch.float32,
        )
    context_aux_mask = _flatten_batch_tensor(
        batch.get("context_aux_mask"),
        device=device,
        dtype=torch.bool,
    )
    if context_aux_mask is None:
        context_aux_mask = _flatten_batch_tensor(
            batch.get("label_mask"),
            device=device,
            dtype=torch.bool,
        )
    if context_aux_target is not None and context_aux_mask is None:
        context_aux_mask = torch.isfinite(context_aux_target)

    # legacy group-final 模式优先复用 batch 中已提供的 group contract。
    legacy_group_target = _flatten_batch_tensor(
        batch.get("group_target"),
        device=device,
        dtype=torch.float32,
    )
    if final_output_unit == "group" and legacy_group_target is not None:
        group_target_group, group_valid_group = _masked_group_mean(
            legacy_group_target,
            torch.isfinite(legacy_group_target),
        )
    elif context_aux_target is not None and context_aux_mask is not None:
        valid = context_aux_mask.bool() & torch.isfinite(context_aux_target)
        if task_type == "classification":
            group_target_group, group_valid_group = _masked_group_mode(
                context_aux_target,
                valid,
            )
        else:
            group_target_group, group_valid_group = _masked_group_mean(
                context_aux_target,
                valid,
            )
    else:
        group_target_group, group_valid_group = None, None

    out["group_target"] = group_target_group

    if task_type == "hurdle":
        if (
            final_output_unit == "group"
            and batch.get("group_zero_target") is not None
            and batch.get("group_pos_target_log") is not None
            and batch.get("group_pos_mask") is not None
        ):
            group_zero_target = _flatten_batch_tensor(
                batch.get("group_zero_target"),
                device=device,
                dtype=torch.float32,
            )
            group_pos_target_log = _flatten_batch_tensor(
                batch.get("group_pos_target_log"),
                device=device,
                dtype=torch.float32,
            )
            group_pos_mask = _flatten_batch_tensor(
                batch.get("group_pos_mask"),
                device=device,
                dtype=torch.float32,
            )
            out["group_zero_target"] = (
                _group_mean_tensor(group_zero_target, group_index)[0]
                if group_zero_target is not None
                else None
            )
            out["group_pos_target_log"] = (
                _group_mean_tensor(group_pos_target_log, group_index)[0]
                if group_pos_target_log is not None
                else None
            )
            out["group_pos_mask"] = (
                _group_mean_tensor(group_pos_mask, group_index)[0] > 0.0
                if group_pos_mask is not None
                else None
            )
        else:
            if group_target_group is None or group_valid_group is None:
                out["group_zero_target"] = None
                out["group_pos_target_log"] = None
                out["group_pos_mask"] = None
            else:
                group_zero_target = torch.where(
                    group_valid_group,
                    (group_target_group > 0.0).to(dtype=group_target_group.dtype),
                    group_target_group.new_full(group_target_group.shape, float("nan")),
                )
                group_pos_mask = (
                    group_valid_group
                    & torch.isfinite(group_target_group)
                    & (group_target_group > 0.0)
                )
                group_pos_target_log = torch.where(
                    group_pos_mask,
                    torch.log1p(group_target_group.clamp(min=0.0)),
                    group_target_group.new_full(group_target_group.shape, float("nan")),
                )
                out["group_zero_target"] = group_zero_target
                out["group_pos_target_log"] = group_pos_target_log
                out["group_pos_mask"] = group_pos_mask
    else:
        out["group_zero_target"] = None
        out["group_pos_target_log"] = None
        out["group_pos_mask"] = None
    return out


def _compute_protocol_aux_losses(
    cfg: Dict[str, Any],
    outputs: Dict[str, Any],
    batch: Dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    training_cfg = cfg.get("training", {}) or {}
    quality_aux_cfg = dict(training_cfg.get("station_quality_aux", {}) or {})
    availability_aux_cfg = dict(training_cfg.get("station_availability_aux", {}) or {})
    g_aux_cfg = dict(training_cfg.get("g_aux", {}) or {})
    g_aux_enabled = bool(g_aux_cfg.get("enabled", True))
    g_aux_weight = max(float(g_aux_cfg.get("weight", 0.05)), 0.0)

    aux_losses: Dict[str, torch.Tensor] = {
        "station_prior_reg_loss": outputs.get("station_prior_reg_loss")
        if torch.is_tensor(outputs.get("station_prior_reg_loss"))
        else _zeros_like_scalar(device, dtype),
        "station_quality_reg_loss": _zeros_like_scalar(device, dtype),
        "quality_aux_loss": _zeros_like_scalar(device, dtype),
        "station_availability_aux_loss": _zeros_like_scalar(device, dtype),
        "residual_reg_loss": _zeros_like_scalar(device, dtype),
        "base_aux_loss": _zeros_like_scalar(device, dtype),
        "sat_retention_loss": _zeros_like_scalar(device, dtype),
        "img_retention_loss": _zeros_like_scalar(device, dtype),
        "tail_local_scale_aux_loss": _zeros_like_scalar(device, dtype),
        "tail_underpred_penalty_loss": _zeros_like_scalar(device, dtype),
        "station_trend_aux_loss": _zeros_like_scalar(device, dtype),
        "station_memory_usage_reg_loss": _zeros_like_scalar(device, dtype),
        "g_aux_loss": _zeros_like_scalar(device, dtype),
    }

    quality_logits = outputs.get("quality_logits")
    if torch.is_tensor(quality_logits) and bool(quality_aux_cfg.get("enabled", False)):
        quality_target = _flatten_batch_tensor(
            batch.get("station_quality_observed_code"),
            device=device,
            dtype=torch.long,
        )
        if quality_target is not None:
            observed_only = bool(quality_aux_cfg.get("observed_only", False))
            valid_mask = quality_target >= 0
            if observed_only:
                observed_mask = _flatten_batch_tensor(
                    batch.get("station_observed_mask"),
                    device=device,
                    dtype=torch.bool,
                )
                if observed_mask is not None:
                    valid_mask = valid_mask & observed_mask.bool()
            if bool(valid_mask.any().item()):
                aux_losses["quality_aux_loss"] = float(
                    quality_aux_cfg.get("weight", 0.0)
                ) * F.cross_entropy(
                    quality_logits[valid_mask],
                    quality_target[valid_mask].long(),
                )

    availability_logits = outputs.get("station_availability_logits")
    if torch.is_tensor(availability_logits) and bool(availability_aux_cfg.get("enabled", False)):
        availability_target = _flatten_batch_tensor(
            batch.get("station_availability_code"),
            device=device,
            dtype=torch.long,
        )
        if availability_target is not None:
            valid_mask = availability_target >= 0
            if bool(valid_mask.any().item()):
                aux_losses["station_availability_aux_loss"] = float(
                    availability_aux_cfg.get("weight", 0.0)
                ) * F.cross_entropy(
                    availability_logits[valid_mask],
                    availability_target[valid_mask].long(),
                )
    g_pred = outputs.get("g_only_pred")
    if g_aux_enabled and g_aux_weight > 0.0 and g_pred is not None:
        task_type = str(cfg.get("task_type", "")).strip().lower()
        labels = _flatten_batch_tensor(batch.get("label"), device=device, dtype=torch.float32)
        label_mask = _flatten_batch_tensor(batch.get("label_mask"), device=device, dtype=torch.bool)
        weight_vec = _flatten_batch_tensor(batch.get("weight"), device=device, dtype=torch.float32)
        if labels is not None and label_mask is not None:
            if weight_vec is None:
                weight_vec = torch.ones_like(labels, dtype=torch.float32, device=device)
            target_transform = str(cfg.get("target_transform", "identity")).strip().lower()
            if task_type == "regression" and torch.is_tensor(g_pred):
                pred = g_pred.view(g_pred.shape[0], -1)[:, 0] if g_pred.dim() > 1 else g_pred
                target = _regression_target_in_loss_space(labels, target_transform=target_transform)
                valid = label_mask.bool() & torch.isfinite(pred) & torch.isfinite(target)
                if bool(valid.any().item()):
                    loss_vec = F.smooth_l1_loss(
                        pred[valid],
                        target[valid].to(dtype=pred.dtype),
                        reduction="none",
                    )
                    aux_losses["g_aux_loss"] = (
                        _weighted_mean_loss(loss_vec, weight_vec[valid].to(dtype=loss_vec.dtype))
                        * g_aux_weight
                    ).to(dtype=dtype)
            elif task_type == "classification" and torch.is_tensor(g_pred):
                labels_long = labels.long()
                valid = label_mask.bool() & torch.isfinite(labels)
                if bool(valid.any().item()):
                    loss_vec = F.cross_entropy(
                        g_pred[valid],
                        labels_long[valid],
                        reduction="none",
                    )
                    aux_losses["g_aux_loss"] = (
                        _weighted_mean_loss(loss_vec, weight_vec[valid].to(dtype=loss_vec.dtype))
                        * g_aux_weight
                    ).to(dtype=dtype)
            elif task_type == "hurdle" and isinstance(g_pred, (tuple, list)) and len(g_pred) == 2:
                logit_z = g_pred[0].view(-1)
                pred_pos = g_pred[1].view(-1)
                zero_target = (labels > 0).to(dtype=logit_z.dtype)
                pos_target = torch.log1p(labels.clamp(min=0.0))
                valid_zero = label_mask.bool() & torch.isfinite(logit_z) & torch.isfinite(labels)
                pieces: List[torch.Tensor] = []
                if bool(valid_zero.any().item()):
                    bce = F.binary_cross_entropy_with_logits(
                        logit_z[valid_zero],
                        zero_target[valid_zero],
                        reduction="none",
                    )
                    pieces.append(
                        _weighted_mean_loss(bce, weight_vec[valid_zero].to(dtype=bce.dtype))
                    )
                valid_pos = valid_zero & (labels > 0) & torch.isfinite(pred_pos)
                if bool(valid_pos.any().item()):
                    reg = F.smooth_l1_loss(
                        pred_pos[valid_pos],
                        pos_target[valid_pos].to(dtype=pred_pos.dtype),
                        reduction="none",
                    )
                    pieces.append(
                        _weighted_mean_loss(reg, weight_vec[valid_pos].to(dtype=reg.dtype))
                    )
                if pieces:
                    aux_losses["g_aux_loss"] = (
                        torch.stack(
                            [piece.to(device=device, dtype=dtype) for piece in pieces]
                        ).mean()
                        * g_aux_weight
                    )
    return aux_losses


def _resolve_protocol_tail_profile(
    cfg: Dict[str, Any],
    *,
    task_type: str,
    unit: str,
    component: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    training_cfg = cfg.get("training", {}) or {}
    extreme_cfg = dict(training_cfg.get("extreme_sample_weighting", {}) or {})
    if not bool(extreme_cfg.get("enabled", False)):
        return None
    apply_to = set(
        _normalize_task_set(
            extreme_cfg.get("apply_to", ["regression", "hurdle"]), ["regression", "hurdle"]
        )
    )
    if str(task_type).lower() not in apply_to:
        return None
    resolved_unit = str(unit).strip().lower()
    resolved_component = str(component or "").strip().lower()
    if str(task_type).lower() == "hurdle" and resolved_unit == "group":
        # group hurdle 的 tail weighting 现在只允许基于 group_target 的 group_profile。
        if resolved_component not in {"", "target", "group_target"}:
            raise ValueError(
                "Current hurdle group tail weighting only supports group_target-based group_profile; "
                f"got component={resolved_component!r}."
            )
        profile = extreme_cfg.get("group_profile")
    else:
        profile = extreme_cfg.get(f"{resolved_unit}_profile")
    if not isinstance(profile, dict) or not bool(profile.get("active", False)):
        return None
    return profile


def _compose_protocol_loss_weights(
    base_weights: torch.Tensor,
    raw_targets: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
    profile: Optional[Dict[str, Any]],
) -> torch.Tensor:
    weight_vec = base_weights.to(dtype=raw_targets.dtype)
    if profile is None:
        return weight_vec
    tail_weight = compute_quantile_tail_weights(
        raw_targets.detach(),
        profile=profile,
        valid_mask=valid_mask,
    )
    return weight_vec * tail_weight[valid_mask].to(dtype=weight_vec.dtype)


def _compute_loss_group_sample_protocol(
    cfg: Dict[str, Any],
    outputs: Dict[str, Any],
    batch: Dict[str, Any],
    device: torch.device,
    class_weights: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    runtime = build_supervision_runtime_view(cfg)
    task_type = str(cfg["task_type"]).lower()
    base_input_unit = str(runtime["base_input_unit"] or "sample")
    final_output_unit = str(runtime["final_output_unit"])
    loader_unit = resolve_effective_loader_unit(cfg)
    uses_image_residual = bool(runtime["uses_image_residual"])
    labels = batch["label"].to(device, non_blocking=True)
    label_mask = batch["label_mask"].to(device, non_blocking=True).bool()
    weights = batch["weight"].to(device, non_blocking=True).float()
    training_cfg = cfg.get("training", {}) or {}
    base_aux_cfg = training_cfg.get("base_aux", {}) or {}
    context_aux_enabled = bool(
        training_cfg.get(
            "context_aux_enabled",
            base_aux_cfg.get("enabled", False),
        )
    )
    context_aux_loss_weight = max(
        float(
            training_cfg.get(
                "context_aux_loss_weight",
                base_aux_cfg.get(
                    "weight",
                    training_cfg.get("base_loss_weight", 0.0),
                ),
            )
        ),
        0.0,
    )
    context_base_aux_weight = context_aux_loss_weight if context_aux_enabled else 0.0
    visual_refinement_aux_enabled = bool(training_cfg.get("visual_refinement_aux_enabled", False))
    visual_refinement_aux_loss_weight = max(
        float(training_cfg.get("visual_refinement_aux_loss_weight", 0.0)),
        0.0,
    )
    visual_refinement_aux_weight = (
        visual_refinement_aux_loss_weight if visual_refinement_aux_enabled else 0.0
    )
    target_transform = str(cfg.get("target_transform", "identity")).strip().lower()
    dynamic_ctx = _resolve_protocol_dynamic_weight_context(cfg)
    pred_value = outputs.get("pred")
    base_value = outputs.get("context_pred", outputs.get("context_base", outputs.get("base")))
    residual_value = outputs.get(
        "visual_refinement",
        outputs.get("sample_residual", outputs.get("residual")),
    )
    group_meta = _compute_group_targets_for_batch(
        batch,
        task_type=task_type,
        final_output_unit=final_output_unit,
        device=device,
    )
    group_index = group_meta["group_index"]
    sample_tail_profile = _resolve_protocol_tail_profile(cfg, task_type=task_type, unit="sample")
    group_tail_profile = _resolve_protocol_tail_profile(cfg, task_type=task_type, unit="group")

    if not bool(label_mask.any().item()):
        return None

    def _set_default_outputs(dtype: torch.dtype) -> None:
        outputs["supervision_base_loss"] = _zeros_like_scalar(device, torch.float32)
        outputs["supervision_context_aux_loss"] = _zeros_like_scalar(device, torch.float32)
        outputs["supervision_pred_loss"] = _zeros_like_scalar(device, torch.float32)
        outputs["supervision_visual_refinement_aux_loss"] = _zeros_like_scalar(
            device, torch.float32
        )
        outputs["supervision_residual_loss"] = _zeros_like_scalar(device, torch.float32)
        outputs["supervision_residual_zero_mean_penalty"] = _zeros_like_scalar(
            device, torch.float32
        )
        outputs["context_aux_loss"] = _zeros_like_scalar(device, torch.float32)
        outputs["visual_refinement_aux_loss"] = _zeros_like_scalar(device, torch.float32)
        outputs["main_task_loss"] = _zeros_like_scalar(device, dtype).detach()

    def _compose_full_weight_vector(
        *,
        base_weights: torch.Tensor,
        raw_targets: torch.Tensor,
        valid_mask: torch.Tensor,
        profile: Optional[Dict[str, Any]],
    ) -> torch.Tensor:
        # active protocol 的权重统一做成“完整向量”，后续 zero/pos 头共用同一套基础权重。
        full = torch.zeros_like(raw_targets, dtype=base_weights.dtype)
        if not bool(valid_mask.any().item()):
            return full
        composed = _compose_protocol_loss_weights(
            base_weights[valid_mask],
            raw_targets.to(dtype=base_weights.dtype),
            valid_mask=valid_mask,
            profile=profile,
        )
        full[valid_mask] = composed.to(dtype=full.dtype)
        return full

    if task_type == "regression":
        if not torch.is_tensor(pred_value):
            raise ValueError("Missing regression prediction tensor")
        pred_value = (
            pred_value.view(pred_value.shape[0], -1)[:, 0] if pred_value.dim() > 1 else pred_value
        )
        target_loss = _regression_target_in_loss_space(labels, target_transform=target_transform)

        if final_output_unit == "group":
            valid = label_mask & torch.isfinite(target_loss) & torch.isfinite(pred_value)
            if not bool(valid.any().item()):
                return None
            loss_vec = F.smooth_l1_loss(
                pred_value[valid], target_loss[valid].to(dtype=pred_value.dtype), reduction="none"
            )
            weight_vec = _compose_protocol_loss_weights(
                weights[valid].to(dtype=loss_vec.dtype),
                labels.to(dtype=loss_vec.dtype),
                valid_mask=valid,
                profile=group_tail_profile,
            )
            main_loss = _weighted_mean_loss(loss_vec, weight_vec)
            _set_default_outputs(main_loss.dtype)
            outputs["supervision_base_loss"] = main_loss.detach().to(torch.float32)
            outputs["supervision_context_aux_loss"] = main_loss.detach().to(torch.float32)
            outputs["context_aux_loss"] = main_loss.detach().to(torch.float32)
            outputs["main_task_loss"] = main_loss.detach()
            aux_losses = _compute_protocol_aux_losses(
                cfg, outputs, batch, device=device, dtype=main_loss.dtype
            )
            outputs.update(aux_losses)
            total = main_loss + sum(aux_losses.values())
            outputs["loss_total"] = total.detach()
            return total

        base_loss = _zeros_like_scalar(device, pred_value.dtype)
        final_loss = _zeros_like_scalar(device, pred_value.dtype)
        visual_refinement_aux_loss = _zeros_like_scalar(device, pred_value.dtype)

        valid = label_mask & torch.isfinite(target_loss) & torch.isfinite(pred_value)
        if bool(valid.any().item()):
            final_vec = F.smooth_l1_loss(
                pred_value[valid], target_loss[valid].to(dtype=pred_value.dtype), reduction="none"
            )
            final_weight = _compose_protocol_loss_weights(
                weights[valid].to(dtype=final_vec.dtype),
                labels.to(dtype=final_vec.dtype),
                valid_mask=valid,
                profile=sample_tail_profile,
            )
            final_loss = _weighted_mean_loss(final_vec, final_weight)

        if base_input_unit == "group":
            base_group_pred = outputs.get(
                "context_group_pred_diagnostic",
                outputs.get("base_group_pred"),
            )
            group_target = group_meta["group_target"]
            if not torch.is_tensor(base_group_pred) or group_target is None:
                raise ValueError(
                    "Missing direct group regression base predictions/targets for base(group)"
                )
            group_target_loss = _regression_target_in_loss_space(
                group_target, target_transform=target_transform
            )
            group_valid = torch.isfinite(group_target_loss) & torch.isfinite(base_group_pred)
            if bool(group_valid.any().item()):
                group_weight = _compose_protocol_loss_weights(
                    torch.ones_like(group_target_loss[group_valid], dtype=base_group_pred.dtype),
                    group_target.to(dtype=base_group_pred.dtype),
                    valid_mask=group_valid,
                    profile=group_tail_profile,
                )
                base_vec = F.smooth_l1_loss(
                    base_group_pred[group_valid],
                    group_target_loss[group_valid].to(dtype=base_group_pred.dtype),
                    reduction="none",
                )
                base_loss = _weighted_mean_loss(base_vec, group_weight)
        else:
            if not torch.is_tensor(base_value):
                raise ValueError("Missing sample regression base predictions for base(sample)")
            base_pred = (
                base_value.view(base_value.shape[0], -1)[:, 0]
                if base_value.dim() > 1
                else base_value
            )
            base_valid = label_mask & torch.isfinite(target_loss) & torch.isfinite(base_pred)
            if bool(base_valid.any().item()):
                base_vec = F.smooth_l1_loss(
                    base_pred[base_valid],
                    target_loss[base_valid].to(dtype=base_pred.dtype),
                    reduction="none",
                )
                base_weight = _compose_protocol_loss_weights(
                    weights[base_valid].to(dtype=base_vec.dtype),
                    labels.to(dtype=base_vec.dtype),
                    valid_mask=base_valid,
                    profile=sample_tail_profile,
                )
                base_loss = _weighted_mean_loss(base_vec, base_weight)

        if (
            visual_refinement_aux_weight > 0.0
            and uses_image_residual
            and torch.is_tensor(residual_value)
        ):
            residual_pred = (
                residual_value.view(residual_value.shape[0], -1)[:, 0]
                if residual_value.dim() > 1
                else residual_value
            )
            if torch.is_tensor(base_value):
                base_detached = base_value.detach()
                base_detached = (
                    base_detached.view(base_detached.shape[0], -1)[:, 0]
                    if base_detached.dim() > 1
                    else base_detached
                )
                # visual_refinement_aux 的监督目标是 y_sample - stopgrad(context_pred)。
                # 该目标不是 sample-to-group residual，更不是 sample-group_mean residual。
                visual_refinement_aux_target = target_loss - base_detached.to(
                    dtype=target_loss.dtype
                )
            else:
                visual_refinement_aux_target = None
            if visual_refinement_aux_target is not None:
                residual_valid = (
                    label_mask
                    & torch.isfinite(visual_refinement_aux_target)
                    & torch.isfinite(residual_pred)
                )
                if bool(residual_valid.any().item()):
                    residual_vec = F.smooth_l1_loss(
                        residual_pred[residual_valid],
                        visual_refinement_aux_target[residual_valid].to(dtype=residual_pred.dtype),
                        reduction="none",
                    )
                    residual_weight = _compose_protocol_loss_weights(
                        weights[residual_valid].to(dtype=residual_vec.dtype),
                        labels.to(dtype=residual_vec.dtype),
                        valid_mask=residual_valid,
                        profile=sample_tail_profile,
                    )
                    visual_refinement_aux_loss = _weighted_mean_loss(
                        residual_vec,
                        residual_weight,
                    )

        weighted_base_loss = base_loss * context_base_aux_weight
        weighted_visual_refinement_aux_loss = (
            visual_refinement_aux_loss * visual_refinement_aux_weight
        )
        main_loss = final_loss + weighted_base_loss + weighted_visual_refinement_aux_loss
        _set_default_outputs(main_loss.dtype)
        outputs["supervision_base_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["supervision_context_aux_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["supervision_pred_loss"] = final_loss.detach().to(torch.float32)
        outputs["supervision_visual_refinement_aux_loss"] = (
            weighted_visual_refinement_aux_loss.detach().to(torch.float32)
        )
        outputs["visual_refinement_aux_loss"] = weighted_visual_refinement_aux_loss.detach().to(
            torch.float32
        )
        outputs["supervision_residual_loss"] = weighted_visual_refinement_aux_loss.detach().to(
            torch.float32
        )  # legacy alias
        outputs["context_aux_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["main_task_loss"] = main_loss.detach()
        aux_losses = _compute_protocol_aux_losses(
            cfg, outputs, batch, device=device, dtype=main_loss.dtype
        )
        outputs.update(aux_losses)
        total = main_loss + sum(aux_losses.values())
        outputs["loss_total"] = total.detach()
        return total

    if task_type == "classification":
        if not torch.is_tensor(pred_value):
            raise ValueError("Missing classification logits")
        labels_long = labels.long()
        cls_cfg = (cfg.get("training", {}) or {}).get("classification", {}) or {}
        label_smoothing = float(cls_cfg.get("label_smoothing", 0.0))
        focal_gamma = float(cls_cfg.get("focal_gamma", 0.0))
        ordinal_lambda = float(cls_cfg.get("ordinal_distance_lambda", 0.0))

        if final_output_unit == "group":
            valid = label_mask & torch.isfinite(labels)
            if not bool(valid.any().item()):
                return None
            main_loss = _classification_objective(
                pred_value[valid],
                labels_long[valid],
                class_weights=class_weights,
                label_smoothing=label_smoothing,
                focal_gamma=focal_gamma,
                ordinal_lambda=ordinal_lambda,
                weight_vec=weights[valid],
            )
            _set_default_outputs(main_loss.dtype)
            outputs["supervision_base_loss"] = main_loss.detach().to(torch.float32)
            outputs["supervision_context_aux_loss"] = main_loss.detach().to(torch.float32)
            outputs["context_aux_loss"] = main_loss.detach().to(torch.float32)
            outputs["main_task_loss"] = main_loss.detach()
            aux_losses = _compute_protocol_aux_losses(
                cfg, outputs, batch, device=device, dtype=main_loss.dtype
            )
            outputs.update(aux_losses)
            total = main_loss + sum(aux_losses.values())
            outputs["loss_total"] = total.detach()
            return total

        final_valid = label_mask
        final_loss = _classification_objective(
            pred_value[final_valid],
            labels_long[final_valid],
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
            ordinal_lambda=ordinal_lambda,
            weight_vec=weights[final_valid],
        )

        base_loss = _zeros_like_scalar(device, final_loss.dtype)
        if base_input_unit == "group":
            base_group_pred = outputs.get(
                "context_group_pred_diagnostic",
                outputs.get("base_group_pred"),
            )
            group_target = group_meta["group_target"]
            if not torch.is_tensor(base_group_pred) or group_target is None:
                raise ValueError(
                    "Missing direct group classification base predictions/targets for base(group)"
                )
            group_target_long = torch.round(group_target).long()
            group_valid = (
                torch.isfinite(group_target)
                if torch.is_floating_point(group_target)
                else torch.ones_like(group_target, dtype=torch.bool)
            )
            if bool(group_valid.any().item()):
                group_weight = torch.ones_like(
                    group_target[group_valid], dtype=base_group_pred.dtype
                )
                base_loss = _classification_objective(
                    base_group_pred[group_valid],
                    group_target_long[group_valid],
                    class_weights=class_weights,
                    label_smoothing=label_smoothing,
                    focal_gamma=focal_gamma,
                    ordinal_lambda=ordinal_lambda,
                    weight_vec=group_weight,
                )
        else:
            if not torch.is_tensor(base_value):
                raise ValueError("Missing sample classification base logits for base(sample)")
            base_loss = _classification_objective(
                base_value[final_valid],
                labels_long[final_valid],
                class_weights=class_weights,
                label_smoothing=label_smoothing,
                focal_gamma=focal_gamma,
                ordinal_lambda=ordinal_lambda,
                weight_vec=weights[final_valid],
            )

        visual_refinement_aux_loss = _zeros_like_scalar(device, final_loss.dtype)
        if (
            visual_refinement_aux_weight > 0.0
            and uses_image_residual
            and torch.is_tensor(residual_value)
            and torch.is_tensor(base_value)
        ):
            aux_logits = base_value.detach().to(dtype=residual_value.dtype) + residual_value
            visual_refinement_aux_loss = _classification_objective(
                aux_logits[final_valid],
                labels_long[final_valid],
                class_weights=class_weights,
                label_smoothing=label_smoothing,
                focal_gamma=focal_gamma,
                ordinal_lambda=ordinal_lambda,
                weight_vec=weights[final_valid],
            )

        weighted_base_loss = base_loss * context_base_aux_weight
        weighted_visual_refinement_aux_loss = (
            visual_refinement_aux_loss * visual_refinement_aux_weight
        )
        main_loss = final_loss + weighted_base_loss + weighted_visual_refinement_aux_loss
        _set_default_outputs(main_loss.dtype)
        outputs["supervision_base_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["supervision_context_aux_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["supervision_pred_loss"] = final_loss.detach().to(torch.float32)
        outputs["supervision_visual_refinement_aux_loss"] = (
            weighted_visual_refinement_aux_loss.detach().to(torch.float32)
        )
        outputs["visual_refinement_aux_loss"] = weighted_visual_refinement_aux_loss.detach().to(
            torch.float32
        )
        outputs["supervision_residual_loss"] = weighted_visual_refinement_aux_loss.detach().to(
            torch.float32
        )
        outputs["context_aux_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["main_task_loss"] = main_loss.detach()
        aux_losses = _compute_protocol_aux_losses(
            cfg, outputs, batch, device=device, dtype=main_loss.dtype
        )
        outputs.update(aux_losses)
        total = main_loss + sum(aux_losses.values())
        outputs["loss_total"] = total.detach()
        return total

    if task_type == "hurdle":
        if not isinstance(pred_value, tuple):
            raise ValueError("Missing hurdle prediction tuple")
        final_zero_logit, final_pos = pred_value

        main_supervision = _select_hurdle_main_supervision_targets(
            task_type=task_type,
            final_output_unit=final_output_unit,
            loader_unit=loader_unit,
            mixed_granularity_active=False,
            batch=batch,
            group_meta=group_meta,
            device=device,
        )

        if final_output_unit == "group":
            if main_supervision["mode"] != "direct_group_standard":
                raise ValueError(
                    "group-final hurdle active main loss must route to direct_group_standard supervision"
                )
            group_target = main_supervision["y_row"]
            group_zero_target = main_supervision["zero_target"]
            group_pos_target_log = main_supervision["pos_target_log"]
            group_pos_mask = main_supervision["pos_mask"]
            if group_index is None:
                raise ValueError("Missing group_index for group-final hurdle supervision")
            # 关键修复：
            # group_target 系列监督来自 _group_mean_tensor(...)，顺序是按 group_index 的 unique(sorted)。
            # final_zero_logit/final_pos 默认是 batch 原顺序（广播后顺序），若直接与 group_target 对齐会发生错位配对。
            # 因此 group-final 主损失必须先把预测也聚合到同一 group 顺序，再与 direct-group target 计算损失。
            final_zero_group, _ = _group_mean_tensor(final_zero_logit, group_index)
            final_pos_group, _ = _group_mean_tensor(final_pos, group_index)
            if (
                final_zero_group.shape[0] != group_zero_target.shape[0]
                or final_pos_group.shape[0] != group_pos_target_log.shape[0]
            ):
                raise ValueError(
                    "group-final hurdle alignment mismatch between grouped predictions and grouped targets"
                )
            group_tail_profile = _resolve_protocol_tail_profile(
                cfg,
                task_type=task_type,
                unit="group",
            )
            group_weight_full = _compose_full_weight_vector(
                base_weights=torch.ones_like(group_target, dtype=final_zero_group.dtype),
                raw_targets=group_target.to(dtype=final_zero_group.dtype),
                valid_mask=torch.isfinite(group_target),
                profile=group_tail_profile,
            )
            final_zero_valid = torch.isfinite(final_zero_group) & torch.isfinite(group_zero_target)
            if not bool(final_zero_valid.any().item()):
                return None
            final_zero_vec = F.binary_cross_entropy_with_logits(
                final_zero_group[final_zero_valid],
                group_zero_target[final_zero_valid].to(dtype=final_zero_group.dtype),
                reduction="none",
            )
            final_zero_weight = _apply_protocol_dynamic_weight(
                group_weight_full[final_zero_valid].to(dtype=final_zero_vec.dtype),
                final_zero_vec,
                task_name="hurdle",
                dynamic_ctx=dynamic_ctx,
            )
            final_zero_loss = _weighted_mean_loss(final_zero_vec, final_zero_weight)

            final_pos_bundle = _compute_hurdle_positive_loss_bundle(
                u_pred=final_pos_group,
                pos_target_log=group_pos_target_log,
                pos_mask=group_pos_mask,
                sample_weights=group_weight_full.to(dtype=final_pos_group.dtype),
                dynamic_ctx=dynamic_ctx,
                dynamic_task_name="hurdle",
                device=device,
                dtype=final_zero_loss.dtype,
            )
            final_pos_loss = final_pos_bundle["loss_total"]

            main_loss = final_zero_loss + final_pos_loss
            _set_default_outputs(main_loss.dtype)
            outputs["supervision_pred_loss"] = main_loss.detach().to(torch.float32)
            outputs["main_task_loss"] = main_loss.detach()
            outputs["hurdle_final_zero_loss"] = final_zero_loss.detach().to(torch.float32)
            outputs["hurdle_final_pos_loss"] = final_pos_loss.detach().to(torch.float32)
            outputs["hurdle_final_pos_log_loss"] = (
                final_pos_bundle["loss_log"].detach().to(torch.float32)
            )
            outputs["hurdle_final_pos_rel_loss"] = (
                final_pos_bundle["loss_rel"].detach().to(torch.float32)
            )
            outputs["hurdle_final_pos_under_loss"] = (
                final_pos_bundle["loss_under"].detach().to(torch.float32)
            )
            outputs["hurdle_final_pos_positive_count"] = torch.tensor(
                float(final_pos_bundle["positive_count"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_final_pos_nonempty_bins"] = torch.tensor(
                float(final_pos_bundle["stats"]["nonempty_bins"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_final_pos_bin_counts"] = list(final_pos_bundle["stats"]["bin_counts"])
            outputs["hurdle_final_pos_bin_mean_losses"] = list(
                final_pos_bundle["stats"]["bin_mean_losses"]
            )
            aux_losses = _compute_protocol_aux_losses(
                cfg, outputs, batch, device=device, dtype=main_loss.dtype
            )
            outputs.update(aux_losses)
            total = main_loss + sum(aux_losses.values())
            outputs["loss_total"] = total.detach()
            return total

        if main_supervision["mode"] != "sample_standard":
            raise ValueError(
                "sample-final hurdle active main loss must route to sample_standard supervision"
            )
        zero_target = main_supervision["zero_target"]
        pos_target_log = main_supervision["pos_target_log"]
        pos_mask = main_supervision["pos_mask"]
        sample_weight_full = _compose_full_weight_vector(
            base_weights=weights.to(dtype=final_zero_logit.dtype),
            raw_targets=labels.to(dtype=final_zero_logit.dtype),
            valid_mask=label_mask & torch.isfinite(labels),
            profile=sample_tail_profile,
        )
        final_zero_valid = (
            label_mask & torch.isfinite(final_zero_logit) & torch.isfinite(zero_target)
        )
        final_zero_vec = F.binary_cross_entropy_with_logits(
            final_zero_logit[final_zero_valid],
            zero_target[final_zero_valid].to(dtype=final_zero_logit.dtype),
            reduction="none",
        )
        final_zero_weight = _apply_protocol_dynamic_weight(
            sample_weight_full[final_zero_valid].to(dtype=final_zero_vec.dtype),
            final_zero_vec,
            task_name="hurdle",
            dynamic_ctx=dynamic_ctx,
        )
        final_zero_loss = _weighted_mean_loss(final_zero_vec, final_zero_weight)
        final_pos_loss = _zeros_like_scalar(device, final_zero_loss.dtype)
        final_pos_bundle = _compute_hurdle_positive_loss_bundle(
            u_pred=final_pos,
            pos_target_log=pos_target_log,
            pos_mask=pos_mask,
            sample_weights=sample_weight_full.to(dtype=final_pos.dtype),
            dynamic_ctx=dynamic_ctx,
            dynamic_task_name="hurdle",
            device=device,
            dtype=final_zero_loss.dtype,
        )
        final_pos_loss = final_pos_bundle["loss_total"]

        base_loss = _zeros_like_scalar(device, final_zero_loss.dtype)
        residual_loss = _zeros_like_scalar(device, final_zero_loss.dtype)
        if base_input_unit == "group":
            base_group_pred = outputs.get("base_group_pred")
            if not isinstance(base_group_pred, tuple):
                raise ValueError("Missing direct hurdle group base predictions for base(group)")
            group_zero_target = group_meta["group_zero_target"]
            group_pos_target_log = group_meta["group_pos_target_log"]
            group_pos_mask = group_meta["group_pos_mask"]
            group_target = group_meta["group_target"]
            if (
                group_zero_target is None
                or group_pos_target_log is None
                or group_pos_mask is None
                or group_target is None
            ):
                raise ValueError("Missing hurdle group targets for base(group)")
            base_zero_logit_group, base_pos_group = base_group_pred
            base_zero_valid = torch.isfinite(base_zero_logit_group) & torch.isfinite(
                group_zero_target
            )
            base_zero_vec = F.binary_cross_entropy_with_logits(
                base_zero_logit_group[base_zero_valid],
                group_zero_target[base_zero_valid].to(dtype=base_zero_logit_group.dtype),
                reduction="none",
            )
            base_group_weight_full = _compose_full_weight_vector(
                base_weights=torch.ones_like(group_target, dtype=base_zero_logit_group.dtype),
                raw_targets=group_target.to(dtype=base_zero_logit_group.dtype),
                valid_mask=torch.isfinite(group_target),
                profile=group_tail_profile,
            )
            base_zero_weight = _apply_protocol_dynamic_weight(
                base_group_weight_full[base_zero_valid].to(dtype=base_zero_vec.dtype),
                base_zero_vec,
                task_name="hurdle",
                dynamic_ctx=dynamic_ctx,
            )
            base_zero_loss = _weighted_mean_loss(base_zero_vec, base_zero_weight)
            base_pos_bundle = _compute_hurdle_positive_loss_bundle(
                u_pred=base_pos_group,
                pos_target_log=group_pos_target_log,
                pos_mask=group_pos_mask,
                sample_weights=base_group_weight_full.to(dtype=base_pos_group.dtype),
                dynamic_ctx=dynamic_ctx,
                dynamic_task_name="hurdle",
                device=device,
                dtype=base_zero_loss.dtype,
            )
            base_pos_loss = base_pos_bundle["loss_total"]
            base_loss = base_zero_loss + base_pos_loss
            outputs["hurdle_base_pos_log_loss"] = (
                base_pos_bundle["loss_log"].detach().to(torch.float32)
            )
            outputs["hurdle_base_pos_rel_loss"] = (
                base_pos_bundle["loss_rel"].detach().to(torch.float32)
            )
            outputs["hurdle_base_pos_under_loss"] = (
                base_pos_bundle["loss_under"].detach().to(torch.float32)
            )
            outputs["hurdle_base_pos_positive_count"] = torch.tensor(
                float(base_pos_bundle["positive_count"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_base_pos_nonempty_bins"] = torch.tensor(
                float(base_pos_bundle["stats"]["nonempty_bins"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_base_pos_bin_counts"] = list(base_pos_bundle["stats"]["bin_counts"])
            outputs["hurdle_base_pos_bin_mean_losses"] = list(
                base_pos_bundle["stats"]["bin_mean_losses"]
            )
        else:
            if not isinstance(base_value, tuple):
                raise ValueError("Missing sample hurdle base predictions for base(sample)")
            base_zero_logit, base_pos = base_value
            base_zero_valid = (
                label_mask & torch.isfinite(base_zero_logit) & torch.isfinite(zero_target)
            )
            base_zero_vec = F.binary_cross_entropy_with_logits(
                base_zero_logit[base_zero_valid],
                zero_target[base_zero_valid].to(dtype=base_zero_logit.dtype),
                reduction="none",
            )
            base_zero_weight = _apply_protocol_dynamic_weight(
                sample_weight_full[base_zero_valid].to(dtype=base_zero_vec.dtype),
                base_zero_vec,
                task_name="hurdle",
                dynamic_ctx=dynamic_ctx,
            )
            base_zero_loss = _weighted_mean_loss(base_zero_vec, base_zero_weight)
            base_pos_bundle = _compute_hurdle_positive_loss_bundle(
                u_pred=base_pos,
                pos_target_log=pos_target_log,
                pos_mask=pos_mask,
                sample_weights=sample_weight_full.to(dtype=base_pos.dtype),
                dynamic_ctx=dynamic_ctx,
                dynamic_task_name="hurdle",
                device=device,
                dtype=base_zero_loss.dtype,
            )
            base_pos_loss = base_pos_bundle["loss_total"]
            base_loss = base_zero_loss + base_pos_loss
            outputs["hurdle_base_pos_log_loss"] = (
                base_pos_bundle["loss_log"].detach().to(torch.float32)
            )
            outputs["hurdle_base_pos_rel_loss"] = (
                base_pos_bundle["loss_rel"].detach().to(torch.float32)
            )
            outputs["hurdle_base_pos_under_loss"] = (
                base_pos_bundle["loss_under"].detach().to(torch.float32)
            )
            outputs["hurdle_base_pos_positive_count"] = torch.tensor(
                float(base_pos_bundle["positive_count"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_base_pos_nonempty_bins"] = torch.tensor(
                float(base_pos_bundle["stats"]["nonempty_bins"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_base_pos_bin_counts"] = list(base_pos_bundle["stats"]["bin_counts"])
            outputs["hurdle_base_pos_bin_mean_losses"] = list(
                base_pos_bundle["stats"]["bin_mean_losses"]
            )

        if (
            uses_image_residual
            and isinstance(residual_value, tuple)
            and isinstance(base_value, tuple)
        ):
            _, residual_pos = residual_value
            _, base_pos_detached = base_value
            residual_bundle = _compute_hurdle_positive_loss_bundle(
                u_pred=base_pos_detached.detach().to(dtype=residual_pos.dtype) + residual_pos,
                pos_target_log=pos_target_log,
                pos_mask=pos_mask,
                sample_weights=sample_weight_full.to(dtype=residual_pos.dtype),
                dynamic_ctx=dynamic_ctx,
                dynamic_task_name="hurdle",
                device=device,
                dtype=residual_pos.dtype,
            )
            residual_loss = residual_bundle["loss_total"]
            outputs["hurdle_resid_pos_log_loss"] = (
                residual_bundle["loss_log"].detach().to(torch.float32)
            )
            outputs["hurdle_resid_pos_rel_loss"] = (
                residual_bundle["loss_rel"].detach().to(torch.float32)
            )
            outputs["hurdle_resid_pos_under_loss"] = (
                residual_bundle["loss_under"].detach().to(torch.float32)
            )
            outputs["hurdle_resid_pos_positive_count"] = torch.tensor(
                float(residual_bundle["positive_count"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_resid_pos_nonempty_bins"] = torch.tensor(
                float(residual_bundle["stats"]["nonempty_bins"]),
                device=device,
                dtype=torch.float32,
            )
            outputs["hurdle_resid_pos_bin_counts"] = list(residual_bundle["stats"]["bin_counts"])
            outputs["hurdle_resid_pos_bin_mean_losses"] = list(
                residual_bundle["stats"]["bin_mean_losses"]
            )

        weighted_base_loss = base_loss * context_base_aux_weight
        weighted_visual_refinement_aux_loss = residual_loss * visual_refinement_aux_weight
        main_loss = (
            weighted_base_loss
            + final_zero_loss
            + final_pos_loss
            + residual_loss
            + weighted_visual_refinement_aux_loss
        )
        _set_default_outputs(main_loss.dtype)
        outputs["supervision_base_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["supervision_context_aux_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["supervision_pred_loss"] = (
            (final_zero_loss + final_pos_loss).detach().to(torch.float32)
        )
        outputs["supervision_residual_loss"] = residual_loss.detach().to(torch.float32)
        outputs["supervision_visual_refinement_aux_loss"] = (
            weighted_visual_refinement_aux_loss.detach().to(torch.float32)
        )
        outputs["visual_refinement_aux_loss"] = weighted_visual_refinement_aux_loss.detach().to(
            torch.float32
        )
        outputs["context_aux_loss"] = weighted_base_loss.detach().to(torch.float32)
        outputs["main_task_loss"] = main_loss.detach()
        outputs["hurdle_base_zero_loss"] = (
            (base_zero_loss * context_base_aux_weight).detach().to(torch.float32)
        )
        outputs["hurdle_base_pos_loss"] = (
            (base_pos_loss * context_base_aux_weight).detach().to(torch.float32)
        )
        outputs["hurdle_final_zero_loss"] = final_zero_loss.detach().to(torch.float32)
        outputs["hurdle_final_pos_loss"] = final_pos_loss.detach().to(torch.float32)
        outputs["hurdle_resid_pos_loss"] = residual_loss.detach().to(torch.float32)
        outputs["hurdle_final_pos_log_loss"] = (
            final_pos_bundle["loss_log"].detach().to(torch.float32)
        )
        outputs["hurdle_final_pos_rel_loss"] = (
            final_pos_bundle["loss_rel"].detach().to(torch.float32)
        )
        outputs["hurdle_final_pos_under_loss"] = (
            final_pos_bundle["loss_under"].detach().to(torch.float32)
        )
        outputs["hurdle_final_pos_positive_count"] = torch.tensor(
            float(final_pos_bundle["positive_count"]),
            device=device,
            dtype=torch.float32,
        )
        outputs["hurdle_final_pos_nonempty_bins"] = torch.tensor(
            float(final_pos_bundle["stats"]["nonempty_bins"]),
            device=device,
            dtype=torch.float32,
        )
        outputs["hurdle_final_pos_bin_counts"] = list(final_pos_bundle["stats"]["bin_counts"])
        outputs["hurdle_final_pos_bin_mean_losses"] = list(
            final_pos_bundle["stats"]["bin_mean_losses"]
        )
        aux_losses = _compute_protocol_aux_losses(
            cfg, outputs, batch, device=device, dtype=main_loss.dtype
        )
        outputs.update(aux_losses)
        total = main_loss + sum(aux_losses.values())
        outputs["loss_total"] = total.detach()
        return total

    raise ValueError(f"Unknown task_type: {task_type}")


def _compute_loss(
    cfg,
    outputs,
    batch,
    device,
    class_weights: Optional[torch.Tensor],
    loss_schedule: Optional[Dict[str, Any]] = None,
):
    cfg = normalize_supervision_cfg(cfg)
    framework = supervision_framework(cfg)
    if framework != "group_sample_protocol_v1":
        raise ValueError(
            "Unsupported supervision framework after group-protocol rewrite: "
            f"{framework}. Old supervision semantics are no longer available."
        )
    # 训练时唯一的 active 主损失入口是 _compute_loss_group_sample_protocol。
    # 下方残留的旧 body 不再参与当前 round_010 的真实训练路由，避免再次误判为 active path。
    return _compute_loss_group_sample_protocol(
        cfg,
        outputs,
        batch,
        device,
        class_weights,
    )
    task_type = cfg["task_type"]
    weights = batch["weight"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    label_mask = batch["label_mask"].to(device, non_blocking=True)
    training_cfg = cfg.get("training", {}) or {}
    supervision_cfg = cfg.get("supervision", {}) or {}
    supervision_mode = supervision_framework(cfg)
    supervision_group_unit = str(supervision_cfg.get("group_unit", "plot_date")).strip().lower()
    supervision_regression_cfg = supervision_cfg.get("regression", {}) or {}
    supervision_hurdle_cfg = supervision_cfg.get("hurdle", {}) or {}
    supervision_classification_cfg = supervision_cfg.get("classification", {}) or {}
    pred_loss_weight_cfg = max(float(supervision_regression_cfg.get("pred_loss_weight", 1.0)), 0.0)
    residual_loss_weight_cfg = max(
        float(supervision_regression_cfg.get("residual_loss_weight", 1.0)), 0.0
    )
    residual_zero_mean_weight_cfg = max(
        float(supervision_regression_cfg.get("residual_zero_mean_weight", 0.0)),
        0.0,
    )
    regression_base_loss_weight_cfg = max(
        float(
            supervision_regression_cfg.get(
                "base_loss_weight",
                training_cfg.get("base_loss_weight", 1.0),
            )
        ),
        0.0,
    )
    hurdle_base_zero_loss_weight_cfg = max(
        float(supervision_hurdle_cfg.get("base_zero_loss_weight", 1.0)),
        0.0,
    )
    hurdle_base_pos_loss_weight_cfg = max(
        float(supervision_hurdle_cfg.get("base_pos_loss_weight", 1.0)),
        0.0,
    )
    hurdle_final_zero_loss_weight_cfg = max(
        float(supervision_hurdle_cfg.get("final_zero_loss_weight", 1.0)),
        0.0,
    )
    hurdle_final_pos_loss_weight_cfg = max(
        float(supervision_hurdle_cfg.get("final_pos_loss_weight", 1.0)),
        0.0,
    )
    hurdle_resid_pos_loss_weight_cfg = max(
        float(supervision_hurdle_cfg.get("resid_pos_loss_weight", 1.0)),
        0.0,
    )
    hurdle_residual_zero_mean_weight_cfg = max(
        float(supervision_hurdle_cfg.get("residual_zero_mean_weight", 0.0)),
        0.0,
    )
    classification_base_loss_weight_cfg = max(
        float(supervision_classification_cfg.get("base_loss_weight", 1.0)),
        0.0,
    )
    classification_final_loss_weight_cfg = max(
        float(supervision_classification_cfg.get("final_loss_weight", 1.0)),
        0.0,
    )
    classification_residual_consistency_weight_cfg = max(
        float(supervision_classification_cfg.get("residual_consistency_weight", 0.0)),
        0.0,
    )
    dynamic_cfg = training_cfg.get("dynamic_loss", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    station_quality_cfg = model_cfg.get("station_quality", {}) or {}
    station_quality_gate_cfg = model_cfg.get("station_quality_gate", {}) or {}
    quality_aux_cfg = training_cfg.get("station_quality_aux", {}) or {}
    availability_aux_cfg = training_cfg.get("station_availability_aux", {}) or {}
    station_quality_reg_cfg = training_cfg.get("station_quality_reg", {}) or {}
    residual_reg_cfg = training_cfg.get("residual_reg", {}) or {}
    base_aux_cfg = training_cfg.get("base_aux", {}) or {}
    context_aux_enabled = bool(
        training_cfg.get(
            "context_aux_enabled",
            base_aux_cfg.get("enabled", False),
        )
    )
    context_aux_loss_weight = float(
        training_cfg.get(
            "context_aux_loss_weight",
            base_aux_cfg.get(
                "weight",
                training_cfg.get("base_loss_weight", 0.0),
            ),
        )
    )
    unimodal_retention_cfg = training_cfg.get("unimodal_retention", {}) or {}
    extreme_weighting_cfg = training_cfg.get("extreme_sample_weighting", {}) or {}
    regression_cfg = training_cfg.get("regression", {}) or {}
    tail_underpred_penalty_cfg = regression_cfg.get("tail_underpred_penalty", {}) or {}
    tail_local_scale_aux_cfg = training_cfg.get("tail_local_scale_aux", {}) or {}
    station_trend_aux_cfg = training_cfg.get("station_trend_aux", {}) or {}
    station_memory_usage_reg_cfg = training_cfg.get("station_memory_usage_reg", {}) or {}
    local_scale_cfg = (cfg.get("model", {}) or {}).get("residual_scale", {}) or {}
    sample_unit_mode_cfg = resolve_effective_loader_unit(cfg)
    local_scale_min_cfg = float(local_scale_cfg.get("local_scale_min", 0.5))
    local_scale_max_cfg = float(local_scale_cfg.get("local_scale_max", 1.5))
    if not np.isfinite(local_scale_min_cfg):
        local_scale_min_cfg = 0.5
    if not np.isfinite(local_scale_max_cfg) or local_scale_max_cfg <= local_scale_min_cfg:
        local_scale_max_cfg = local_scale_min_cfg + 1.0
    base_target_raw = batch.get("base_target")
    base_mask_raw = batch.get("base_mask")
    group_target_raw = batch.get("group_target")
    group_mask_raw = batch.get("group_mask")
    group_zero_target_raw = batch.get("group_zero_target")
    group_pos_target_log_raw = batch.get("group_pos_target_log")
    group_pos_mask_raw = batch.get("group_pos_mask")
    residual_target_raw = batch.get("residual_target")
    residual_target_loss_space_raw = batch.get("residual_target_loss_space")
    residual_mask_raw = batch.get("residual_mask")
    zero_target_raw = batch.get("zero_target")
    pos_target_log_raw = batch.get("pos_target_log")
    pos_mask_raw = batch.get("pos_mask")
    pos_residual_target_raw = batch.get("pos_residual_target")
    pos_residual_mask_raw = batch.get("pos_residual_mask")
    base_weight_raw = batch.get("base_weight")
    residual_weight_raw = batch.get("residual_weight")
    group_id_raw = batch.get("group_id")
    base_target = (
        base_target_raw.to(device, non_blocking=True) if torch.is_tensor(base_target_raw) else None
    )
    base_mask = (
        base_mask_raw.to(device, non_blocking=True).bool()
        if torch.is_tensor(base_mask_raw)
        else None
    )
    group_target = (
        group_target_raw.to(device, non_blocking=True)
        if torch.is_tensor(group_target_raw)
        else None
    )
    group_mask = (
        group_mask_raw.to(device, non_blocking=True).bool()
        if torch.is_tensor(group_mask_raw)
        else None
    )
    group_zero_target = (
        group_zero_target_raw.to(device, non_blocking=True)
        if torch.is_tensor(group_zero_target_raw)
        else None
    )
    group_pos_target_log = (
        group_pos_target_log_raw.to(device, non_blocking=True)
        if torch.is_tensor(group_pos_target_log_raw)
        else None
    )
    group_pos_mask = (
        group_pos_mask_raw.to(device, non_blocking=True).bool()
        if torch.is_tensor(group_pos_mask_raw)
        else None
    )
    residual_target = (
        residual_target_raw.to(device, non_blocking=True)
        if torch.is_tensor(residual_target_raw)
        else None
    )
    residual_target_loss_space = (
        residual_target_loss_space_raw.to(device, non_blocking=True)
        if torch.is_tensor(residual_target_loss_space_raw)
        else None
    )
    residual_mask = (
        residual_mask_raw.to(device, non_blocking=True).bool()
        if torch.is_tensor(residual_mask_raw)
        else None
    )
    zero_target = (
        zero_target_raw.to(device, non_blocking=True) if torch.is_tensor(zero_target_raw) else None
    )
    pos_target_log = (
        pos_target_log_raw.to(device, non_blocking=True)
        if torch.is_tensor(pos_target_log_raw)
        else None
    )
    pos_mask = (
        pos_mask_raw.to(device, non_blocking=True).bool() if torch.is_tensor(pos_mask_raw) else None
    )
    pos_residual_target = (
        pos_residual_target_raw.to(device, non_blocking=True)
        if torch.is_tensor(pos_residual_target_raw)
        else None
    )
    pos_residual_mask = (
        pos_residual_mask_raw.to(device, non_blocking=True).bool()
        if torch.is_tensor(pos_residual_mask_raw)
        else None
    )
    base_weight = (
        base_weight_raw.to(device, non_blocking=True) if torch.is_tensor(base_weight_raw) else None
    )
    residual_weight = (
        residual_weight_raw.to(device, non_blocking=True)
        if torch.is_tensor(residual_weight_raw)
        else None
    )
    station_quality_tier_raw = batch.get("station_quality_tier")
    station_quality_tier = (
        station_quality_tier_raw.to(device, non_blocking=True).long().view(-1)
        if torch.is_tensor(station_quality_tier_raw)
        else None
    )
    station_availability_code_raw = batch.get("station_availability_code")
    station_availability_code = (
        station_availability_code_raw.to(device, non_blocking=True).long().view(-1)
        if torch.is_tensor(station_availability_code_raw)
        else None
    )
    station_quality_observed_code_raw = batch.get("station_quality_observed_code")
    station_quality_observed_code = (
        station_quality_observed_code_raw.to(device, non_blocking=True).long().view(-1)
        if torch.is_tensor(station_quality_observed_code_raw)
        else None
    )
    station_recent_days_raw = batch.get("station_recent_days_30")
    station_recent_days = (
        station_recent_days_raw.to(device, non_blocking=True).float().view(-1)
        if torch.is_tensor(station_recent_days_raw)
        else None
    )
    station_last_delta_raw = batch.get("station_last_delta_30")
    station_last_delta = (
        station_last_delta_raw.to(device, non_blocking=True).float().view(-1)
        if torch.is_tensor(station_last_delta_raw)
        else None
    )
    station_observed_mask_raw = batch.get("station_observed_mask")
    station_observed_mask = (
        station_observed_mask_raw.to(device, non_blocking=True).bool().view(-1)
        if torch.is_tensor(station_observed_mask_raw)
        else None
    )

    mixed_granularity_active = supervision_mode == "mixed_granularity"
    if mixed_granularity_active and supervision_group_unit != "plot_date":
        raise NotImplementedError(
            f"mixed_granularity only supports supervision.group_unit=plot_date, got: {supervision_group_unit}"
        )

    loss_schedule = loss_schedule or {}

    dynamic_enabled = bool(dynamic_cfg.get("enabled", False)) and bool(torch.is_grad_enabled())
    dynamic_alpha = max(float(dynamic_cfg.get("alpha", 0.0)), 0.0)
    dynamic_min_factor = max(float(dynamic_cfg.get("min_factor", 0.5)), 0.0)
    dynamic_max_factor = max(float(dynamic_cfg.get("max_factor", 3.0)), dynamic_min_factor)
    dynamic_eps = max(float(dynamic_cfg.get("eps", 1e-6)), 1e-12)
    dynamic_norm = str(dynamic_cfg.get("loss_norm", "mean")).strip().lower()
    dynamic_apply_to_raw = dynamic_cfg.get("apply_to", ["regression", "hurdle", "classification"])
    if isinstance(dynamic_apply_to_raw, str):
        dynamic_apply_to = {dynamic_apply_to_raw.strip().lower()}
    else:
        dynamic_apply_to = {str(v).strip().lower() for v in dynamic_apply_to_raw}
    if not dynamic_apply_to:
        dynamic_apply_to = {"regression", "hurdle", "classification"}

    # 辅助 loss 本体保持不变，这里只把“静态配置权重”替换成“当前 epoch 的 effective weight”。
    # 这样可以把 residual_reg、quality 相关约束错峰引入，避免在同一时间点同时满强度切换。
    station_quality_reg_enabled = bool(
        station_quality_reg_cfg.get("enabled", station_quality_cfg.get("enabled", True))
    )
    station_quality_reg_target_weight = float(
        station_quality_reg_cfg.get("weight", station_quality_cfg.get("reg_weight", 0.0))
    )
    station_quality_reg_weight = max(
        float(
            loss_schedule.get(
                "effective_station_quality_reg_weight", station_quality_reg_target_weight
            )
        ),
        0.0,
    )
    quality_aux_enabled = bool(quality_aux_cfg.get("enabled", False))
    quality_aux_target_weight = float(quality_aux_cfg.get("weight", 0.0))
    quality_aux_weight = max(
        float(loss_schedule.get("effective_station_quality_aux_weight", quality_aux_target_weight)),
        0.0,
    )
    quality_aux_type = str(quality_aux_cfg.get("type", "hybrid")).strip().lower()
    quality_aux_observed_only = bool(quality_aux_cfg.get("observed_only", False))
    availability_aux_enabled = bool(availability_aux_cfg.get("enabled", False))
    availability_aux_target_weight = float(availability_aux_cfg.get("weight", 0.0))
    availability_aux_weight = max(
        float(
            loss_schedule.get(
                "effective_station_availability_aux_weight",
                availability_aux_target_weight,
            )
        ),
        0.0,
    )
    residual_reg_enabled = bool(residual_reg_cfg.get("enabled", False))
    residual_reg_target_weight = float(residual_reg_cfg.get("weight", 0.0))
    residual_reg_weight = max(
        float(loss_schedule.get("effective_residual_reg_weight", residual_reg_target_weight)),
        0.0,
    )
    residual_reg_type = str(residual_reg_cfg.get("type", "auto")).strip().lower()
    base_aux_enabled = bool(base_aux_cfg.get("enabled", False))
    base_aux_weight = max(float(base_aux_cfg.get("weight", 0.0)), 0.0)
    # legacy 路径可选的单模态 retention：当前 sample-level 主流程默认不接入。
    # sat_only_pred / img_only_pred 在正式流程默认仅用于 diagnostic 输出。
    unimodal_retention_enabled = bool(unimodal_retention_cfg.get("enabled", False))
    sat_retention_weight = max(float(unimodal_retention_cfg.get("satellite_weight", 0.0)), 0.0)
    img_retention_weight = max(float(unimodal_retention_cfg.get("image_weight", 0.0)), 0.0)
    target_transform = cfg.get("target_transform", "identity")

    def _zero(dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((), device=device, dtype=dtype)

    def _with_aux_loss(main_loss: torch.Tensor) -> torch.Tensor:
        total = main_loss
        for key in (
            "station_prior_reg_loss",
            "station_quality_reg_loss",
            "quality_aux_loss",
            "residual_reg_loss",
            "base_aux_loss",
            "sat_retention_loss",
            "img_retention_loss",
            "tail_local_scale_aux_loss",
            "tail_underpred_penalty_loss",
            "station_trend_aux_loss",
            "station_memory_usage_reg_loss",
        ):
            aux = outputs.get(key)
            if aux is None or (not torch.is_tensor(aux)):
                continue
            total = total + aux.to(device=main_loss.device, dtype=main_loss.dtype)
        outputs["main_task_loss"] = main_loss.detach()
        outputs["loss_total"] = total.detach()
        return total

    def _weighted_mean(loss_vec: torch.Tensor, weight_vec: torch.Tensor) -> torch.Tensor:
        denom = weight_vec.sum()
        if bool((denom <= 0).item()):
            return torch.zeros((), device=loss_vec.device, dtype=loss_vec.dtype)
        return (loss_vec * weight_vec).sum() / denom

    def _dynamic_weight(
        weight_vec: torch.Tensor, loss_vec: torch.Tensor, task_name: str
    ) -> torch.Tensor:
        if (
            not dynamic_enabled
            or dynamic_alpha <= 0.0
            or task_name not in dynamic_apply_to
            or loss_vec.numel() == 0
            or weight_vec.numel() == 0
        ):
            return weight_vec

        difficulty = torch.nan_to_num(loss_vec.detach(), nan=0.0, posinf=0.0, neginf=0.0)
        center = difficulty.median() if dynamic_norm == "median" else difficulty.mean()
        center = center.clamp(min=dynamic_eps)

        factor = torch.pow((difficulty / center).clamp(min=dynamic_eps), dynamic_alpha)
        factor = factor.clamp(min=dynamic_min_factor, max=dynamic_max_factor)

        base_sum = weight_vec.sum()
        if bool((base_sum <= 0).item()):
            return weight_vec
        avg_factor = (weight_vec * factor).sum() / base_sum.clamp(min=dynamic_eps)
        factor = factor / avg_factor.clamp(min=dynamic_eps)
        return weight_vec * factor

    def _classification_ce_loss_vec(
        logits_local: torch.Tensor,
        labels_local: torch.Tensor,
        *,
        label_smoothing_local: float,
    ) -> torch.Tensor:
        """分类任务 per-sample CE，统一封装 label smoothing 逻辑。"""
        if label_smoothing_local > 0.0:
            log_probs = F.log_softmax(logits_local, dim=1)
            num_classes = log_probs.size(1)
            smooth = float(label_smoothing_local)
            smooth = min(max(smooth, 0.0), 1.0)
            true_dist = torch.full_like(log_probs, smooth / max(num_classes - 1, 1))
            true_dist.scatter_(1, labels_local.unsqueeze(1), 1.0 - smooth)
            if class_weights is not None:
                weight = class_weights.unsqueeze(0)
                return -(true_dist * log_probs * weight).sum(dim=1)
            return -(true_dist * log_probs).sum(dim=1)
        return F.cross_entropy(logits_local, labels_local, weight=class_weights, reduction="none")

    def _huber_vec(
        pred_local: torch.Tensor, target_local: torch.Tensor, delta: float
    ) -> torch.Tensor:
        # Piecewise Huber in linear space for large-target robustness.
        delta_t = torch.tensor(
            max(float(delta), 1e-6), device=pred_local.device, dtype=pred_local.dtype
        )
        abs_err = (pred_local - target_local).abs()
        quadratic = torch.minimum(abs_err, delta_t)
        return 0.5 * quadratic.pow(2) + delta_t * (abs_err - quadratic)

    def _flatten_optional_1d(
        value: Optional[torch.Tensor], *, dtype: Optional[torch.dtype] = None
    ) -> Optional[torch.Tensor]:
        if not torch.is_tensor(value):
            return None
        tensor = value.to(device=device, non_blocking=True)
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        if tensor.dim() > 1:
            tensor = tensor.view(tensor.shape[0], -1)[:, 0]
        return tensor

    def _sample_mean(value: Any) -> Optional[torch.Tensor]:
        if not torch.is_tensor(value) or value.numel() == 0:
            return None
        tensor = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if tensor.dim() == 0:
            return tensor.reshape(1)
        return tensor.reshape(tensor.shape[0], -1).mean(dim=1)

    def _sample_max(value: Any) -> Optional[torch.Tensor]:
        if not torch.is_tensor(value) or value.numel() == 0:
            return None
        tensor = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if tensor.dim() == 0:
            return tensor.reshape(1)
        return tensor.reshape(tensor.shape[0], -1).max(dim=1).values

    # ?? target_resample???????? loss-level ??????????????
    extreme_apply_to = set(
        _normalize_task_set(
            extreme_weighting_cfg.get("apply_to", ["regression", "hurdle"]),
            ["regression", "hurdle"],
        )
    )
    extreme_enabled = bool(extreme_weighting_cfg.get("enabled", False))
    extreme_active = bool(extreme_weighting_cfg.get("active", False))
    extreme_low_th = extreme_weighting_cfg.get("low_threshold")
    extreme_high_th = extreme_weighting_cfg.get("high_threshold")
    extreme_low_th = float(extreme_low_th) if extreme_low_th is not None else float("nan")
    extreme_high_th = float(extreme_high_th) if extreme_high_th is not None else float("nan")
    if not np.isfinite(extreme_low_th) or not np.isfinite(extreme_high_th):
        extreme_active = False
    low_weight = float(extreme_weighting_cfg.get("low_weight", 1.05))
    mid_weight = float(extreme_weighting_cfg.get("mid_weight", 1.00))
    high_weight = float(extreme_weighting_cfg.get("high_weight", 1.45))

    valid_label_mask = label_mask.bool() & torch.isfinite(labels)
    if extreme_active:
        extreme_low_mask = valid_label_mask & (labels <= extreme_low_th)
        extreme_high_mask = valid_label_mask & (labels >= extreme_high_th)
    else:
        extreme_low_mask = torch.zeros_like(valid_label_mask)
        extreme_high_mask = torch.zeros_like(valid_label_mask)
    extreme_mid_mask = valid_label_mask & (~extreme_low_mask) & (~extreme_high_mask)

    extreme_loss_weight = weights.new_ones(weights.shape)
    if extreme_enabled and extreme_active and task_type in extreme_apply_to:
        extreme_loss_weight = torch.full_like(weights, fill_value=float(mid_weight))
        if bool(extreme_low_mask.any().item()):
            extreme_loss_weight[extreme_low_mask] = float(low_weight)
        if bool(extreme_high_mask.any().item()):
            extreme_loss_weight[extreme_high_mask] = float(high_weight)

    if bool(valid_label_mask.any().item()):
        low_frac = float(extreme_low_mask[valid_label_mask].float().mean().item())
        high_frac = float(extreme_high_mask[valid_label_mask].float().mean().item())
        valid_extreme_weight = extreme_loss_weight[valid_label_mask].float()
        extreme_weight_mean = float(valid_extreme_weight.mean().item())
        extreme_weight_max = float(valid_extreme_weight.max().item())
    else:
        low_frac = 0.0
        high_frac = 0.0
        extreme_weight_mean = 1.0
        extreme_weight_max = 1.0

    outputs["extreme_low_threshold"] = torch.tensor(
        extreme_low_th if np.isfinite(extreme_low_th) else 0.0,
        device=device,
        dtype=torch.float32,
    )
    outputs["extreme_high_threshold"] = torch.tensor(
        extreme_high_th if np.isfinite(extreme_high_th) else 0.0,
        device=device,
        dtype=torch.float32,
    )
    outputs["extreme_low_frac"] = torch.tensor(low_frac, device=device, dtype=torch.float32)
    outputs["extreme_high_frac"] = torch.tensor(high_frac, device=device, dtype=torch.float32)
    outputs["extreme_loss_weight_mean"] = torch.tensor(
        extreme_weight_mean, device=device, dtype=torch.float32
    )
    outputs["extreme_loss_weight_max"] = torch.tensor(
        extreme_weight_max, device=device, dtype=torch.float32
    )

    # residual_reg ??????????????? + ???????????
    tail_relax_cfg = residual_reg_cfg.get("tail_relax", {}) or {}
    tail_relax_enabled = bool(tail_relax_cfg.get("enabled", False))
    tail_relax_mode = str(tail_relax_cfg.get("mode", "match_extreme_weighting")).strip().lower()
    tail_low_factor = float(tail_relax_cfg.get("low_factor", 0.80))
    tail_mid_factor = float(tail_relax_cfg.get("mid_factor", 1.00))
    tail_high_factor = float(tail_relax_cfg.get("high_factor", 0.45))
    residual_reg_sample_factor = torch.full_like(weights, fill_value=tail_mid_factor)
    if (
        tail_relax_enabled
        and tail_relax_mode == "match_extreme_weighting"
        and task_type in {"regression", "hurdle"}
        and extreme_active
    ):
        if bool(extreme_low_mask.any().item()):
            residual_reg_sample_factor[extreme_low_mask] = float(tail_low_factor)
        if bool(extreme_high_mask.any().item()):
            residual_reg_sample_factor[extreme_high_mask] = float(tail_high_factor)

    if bool(valid_label_mask.any().item()):
        residual_reg_effective_mean = float(
            residual_reg_sample_factor[valid_label_mask].float().mean().item()
        )
    else:
        residual_reg_effective_mean = float(tail_mid_factor)
    tail_union_mask = extreme_low_mask | extreme_high_mask
    if bool(tail_union_mask.any().item()):
        residual_reg_effective_tail_mean = float(
            residual_reg_sample_factor[tail_union_mask].float().mean().item()
        )
    else:
        residual_reg_effective_tail_mean = float(tail_mid_factor)
    outputs["residual_reg_tail_factor_low"] = torch.tensor(
        tail_low_factor, device=device, dtype=torch.float32
    )
    outputs["residual_reg_tail_factor_high"] = torch.tensor(
        tail_high_factor, device=device, dtype=torch.float32
    )
    outputs["residual_reg_effective_mean"] = torch.tensor(
        residual_reg_effective_mean, device=device, dtype=torch.float32
    )
    outputs["residual_reg_effective_tail_mean"] = torch.tensor(
        residual_reg_effective_tail_mean, device=device, dtype=torch.float32
    )

    local_scale_sample = _sample_mean(outputs.get("residual_local_scale"))
    if local_scale_sample is not None and local_scale_sample.numel() == labels.numel():
        tail_local_scale_mean = float(local_scale_sample.float().mean().item())
        tail_low_local_scale_mean = (
            float(local_scale_sample[extreme_low_mask].float().mean().item())
            if bool(extreme_low_mask.any().item())
            else 0.0
        )
        tail_high_local_scale_mean = (
            float(local_scale_sample[extreme_high_mask].float().mean().item())
            if bool(extreme_high_mask.any().item())
            else 0.0
        )
        mid_local_scale_mean = (
            float(local_scale_sample[extreme_mid_mask].float().mean().item())
            if bool(extreme_mid_mask.any().item())
            else 0.0
        )
    else:
        local_scale_sample = None
        tail_local_scale_mean = 0.0
        tail_low_local_scale_mean = 0.0
        tail_high_local_scale_mean = 0.0
        mid_local_scale_mean = 0.0

    outputs["tail_local_scale_mean"] = torch.tensor(
        tail_local_scale_mean, device=device, dtype=torch.float32
    )
    outputs["tail_low_local_scale_mean"] = torch.tensor(
        tail_low_local_scale_mean, device=device, dtype=torch.float32
    )
    outputs["tail_high_local_scale_mean"] = torch.tensor(
        tail_high_local_scale_mean, device=device, dtype=torch.float32
    )
    outputs["mid_local_scale_mean"] = torch.tensor(
        mid_local_scale_mean, device=device, dtype=torch.float32
    )
    outputs["tail_low_count"] = torch.tensor(
        float(extreme_low_mask.sum().item()), device=device, dtype=torch.float32
    )
    outputs["tail_high_count"] = torch.tensor(
        float(extreme_high_mask.sum().item()), device=device, dtype=torch.float32
    )
    outputs["tail_local_scale_aux_low_loss"] = torch.zeros((), device=device, dtype=torch.float32)
    outputs["tail_local_scale_aux_high_loss"] = torch.zeros((), device=device, dtype=torch.float32)
    tail_underpred_mode = _normalize_tail_underpred_threshold_mode(
        tail_underpred_penalty_cfg.get("threshold_mode", "high_tail")
    )
    tail_underpred_resolved_trainset_threshold = tail_underpred_penalty_cfg.get(
        "resolved_trainset_threshold"
    )
    try:
        tail_underpred_resolved_trainset_threshold = float(
            tail_underpred_resolved_trainset_threshold
        )
        if not np.isfinite(tail_underpred_resolved_trainset_threshold):
            tail_underpred_resolved_trainset_threshold = None
    except (TypeError, ValueError):
        tail_underpred_resolved_trainset_threshold = None
    tail_underpred_threshold_default = (
        tail_underpred_resolved_trainset_threshold
        if (
            bool(tail_underpred_penalty_cfg.get("use_trainset_high_threshold", True))
            and tail_underpred_resolved_trainset_threshold is not None
        )
        else (extreme_high_th if np.isfinite(extreme_high_th) else 0.0)
    )
    outputs["tail_underpred_penalty_loss"] = torch.zeros((), device=device, dtype=torch.float32)
    outputs["tail_underpred_penalty_weight_eff"] = torch.zeros(
        (), device=device, dtype=torch.float32
    )
    outputs["tail_underpred_frac"] = torch.zeros((), device=device, dtype=torch.float32)
    outputs["tail_underpred_threshold"] = torch.tensor(
        tail_underpred_threshold_default,
        device=device,
        dtype=torch.float32,
    )
    outputs["tail_underpred_threshold_mode"] = torch.tensor(
        _tail_underpred_threshold_mode_code(tail_underpred_mode),
        device=device,
        dtype=torch.float32,
    )
    outputs["tail_underpred_mean_gap"] = torch.zeros((), device=device, dtype=torch.float32)

    trend_usage_sample = outputs.get("trend_memory_usage_sample")
    if torch.is_tensor(trend_usage_sample) and trend_usage_sample.numel() > 0:
        trend_usage_sample = trend_usage_sample.to(device=device)
        if trend_usage_sample.dim() > 1:
            trend_usage_sample = trend_usage_sample.reshape(trend_usage_sample.shape[0], -1).mean(
                dim=1
            )
    else:
        trend_usage_sample = _sample_mean(outputs.get("trend_memory_usage"))
    quality_usage_sample = outputs.get("quality_memory_usage_sample")
    if torch.is_tensor(quality_usage_sample) and quality_usage_sample.numel() > 0:
        quality_usage_sample = quality_usage_sample.to(device=device)
        if quality_usage_sample.dim() > 1:
            quality_usage_sample = quality_usage_sample.reshape(
                quality_usage_sample.shape[0], -1
            ).mean(dim=1)
    else:
        quality_usage_sample = _sample_mean(outputs.get("quality_memory_usage"))

    trend_usage_sample_mean = (
        float(trend_usage_sample.float().mean().item())
        if torch.is_tensor(trend_usage_sample) and trend_usage_sample.numel() > 0
        else 0.0
    )
    quality_usage_sample_mean = (
        float(quality_usage_sample.float().mean().item())
        if torch.is_tensor(quality_usage_sample) and quality_usage_sample.numel() > 0
        else 0.0
    )
    outputs["trend_memory_usage_sample_mean"] = torch.tensor(
        trend_usage_sample_mean, device=device, dtype=torch.float32
    )
    outputs["quality_memory_usage_sample_mean"] = torch.tensor(
        quality_usage_sample_mean, device=device, dtype=torch.float32
    )

    def _quality_score_target(dtype: torch.dtype) -> Optional[torch.Tensor]:
        static_gate = outputs.get("static_quality_gate")
        target = _sample_mean(static_gate)
        if target is not None:
            return target.to(device=device, dtype=dtype)
        quality_target_tier = (
            station_quality_observed_code
            if station_quality_observed_code is not None
            else station_quality_tier
        )
        if quality_target_tier is None:
            return None
        low = float(station_quality_gate_cfg.get("init_low", 0.3))
        usable = float(station_quality_gate_cfg.get("init_usable", 0.6))
        healthy = float(station_quality_gate_cfg.get("init_healthy", 0.95))
        ref = torch.tensor([low, usable, healthy], device=device, dtype=dtype)
        tier = quality_target_tier.clamp(min=0, max=2)
        return ref[tier]

    def _compute_station_quality_reg_loss(dtype: torch.dtype) -> torch.Tensor:
        # ??????????????????? side-condition ????????
        if (not station_quality_reg_enabled) or station_quality_reg_weight <= 0.0:
            return _zero(dtype)
        gate_sample = _sample_mean(outputs.get("station_quality_branch_gate"))
        energy_sample = _sample_mean(outputs.get("station_quality_energy"))
        final_gate_sample = _sample_mean(outputs.get("station_quality_gate"))
        valid_ratio = _sample_max(outputs.get("station_valid_ratio"))
        components = []
        if gate_sample is not None:
            components.append(gate_sample.pow(2))
        if energy_sample is not None:
            energy_scale = energy_sample.detach().mean().clamp(min=1e-6)
            energy_norm = energy_sample / energy_scale
            components.append(energy_norm)
            if gate_sample is not None:
                components.append(gate_sample * energy_norm)
        elif final_gate_sample is not None:
            components.append(final_gate_sample.pow(2))
        if not components:
            return _zero(dtype)
        reg_vec = torch.stack(components, dim=0).mean(dim=0).to(dtype=dtype)
        valid = torch.ones_like(reg_vec, dtype=torch.bool, device=device)
        if valid_ratio is not None:
            valid = valid & (valid_ratio > 0.0)
        if station_observed_mask is not None:
            valid = valid & station_observed_mask.bool()
        if not bool(valid.any().item()):
            return _zero(dtype)
        return (
            _weighted_mean(reg_vec[valid], weights[valid].to(dtype=dtype))
            * station_quality_reg_weight
        )

    def _compute_quality_aux_loss(dtype: torch.dtype) -> torch.Tensor:
        # quality estimator ??????????????????
        if not quality_aux_enabled or quality_aux_weight <= 0.0:
            return _zero(dtype)
        pieces: List[torch.Tensor] = []
        quality_logits = outputs.get("quality_logits")
        if (
            quality_aux_type in {"classification", "hybrid"}
            and torch.is_tensor(quality_logits)
            and (station_quality_observed_code is not None or station_quality_tier is not None)
            and quality_logits.numel() > 0
        ):
            tier_target_source = (
                station_quality_observed_code
                if station_quality_observed_code is not None
                else station_quality_tier
            )
            tier_target = tier_target_source.clamp(min=0, max=2)
            valid = torch.ones_like(tier_target, dtype=torch.bool, device=device)
            if station_quality_observed_code is not None:
                valid = valid & (station_quality_observed_code >= 0)
            if quality_aux_observed_only and station_observed_mask is not None:
                valid = valid & station_observed_mask.bool()
            if bool(valid.any().item()):
                ce = F.cross_entropy(quality_logits[valid], tier_target[valid], reduction="none")
                pieces.append(_weighted_mean(ce, weights[valid].to(dtype=ce.dtype)))
        quality_score = outputs.get("quality_score")
        if quality_aux_type in {"regression", "hybrid"} and torch.is_tensor(quality_score):
            score_target = _quality_score_target(quality_score.dtype)
            score_pred = _sample_mean(quality_score)
            if score_pred is not None and score_target is not None:
                valid = torch.isfinite(score_target)
                if station_quality_observed_code is not None:
                    valid = valid & (station_quality_observed_code >= 0)
                if quality_aux_observed_only and station_observed_mask is not None:
                    valid = valid & station_observed_mask.bool()
                if bool(valid.any().item()):
                    reg = F.smooth_l1_loss(score_pred[valid], score_target[valid], reduction="none")
                    pieces.append(_weighted_mean(reg, weights[valid].to(dtype=reg.dtype)))
        if not pieces:
            return _zero(dtype)
        aux = torch.stack([piece.to(device=device, dtype=dtype) for piece in pieces]).mean()
        return aux * quality_aux_weight

    def _compute_station_availability_aux_loss(dtype: torch.dtype) -> torch.Tensor:
        if not availability_aux_enabled or availability_aux_weight <= 0.0:
            return _zero(dtype)
        availability_logits = outputs.get("station_availability_logits")
        if not torch.is_tensor(availability_logits) or availability_logits.numel() == 0:
            return _zero(dtype)
        if station_availability_code is None:
            return _zero(dtype)
        target = station_availability_code.clamp(min=0, max=2)
        valid = torch.ones_like(target, dtype=torch.bool, device=device)
        if not bool(valid.any().item()):
            return _zero(dtype)
        ce = F.cross_entropy(availability_logits[valid], target[valid], reduction="none")
        return _weighted_mean(ce, weights[valid].to(dtype=ce.dtype)) * availability_aux_weight

    def _compute_residual_reg_loss(dtype: torch.dtype) -> torch.Tensor:
        # ??? residual ???????????????????? residual ????????
        if not residual_reg_enabled or residual_reg_weight <= 0.0:
            return _zero(dtype)

        def _penalty(value: torch.Tensor, mode: str) -> torch.Tensor:
            if mode in {"l2", "mse"}:
                return value.pow(2)
            if mode in {"smooth_l1", "huber"}:
                return F.smooth_l1_loss(value, torch.zeros_like(value), reduction="none")
            return value.abs()

        loss_mode = residual_reg_type
        if task_type == "regression":
            residual = outputs.get("residual")
            valid = label_mask.bool()
            if not torch.is_tensor(residual) or not bool(valid.any().item()):
                return _zero(dtype)
            reg_mode = "l1" if loss_mode == "auto" else loss_mode
            reg_vec = _penalty(residual[valid].to(dtype=dtype), reg_mode)
            reg_factor = residual_reg_sample_factor[valid].to(dtype=dtype)
            reg_vec = reg_vec * reg_factor
            return _weighted_mean(reg_vec, weights[valid].to(dtype=dtype)) * residual_reg_weight

        if task_type == "classification":
            residual = outputs.get("residual")
            valid = label_mask.bool()
            if not torch.is_tensor(residual) or not bool(valid.any().item()):
                return _zero(dtype)
            reg_mode = "l2" if loss_mode == "auto" else loss_mode
            reg = _penalty(residual[valid].to(dtype=dtype), reg_mode)
            reg_vec = reg.mean(dim=-1) if reg.dim() > 1 else reg
            reg_factor = residual_reg_sample_factor[valid].to(dtype=dtype)
            reg_vec = reg_vec * reg_factor
            return _weighted_mean(reg_vec, weights[valid].to(dtype=dtype)) * residual_reg_weight

        if task_type == "hurdle":
            residual = outputs.get("residual")
            valid = label_mask.bool()
            if (
                not isinstance(residual, (tuple, list))
                or len(residual) != 2
                or not bool(valid.any().item())
            ):
                return _zero(dtype)
            residual_z, residual_pos = residual
            reg_mode = "l1" if loss_mode == "auto" else loss_mode
            reg_z = _penalty(residual_z[valid].to(dtype=dtype), reg_mode)
            reg_pos = _penalty(residual_pos[valid].to(dtype=dtype), reg_mode)
            reg_vec = 0.5 * (reg_z + reg_pos)
            reg_factor = residual_reg_sample_factor[valid].to(dtype=dtype)
            reg_vec = reg_vec * reg_factor
            return _weighted_mean(reg_vec, weights[valid].to(dtype=dtype)) * residual_reg_weight

        return _zero(dtype)

    def _compute_base_aux_loss(dtype: torch.dtype) -> torch.Tensor:
        # ?? base ???????????????????? base ???
        if not base_aux_enabled or base_aux_weight <= 0.0:
            return _zero(dtype)
        if base_target is None or base_mask is None:
            return _zero(dtype)
        target = base_target.float()
        if target.dim() > 1:
            target = target.view(target.shape[0], -1)[:, 0]
        mask = base_mask.bool()
        if not bool(mask.any().item()):
            return _zero(dtype)

        if task_type == "regression":
            base_pred = outputs.get("base")
            if not torch.is_tensor(base_pred):
                return _zero(dtype)
            target_t = torch.log1p(target.clamp(min=0.0)) if target_transform == "log1p" else target
            reg = F.smooth_l1_loss(
                base_pred[mask], target_t[mask].to(dtype=base_pred.dtype), reduction="none"
            )
            return _weighted_mean(reg, weights[mask].to(dtype=reg.dtype)) * base_aux_weight

        if task_type == "classification":
            base_logits = outputs.get("base")
            if not torch.is_tensor(base_logits):
                return _zero(dtype)
            cls_target = target.long().clamp(min=0, max=max(base_logits.shape[-1] - 1, 0))
            ce = F.cross_entropy(
                base_logits[mask], cls_target[mask], weight=class_weights, reduction="none"
            )
            return _weighted_mean(ce, weights[mask].to(dtype=ce.dtype)) * base_aux_weight

        if task_type == "hurdle":
            base_pred = outputs.get("base")
            if not isinstance(base_pred, (tuple, list)) or len(base_pred) != 2:
                return _zero(dtype)
            base_z, base_pos = base_pred
            if sample_unit_mode_cfg == "plot_date" and torch.is_tensor(group_zero_target):
                group_zero_target_t = _flatten_optional_1d(group_zero_target, dtype=base_z.dtype)
                group_pos_target_log_t = _flatten_optional_1d(
                    group_pos_target_log, dtype=base_pos.dtype
                )
                group_pos_mask_t = _flatten_optional_1d(group_pos_mask, dtype=torch.bool)
                if group_zero_target_t is None:
                    return _zero(dtype)
                pieces = []
                zero_valid = mask & torch.isfinite(group_zero_target_t) & torch.isfinite(base_z)
                if bool(zero_valid.any().item()):
                    bce = F.binary_cross_entropy_with_logits(
                        base_z[zero_valid],
                        group_zero_target_t[zero_valid].to(dtype=base_z.dtype),
                        reduction="none",
                    )
                    pieces.append(_weighted_mean(bce, weights[zero_valid].to(dtype=bce.dtype)))
                if group_pos_target_log_t is not None and group_pos_mask_t is not None:
                    pos_valid = (
                        mask
                        & group_pos_mask_t.bool()
                        & torch.isfinite(group_pos_target_log_t)
                        & torch.isfinite(base_pos)
                    )
                    if bool(pos_valid.any().item()):
                        reg = F.smooth_l1_loss(
                            base_pos[pos_valid],
                            group_pos_target_log_t[pos_valid].to(dtype=base_pos.dtype),
                            reduction="none",
                        )
                        pieces.append(_weighted_mean(reg, weights[pos_valid].to(dtype=reg.dtype)))
                if not pieces:
                    return _zero(dtype)
                return (
                    torch.stack([piece.to(device=device, dtype=dtype) for piece in pieces]).mean()
                    * base_aux_weight
                )

            target_lin = target.clamp(min=0.0)
            z_target = (target_lin > 0).float()
            pieces = []
            bce = F.binary_cross_entropy_with_logits(base_z[mask], z_target[mask], reduction="none")
            pieces.append(_weighted_mean(bce, weights[mask].to(dtype=bce.dtype)))
            pos_mask_local = mask & (z_target > 0)
            if bool(pos_mask_local.any().item()):
                pos_target = (
                    torch.log1p(target_lin[pos_mask_local])
                    if target_transform == "log1p"
                    else target_lin[pos_mask_local]
                )
                reg = F.smooth_l1_loss(
                    base_pos[pos_mask_local], pos_target.to(dtype=base_pos.dtype), reduction="none"
                )
                pieces.append(_weighted_mean(reg, weights[pos_mask_local].to(dtype=reg.dtype)))
            if not pieces:
                return _zero(dtype)
            return (
                torch.stack([piece.to(device=device, dtype=dtype) for piece in pieces]).mean()
                * base_aux_weight
            )

        return _zero(dtype)

    def _compute_tail_local_scale_aux_loss(dtype: torch.dtype) -> torch.Tensor:
        """????????? local scale??????? scale ???"""
        if not bool(torch.is_grad_enabled()):
            return _zero(dtype)
        if not bool(tail_local_scale_aux_cfg.get("enabled", False)):
            return _zero(dtype)
        apply_to = set(
            _normalize_task_set(
                tail_local_scale_aux_cfg.get("apply_to", ["regression", "hurdle"]),
                ["regression", "hurdle"],
            )
        )
        if task_type not in apply_to:
            return _zero(dtype)
        aux_weight = max(float(tail_local_scale_aux_cfg.get("weight", 0.03)), 0.0)
        if aux_weight <= 0.0 or local_scale_sample is None:
            return _zero(dtype)

        def _resolve_local_scale_target(value: Any) -> float:
            target = float(value)
            if 0.0 <= target <= 1.0:
                span = max(local_scale_max_cfg - local_scale_min_cfg, 1e-6)
                return float(local_scale_min_cfg + span * target)
            return float(min(max(target, local_scale_min_cfg), local_scale_max_cfg))

        target_low = _resolve_local_scale_target(
            tail_local_scale_aux_cfg.get("target_min_scale_low", 0.35)
        )
        target_high = _resolve_local_scale_target(
            tail_local_scale_aux_cfg.get("target_min_scale_high", 0.60)
        )

        low_count = int(extreme_low_mask.sum().item())
        high_count = int(extreme_high_mask.sum().item())
        if low_count + high_count <= 0:
            return _zero(dtype)

        low_loss = _zero(dtype)
        high_loss = _zero(dtype)
        low_weight_sum = _zero(dtype)
        high_weight_sum = _zero(dtype)

        if low_count > 0:
            low_values = local_scale_sample[extreme_low_mask].to(dtype=dtype)
            low_penalty = F.relu(low_values.new_tensor(target_low) - low_values)
            low_weights = weights[extreme_low_mask].to(dtype=dtype)
            low_loss = _weighted_mean(low_penalty, low_weights)
            low_weight_sum = low_weights.sum()

        if high_count > 0:
            high_values = local_scale_sample[extreme_high_mask].to(dtype=dtype)
            high_penalty = F.relu(high_values.new_tensor(target_high) - high_values)
            high_weights = weights[extreme_high_mask].to(dtype=dtype)
            high_loss = _weighted_mean(high_penalty, high_weights)
            high_weight_sum = high_weights.sum()

        tail_weight_sum = low_weight_sum + high_weight_sum
        if bool((tail_weight_sum <= 0).item()):
            return _zero(dtype)

        low_share = low_weight_sum / tail_weight_sum
        high_share = high_weight_sum / tail_weight_sum
        low_component = low_loss * low_share
        high_component = high_loss * high_share
        outputs["tail_local_scale_aux_low_loss"] = (
            (low_component * aux_weight).detach().to(device=device, dtype=torch.float32)
        )
        outputs["tail_local_scale_aux_high_loss"] = (
            (high_component * aux_weight).detach().to(device=device, dtype=torch.float32)
        )
        return (low_component + high_component).to(dtype=dtype) * aux_weight

    def _compute_tail_underpred_penalty_loss(dtype: torch.dtype) -> torch.Tensor:
        """高尾低估定向惩罚：只惩罚 tail 中 y_true > y_pred 的样本。"""
        if not bool(torch.is_grad_enabled()):
            return _zero(dtype)
        if not bool(tail_underpred_penalty_cfg.get("enabled", False)):
            return _zero(dtype)
        apply_to = set(
            _normalize_task_set(
                tail_underpred_penalty_cfg.get("apply_to", ["regression", "hurdle"]),
                ["regression", "hurdle"],
            )
        )
        if task_type not in apply_to:
            return _zero(dtype)

        def _finite_scalar(value: Any) -> Optional[float]:
            try:
                scalar = float(value)
            except (TypeError, ValueError):
                return None
            if not np.isfinite(scalar):
                return None
            return scalar

        current_epoch = int(loss_schedule.get("current_epoch", 0))
        start_epoch = int(tail_underpred_penalty_cfg.get("start_epoch", 0))
        warmup_epochs = int(tail_underpred_penalty_cfg.get("warmup_epochs", 0))
        penalty_weight_target = max(float(tail_underpred_penalty_cfg.get("weight", 0.0)), 0.0)
        if warmup_epochs > 0:
            penalty_weight_eff = compute_warmup_weight(
                epoch=current_epoch,
                start_epoch=start_epoch,
                warmup_epochs=warmup_epochs,
                target_weight=penalty_weight_target,
                init_weight=0.0,
            )
        elif current_epoch >= start_epoch:
            penalty_weight_eff = penalty_weight_target
        else:
            penalty_weight_eff = 0.0
        outputs["tail_underpred_penalty_weight_eff"] = torch.tensor(
            float(max(penalty_weight_eff, 0.0)),
            device=device,
            dtype=torch.float32,
        )
        threshold_mode = _normalize_tail_underpred_threshold_mode(
            tail_underpred_penalty_cfg.get("threshold_mode", "high_tail")
        )
        outputs["tail_underpred_threshold_mode"] = torch.tensor(
            _tail_underpred_threshold_mode_code(threshold_mode),
            device=device,
            dtype=torch.float32,
        )
        if current_epoch < start_epoch:
            return _zero(dtype)
        if penalty_weight_eff <= 0.0 or (not bool(valid_label_mask.any().item())):
            return _zero(dtype)
        power = max(float(tail_underpred_penalty_cfg.get("power", 1.0)), 1e-6)
        normalize_by_target = bool(tail_underpred_penalty_cfg.get("normalize_by_target", False))
        use_trainset_high_threshold = bool(
            tail_underpred_penalty_cfg.get("use_trainset_high_threshold", True)
        )

        default_upper_q = (
            0.90
            if threshold_mode == "extreme_tail"
            else float(extreme_weighting_cfg.get("upper_quantile", 0.80))
        )
        upper_q = _finite_scalar(tail_underpred_penalty_cfg.get("upper_quantile", default_upper_q))
        if upper_q is None:
            upper_q = float(default_upper_q)
        resolved_upper_q = _finite_scalar(tail_underpred_penalty_cfg.get("resolved_upper_quantile"))
        if resolved_upper_q is not None:
            upper_q = float(resolved_upper_q)
        upper_q = float(min(max(upper_q, 0.0), 1.0))

        tail_threshold: Optional[float] = None
        if use_trainset_high_threshold:
            if threshold_mode == "high_tail" and np.isfinite(extreme_high_th):
                tail_threshold = float(extreme_high_th)
            else:
                resolved_trainset_threshold = _finite_scalar(
                    tail_underpred_penalty_cfg.get("resolved_trainset_threshold")
                )
                if resolved_trainset_threshold is not None:
                    tail_threshold = float(resolved_trainset_threshold)

        if tail_threshold is None:
            valid_labels = labels[valid_label_mask].float()
            if valid_labels.numel() == 0:
                return _zero(dtype)
            tail_threshold = float(torch.quantile(valid_labels, upper_q).item())
        outputs["tail_underpred_threshold"] = torch.tensor(
            tail_threshold, device=device, dtype=torch.float32
        )

        tail_mask = valid_label_mask & (labels >= tail_threshold)
        if not bool(tail_mask.any().item()):
            return _zero(dtype)

        if task_type == "regression":
            pred_value = outputs.get("pred")
            if not torch.is_tensor(pred_value) or pred_value.numel() == 0:
                return _zero(dtype)
            pred_linear = (
                torch.expm1(pred_value).clamp(min=0.0)
                if target_transform == "log1p"
                else pred_value
            )
        elif task_type == "hurdle":
            pred_value = outputs.get("pred")
            if not isinstance(pred_value, (tuple, list)) or len(pred_value) != 2:
                return _zero(dtype)
            logit_z, pred_pos = pred_value
            pred_pos_lin = torch.expm1(pred_pos).clamp(min=0.0)
            pred_linear = torch.sigmoid(logit_z) * pred_pos_lin
        else:
            return _zero(dtype)

        true_linear = labels.clamp(min=0.0)
        raw_gap = F.relu(
            true_linear[tail_mask].to(dtype=dtype) - pred_linear[tail_mask].to(dtype=dtype)
        )
        if raw_gap.numel() == 0:
            return _zero(dtype)

        outputs["tail_underpred_frac"] = torch.tensor(
            float((raw_gap > 0).float().mean().item()),
            device=device,
            dtype=torch.float32,
        )
        outputs["tail_underpred_mean_gap"] = torch.tensor(
            float(raw_gap.mean().item()),
            device=device,
            dtype=torch.float32,
        )

        penalty_gap = raw_gap
        if normalize_by_target:
            denom = true_linear[tail_mask].to(dtype=dtype).clamp(min=0.0) + raw_gap.new_tensor(1e-6)
            penalty_gap = raw_gap / denom
        penalty_vec = penalty_gap.pow(power)
        penalty = _weighted_mean(penalty_vec, weights[tail_mask].to(dtype=dtype)) * float(
            penalty_weight_eff
        )
        outputs["tail_underpred_penalty_loss"] = penalty.detach().to(
            device=device, dtype=torch.float32
        )
        return penalty

    def _compute_station_trend_aux_loss(dtype: torch.dtype) -> torch.Tensor:
        """Station trend ???????sin_doy/cos_doy??"""
        if not bool(station_trend_aux_cfg.get("enabled", False)):
            return _zero(dtype)
        aux_weight = max(float(station_trend_aux_cfg.get("weight", 0.05)), 0.0)
        if aux_weight <= 0.0:
            return _zero(dtype)

        trend_pred = outputs.get("trend_aux_pred")
        station_prior_num = batch.get("station_prior_num")
        if not torch.is_tensor(trend_pred) or trend_pred.numel() == 0:
            return _zero(dtype)
        if not torch.is_tensor(station_prior_num) or station_prior_num.numel() == 0:
            return _zero(dtype)

        resolved_indices = loss_schedule.get("station_trend_aux_target_indices")
        if resolved_indices is None:
            resolved_indices = station_trend_aux_cfg.get("resolved_target_indices", [])
        if isinstance(resolved_indices, (int, float)):
            resolved_indices = [int(resolved_indices)]
        resolved_indices = [
            int(idx)
            for idx in list(resolved_indices or [])
            if isinstance(idx, (int, np.integer, float, np.floating))
        ]
        if not resolved_indices:
            return _zero(dtype)

        target_tensor = station_prior_num.to(device=device, dtype=trend_pred.dtype)
        usable_indices = [idx for idx in resolved_indices if 0 <= idx < int(target_tensor.shape[1])]
        if not usable_indices:
            return _zero(dtype)
        target = target_tensor[:, usable_indices]
        pred = trend_pred
        if pred.dim() == 1:
            pred = pred.unsqueeze(-1)
        if pred.dim() > 2:
            pred = pred.reshape(pred.shape[0], -1)
        if int(pred.shape[1]) < len(usable_indices):
            target = target[:, : int(pred.shape[1])]
        elif int(pred.shape[1]) > len(usable_indices):
            pred = pred[:, : len(usable_indices)]

        valid = label_mask.bool()
        valid = valid & torch.isfinite(target).all(dim=1) & torch.isfinite(pred).all(dim=1)
        if not bool(valid.any().item()):
            return _zero(dtype)

        trend_loss_type = str(station_trend_aux_cfg.get("loss", "smooth_l1")).strip().lower()
        if trend_loss_type in {"l1", "mae"}:
            loss_vec = (pred[valid] - target[valid]).abs().mean(dim=1)
        else:
            loss_vec = F.smooth_l1_loss(pred[valid], target[valid], reduction="none").mean(dim=1)
        return _weighted_mean(loss_vec, weights[valid].to(dtype=loss_vec.dtype)) * aux_weight

    def _compute_station_memory_usage_reg_loss(dtype: torch.dtype) -> torch.Tensor:
        """?? usage floor ????? station memory usage ?????"""
        if not bool(torch.is_grad_enabled()):
            return _zero(dtype)
        if not bool(station_memory_usage_reg_cfg.get("enabled", False)):
            return _zero(dtype)
        current_epoch = int(loss_schedule.get("current_epoch", 0))
        start_epoch = int(station_memory_usage_reg_cfg.get("start_epoch", 4))
        if current_epoch < start_epoch:
            return _zero(dtype)

        reg_weight = max(float(station_memory_usage_reg_cfg.get("weight", 0.01)), 0.0)
        if reg_weight <= 0.0:
            return _zero(dtype)
        if (trend_usage_sample is None) or (quality_usage_sample is None):
            return _zero(dtype)

        trend_floor = float(station_memory_usage_reg_cfg.get("trend_floor", 0.10))
        quality_floor = float(station_memory_usage_reg_cfg.get("quality_floor", 0.05))
        trend_mean = trend_usage_sample.float().mean()
        quality_mean = quality_usage_sample.float().mean()
        penalty = F.relu(trend_mean.new_tensor(trend_floor) - trend_mean)
        penalty = penalty + F.relu(quality_mean.new_tensor(quality_floor) - quality_mean)
        return penalty.to(dtype=dtype) * reg_weight

    def _resolve_modal_valid_mask(mask_key: str) -> torch.Tensor:
        mask = _flatten_optional_1d(outputs.get(mask_key), dtype=torch.bool)
        valid = label_mask.bool()
        if mask is not None:
            valid = valid & mask.bool()
        return valid

    def _compute_regression_direct_loss(
        pred_value: Any,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred_tensor = _flatten_optional_1d(pred_value, dtype=weights.dtype)
        if pred_tensor is None:
            return _zero(weights.dtype)
        direct_valid = valid_mask & torch.isfinite(pred_tensor)
        if not bool(direct_valid.any().item()):
            return _zero(pred_tensor.dtype)

        if target_transform == "log1p":
            target = torch.log1p(labels.clamp(min=0.0))
            pred_linear = torch.expm1(pred_tensor).clamp(min=0.0)
            target_linear = labels.clamp(min=0.0)
        else:
            target = labels
            pred_linear = pred_tensor
            target_linear = labels

        base_weights = weights[direct_valid] * extreme_loss_weight[direct_valid].to(
            dtype=weights.dtype
        )
        loss_vec = F.smooth_l1_loss(
            pred_tensor[direct_valid],
            target[direct_valid].to(dtype=pred_tensor.dtype),
            reduction="none",
        )
        loss_log = _weighted_mean(
            loss_vec,
            _dynamic_weight(base_weights, loss_vec, "regression"),
        )

        loss_mode = str(regression_cfg.get("loss_mode", "smooth_l1")).lower()
        if loss_mode not in {"smooth_l1", "mixed"}:
            loss_mode = "smooth_l1"
        if loss_mode == "smooth_l1":
            return loss_log

        mixed_cfg = regression_cfg.get("mixed", {}) or {}
        w_log = max(float(mixed_cfg.get("log_smooth_l1_weight", 1.0)), 0.0)
        w_lin = max(float(mixed_cfg.get("lin_huber_weight", 0.2)), 0.0)
        w_rel = max(float(mixed_cfg.get("rel_l1_weight", 0.1)), 0.0)
        weight_sum = w_log + w_lin + w_rel
        if weight_sum <= 0.0:
            return loss_log

        lin_huber_delta = float(mixed_cfg.get("lin_huber_delta", 1200.0))
        rel_eps = max(float(mixed_cfg.get("rel_eps", 100.0)), 1e-6)
        pred_linear_valid = pred_linear[direct_valid]
        target_linear_valid = target_linear[direct_valid]
        lin_vec = _huber_vec(pred_linear_valid, target_linear_valid, lin_huber_delta)
        rel_vec = (pred_linear_valid - target_linear_valid).abs() / (
            target_linear_valid.abs() + rel_eps
        )
        mixed_vec = (w_log * loss_vec + w_lin * lin_vec + w_rel * rel_vec) / weight_sum
        mixed_weights = _dynamic_weight(base_weights, mixed_vec, "regression")
        return _weighted_mean(mixed_vec, mixed_weights)

    def _compute_hurdle_direct_loss(
        pred_value: Any,
        valid_mask: torch.Tensor,
        *,
        force_sample_targets: bool,
    ) -> torch.Tensor:
        if not isinstance(pred_value, (tuple, list)) or len(pred_value) != 2:
            return _zero(weights.dtype)
        logit_z = _flatten_optional_1d(pred_value[0], dtype=weights.dtype)
        pred_pos = _flatten_optional_1d(pred_value[1], dtype=weights.dtype)
        if logit_z is None or pred_pos is None:
            return _zero(weights.dtype)

        if sample_unit_mode_cfg == "plot_date" and (not force_sample_targets):
            group_zero_target_t = _flatten_optional_1d(group_zero_target, dtype=weights.dtype)
            group_pos_target_log_t = _flatten_optional_1d(group_pos_target_log, dtype=weights.dtype)
            group_pos_mask_t = _flatten_optional_1d(group_pos_mask, dtype=torch.bool)
            if (
                group_zero_target_t is None
                or group_pos_target_log_t is None
                or group_pos_mask_t is None
            ):
                return _zero(weights.dtype)
            zero_valid = valid_mask & torch.isfinite(group_zero_target_t) & torch.isfinite(logit_z)
            if bool(zero_valid.any().item()):
                bce = F.binary_cross_entropy_with_logits(
                    logit_z[zero_valid],
                    group_zero_target_t[zero_valid].to(dtype=logit_z.dtype),
                    reduction="none",
                )
                bce_weights = _dynamic_weight(
                    weights[zero_valid] * extreme_loss_weight[zero_valid].to(dtype=weights.dtype),
                    bce,
                    "hurdle",
                )
                loss_bce = _weighted_mean(bce, bce_weights)
            else:
                loss_bce = _zero(weights.dtype)

            pos_valid = (
                valid_mask
                & group_pos_mask_t.bool()
                & torch.isfinite(group_pos_target_log_t)
                & torch.isfinite(pred_pos)
            )
            if bool(pos_valid.any().item()):
                reg = F.smooth_l1_loss(
                    pred_pos[pos_valid],
                    group_pos_target_log_t[pos_valid].to(dtype=pred_pos.dtype),
                    reduction="none",
                )
                reg_weights = _dynamic_weight(
                    weights[pos_valid] * extreme_loss_weight[pos_valid].to(dtype=weights.dtype),
                    reg,
                    "hurdle",
                )
                loss_reg = _weighted_mean(reg, reg_weights)
            else:
                loss_reg = _zero(loss_bce.dtype)
            return loss_bce + loss_reg

        zero_target_local = (labels > 0).float()
        zero_valid = valid_mask & torch.isfinite(logit_z)
        if bool(zero_valid.any().item()):
            bce = F.binary_cross_entropy_with_logits(
                logit_z[zero_valid],
                zero_target_local[zero_valid].to(dtype=logit_z.dtype),
                reduction="none",
            )
            bce_weights = _dynamic_weight(
                weights[zero_valid] * extreme_loss_weight[zero_valid].to(dtype=weights.dtype),
                bce,
                "hurdle",
            )
            loss_bce = _weighted_mean(bce, bce_weights)
        else:
            loss_bce = _zero(weights.dtype)

        pos_valid = valid_mask & (zero_target_local > 0) & torch.isfinite(pred_pos)
        if bool(pos_valid.any().item()):
            pos_target = torch.log1p(labels[pos_valid].clamp(min=0.0))
            reg = F.smooth_l1_loss(
                pred_pos[pos_valid],
                pos_target.to(dtype=pred_pos.dtype),
                reduction="none",
            )
            reg_weights = _dynamic_weight(
                weights[pos_valid] * extreme_loss_weight[pos_valid].to(dtype=weights.dtype),
                reg,
                "hurdle",
            )
            loss_reg = _weighted_mean(reg, reg_weights)
        else:
            loss_reg = _zero(loss_bce.dtype)
        return loss_bce + loss_reg

    def _compute_classification_direct_loss(
        logits_value: Any,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(logits_value):
            return _zero(weights.dtype)
        logits = logits_value.to(device=device)
        cls_cfg = training_cfg.get("classification", {}) or {}
        label_smoothing = float(cls_cfg.get("label_smoothing", 0.0))
        focal_gamma = float(cls_cfg.get("focal_gamma", 0.0))
        ordinal_lambda = float(cls_cfg.get("ordinal_distance_lambda", 0.0))
        labels_long = labels.long()
        direct_valid = valid_mask.bool()
        if not bool(direct_valid.any().item()):
            return _zero(logits.dtype)

        valid_weights = _dynamic_weight(
            weights[direct_valid] * extreme_loss_weight[direct_valid].to(dtype=weights.dtype),
            _classification_ce_loss_vec(
                logits[direct_valid],
                labels_long[direct_valid],
                label_smoothing_local=label_smoothing,
            ),
            "classification",
        )
        return _classification_objective(
            logits[direct_valid],
            labels_long[direct_valid],
            class_weights=None,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
            ordinal_lambda=ordinal_lambda,
            weight_vec=valid_weights,
        )

    def _compute_satellite_base_style_loss(pred_value: Any) -> torch.Tensor:
        sat_valid_mask = _resolve_modal_valid_mask("sat_only_valid_mask")
        if task_type == "regression":
            pred_tensor = _flatten_optional_1d(pred_value, dtype=weights.dtype)
            if pred_tensor is None:
                return _zero(weights.dtype)
            base_target_tensor = group_target if torch.is_tensor(group_target) else base_target
            base_mask_tensor = group_mask if torch.is_tensor(group_mask) else base_mask
            if not torch.is_tensor(base_target_tensor) or not torch.is_tensor(base_mask_tensor):
                return _zero(pred_tensor.dtype)
            base_weight_vec = (
                base_weight.to(device=device, dtype=weights.dtype)
                if torch.is_tensor(base_weight)
                else torch.ones_like(weights)
            )
            if base_weight_vec.dim() > 1:
                base_weight_vec = base_weight_vec.view(base_weight_vec.shape[0], -1)[:, 0]
            if base_target_tensor.dim() > 1:
                base_target_tensor = base_target_tensor.view(base_target_tensor.shape[0], -1)[:, 0]
            target_loss = (
                torch.log1p(base_target_tensor.clamp(min=0.0))
                if target_transform == "log1p"
                else base_target_tensor
            )
            base_valid = (
                sat_valid_mask
                & base_mask_tensor.bool()
                & torch.isfinite(target_loss)
                & torch.isfinite(pred_tensor)
            )
            if not bool(base_valid.any().item()):
                return _zero(pred_tensor.dtype)
            base_loss_vec = F.smooth_l1_loss(
                pred_tensor[base_valid],
                target_loss[base_valid].to(dtype=pred_tensor.dtype),
                reduction="none",
            )
            return _weighted_mean(
                base_loss_vec,
                base_weight_vec[base_valid].to(dtype=base_loss_vec.dtype),
            )

        if task_type == "classification":
            if not torch.is_tensor(pred_value):
                return _zero(weights.dtype)
            group_target_t = _flatten_optional_1d(group_target, dtype=weights.dtype)
            group_mask_t = _flatten_optional_1d(group_mask, dtype=torch.bool)
            base_weight_vec = _flatten_optional_1d(base_weight, dtype=weights.dtype)
            if group_target_t is None or group_mask_t is None or base_weight_vec is None:
                return _zero(pred_value.dtype)
            base_target_local = group_target_t.long().clamp(
                min=0,
                max=max(pred_value.shape[-1] - 1, 0),
            )
            base_valid = sat_valid_mask & group_mask_t.bool() & torch.isfinite(group_target_t)
            if not bool(base_valid.any().item()):
                return _zero(pred_value.dtype)
            base_loss_vec = _classification_ce_loss_vec(
                pred_value[base_valid],
                base_target_local[base_valid],
                label_smoothing_local=float(
                    (training_cfg.get("classification", {}) or {}).get("label_smoothing", 0.0)
                ),
            )
            return _weighted_mean(
                base_loss_vec,
                base_weight_vec[base_valid].to(dtype=base_loss_vec.dtype),
            )

        if task_type == "hurdle":
            if not isinstance(pred_value, (tuple, list)) or len(pred_value) != 2:
                return _zero(weights.dtype)
            base_zero_logit = _flatten_optional_1d(pred_value[0], dtype=weights.dtype)
            base_pos_mean = _flatten_optional_1d(pred_value[1], dtype=weights.dtype)
            group_zero_target_t = _flatten_optional_1d(group_zero_target, dtype=weights.dtype)
            group_pos_target_log_t = _flatten_optional_1d(group_pos_target_log, dtype=weights.dtype)
            group_pos_mask_t = _flatten_optional_1d(group_pos_mask, dtype=torch.bool)
            base_weight_vec = _flatten_optional_1d(base_weight, dtype=weights.dtype)
            if (
                base_zero_logit is None
                or base_pos_mean is None
                or group_zero_target_t is None
                or group_pos_target_log_t is None
                or group_pos_mask_t is None
                or base_weight_vec is None
            ):
                return _zero(weights.dtype)
            base_zero_valid = (
                sat_valid_mask
                & torch.isfinite(group_zero_target_t)
                & torch.isfinite(base_zero_logit)
            )
            if bool(base_zero_valid.any().item()):
                base_zero_loss_vec = F.binary_cross_entropy_with_logits(
                    base_zero_logit[base_zero_valid],
                    group_zero_target_t[base_zero_valid].to(dtype=base_zero_logit.dtype),
                    reduction="none",
                )
                base_zero_loss = _weighted_mean(
                    base_zero_loss_vec,
                    base_weight_vec[base_zero_valid].to(dtype=base_zero_loss_vec.dtype),
                )
            else:
                base_zero_loss = _zero(weights.dtype)
            base_pos_valid = (
                sat_valid_mask
                & group_pos_mask_t.bool()
                & torch.isfinite(group_pos_target_log_t)
                & torch.isfinite(base_pos_mean)
            )
            if bool(base_pos_valid.any().item()):
                base_pos_loss_vec = F.smooth_l1_loss(
                    base_pos_mean[base_pos_valid],
                    group_pos_target_log_t[base_pos_valid].to(dtype=base_pos_mean.dtype),
                    reduction="none",
                )
                base_pos_loss = _weighted_mean(
                    base_pos_loss_vec,
                    base_weight_vec[base_pos_valid].to(dtype=base_pos_loss_vec.dtype),
                )
            else:
                base_pos_loss = _zero(weights.dtype)
            return (
                hurdle_base_zero_loss_weight_cfg * base_zero_loss
                + hurdle_base_pos_loss_weight_cfg * base_pos_loss
            )

        return _zero(weights.dtype)

    def _compute_unimodal_retention_loss(
        pred_key: str,
        mask_key: str,
        *,
        modal_role: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not unimodal_retention_enabled:
            return _zero(dtype)
        weight = sat_retention_weight if modal_role == "satellite" else img_retention_weight
        if weight <= 0.0:
            return _zero(dtype)

        pred_value = outputs.get(pred_key)
        if pred_value is None:
            return _zero(dtype)

        # 纯单模态辅助监督要守住 encoder 后的“纯路径”能力，
        # 所以这里显式读取 sat_only_pred / img_only_pred，而不是 refinement 之后的状态。
        # 该 loss 会在 _with_aux_loss 中并入总损失并参与反向传播，不是只做日志记录。
        if modal_role == "satellite" and mixed_granularity_active:
            loss_value = _compute_satellite_base_style_loss(pred_value)
        else:
            valid_mask = _resolve_modal_valid_mask(mask_key)
            if task_type == "regression":
                loss_value = _compute_regression_direct_loss(pred_value, valid_mask)
            elif task_type == "hurdle":
                loss_value = _compute_hurdle_direct_loss(
                    pred_value,
                    valid_mask,
                    force_sample_targets=bool(mixed_granularity_active and modal_role == "image"),
                )
            elif task_type == "classification":
                loss_value = _compute_classification_direct_loss(pred_value, valid_mask)
            else:
                loss_value = _zero(dtype)
        return loss_value.to(device=device, dtype=dtype) * weight

    def _resolve_mixed_residual_available_mask() -> torch.Tensor:
        """Strict mixed semantics:

        sample-level final / residual supervision is only allowed on samples whose
        residual path is actually available in the current batch. This prevents the
        satellite/base branch from silently receiving sample-level supervision when
        image residuals are disabled or missing.
        """
        mask = outputs.get("residual_available_mask")
        if torch.is_tensor(mask):
            mask_t = _flatten_optional_1d(mask, dtype=torch.bool)
            if mask_t is not None:
                return mask_t.to(device=device, dtype=torch.bool)
        if not bool(outputs.get("uses_residual_path", False)):
            return torch.zeros_like(label_mask, device=device, dtype=torch.bool)
        raise ValueError(
            "Missing outputs['residual_available_mask'] for mixed_granularity supervision"
        )

    def _set_mixed_supervision_counts(
        residual_available_mask: torch.Tensor,
        mixed_sample_mask: torch.Tensor,
    ) -> None:
        outputs["supervision_residual_available_count"] = residual_available_mask.to(
            device=device,
            dtype=torch.float32,
        ).sum()
        outputs["supervision_mixed_sample_count"] = mixed_sample_mask.to(
            device=device,
            dtype=torch.float32,
        ).sum()

    main_loss: Optional[torch.Tensor] = None
    group_base_aux_term: Optional[torch.Tensor] = None
    outputs["supervision_residual_available_count"] = _zero(torch.float32)
    outputs["supervision_mixed_sample_count"] = _zero(torch.float32)
    outputs["sat_retention_loss"] = _zero(torch.float32)
    outputs["img_retention_loss"] = _zero(torch.float32)
    for key in (
        "hurdle_base_zero_loss",
        "hurdle_base_pos_loss",
        "hurdle_final_zero_loss",
        "hurdle_final_pos_loss",
        "hurdle_resid_pos_loss",
        "hurdle_resid_pos_zero_mean_penalty",
    ):
        outputs[key] = _zero(torch.float32)
    if task_type == "regression":
        valid = label_mask.bool()
        if valid.sum() == 0:
            return None

        if mixed_granularity_active:
            # 混合监督：sample 级 pred + group 级 base + sample 相对 group 的 residual。
            pred_value = outputs.get("pred")
            base_pred = outputs.get("base")
            residual_pred = outputs.get("residual")
            if (
                (not torch.is_tensor(pred_value))
                or (not torch.is_tensor(base_pred))
                or (not torch.is_tensor(residual_pred))
            ):
                raise ValueError("Missing regression outputs for mixed_granularity supervision")

            if pred_value.dim() > 1:
                pred_value = pred_value.view(pred_value.shape[0], -1)[:, 0]
            if base_pred.dim() > 1:
                base_pred = base_pred.view(base_pred.shape[0], -1)[:, 0]
            if residual_pred.dim() > 1:
                residual_pred = residual_pred.view(residual_pred.shape[0], -1)[:, 0]

            residual_available_mask = _resolve_mixed_residual_available_mask()
            sample_target = (
                torch.log1p(labels.clamp(min=0.0)) if target_transform == "log1p" else labels
            )
            mixed_sample_mask = valid & residual_available_mask
            _set_mixed_supervision_counts(residual_available_mask, mixed_sample_mask)
            pred_valid = (
                mixed_sample_mask & torch.isfinite(sample_target) & torch.isfinite(pred_value)
            )
            residual_weight_vec = (
                residual_weight.to(device=device, dtype=weights.dtype)
                if torch.is_tensor(residual_weight)
                else weights
            )
            if residual_weight_vec.dim() > 1:
                residual_weight_vec = residual_weight_vec.view(residual_weight_vec.shape[0], -1)[
                    :, 0
                ]
            if bool(pred_valid.any().item()):
                pred_weights = residual_weight_vec[pred_valid] * extreme_loss_weight[pred_valid].to(
                    dtype=residual_weight_vec.dtype
                )
                pred_loss_vec = F.smooth_l1_loss(
                    pred_value[pred_valid],
                    sample_target[pred_valid].to(dtype=pred_value.dtype),
                    reduction="none",
                )
                pred_loss = _weighted_mean(
                    pred_loss_vec,
                    _dynamic_weight(pred_weights, pred_loss_vec, "regression"),
                )
            else:
                pred_loss = _zero(weights.dtype)

            base_target_tensor = group_target if torch.is_tensor(group_target) else base_target
            base_mask_tensor = group_mask if torch.is_tensor(group_mask) else base_mask
            base_weight_vec = (
                base_weight.to(device=device, dtype=weights.dtype)
                if torch.is_tensor(base_weight)
                else torch.ones_like(weights)
            )
            if base_weight_vec.dim() > 1:
                base_weight_vec = base_weight_vec.view(base_weight_vec.shape[0], -1)[:, 0]
            if torch.is_tensor(base_target_tensor) and torch.is_tensor(base_mask_tensor):
                if base_target_tensor.dim() > 1:
                    base_target_tensor = base_target_tensor.view(base_target_tensor.shape[0], -1)[
                        :, 0
                    ]
                base_mask_tensor = base_mask_tensor.bool()
                base_target_loss = (
                    torch.log1p(base_target_tensor.clamp(min=0.0))
                    if target_transform == "log1p"
                    else base_target_tensor
                )
                base_valid = (
                    base_mask_tensor & torch.isfinite(base_target_loss) & torch.isfinite(base_pred)
                )
                if bool(base_valid.any().item()):
                    base_loss_vec = F.smooth_l1_loss(
                        base_pred[base_valid],
                        base_target_loss[base_valid].to(dtype=base_pred.dtype),
                        reduction="none",
                    )
                    base_loss = _weighted_mean(
                        base_loss_vec,
                        base_weight_vec[base_valid].to(dtype=base_loss_vec.dtype),
                    )
                else:
                    base_loss = _zero(pred_loss.dtype)
            else:
                base_loss = _zero(pred_loss.dtype)
            group_base_aux_term = base_loss * regression_base_loss_weight_cfg

            residual_mask_tensor = (
                residual_mask.bool()
                if torch.is_tensor(residual_mask)
                else (
                    label_mask.bool()
                    & (group_mask.bool() if torch.is_tensor(group_mask) else valid)
                )
            )
            if torch.is_tensor(base_target_tensor):
                if base_target_tensor.dim() > 1:
                    base_target_tensor = base_target_tensor.view(base_target_tensor.shape[0], -1)[
                        :, 0
                    ]
                if torch.is_tensor(residual_target_loss_space):
                    residual_target_tensor = residual_target_loss_space.to(
                        device=device,
                        dtype=labels.dtype,
                    )
                else:
                    residual_target_tensor = (
                        torch.log1p(labels.clamp(min=0.0))
                        - torch.log1p(base_target_tensor.clamp(min=0.0))
                        if target_transform == "log1p"
                        else (
                            residual_target.to(device=device, dtype=labels.dtype)
                            if torch.is_tensor(residual_target)
                            else (labels - base_target_tensor.to(dtype=labels.dtype))
                        )
                    )
            elif torch.is_tensor(residual_target):
                residual_target_tensor = residual_target.to(device=device, dtype=labels.dtype)
            elif torch.is_tensor(residual_target_loss_space):
                residual_target_tensor = residual_target_loss_space.to(
                    device=device,
                    dtype=labels.dtype,
                )
            else:
                residual_target_tensor = labels.new_zeros(labels.shape)
            if residual_target_tensor.dim() > 1:
                residual_target_tensor = residual_target_tensor.view(
                    residual_target_tensor.shape[0], -1
                )[:, 0]
            residual_valid = (
                residual_mask_tensor
                & residual_available_mask
                & torch.isfinite(residual_target_tensor)
                & torch.isfinite(residual_pred)
            )
            if bool(residual_valid.any().item()):
                residual_loss_vec = F.smooth_l1_loss(
                    residual_pred[residual_valid],
                    residual_target_tensor[residual_valid].to(dtype=residual_pred.dtype),
                    reduction="none",
                )
                residual_weights = residual_weight_vec[residual_valid] * extreme_loss_weight[
                    residual_valid
                ].to(dtype=residual_weight_vec.dtype)
                residual_loss = _weighted_mean(
                    residual_loss_vec,
                    _dynamic_weight(residual_weights, residual_loss_vec, "regression"),
                )
            else:
                residual_loss = _zero(pred_loss.dtype)

            zero_mean_penalty = _zero(pred_loss.dtype)
            if residual_zero_mean_weight_cfg > 0.0 and bool(residual_valid.any().item()):
                group_ids = None
                if isinstance(group_id_raw, (list, tuple)):
                    group_ids = [str(v) for v in group_id_raw]
                elif isinstance(group_id_raw, np.ndarray):
                    group_ids = [str(v) for v in group_id_raw.tolist()]
                if group_ids is not None and len(group_ids) == int(residual_valid.shape[0]):
                    valid_indices = torch.nonzero(residual_valid, as_tuple=False).view(-1).tolist()
                    grouped_indices: Dict[str, List[int]] = {}
                    for idx in valid_indices:
                        gid = group_ids[idx]
                        grouped_indices.setdefault(gid, []).append(int(idx))
                    penalty_terms: List[torch.Tensor] = []
                    for idx_list in grouped_indices.values():
                        if len(idx_list) < 2:
                            continue
                        idx_tensor = torch.tensor(idx_list, device=device, dtype=torch.long)
                        penalty_terms.append(residual_pred[idx_tensor].mean().pow(2))
                    if penalty_terms:
                        zero_mean_penalty = torch.stack(penalty_terms).mean()

            outputs["supervision_pred_loss"] = pred_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["supervision_residual_loss"] = residual_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["supervision_base_loss"] = base_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["supervision_residual_zero_mean_penalty"] = zero_mean_penalty.detach().to(
                device=device,
                dtype=torch.float32,
            )
            main_loss = (
                pred_loss_weight_cfg * pred_loss
                + residual_loss_weight_cfg * residual_loss
                + residual_zero_mean_weight_cfg * zero_mean_penalty
            )
        else:
            valid_weights = weights[valid] * extreme_loss_weight[valid].to(dtype=weights.dtype)
            if target_transform == "log1p":
                target = torch.log1p(labels.clamp(min=0.0))
                pred_linear = torch.expm1(outputs["pred"]).clamp(min=0.0)
                target_linear = labels.clamp(min=0.0)
            else:
                target = labels
                pred_linear = outputs["pred"]
                target_linear = labels
            pred = outputs["pred"]
            loss_fn = nn.SmoothL1Loss(reduction="none")
            loss_vec = loss_fn(pred[valid], target[valid])
            loss_log = _weighted_mean(
                loss_vec, _dynamic_weight(valid_weights, loss_vec, "regression")
            )

            loss_mode = str(regression_cfg.get("loss_mode", "smooth_l1")).lower()
            if loss_mode not in {"smooth_l1", "mixed"}:
                loss_mode = "smooth_l1"
            if loss_mode == "smooth_l1":
                main_loss = loss_log
            else:
                mixed_cfg = regression_cfg.get("mixed", {}) or {}
                w_log = max(float(mixed_cfg.get("log_smooth_l1_weight", 1.0)), 0.0)
                w_lin = max(float(mixed_cfg.get("lin_huber_weight", 0.2)), 0.0)
                w_rel = max(float(mixed_cfg.get("rel_l1_weight", 0.1)), 0.0)
                weight_sum = w_log + w_lin + w_rel
                if weight_sum <= 0.0:
                    main_loss = loss_log
                else:
                    lin_huber_delta = float(mixed_cfg.get("lin_huber_delta", 1200.0))
                    rel_eps = max(float(mixed_cfg.get("rel_eps", 100.0)), 1e-6)
                    pred_linear_valid = pred_linear[valid]
                    target_linear_valid = target_linear[valid]
                    lin_vec = _huber_vec(pred_linear_valid, target_linear_valid, lin_huber_delta)
                    rel_vec = (pred_linear_valid - target_linear_valid).abs() / (
                        target_linear_valid.abs() + rel_eps
                    )
                    mixed_vec = (w_log * loss_vec + w_lin * lin_vec + w_rel * rel_vec) / weight_sum
                    mixed_weights = _dynamic_weight(valid_weights, mixed_vec, "regression")
                    main_loss = _weighted_mean(mixed_vec, mixed_weights)

    elif task_type == "hurdle":
        logit_z, pred_pos = outputs["pred"]
        valid = label_mask.bool() & torch.isfinite(labels)
        if valid.sum() == 0:
            return None

        if mixed_granularity_active:
            # hurdle mixed-supervision:
            # - base_zero_logit 学组内有穗比例（soft target）；
            # - base_pos_mean 学组内正样本 log1p 条件均值；
            # - zero-part 不构造显式 residual target，只靠最终 sample BCE 学习；
            # - positive residual 明确学样本相对组条件均值的偏差。
            # 严格语义：sample-level final / residual loss 只在 residual path 真正可用时生效。
            base_zero_logit = outputs.get("base_zero_logit")
            base_pos_mean = outputs.get("base_pos_mean")
            residual_zero_logit = outputs.get("residual_zero_logit")
            residual_pos = outputs.get("residual_pos")
            final_zero_logit = outputs.get("final_zero_logit")
            final_pos = outputs.get("final_pos")
            if not torch.is_tensor(base_zero_logit):
                base_pred = outputs.get("base")
                if isinstance(base_pred, (tuple, list)) and len(base_pred) == 2:
                    base_zero_logit, base_pos_mean = base_pred
            if not torch.is_tensor(residual_zero_logit):
                residual_pred = outputs.get("residual")
                if isinstance(residual_pred, (tuple, list)) and len(residual_pred) == 2:
                    residual_zero_logit, residual_pos = residual_pred
            if not torch.is_tensor(final_zero_logit):
                pred_value = outputs.get("pred")
                if isinstance(pred_value, (tuple, list)) and len(pred_value) == 2:
                    final_zero_logit, final_pos = pred_value
            if not all(
                torch.is_tensor(v)
                for v in (
                    base_zero_logit,
                    base_pos_mean,
                    residual_zero_logit,
                    residual_pos,
                    final_zero_logit,
                    final_pos,
                )
            ):
                raise ValueError("Missing hurdle outputs for mixed_granularity supervision")

            base_zero_logit = _flatten_optional_1d(base_zero_logit, dtype=weights.dtype)
            base_pos_mean = _flatten_optional_1d(base_pos_mean, dtype=weights.dtype)
            residual_zero_logit = _flatten_optional_1d(residual_zero_logit, dtype=weights.dtype)
            residual_pos = _flatten_optional_1d(residual_pos, dtype=weights.dtype)
            final_zero_logit = _flatten_optional_1d(final_zero_logit, dtype=weights.dtype)
            final_pos = _flatten_optional_1d(final_pos, dtype=weights.dtype)
            group_zero_target_t = _flatten_optional_1d(group_zero_target, dtype=weights.dtype)
            group_pos_target_log_t = _flatten_optional_1d(group_pos_target_log, dtype=weights.dtype)
            group_pos_mask_t = _flatten_optional_1d(group_pos_mask, dtype=torch.bool)
            zero_target_t = _flatten_optional_1d(zero_target, dtype=weights.dtype)
            pos_target_log_t = _flatten_optional_1d(pos_target_log, dtype=weights.dtype)
            pos_mask_t = _flatten_optional_1d(pos_mask, dtype=torch.bool)
            pos_residual_target_t = _flatten_optional_1d(pos_residual_target, dtype=weights.dtype)
            pos_residual_mask_t = _flatten_optional_1d(pos_residual_mask, dtype=torch.bool)
            base_weight_vec = _flatten_optional_1d(base_weight, dtype=weights.dtype)
            residual_weight_vec = _flatten_optional_1d(residual_weight, dtype=weights.dtype)

            if any(
                value is None
                for value in (
                    group_zero_target_t,
                    group_pos_target_log_t,
                    group_pos_mask_t,
                    zero_target_t,
                    pos_target_log_t,
                    pos_mask_t,
                    pos_residual_target_t,
                    pos_residual_mask_t,
                    base_weight_vec,
                )
            ):
                raise ValueError("Missing hurdle mixed-supervision targets in batch")
            if residual_weight_vec is None:
                residual_weight_vec = weights
            residual_available_mask = _resolve_mixed_residual_available_mask()
            mixed_sample_mask = valid & residual_available_mask
            _set_mixed_supervision_counts(residual_available_mask, mixed_sample_mask)

            base_zero_valid = (
                valid & torch.isfinite(group_zero_target_t) & torch.isfinite(base_zero_logit)
            )
            if bool(base_zero_valid.any().item()):
                base_zero_loss_vec = F.binary_cross_entropy_with_logits(
                    base_zero_logit[base_zero_valid],
                    group_zero_target_t[base_zero_valid].to(dtype=base_zero_logit.dtype),
                    reduction="none",
                )
                base_zero_loss = _weighted_mean(
                    base_zero_loss_vec,
                    base_weight_vec[base_zero_valid].to(dtype=base_zero_loss_vec.dtype),
                )
            else:
                base_zero_loss = _zero(weights.dtype)

            base_pos_valid = (
                valid
                & group_pos_mask_t.bool()
                & torch.isfinite(group_pos_target_log_t)
                & torch.isfinite(base_pos_mean)
            )
            if bool(base_pos_valid.any().item()):
                base_pos_loss_vec = F.smooth_l1_loss(
                    base_pos_mean[base_pos_valid],
                    group_pos_target_log_t[base_pos_valid].to(dtype=base_pos_mean.dtype),
                    reduction="none",
                )
                base_pos_loss = _weighted_mean(
                    base_pos_loss_vec,
                    base_weight_vec[base_pos_valid].to(dtype=base_pos_loss_vec.dtype),
                )
            else:
                base_pos_loss = _zero(weights.dtype)

            final_zero_valid = (
                mixed_sample_mask & torch.isfinite(final_zero_logit) & torch.isfinite(zero_target_t)
            )
            if bool(final_zero_valid.any().item()):
                final_zero_loss_vec = F.binary_cross_entropy_with_logits(
                    final_zero_logit[final_zero_valid],
                    zero_target_t[final_zero_valid].to(dtype=final_zero_logit.dtype),
                    reduction="none",
                )
                final_zero_weights = residual_weight_vec[final_zero_valid] * extreme_loss_weight[
                    final_zero_valid
                ].to(dtype=residual_weight_vec.dtype)
                final_zero_loss = _weighted_mean(
                    final_zero_loss_vec,
                    _dynamic_weight(final_zero_weights, final_zero_loss_vec, "hurdle"),
                )
            else:
                final_zero_loss = _zero(weights.dtype)

            final_pos_valid = (
                mixed_sample_mask
                & pos_mask_t.bool()
                & torch.isfinite(pos_target_log_t)
                & torch.isfinite(final_pos)
            )
            if bool(final_pos_valid.any().item()):
                final_pos_loss_vec = F.smooth_l1_loss(
                    final_pos[final_pos_valid],
                    pos_target_log_t[final_pos_valid].to(dtype=final_pos.dtype),
                    reduction="none",
                )
                final_pos_weights = residual_weight_vec[final_pos_valid] * extreme_loss_weight[
                    final_pos_valid
                ].to(dtype=residual_weight_vec.dtype)
                final_pos_loss = _weighted_mean(
                    final_pos_loss_vec,
                    _dynamic_weight(final_pos_weights, final_pos_loss_vec, "hurdle"),
                )
            else:
                final_pos_loss = _zero(weights.dtype)

            resid_pos_valid = (
                mixed_sample_mask
                & pos_residual_mask_t.bool()
                & torch.isfinite(pos_residual_target_t)
                & torch.isfinite(residual_pos)
            )
            if bool(resid_pos_valid.any().item()):
                resid_pos_loss_vec = F.smooth_l1_loss(
                    residual_pos[resid_pos_valid],
                    pos_residual_target_t[resid_pos_valid].to(dtype=residual_pos.dtype),
                    reduction="none",
                )
                resid_pos_weights = residual_weight_vec[resid_pos_valid] * extreme_loss_weight[
                    resid_pos_valid
                ].to(dtype=residual_weight_vec.dtype)
                resid_pos_loss = _weighted_mean(
                    resid_pos_loss_vec,
                    _dynamic_weight(resid_pos_weights, resid_pos_loss_vec, "hurdle"),
                )
            else:
                resid_pos_loss = _zero(weights.dtype)

            resid_pos_zero_mean_penalty = _zero(weights.dtype)
            if hurdle_residual_zero_mean_weight_cfg > 0.0 and bool(resid_pos_valid.any().item()):
                group_ids = None
                if isinstance(group_id_raw, (list, tuple)):
                    group_ids = [str(v) for v in group_id_raw]
                elif isinstance(group_id_raw, np.ndarray):
                    group_ids = [str(v) for v in group_id_raw.tolist()]
                if group_ids is not None and len(group_ids) == int(resid_pos_valid.shape[0]):
                    valid_indices = (
                        torch.nonzero(
                            resid_pos_valid & pos_mask_t.bool(),
                            as_tuple=False,
                        )
                        .view(-1)
                        .tolist()
                    )
                    grouped_indices: Dict[str, List[int]] = {}
                    for idx in valid_indices:
                        gid = group_ids[idx]
                        grouped_indices.setdefault(gid, []).append(int(idx))
                    penalty_terms: List[torch.Tensor] = []
                    for idx_list in grouped_indices.values():
                        if len(idx_list) < 2:
                            continue
                        idx_tensor = torch.tensor(idx_list, device=device, dtype=torch.long)
                        penalty_terms.append(residual_pos[idx_tensor].mean().pow(2))
                    if penalty_terms:
                        resid_pos_zero_mean_penalty = torch.stack(penalty_terms).mean()

            weighted_base_loss = (
                hurdle_base_zero_loss_weight_cfg * base_zero_loss
                + hurdle_base_pos_loss_weight_cfg * base_pos_loss
            )
            group_base_aux_term = weighted_base_loss
            outputs["supervision_base_loss"] = weighted_base_loss.detach().to(
                device=device,
                dtype=torch.float32,
            )
            outputs["supervision_pred_loss"] = (
                (
                    hurdle_final_zero_loss_weight_cfg * final_zero_loss
                    + hurdle_final_pos_loss_weight_cfg * final_pos_loss
                )
                .detach()
                .to(device=device, dtype=torch.float32)
            )
            outputs["supervision_residual_loss"] = (
                (hurdle_resid_pos_loss_weight_cfg * resid_pos_loss)
                .detach()
                .to(device=device, dtype=torch.float32)
            )
            outputs["supervision_residual_zero_mean_penalty"] = (
                (hurdle_residual_zero_mean_weight_cfg * resid_pos_zero_mean_penalty)
                .detach()
                .to(device=device, dtype=torch.float32)
            )
            outputs["hurdle_base_zero_loss"] = base_zero_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["hurdle_base_pos_loss"] = base_pos_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["hurdle_final_zero_loss"] = final_zero_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["hurdle_final_pos_loss"] = final_pos_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["hurdle_resid_pos_loss"] = resid_pos_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["hurdle_resid_pos_zero_mean_penalty"] = resid_pos_zero_mean_penalty.detach().to(
                device=device,
                dtype=torch.float32,
            )
            main_loss = (
                hurdle_final_zero_loss_weight_cfg * final_zero_loss
                + hurdle_final_pos_loss_weight_cfg * final_pos_loss
                + hurdle_resid_pos_loss_weight_cfg * resid_pos_loss
                + hurdle_residual_zero_mean_weight_cfg * resid_pos_zero_mean_penalty
            )
        elif sample_unit_mode_cfg == "plot_date":
            group_zero_target_t = _flatten_optional_1d(group_zero_target, dtype=weights.dtype)
            group_pos_target_log_t = _flatten_optional_1d(group_pos_target_log, dtype=weights.dtype)
            group_pos_mask_t = _flatten_optional_1d(group_pos_mask, dtype=torch.bool)
            if (
                group_zero_target_t is None
                or group_pos_target_log_t is None
                or group_pos_mask_t is None
            ):
                raise ValueError("Missing hurdle plot_date group targets in batch")
            zero_valid = valid & torch.isfinite(group_zero_target_t) & torch.isfinite(logit_z)
            bce = nn.BCEWithLogitsLoss(reduction="none")(
                logit_z[zero_valid],
                group_zero_target_t[zero_valid].to(dtype=logit_z.dtype),
            )
            bce_weights = _dynamic_weight(
                weights[zero_valid] * extreme_loss_weight[zero_valid].to(dtype=weights.dtype),
                bce,
                "hurdle",
            )
            loss_bce = _weighted_mean(bce, bce_weights)

            pos_valid = (
                valid
                & group_pos_mask_t.bool()
                & torch.isfinite(group_pos_target_log_t)
                & torch.isfinite(pred_pos)
            )
            if bool(pos_valid.any().item()):
                reg = nn.SmoothL1Loss(reduction="none")(
                    pred_pos[pos_valid],
                    group_pos_target_log_t[pos_valid].to(dtype=pred_pos.dtype),
                )
                reg_weights = _dynamic_weight(
                    weights[pos_valid] * extreme_loss_weight[pos_valid].to(dtype=weights.dtype),
                    reg,
                    "hurdle",
                )
                loss_reg = _weighted_mean(reg, reg_weights)
            else:
                loss_reg = torch.zeros((), device=device, dtype=loss_bce.dtype)
            main_loss = loss_bce + loss_reg
        else:
            y = labels
            z = (y > 0).float()
            bce = nn.BCEWithLogitsLoss(reduction="none")(logit_z[valid], z[valid])
            bce_weights = _dynamic_weight(
                weights[valid] * extreme_loss_weight[valid].to(dtype=weights.dtype),
                bce,
                "hurdle",
            )
            loss_bce = _weighted_mean(bce, bce_weights)

            pos_mask_std = (z > 0) & valid
            if pos_mask_std.sum() > 0:
                target_pos = torch.log1p(y[pos_mask_std])
                reg = nn.SmoothL1Loss(reduction="none")(pred_pos[pos_mask_std], target_pos)
                reg_weights = _dynamic_weight(
                    weights[pos_mask_std]
                    * extreme_loss_weight[pos_mask_std].to(dtype=weights.dtype),
                    reg,
                    "hurdle",
                )
                loss_reg = _weighted_mean(reg, reg_weights)
            else:
                loss_reg = torch.zeros((), device=device, dtype=loss_bce.dtype)
            main_loss = loss_bce + loss_reg

    elif task_type == "classification":
        logits = outputs["pred"]
        labels = labels.long()
        valid = label_mask.bool()
        if valid.sum() == 0:
            return None
        cls_cfg = training_cfg.get("classification", {}) or {}
        label_smoothing = float(cls_cfg.get("label_smoothing", 0.0))
        focal_gamma = float(cls_cfg.get("focal_gamma", 0.0))
        ordinal_lambda = float(cls_cfg.get("ordinal_distance_lambda", 0.0))

        if mixed_granularity_active:
            base_logits = outputs.get("base")
            if not torch.is_tensor(base_logits):
                raise ValueError("Missing classification outputs for mixed_granularity supervision")
            group_target_t = _flatten_optional_1d(group_target, dtype=weights.dtype)
            group_mask_t = _flatten_optional_1d(group_mask, dtype=torch.bool)
            base_weight_vec = _flatten_optional_1d(base_weight, dtype=weights.dtype)
            if group_target_t is None or group_mask_t is None or base_weight_vec is None:
                raise ValueError("Missing classification mixed-supervision targets in batch")

            base_target = group_target_t.long().clamp(min=0, max=max(base_logits.shape[-1] - 1, 0))
            base_valid = group_mask_t.bool() & torch.isfinite(group_target_t)
            if bool(base_valid.any().item()):
                base_loss_vec = _classification_ce_loss_vec(
                    base_logits[base_valid],
                    base_target[base_valid],
                    label_smoothing_local=label_smoothing,
                )
                base_loss = _weighted_mean(
                    base_loss_vec,
                    base_weight_vec[base_valid].to(dtype=base_loss_vec.dtype),
                )
            else:
                base_loss = _zero(weights.dtype)
            group_base_aux_term = classification_base_loss_weight_cfg * base_loss

            residual_available_mask = _resolve_mixed_residual_available_mask()
            mixed_sample_mask = valid & residual_available_mask
            _set_mixed_supervision_counts(residual_available_mask, mixed_sample_mask)
            if bool(mixed_sample_mask.any().item()):
                final_loss_vec = _classification_ce_loss_vec(
                    logits[mixed_sample_mask],
                    labels[mixed_sample_mask],
                    label_smoothing_local=label_smoothing,
                )
                if focal_gamma > 0.0:
                    probs = torch.softmax(logits[mixed_sample_mask], dim=1)
                    pt = probs.gather(1, labels[mixed_sample_mask].unsqueeze(1)).squeeze(1)
                    final_loss_vec = final_loss_vec * torch.pow(1.0 - pt, focal_gamma)
                valid_weights = _dynamic_weight(
                    weights[mixed_sample_mask]
                    * extreme_loss_weight[mixed_sample_mask].to(dtype=weights.dtype),
                    final_loss_vec,
                    "classification",
                )
                final_loss = _weighted_mean(final_loss_vec, valid_weights)

                if ordinal_lambda > 0.0:
                    probs = torch.softmax(logits[mixed_sample_mask], dim=1)
                    num_classes = probs.size(1)
                    class_idx = torch.arange(num_classes, device=device).unsqueeze(0)
                    dist = torch.abs(class_idx - labels[mixed_sample_mask].unsqueeze(1)).float()
                    expected_dist = (probs * dist).sum(dim=1)
                    ordinal_loss = _weighted_mean(expected_dist, valid_weights)
                    final_loss = final_loss + ordinal_lambda * ordinal_loss
            else:
                final_loss = _zero(weights.dtype)

            consistency_penalty = _zero(weights.dtype)
            if classification_residual_consistency_weight_cfg > 0.0 and bool(
                mixed_sample_mask.any().item()
            ):
                group_ids = None
                if isinstance(group_id_raw, (list, tuple)):
                    group_ids = [str(v) for v in group_id_raw]
                elif isinstance(group_id_raw, np.ndarray):
                    group_ids = [str(v) for v in group_id_raw.tolist()]
                if group_ids is not None and len(group_ids) == int(mixed_sample_mask.shape[0]):
                    valid_indices = (
                        torch.nonzero(mixed_sample_mask, as_tuple=False).view(-1).tolist()
                    )
                    grouped_indices: Dict[str, List[int]] = {}
                    for idx in valid_indices:
                        gid = group_ids[idx]
                        grouped_indices.setdefault(gid, []).append(int(idx))
                    penalty_terms: List[torch.Tensor] = []
                    final_probs_all = torch.softmax(logits, dim=1)
                    base_probs_all = torch.softmax(base_logits, dim=1)
                    for idx_list in grouped_indices.values():
                        if len(idx_list) < 2:
                            continue
                        idx_tensor = torch.tensor(idx_list, device=device, dtype=torch.long)
                        penalty_terms.append(
                            F.mse_loss(
                                final_probs_all[idx_tensor].mean(dim=0),
                                base_probs_all[idx_tensor].mean(dim=0),
                                reduction="mean",
                            )
                        )
                    if penalty_terms:
                        consistency_penalty = torch.stack(penalty_terms).mean()

            outputs["supervision_base_loss"] = base_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["supervision_pred_loss"] = final_loss.detach().to(
                device=device, dtype=torch.float32
            )
            outputs["supervision_residual_loss"] = _zero(torch.float32)
            outputs["supervision_residual_zero_mean_penalty"] = consistency_penalty.detach().to(
                device=device,
                dtype=torch.float32,
            )
            main_loss = (
                classification_final_loss_weight_cfg * final_loss
                + classification_residual_consistency_weight_cfg * consistency_penalty
            )
        else:
            loss_vec = _classification_ce_loss_vec(
                logits[valid],
                labels[valid],
                label_smoothing_local=label_smoothing,
            )
            if focal_gamma > 0.0:
                probs = torch.softmax(logits[valid], dim=1)
                pt = probs.gather(1, labels[valid].unsqueeze(1)).squeeze(1)
                loss_vec = loss_vec * torch.pow(1.0 - pt, focal_gamma)
            valid_weights = _dynamic_weight(
                weights[valid] * extreme_loss_weight[valid].to(dtype=weights.dtype),
                loss_vec,
                "classification",
            )
            main_loss = _weighted_mean(loss_vec, valid_weights)

            if ordinal_lambda > 0.0 and valid.any():
                probs = torch.softmax(logits[valid], dim=1)
                num_classes = probs.size(1)
                class_idx = torch.arange(num_classes, device=device).unsqueeze(0)
                dist = torch.abs(class_idx - labels[valid].unsqueeze(1)).float()
                expected_dist = (probs * dist).sum(dim=1)
                ordinal_loss = _weighted_mean(expected_dist, valid_weights)
                main_loss = main_loss + ordinal_lambda * ordinal_loss

    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    loss_dtype = main_loss.dtype
    outputs["station_quality_reg_loss"] = _compute_station_quality_reg_loss(loss_dtype)
    outputs["quality_aux_loss"] = _compute_quality_aux_loss(loss_dtype)
    outputs["station_availability_aux_loss"] = _compute_station_availability_aux_loss(loss_dtype)
    outputs["residual_reg_loss"] = _compute_residual_reg_loss(loss_dtype)
    if mixed_granularity_active:
        outputs["base_aux_loss"] = (
            group_base_aux_term.to(device=device, dtype=loss_dtype)
            if torch.is_tensor(group_base_aux_term)
            else _zero(loss_dtype)
        )
    else:
        outputs["base_aux_loss"] = _compute_base_aux_loss(loss_dtype)
    outputs["tail_local_scale_aux_loss"] = _compute_tail_local_scale_aux_loss(loss_dtype)
    outputs["tail_underpred_penalty_loss"] = _compute_tail_underpred_penalty_loss(loss_dtype)
    outputs["station_trend_aux_loss"] = _compute_station_trend_aux_loss(loss_dtype)
    outputs["station_memory_usage_reg_loss"] = _compute_station_memory_usage_reg_loss(loss_dtype)
    outputs["sat_retention_loss"] = _compute_unimodal_retention_loss(
        "sat_only_pred",
        "sat_only_valid_mask",
        modal_role="satellite",
        dtype=loss_dtype,
    )
    outputs["img_retention_loss"] = _compute_unimodal_retention_loss(
        "img_only_pred",
        "img_only_valid_mask",
        modal_role="image",
        dtype=loss_dtype,
    )
    if "station_prior_reg_loss" not in outputs or outputs.get("station_prior_reg_loss") is None:
        outputs["station_prior_reg_loss"] = _zero(loss_dtype)

    return _with_aux_loss(main_loss)


def _collect_predictions(cfg, outputs, batch, device):
    return collect_shared_predictions(cfg, outputs, batch, device)


def _evaluate(
    cfg,
    model,
    loader,
    device,
    split_name,
    save_dir: Path = None,
    compute_loss: bool = False,
    class_weights: Optional[torch.Tensor] = None,
    return_raw: bool = False,
    loss_schedule: Optional[Dict[str, Any]] = None,
    performance_runtime: Optional[Dict[str, Any]] = None,
):
    model.eval()
    role_contract = station_role_from_cfg(cfg)
    prediction_state = init_prediction_state()
    losses = []
    structured_meter = _init_structured_meter()
    runtime = build_supervision_runtime_view(cfg)
    require_group_complete_batches = bool(
        runtime["has_base"]
        and str(runtime["base_input_unit"] or "sample") == "group"
        and str(runtime["final_output_unit"]) == "sample"
    )

    with torch.no_grad():
        for batch in loader:
            if require_group_complete_batches:
                validate_group_complete_batch(
                    batch["group_id"],
                    batch["group_size"].detach().cpu().tolist(),
                )
            # 卫星表格特征（数值/类别/存在性）
            sat_tab_num = batch.get("sat_tab_num")
            sat_tab_cat = batch.get("sat_tab_cat")
            sat_present = batch.get("sat_present")
            station_prior_num = batch.get("station_prior_num")
            station_prior_site_code = batch.get("station_prior_site_code")
            station_quality_tier = batch.get("station_quality_tier")
            station_availability_code = batch.get("station_availability_code")
            station_quality_observed_code = batch.get("station_quality_observed_code")
            station_recent_days = batch.get("station_recent_days_30")
            station_last_delta = batch.get("station_last_delta_30")
            station_observed_mask = batch.get("station_observed_mask")
            with _autocast_context(
                performance_runtime or {},
                device=device,
            ):
                outputs = model(
                    sat_tab_num=sat_tab_num.to(device, non_blocking=True)
                    if sat_tab_num is not None
                    else None,
                    sat_tab_cat=sat_tab_cat.to(device, non_blocking=True)
                    if sat_tab_cat is not None
                    else None,
                    sat_present=sat_present.to(device, non_blocking=True)
                    if sat_present is not None
                    else None,
                    station_images=batch["station_images"].to(device, non_blocking=True),
                    station_delta_days=batch["station_delta_days"].to(device, non_blocking=True),
                    station_mask=batch["station_mask"].to(device, non_blocking=True),
                    station_hour=batch["station_hour"].to(device, non_blocking=True),
                    station_prior_num=station_prior_num.to(device, non_blocking=True)
                    if station_prior_num is not None
                    else None,
                    station_prior_site_code=station_prior_site_code.to(device, non_blocking=True)
                    if station_prior_site_code is not None
                    else None,
                    station_quality_tier=station_quality_tier.to(device, non_blocking=True)
                    if station_quality_tier is not None
                    else None,
                    station_availability_code=station_availability_code.to(
                        device, non_blocking=True
                    )
                    if station_availability_code is not None
                    else None,
                    station_quality_observed_code=station_quality_observed_code.to(
                        device, non_blocking=True
                    )
                    if station_quality_observed_code is not None
                    else None,
                    station_recent_days_30=station_recent_days.to(device, non_blocking=True)
                    if station_recent_days is not None
                    else None,
                    station_last_delta_30=station_last_delta.to(device, non_blocking=True)
                    if station_last_delta is not None
                    else None,
                    station_observed_mask=station_observed_mask.to(device, non_blocking=True)
                    if station_observed_mask is not None
                    else None,
                    images=batch["images"].to(device, non_blocking=True),
                    img_mask=batch["img_mask"].to(device, non_blocking=True),
                    base_group_index=batch["base_group_index"].to(device, non_blocking=True),
                )
                assert_outputs_contract(role_contract, outputs)
                if compute_loss:
                    loss = _compute_loss(
                        cfg,
                        outputs,
                        batch,
                        device,
                        class_weights,
                        loss_schedule=loss_schedule,
                    )
                else:
                    loss = None
            if compute_loss:
                if loss is not None:
                    loss_value = float(loss.item())
                    losses.append(loss_value)
                    batch_size = int(batch["label"].shape[0]) if "label" in batch else 0
                    batch_summary = _build_single_batch_summary(
                        outputs,
                        batch_size,
                        loss_value=loss_value,
                        device=device,
                    )
                    _update_structured_meter(structured_meter, batch_summary, batch_size)
            result = _collect_predictions(cfg, outputs, batch, device)
            accumulate_prediction_state(prediction_state, cfg, outputs, batch, result)

    eval_cfg = cfg.get("eval", {}) or {}
    dump_dispersion = bool(eval_cfg.get("dump_dispersion_metrics", True))
    finalized = finalize_predictions(
        cfg,
        prediction_state,
        split_name=split_name,
        save_dir=save_dir,
        dump_dispersion=dump_dispersion,
    )
    metrics = finalized["metrics"]

    if compute_loss and losses:
        structured_summary = _finalize_structured_meter(structured_meter)
        metrics.setdefault("extra", {})
        metrics["extra"]["loss_breakdown"] = {
            key: structured_summary.get(key, 0.0) for key in STRUCTURED_LOSS_LOG_KEYS
        }
        metrics["extra"]["structured_monitoring"] = {
            key: structured_summary.get(key, 0.0) for key in STRUCTURED_DIAG_LOG_KEYS
        }
        metrics["extra"]["loss_total"] = float(np.mean(losses))
    avg_loss = float(np.mean(losses)) if losses else float("nan")
    if return_raw:
        raw = finalized["raw"]
        return metrics, finalized["preds_valid"], avg_loss, raw
    return metrics, finalized["preds_valid"], avg_loss


def main():
    args = parse_args()
    console = Console()
    task_arg = args.task or args.config
    if not task_arg:
        raise ValueError("Missing --task/--config")
    cfg = _resolve_config(Path(task_arg), args.csv_path, args.base_config)
    station_role_contract = attach_station_role(cfg)
    if args.epochs is not None:
        cfg.setdefault("training", {})
        cfg["training"]["epochs"] = int(args.epochs)

    seed_everything(cfg["seed"])

    task_name = cfg["task_name"]
    run_dir = _project_root() / "runs" / task_name
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    run_dir = run_dir / f"{timestamp}_seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=False)

    logger = setup_logger(
        run_dir / "console.log",
        name=f"ricerolenet.train.{timestamp}",
        console=console,
    )
    cfg = normalize_supervision_cfg(cfg, logger=logger)
    logger.info("Task: %s", task_name)
    logger.info("CSV: %s", cfg["csv_path"])
    logger.info(
        "StationRole: mode=%s strategy=%s station_enabled=%s station_context_enabled=%s station_direct_prediction_allowed=%s modalities=%s",
        station_role_contract.mode,
        station_role_contract.strategy,
        station_role_contract.station_enabled,
        station_role_contract.station_context_enabled,
        station_role_contract.station_direct_prediction_allowed,
        station_role_contract.modalities,
    )

    df = load_csv(cfg["csv_path"])
    train_loader, val_loader, test_loader, manifest, domain_filter_summary = _prepare_dataloaders(
        cfg, df, logger=logger
    )
    training_cfg = cfg.get("training", {}) or {}
    train_loader_runtime = _resolve_loader_runtime(training_cfg, for_eval=False)
    eval_loader_runtime = _resolve_loader_runtime(training_cfg, for_eval=True)
    bucket_cfg = training_cfg.get("bucket_sampler", {}) or {}
    logger.info(
        "DataLoader: batch_size=%d train_num_workers=%d train_pin_memory=%s train_persistent_workers=%s train_prefetch_factor=%s eval_num_workers=%d eval_pin_memory=%s eval_persistent_workers=%s eval_prefetch_factor=%s bucket_sampler=%s",
        int(training_cfg.get("batch_size", 0)),
        int(train_loader_runtime["num_workers"]),
        bool(train_loader_runtime["pin_memory"]),
        bool(train_loader_runtime["persistent_workers"]),
        train_loader_runtime["prefetch_factor"]
        if int(train_loader_runtime["num_workers"]) > 0
        else "n/a",
        int(eval_loader_runtime["num_workers"]),
        bool(eval_loader_runtime["pin_memory"]),
        bool(eval_loader_runtime["persistent_workers"]),
        eval_loader_runtime["prefetch_factor"]
        if int(eval_loader_runtime["num_workers"]) > 0
        else "n/a",
        bool(bucket_cfg.get("enabled", False)),
    )
    target_resample_info = getattr(train_loader.dataset, "target_resample_info", {})
    if isinstance(target_resample_info, dict):
        logger.info(
            "TargetResample: unit=%s enabled=%s active=%s effective_bins=%s bin_counts=%s tail_mode=%s top_bin_count=%s normalize_weights=%s bin_weights=%s weight_min=%s weight_max=%s num_samples=%s groups_per_epoch=%s bucket_sampler_disabled=%s",
            target_resample_info.get("unit"),
            bool(target_resample_info.get("enabled", False)),
            bool(target_resample_info.get("active", False)),
            target_resample_info.get("effective_bins"),
            target_resample_info.get("bin_counts"),
            target_resample_info.get("tail_mode"),
            target_resample_info.get("top_bin_count"),
            target_resample_info.get("normalize_weights"),
            target_resample_info.get("bin_weights"),
            target_resample_info.get("weight_min"),
            target_resample_info.get("weight_max"),
            target_resample_info.get("num_samples"),
            target_resample_info.get("groups_per_epoch"),
            bool(target_resample_info.get("bucket_sampler_disabled", False)),
        )

    # 记录 sat_present 非零比例（train/val/test 各一次）
    extreme_weighting_cfg = _resolve_extreme_sample_weighting_cfg(
        cfg, train_loader.dataset, logger=logger
    )
    station_trend_aux_cfg_resolved = _resolve_station_trend_aux_targets(
        cfg, train_loader.dataset, logger=logger
    )

    _log_sat_present_ratio(logger, "train", train_loader.dataset)
    _log_sat_present_ratio(logger, "val", val_loader.dataset)
    _log_sat_present_ratio(logger, "test", test_loader.dataset)

    total_rows = len(df)
    total_cols = df.shape[1]
    train_unit_meta = getattr(train_loader.dataset, "sample_unit_meta", {}) or {}
    val_unit_meta = getattr(val_loader.dataset, "sample_unit_meta", {}) or {}
    test_unit_meta = getattr(test_loader.dataset, "sample_unit_meta", {}) or {}
    supervision_mode = supervision_framework(cfg)
    dataset_unit_mode = (
        str(train_unit_meta.get("sample_unit", resolve_effective_loader_unit(cfg))).strip().lower()
    )
    train_count = int(train_unit_meta.get("raw_rows", len(manifest.get("train_ids", []))))
    val_count = int(val_unit_meta.get("raw_rows", len(manifest.get("val_ids", []))))
    test_count = int(test_unit_meta.get("raw_rows", len(manifest.get("test_ids", []))))
    train_effective = int(len(train_loader.dataset))
    val_effective = int(len(val_loader.dataset))
    test_effective = int(len(test_loader.dataset))
    split_total = max(train_count + val_count + test_count, 1)
    logger.info(
        "Data: rows=%d cols=%d label=%s dataset_unit=%s supervision_framework=%s",
        total_rows,
        total_cols,
        cfg.get("label_col", "n/a"),
        dataset_unit_mode,
        supervision_mode,
    )
    logger.info(
        "Split(raw_rows): train=%d val=%d test=%d ratio=%.2f/%.2f/%.2f",
        train_count,
        val_count,
        test_count,
        train_count / split_total,
        val_count / split_total,
        test_count / split_total,
    )
    logger.info(
        "Split(effective_units): train=%d val=%d test=%d",
        train_effective,
        val_effective,
        test_effective,
    )

    _save_resolved_config(run_dir, cfg)
    save_json(run_dir / "split_manifest.json", manifest)
    if isinstance(domain_filter_summary, dict):
        save_json(run_dir / "domain_filter_summary.json", domain_filter_summary)

    # -------- P2: 保存卫星 tabular 预处理统计量（若启用）--------
    sat_tab_preprocessor = getattr(train_loader.dataset, "sat_tab_preprocessor", None)
    if sat_tab_preprocessor is not None:
        _sync_sat_tab_model_dims_from_preprocessor(cfg, sat_tab_preprocessor)
        stats_out = run_dir / "artifacts" / "sat_tab_preprocess.json"
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        save_json(stats_out, sat_tab_preprocessor.to_stats())
        cfg.setdefault("satellite", {})
        cfg["satellite"].setdefault("tabular", {})
        cfg["satellite"]["tabular"]["preprocess_stats_path"] = str(stats_out)
        _save_resolved_config(run_dir, cfg)
        logger.info("Saved sat_tab_preprocess stats: %s", stats_out)

    station_prior_stats = getattr(train_loader.dataset, "station_prior_stats", None)
    if isinstance(station_prior_stats, dict) and bool(station_prior_stats.get("enabled", False)):
        stats_out = run_dir / "artifacts" / "station_prior_preprocess.json"
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        save_json(stats_out, station_prior_stats)
        cfg.setdefault("station_images", {})
        cfg["station_images"].setdefault("temporal_prior", {})
        cfg["station_images"]["temporal_prior"]["preprocess_stats_path"] = str(stats_out)
        _save_resolved_config(run_dir, cfg)
        logger.info("Saved station_prior_preprocess stats: %s", stats_out)

    # 训练开始一次性打印窗口供给统计（只读 mask 数量，不扰动随机性）
    try:
        _log_data_window_summary(logger, train_loader.dataset)
    except Exception as e:
        logger.warning("[DataWindow] Summary failed: %s", e)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    performance_runtime = _resolve_performance_runtime(cfg, device=device)
    _apply_performance_runtime(performance_runtime)
    logger.info(
        "[RunInit] task=%s split=train=%d val=%d test=%d device=%s",
        task_name,
        train_effective,
        val_effective,
        test_effective,
        device,
    )

    model = _build_model(cfg).to(device)
    assert_model_contract(station_role_contract, model)
    _configure_model_performance(model, performance_runtime)
    branch_pretrained_resolution = apply_pretrained_branch_initialization(
        model,
        cfg,
        logger=logger,
    )
    station_legacy_warmstart_meta = _apply_station_legacy_warmstart(
        model,
        cfg,
        logger=logger,
    )
    model_warmstart_meta = _apply_model_warmstart(
        model,
        cfg,
        logger=logger,
    )
    setattr(model, "_branch_pretrained_init_meta", branch_pretrained_resolution)
    setattr(model, "_station_legacy_warmstart_meta", station_legacy_warmstart_meta)
    setattr(model, "_model_warmstart_meta", model_warmstart_meta)
    setattr(model, "_branch_freeze_schedule", normalize_freeze_schedule_cfg(cfg))
    setattr(
        model, "_branch_optimizer_plan", build_branch_optimizer_plan(model, trainable_only=False)
    )
    branch_plan = getattr(model, "structured_branch_plan", {}) or {}
    logger.info(
        "[Structured] primary_predictor=%s branch_roles=%s prediction_form=%s",
        branch_plan.get("primary_predictor", "satellite"),
        branch_plan.get("branch_roles", {}),
        branch_plan.get("prediction_form", "pred = active_head(exec_context)"),
    )
    logger.info(
        "[Structured] station_provider_channels=%s station_quality_gate=static prior + detached learned gate",
        branch_plan.get("station_provider_channels", {}),
    )
    run_meta = _collect_run_meta(cfg, model)
    run_meta["protocol_units"] = {
        "dataset_unit": dataset_unit_mode,
        "train": dict(train_unit_meta),
        "val": dict(val_unit_meta),
        "test": dict(test_unit_meta),
    }
    run_meta["target_resample"] = (
        dict(target_resample_info) if isinstance(target_resample_info, dict) else {}
    )
    run_meta["extreme_sample_weighting"] = dict(
        (cfg.get("training", {}) or {}).get("extreme_sample_weighting", {}) or {}
    )
    run_meta["branch_optimizer"] = dict(_resolve_branch_optimizer_cfg(cfg))
    run_meta["tail_local_scale_aux"] = dict(
        (cfg.get("training", {}) or {}).get("tail_local_scale_aux", {}) or {}
    )
    tail_underpred_cfg_meta = ((cfg.get("training", {}) or {}).get("regression", {}) or {}).get(
        "tail_underpred_penalty", {}
    ) or {}
    run_meta["tail_underpred_penalty"] = dict(tail_underpred_cfg_meta)
    run_meta["station_trend_aux"] = dict(
        (cfg.get("training", {}) or {}).get("station_trend_aux", {}) or {}
    )
    run_meta["station_memory_usage_reg"] = dict(
        (cfg.get("training", {}) or {}).get("station_memory_usage_reg", {}) or {}
    )
    run_meta["station_domain"] = dict((cfg.get("station_domain", {}) or {}))
    if isinstance(domain_filter_summary, dict):
        run_meta["station_domain"]["summary"] = {
            "mode": domain_filter_summary.get("mode"),
            "csv_path": domain_filter_summary.get("csv_path"),
            "splits": {
                split_name: dict(split_payload)
                for split_name, split_payload in (
                    domain_filter_summary.get("splits", {}) or {}
                ).items()
            },
        }
    ema_cfg_meta = (cfg.get("training", {}) or {}).get("ema", {}) or {}
    run_meta["ema"] = {
        "enabled": bool(ema_cfg_meta.get("enabled", False)),
        "decay": float(ema_cfg_meta.get("decay", 0.999)),
        "update_after_step": int(ema_cfg_meta.get("update_after_step", 0)),
        "use_for_eval": bool(ema_cfg_meta.get("use_for_eval", True)),
    }
    save_json(run_dir / "run_meta.json", run_meta)
    logger.info("Saved run meta: %s", run_dir / "run_meta.json")
    logger.info(
        "Forward mode: mode=%s legacy_forward_enabled=%s context_aux_enabled=%s context_aux_loss_weight=%s",
        run_meta.get("forward_mode"),
        run_meta.get("legacy_forward_enabled"),
        run_meta.get("context_aux_enabled", run_meta.get("base_aux_enabled")),
        _format_float(
            run_meta.get("regularization", {}).get(
                "context_aux_loss_weight",
                run_meta.get("regularization", {}).get("base_aux_weight"),
            ),
            default="0.0000",
        ),
    )
    logger.info(
        "Station prediction gate: enabled=%s mode=%s blend_alpha=%s supervise_observed_only=%s",
        run_meta.get("station_prediction_gate", {}).get("enabled"),
        run_meta.get("station_prediction_gate", {}).get("mode"),
        _format_float(
            run_meta.get("station_prediction_gate", {}).get("blend_alpha"),
            default="0.0000",
        ),
        run_meta.get("station_prediction_gate", {}).get("supervise_observed_only"),
    )
    logger.info(
        "Image conditioning: use_film=%s use_sat_context_in_detail_block=%s station_memory_enabled=%s local_scale=%s quality_aux_enabled=%s residual_reg=%s/%s",
        run_meta.get("use_film"),
        run_meta.get("image_conditioning", {}).get("use_sat_context_in_detail_block"),
        run_meta.get("station_memory_enabled"),
        run_meta.get("residual_local_scale_enabled"),
        run_meta.get("station_quality_aux_enabled"),
        run_meta.get("regularization", {}).get("residual_reg_enabled"),
        run_meta.get("regularization", {}).get("residual_reg_type"),
    )

    # 关键口径日志：预训练加载/冻结、视角配置、残差门控
    img_meta = run_meta["image_backbone"]
    st_meta = run_meta["station_backbone"]
    view_meta = run_meta["view"]
    resid_meta = run_meta["residual_scale"]
    logger.info(
        "Image backbone: name=%s pretrained=%s required=%s loaded=%s freeze_config=%s freeze_effective=%s",
        img_meta["name"],
        img_meta["pretrained"],
        img_meta["pretrained_required"],
        img_meta["pretrained_loaded"],
        img_meta["freeze_config"],
        img_meta["freeze_effective"],
    )
    logger.info(
        "Station backbone: name=%s pretrained=%s required=%s loaded=%s freeze_config=%s freeze_effective=%s",
        st_meta["name"],
        st_meta["pretrained"],
        st_meta["pretrained_required"],
        st_meta["pretrained_loaded"],
        st_meta["freeze_config"],
        st_meta["freeze_effective"],
    )
    branch_init_meta = run_meta.get("branch_pretrained_resolution", {}) or {}
    for branch_name, branch_init in branch_init_meta.items():
        logger.info(
            "Branch init: branch=%s enabled=%s family=%s task=%s status=%s registry_status=%s loaded_keys=%s fallback=%s",
            branch_name,
            bool(branch_init.get("enabled", False)),
            branch_init.get("family"),
            branch_init.get("task_name"),
            branch_init.get("status"),
            branch_init.get("registry_status"),
            branch_init.get("loaded_key_count"),
            branch_init.get("fallback"),
        )
    branch_freeze_meta = run_meta.get("branch_freeze_schedule", {}) or {}
    for branch_name, branch_freeze in branch_freeze_meta.items():
        logger.info(
            "Branch freeze schedule: branch=%s enabled=%s freeze_epochs=%s lr_multiplier_after_unfreeze=%s",
            branch_name,
            bool(branch_freeze.get("enabled", False)),
            branch_freeze.get("freeze_epochs"),
            _format_float(branch_freeze.get("lr_multiplier_after_unfreeze"), default="1.0000"),
        )
    optimizer_plan_groups = (run_meta.get("branch_optimizer_groups_plan", {}) or {}).get(
        "groups", {}
    )
    if optimizer_plan_groups:
        logger.info(
            "Branch optimizer plan: satellite_branch=%s image_branch=%s station_branch=%s fusion_head=%s",
            optimizer_plan_groups.get("satellite_branch", {}).get("num_parameters", 0),
            optimizer_plan_groups.get("image_branch", {}).get("num_parameters", 0),
            optimizer_plan_groups.get("station_branch", {}).get("num_parameters", 0),
            optimizer_plan_groups.get("fusion_head", {}).get("num_parameters", 0),
        )
    logger.info(
        "View: encoding=%s pooling=%s source=%s angles=%s cross_view=%s layers=%s heads=%s",
        view_meta["view_encoding"],
        view_meta["view_pooling"],
        view_meta["view_angles_source"],
        view_meta["view_angles_deg"],
        view_meta["use_cross_view"],
        view_meta["cross_view_layers"],
        view_meta["cross_view_heads"],
    )
    logger.info(
        "Residual: mode=%s enabled=%s init=%s max=%s head=%s prenorm=%s dropout=%s global_use_station_quality=%s global_use_station_trend=%s",
        resid_meta.get("mode"),
        resid_meta.get("enabled"),
        resid_meta.get("scale_init"),
        resid_meta.get("scale_max"),
        resid_meta.get("head"),
        resid_meta.get("prenorm"),
        resid_meta.get("dropout"),
        resid_meta.get("global_scale_use_station_quality"),
        resid_meta.get("global_scale_use_station_trend"),
    )

    class_weights = None
    if cfg["task_type"] == "classification":
        cls_cfg = (cfg.get("training", {}) or {}).get("classification", {}) or {}
        class_weights = _compute_class_weights(
            train_loader.dataset,
            int(cfg["num_classes"]),
            device,
            mode=str(cls_cfg.get("class_weighting", "inv_freq")),
            effective_num_beta=float(cls_cfg.get("effective_num_beta", 0.999)),
        )

    training_cfg = cfg["training"]
    base_lr = float(training_cfg["lr"])
    weight_decay = float(training_cfg["weight_decay"])
    freeze_backbone_epochs = int(training_cfg.get("freeze_backbone_epochs", 0))
    station_freeze_epochs = int(
        training_cfg.get("station_freeze_backbone_epochs", freeze_backbone_epochs)
    )
    image_backbone_lr_ramp_epochs = max(
        int(training_cfg.get("image_backbone_lr_ramp_epochs", 0)), 0
    )
    station_backbone_lr_ramp_epochs = max(
        int(training_cfg.get("station_backbone_lr_ramp_epochs", image_backbone_lr_ramp_epochs)),
        0,
    )
    backbone_lr_mult = float(training_cfg.get("backbone_lr_mult", 0.1))
    station_backbone_lr_mult = float(training_cfg.get("station_backbone_lr_mult", backbone_lr_mult))
    residual_lr_mult = float(training_cfg.get("residual_lr_mult", 2.0))
    station_prior_alpha_lr_mult = float(training_cfg.get("station_prior_alpha_lr_mult", 0.15))
    station_prior_alpha_lr_mult = float(max(station_prior_alpha_lr_mult, 0.0))
    station_prior_warmup_epochs = int(training_cfg.get("station_prior_warmup_epochs", 10))
    station_prior_warmup_epochs = max(station_prior_warmup_epochs, 0)
    training_station_quality_aux_cfg = training_cfg.get("station_quality_aux", {}) or {}
    training_station_quality_reg_cfg = training_cfg.get("station_quality_reg", {}) or {}
    training_residual_reg_cfg = training_cfg.get("residual_reg", {}) or {}
    model_station_quality_cfg = cfg.get("model", {}).get("station_quality", {}) or {}
    residual_reg_enabled_cfg = bool(training_residual_reg_cfg.get("enabled", False))
    residual_reg_target_weight = max(float(training_residual_reg_cfg.get("weight", 0.0)), 0.0)
    residual_reg_start_epoch = int(training_residual_reg_cfg.get("start_epoch", 1))
    residual_reg_warmup_epochs = max(int(training_residual_reg_cfg.get("warmup_epochs", 0)), 0)
    residual_reg_init_weight = float(training_residual_reg_cfg.get("init_weight", 0.0))
    station_quality_aux_enabled_cfg = bool(training_station_quality_aux_cfg.get("enabled", False))
    station_quality_aux_target_weight = max(
        float(training_station_quality_aux_cfg.get("weight", 0.0)), 0.0
    )
    station_quality_aux_start_epoch = int(training_station_quality_aux_cfg.get("start_epoch", 1))
    station_quality_aux_warmup_epochs = max(
        int(training_station_quality_aux_cfg.get("warmup_epochs", 0)), 0
    )
    station_quality_aux_init_weight = float(
        training_station_quality_aux_cfg.get("init_weight", 0.0)
    )
    station_quality_reg_enabled_cfg = bool(
        training_station_quality_reg_cfg.get(
            "enabled", model_station_quality_cfg.get("enabled", True)
        )
    )
    station_quality_reg_target_weight = max(
        float(
            training_station_quality_reg_cfg.get(
                "weight", model_station_quality_cfg.get("reg_weight", 0.0)
            )
        ),
        0.0,
    )
    station_quality_reg_start_epoch = int(training_station_quality_reg_cfg.get("start_epoch", 1))
    station_quality_reg_warmup_epochs = max(
        int(training_station_quality_reg_cfg.get("warmup_epochs", 0)), 0
    )
    station_quality_reg_init_weight = float(
        training_station_quality_reg_cfg.get("init_weight", 0.0)
    )
    residual_weight_decay_cfg = training_cfg.get("residual_weight_decay", None)
    residual_weight_decay = (
        weight_decay if residual_weight_decay_cfg is None else float(residual_weight_decay_cfg)
    )
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 0.0))
    early_stop_patience = int(training_cfg.get("early_stop_patience", 15))
    scheduler_type = str(training_cfg.get("scheduler", "plateau")).lower()
    plateau_patience = int(training_cfg.get("plateau_patience", 5))
    plateau_factor = float(training_cfg.get("plateau_factor", 0.2))
    min_lr = float(training_cfg.get("min_lr", 1e-6))
    warmup_epochs = int(training_cfg.get("lr_warmup_epochs", 0))
    train_metrics_every_epochs = max(int(training_cfg.get("train_metrics_every_epochs", 1)), 1)
    save_last_every_epochs = max(int(training_cfg.get("save_last_every_epochs", 1)), 1)
    perf_cfg = training_cfg.get("perf", {}) or {}
    logging_cfg = cfg.get("logging", {}) or {}
    perf_log_interval_steps = int(
        logging_cfg.get("log_interval", perf_cfg.get("log_interval_steps", 100))
    )
    if perf_log_interval_steps < 0:
        perf_log_interval_steps = 0
    log_window_size = int(
        logging_cfg.get(
            "window_size",
            perf_log_interval_steps if perf_log_interval_steps > 0 else 50,
        )
    )
    log_window_size = max(log_window_size, 1)
    save_csv_records = bool(logging_cfg.get("save_csv", True))
    save_jsonl_records = bool(logging_cfg.get("save_jsonl", False))
    save_predictions_every_n_epoch = int(logging_cfg.get("save_predictions_every_n_epoch", 0))
    print_structure_diagnostics = bool(logging_cfg.get("print_structure_diagnostics", True))
    perf_warmup_steps = max(int(perf_cfg.get("warmup_steps", 5)), 0)
    ema_cfg = training_cfg.get("ema", {}) or {}
    ema_enabled = bool(ema_cfg.get("enabled", False))
    ema_decay = float(ema_cfg.get("decay", 0.999))
    ema_decay = float(min(max(ema_decay, 0.0), 0.999999))
    ema_update_after_step = max(int(ema_cfg.get("update_after_step", 0)), 0)
    ema_use_for_eval = bool(ema_cfg.get("use_for_eval", True))

    logger.info(
        "Runtime controls: train_metrics_every_epochs=%d save_last_every_epochs=%d log_interval=%s window_size=%d perf_warmup_steps=%d save_csv=%s save_jsonl=%s save_predictions_every_n_epoch=%d print_structure_diagnostics=%s",
        train_metrics_every_epochs,
        save_last_every_epochs,
        perf_log_interval_steps if perf_log_interval_steps > 0 else "off",
        log_window_size,
        perf_warmup_steps,
        save_csv_records,
        save_jsonl_records,
        save_predictions_every_n_epoch,
        print_structure_diagnostics,
    )
    logger.info(
        "EMA: enabled=%s decay=%s update_after_step=%d use_for_eval=%s",
        ema_enabled,
        _format_float(ema_decay),
        ema_update_after_step,
        ema_use_for_eval,
    )
    logger.info(
        "Performance: amp=%s amp_dtype=%s grad_scaler=%s allow_tf32=%s cudnn_benchmark=%s channels_last=%s float32_matmul_precision=%s",
        performance_runtime["amp_enabled"],
        performance_runtime["amp_dtype_name"],
        performance_runtime["grad_scaler_enabled"],
        performance_runtime["allow_tf32"],
        performance_runtime["cudnn_benchmark"],
        performance_runtime["channels_last"],
        performance_runtime["float32_matmul_precision"],
    )
    if cfg["task_type"] == "regression":
        reg_cfg = training_cfg.get("regression", {}) or {}
        reg_mode = str(reg_cfg.get("loss_mode", "smooth_l1")).lower()
        mixed_cfg = reg_cfg.get("mixed", {}) or {}
        logger.info(
            "Regression loss: mode=%s log_smooth_l1_weight=%s lin_huber_weight=%s rel_l1_weight=%s lin_huber_delta=%s rel_eps=%s",
            reg_mode,
            _format_float(float(mixed_cfg.get("log_smooth_l1_weight", 1.0))),
            _format_float(float(mixed_cfg.get("lin_huber_weight", 0.2))),
            _format_float(float(mixed_cfg.get("rel_l1_weight", 0.1))),
            _format_float(float(mixed_cfg.get("lin_huber_delta", 1200.0))),
            _format_float(float(mixed_cfg.get("rel_eps", 100.0))),
        )
    dynamic_cfg = training_cfg.get("dynamic_loss", {}) or {}
    dynamic_apply_to = dynamic_cfg.get("apply_to", ["regression", "hurdle", "classification"])
    if isinstance(dynamic_apply_to, str):
        dynamic_apply_to_text = dynamic_apply_to.strip().lower()
    else:
        dynamic_apply_to_text = ",".join(str(v).strip().lower() for v in dynamic_apply_to)
    logger.info(
        "Dynamic loss: enabled=%s alpha=%s min_factor=%s max_factor=%s loss_norm=%s apply_to=%s train_only=%s",
        bool(dynamic_cfg.get("enabled", False)),
        _format_float(float(dynamic_cfg.get("alpha", 0.0))),
        _format_float(float(dynamic_cfg.get("min_factor", 0.5))),
        _format_float(float(dynamic_cfg.get("max_factor", 3.0))),
        str(dynamic_cfg.get("loss_norm", "mean")),
        dynamic_apply_to_text if dynamic_apply_to_text else "all",
        "yes",
    )
    tail_local_scale_aux_cfg_train = training_cfg.get("tail_local_scale_aux", {}) or {}
    tail_underpred_penalty_cfg_train = (training_cfg.get("regression", {}) or {}).get(
        "tail_underpred_penalty", {}
    ) or {}
    station_trend_aux_cfg_train = training_cfg.get("station_trend_aux", {}) or {}
    station_memory_usage_reg_cfg_train = training_cfg.get("station_memory_usage_reg", {}) or {}
    logger.info(
        "Extreme weighting (compatible target_resample): enabled=%s active=%s low_th=%s high_th=%s low_frac=%.4f high_frac=%.4f weights(low/mid/high)=%s/%s/%s",
        bool(extreme_weighting_cfg.get("enabled", False)),
        bool(extreme_weighting_cfg.get("active", False)),
        _format_float(extreme_weighting_cfg.get("low_threshold"), default="n/a"),
        _format_float(extreme_weighting_cfg.get("high_threshold"), default="n/a"),
        float(extreme_weighting_cfg.get("train_low_frac", 0.0) or 0.0),
        float(extreme_weighting_cfg.get("train_high_frac", 0.0) or 0.0),
        _format_float(float(extreme_weighting_cfg.get("low_weight", 1.0))),
        _format_float(float(extreme_weighting_cfg.get("mid_weight", 1.0))),
        _format_float(float(extreme_weighting_cfg.get("high_weight", 1.0))),
    )
    logger.info(
        "Tail local scale aux: enabled=%s weight=%s ratio_low=%s ratio_high=%s apply_to=%s",
        bool(tail_local_scale_aux_cfg_train.get("enabled", False)),
        _format_float(float(tail_local_scale_aux_cfg_train.get("weight", 0.03))),
        _format_float(float(tail_local_scale_aux_cfg_train.get("target_min_scale_low", 0.35))),
        _format_float(float(tail_local_scale_aux_cfg_train.get("target_min_scale_high", 0.60))),
        ",".join(
            _normalize_task_set(
                tail_local_scale_aux_cfg_train.get("apply_to", ["regression", "hurdle"]),
                ["regression", "hurdle"],
            )
        ),
    )
    logger.info(
        "Tail underpred penalty: enabled=%s weight=%s start_epoch=%d warmup_epochs=%d power=%s mode=%s upper_q=%s use_trainset_high_threshold=%s normalize_by_target=%s apply_to=%s",
        bool(tail_underpred_penalty_cfg_train.get("enabled", False)),
        _format_float(float(tail_underpred_penalty_cfg_train.get("weight", 0.0))),
        int(tail_underpred_penalty_cfg_train.get("start_epoch", 0)),
        int(tail_underpred_penalty_cfg_train.get("warmup_epochs", 0)),
        _format_float(float(tail_underpred_penalty_cfg_train.get("power", 1.0))),
        _normalize_tail_underpred_threshold_mode(
            tail_underpred_penalty_cfg_train.get("threshold_mode", "high_tail")
        ),
        _format_float(
            float(
                tail_underpred_penalty_cfg_train.get(
                    "upper_quantile",
                    extreme_weighting_cfg.get("upper_quantile", 0.80),
                )
            )
        ),
        bool(tail_underpred_penalty_cfg_train.get("use_trainset_high_threshold", True)),
        bool(tail_underpred_penalty_cfg_train.get("normalize_by_target", False)),
        ",".join(
            _normalize_task_set(
                tail_underpred_penalty_cfg_train.get("apply_to", ["regression", "hurdle"]),
                ["regression", "hurdle"],
            )
        ),
    )
    logger.info(
        "Station trend aux: enabled=%s weight=%s loss=%s target_cols=%s resolved_indices=%s",
        bool(station_trend_aux_cfg_train.get("enabled", False)),
        _format_float(float(station_trend_aux_cfg_train.get("weight", 0.05))),
        str(station_trend_aux_cfg_train.get("loss", "smooth_l1")),
        station_trend_aux_cfg_train.get("target_cols", []),
        station_trend_aux_cfg_train.get("resolved_target_indices", []),
    )
    station_prediction_gate_cfg_train = (cfg.get("model", {}) or {}).get(
        "station_prediction_gate", {}
    ) or {}
    logger.info(
        "Station prediction gate config: enabled=%s mode=%s blend_alpha=%s supervise_observed_only=%s",
        bool(station_prediction_gate_cfg_train.get("enabled", True)),
        str(station_prediction_gate_cfg_train.get("mode", "dynamic")),
        _format_float(float(station_prediction_gate_cfg_train.get("blend_alpha", 0.5))),
        bool(station_prediction_gate_cfg_train.get("supervise_observed_only", True)),
    )
    logger.info(
        "Station memory usage reg: enabled=%s weight=%s trend_floor=%s quality_floor=%s start_epoch=%d",
        bool(station_memory_usage_reg_cfg_train.get("enabled", False)),
        _format_float(float(station_memory_usage_reg_cfg_train.get("weight", 0.01))),
        _format_float(float(station_memory_usage_reg_cfg_train.get("trend_floor", 0.10))),
        _format_float(float(station_memory_usage_reg_cfg_train.get("quality_floor", 0.05))),
        int(station_memory_usage_reg_cfg_train.get("start_epoch", 4)),
    )
    logger.info(
        "Station prior alpha lr multiplier=%s",
        _format_float(station_prior_alpha_lr_mult),
    )
    logger.info(
        "Station prior warmup epochs=%d",
        station_prior_warmup_epochs,
    )
    logger.info(
        "Backbone schedule: freeze_backbone_epochs=%d station_freeze_backbone_epochs=%d image_backbone_lr_ramp_epochs=%d station_backbone_lr_ramp_epochs=%d",
        freeze_backbone_epochs,
        station_freeze_epochs,
        image_backbone_lr_ramp_epochs,
        station_backbone_lr_ramp_epochs,
    )
    logger.info(
        "Aux schedule: residual_reg(enabled=%s,start=%d,warmup=%d,init=%s,target=%s) quality_aux(enabled=%s,start=%d,warmup=%d,init=%s,target=%s) station_quality_reg(enabled=%s,start=%d,warmup=%d,init=%s,target=%s)",
        residual_reg_enabled_cfg,
        residual_reg_start_epoch,
        residual_reg_warmup_epochs,
        _format_float(residual_reg_init_weight),
        _format_float(residual_reg_target_weight),
        station_quality_aux_enabled_cfg,
        station_quality_aux_start_epoch,
        station_quality_aux_warmup_epochs,
        _format_float(station_quality_aux_init_weight),
        _format_float(station_quality_aux_target_weight),
        station_quality_reg_enabled_cfg,
        station_quality_reg_start_epoch,
        station_quality_reg_warmup_epochs,
        _format_float(station_quality_reg_init_weight),
        _format_float(station_quality_reg_target_weight),
    )

    image_cfg = cfg["model"].get("image", {})
    station_cfg = cfg["model"].get("station", {})
    image_backbone = getattr(model, "image_backbone", None)
    station_backbone = getattr(model, "station_backbone", None)

    modalities = _resolve_modalities(cfg)
    branch_optimizer_cfg = _resolve_branch_optimizer_cfg(cfg)
    branch_optimizer_enabled = bool(branch_optimizer_cfg.get("enabled", False))
    sat_only = (
        bool(modalities.get("satellite", True))
        and not bool(modalities.get("image", True))
        and not bool(modalities.get("station", True))
    )

    def _freeze_module(module) -> None:
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = False

    # 仅卫星模态时，冻结与卫星无关的模块参数
    if not modalities.get("image", True):
        for module in [
            getattr(model, "image_proj", None),
            getattr(model, "view_embed", None),
            getattr(model, "view_angle_fc", None),
            getattr(model, "cross_view_encoder", None),
            getattr(model, "view_attn", None),
            getattr(model, "view_ctx_q", None),
            getattr(model, "view_ctx_k", None),
            getattr(model, "context_to_img", None),
            getattr(model, "film", None),
            getattr(model, "resid_prenorm", None),
            getattr(model, "resid_head", None),
        ]:
            _freeze_module(module)
        if getattr(model, "resid_scale_param", None) is not None:
            model.resid_scale_param.requires_grad = False

    if not modalities.get("station", True):
        for module in [
            getattr(model, "station_backbone", None),
            getattr(model, "station_proj", None),
            getattr(model, "station_time_embed", None),
            getattr(model, "station_encoder", None),
        ]:
            _freeze_module(module)

    image_freeze_cfg = bool(image_cfg.get("freeze_backbone", True))
    station_freeze_cfg = bool(station_cfg.get("freeze_backbone", True))

    if image_backbone is not None and not image_freeze_cfg:
        image_backbone.set_freeze(False)
    if station_backbone is not None and not station_freeze_cfg:
        station_backbone.set_freeze(False)

    freeze_image = bool(image_backbone.freeze) if image_backbone is not None else False
    freeze_station = bool(station_backbone.freeze) if station_backbone is not None else False
    image_freeze_schedule_enabled = bool(
        image_backbone is not None and image_freeze_cfg and freeze_image
    )
    station_freeze_schedule_enabled = bool(
        station_backbone is not None and station_freeze_cfg and freeze_station
    )

    backbone_params = (
        list(image_backbone.backbone.parameters()) if image_backbone is not None else []
    )
    station_params = (
        list(station_backbone.backbone.parameters()) if station_backbone is not None else []
    )
    backbone_param_ids = {id(p) for p in backbone_params + station_params}
    other_params = [
        p for p in model.parameters() if id(p) not in backbone_param_ids and p.requires_grad
    ]

    if branch_optimizer_enabled:
        all_branch_params = collect_branch_parameters(model, trainable_only=False)
        if not bool(modalities.get("station", True)):
            for _, param in all_branch_params.get("station_branch", []):
                param.requires_grad = False
        branch_params_trainable = collect_branch_parameters(model, trainable_only=True)

    # residual 相关参数单独分组，提升学习率与可控权重衰减
    residual_modules = [
        getattr(model, "image_proj", None),
        getattr(model, "view_embed", None),
        getattr(model, "view_angle_fc", None),
        getattr(model, "cross_view_encoder", None),
        getattr(model, "view_attn", None),
        getattr(model, "view_ctx_q", None),
        getattr(model, "view_ctx_k", None),
        getattr(model, "context_to_img", None),
        getattr(model, "film", None),
        getattr(model, "resid_prenorm", None),
        getattr(model, "resid_head", None),
    ]
    residual_params = []
    for module in residual_modules:
        if module is None:
            continue
        residual_params.extend(list(module.parameters()))
    if getattr(model, "resid_scale_param", None) is not None:
        residual_params.append(model.resid_scale_param)
    residual_param_ids = {id(p) for p in residual_params}
    residual_params = [
        p for p in residual_params if p.requires_grad and id(p) not in backbone_param_ids
    ]
    station_gate_module = getattr(model, "station_quality_gate", None)
    station_gate_params = (
        list(station_gate_module.parameters()) if station_gate_module is not None else []
    )
    station_gate_param_ids = {id(p) for p in station_gate_params}
    station_prior_alpha_params: List[torch.nn.Parameter] = []
    for alpha_param in [
        getattr(model, "station_prior_alpha_frame", None),
        getattr(model, "station_prior_alpha_day", None),
    ]:
        if isinstance(alpha_param, torch.nn.Parameter) and alpha_param.requires_grad:
            if id(alpha_param) not in backbone_param_ids:
                station_prior_alpha_params.append(alpha_param)
    station_prior_alpha_param_ids = {id(p) for p in station_prior_alpha_params}
    main_params = [
        p
        for p in other_params
        if id(p) not in residual_param_ids
        and id(p) not in station_gate_param_ids
        and id(p) not in station_prior_alpha_param_ids
    ]

    backbone_lr = base_lr * backbone_lr_mult
    station_backbone_lr = base_lr * station_backbone_lr_mult
    # optimizer 初始化时保存 backbone 目标 lr；真正冻结/解冻时的 effective lr 由 epoch 调度统一控制。
    backbone_group_lr = backbone_lr
    station_group_lr = station_backbone_lr

    param_groups = []
    if branch_optimizer_enabled:
        for group_name in ("satellite_branch", "image_branch", "fusion_head"):
            params = [param for _, param in branch_params_trainable.get(group_name, [])]
            if params:
                param_groups.append({"params": params, "lr": base_lr, "name": group_name})
        if bool(modalities.get("station", True)):
            station_branch_params = [
                param for _, param in branch_params_trainable.get("station_branch", [])
            ]
            if station_branch_params:
                param_groups.append(
                    {"params": station_branch_params, "lr": base_lr, "name": "station_branch"}
                )
    else:
        if main_params:
            param_groups.append({"params": main_params, "lr": base_lr, "name": "main"})
        if station_prior_alpha_params:
            param_groups.append(
                {
                    "params": station_prior_alpha_params,
                    "lr": base_lr * station_prior_alpha_lr_mult,
                    "name": "station_prior_alpha",
                    "weight_decay": 0.0,
                }
            )
        if station_gate_params:
            param_groups.append(
                {
                    "params": station_gate_params,
                    "lr": base_lr * 5.0,
                    "name": "station_quality_gate",
                    "weight_decay": 0.0,
                }
            )
        if residual_params:
            param_groups.append(
                {
                    "params": residual_params,
                    "lr": base_lr * residual_lr_mult,
                    "name": "residual",
                    "weight_decay": residual_weight_decay,
                }
            )
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": backbone_group_lr, "name": "image_backbone"}
            )
        if station_params:
            param_groups.append(
                {"params": station_params, "lr": station_group_lr, "name": "station_backbone"}
            )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    _ensure_optimizer_group_names(
        optimizer,
        image_backbone_params=backbone_params,
        station_backbone_params=station_params,
    )
    for group in optimizer.param_groups:
        group["lr_base"] = float(group["lr"])
        group["lr_target"] = float(group["lr"])
        group["lr_effective"] = float(group["lr"])
    ema = (
        _ModelEMA(model, decay=ema_decay, update_after_step=ema_update_after_step)
        if ema_enabled
        else None
    )
    grad_scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(performance_runtime["grad_scaler_enabled"]),
    )

    scheduler = None
    if scheduler_type == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=plateau_patience,
            factor=plateau_factor,
            min_lr=min_lr,
        )

    train_window_csv = run_dir / "train_window.csv"
    epoch_train_csv = run_dir / "epoch_train.csv"
    epoch_val_csv = run_dir / "epoch_val.csv"
    best_summary_path = run_dir / "best_summary.json"
    train_window_jsonl = run_dir / "train_window.jsonl"
    epoch_train_jsonl = run_dir / "epoch_train.jsonl"
    epoch_val_jsonl = run_dir / "epoch_val.jsonl"
    metrics_path = run_dir / "logs" / "metrics_epoch.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        f.write(
            "epoch,train_loss,val_loss,val_r2,val_rmse,val_mae,lr_main,lr_image_backbone,lr_station_backbone,extra\n"
        )

    best_score = -np.inf
    best_state = None
    best_epoch = None
    best_summary_data: Optional[Dict[str, Any]] = None
    last_train_epoch_row: Optional[Dict[str, Any]] = None
    last_val_epoch_row: Optional[Dict[str, Any]] = None
    best_path = run_dir / "checkpoints" / "best.pt"
    last_path = run_dir / "checkpoints" / "last.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    no_improve_epochs = 0
    underdisp_count = 0
    collapse_ratio_count = 0

    total_epochs = int(training_cfg["epochs"])
    best_metric_name = _resolve_val_metric_name(cfg)
    train_loss_hist = []
    val_loss_hist = []
    branch_freeze_schedule_cfg = normalize_freeze_schedule_cfg(cfg)

    with _TrainingConsoleWindow(
        console=console,
        task_name=task_name,
        total_epochs=total_epochs,
    ) as train_window:
        global_step = 0
        try:
            for epoch in range(1, total_epochs + 1):
                # 调度统一在每个 epoch 起点计算：
                # 1) image / station backbone 错峰解冻；
                # 2) 解冻后用短程 lr ramp 恢复，避免优化轨迹被突然打断；
                # 3) residual_reg / quality_aux / station_quality_reg 改为 delayed warmup，而不是静态满权重。
                image_backbone_multiplier, image_backbone_frozen = _compute_backbone_lr_multiplier(
                    epoch,
                    freeze_epochs=freeze_backbone_epochs,
                    ramp_epochs=image_backbone_lr_ramp_epochs,
                    use_schedule=image_freeze_schedule_enabled and bool(backbone_params),
                )
                station_backbone_multiplier, station_backbone_frozen = (
                    _compute_backbone_lr_multiplier(
                        epoch,
                        freeze_epochs=station_freeze_epochs,
                        ramp_epochs=station_backbone_lr_ramp_epochs,
                        use_schedule=station_freeze_schedule_enabled and bool(station_params),
                    )
                )

                if (
                    image_backbone is not None
                    and backbone_params
                    and freeze_image != image_backbone_frozen
                ):
                    image_backbone.set_freeze(image_backbone_frozen)
                    freeze_image = image_backbone_frozen
                    logger.info(
                        "[Freeze] %s_image_backbone epoch=%d",
                        "freezing" if freeze_image else "unfreezing",
                        epoch,
                    )
                else:
                    freeze_image = image_backbone_frozen if image_backbone is not None else False

                if (
                    station_backbone is not None
                    and station_params
                    and freeze_station != station_backbone_frozen
                ):
                    station_backbone.set_freeze(station_backbone_frozen)
                    freeze_station = station_backbone_frozen
                    logger.info(
                        "[Freeze] %s_station_backbone epoch=%d",
                        "freezing" if freeze_station else "unfreezing",
                        epoch,
                    )
                else:
                    freeze_station = (
                        station_backbone_frozen if station_backbone is not None else False
                    )

                station_prior_scale = 1.0
                if station_prior_warmup_epochs > 0:
                    station_prior_scale = min(
                        float(epoch) / float(station_prior_warmup_epochs), 1.0
                    )
                _set_station_prior_global_scale(model, station_prior_scale)

                # residual_reg 延迟进入，先让 I 分支把可用残差学出来，再渐进拉回正则。
                effective_residual_reg_weight = (
                    compute_warmup_weight(
                        epoch=epoch,
                        start_epoch=residual_reg_start_epoch,
                        warmup_epochs=residual_reg_warmup_epochs,
                        target_weight=residual_reg_target_weight,
                        init_weight=residual_reg_init_weight,
                    )
                    if residual_reg_enabled_cfg
                    else 0.0
                )
                # quality_aux / station_quality_reg 也延迟进入，避免 station 分支在刚建立表示时被过早压回去。
                effective_station_quality_aux_weight = (
                    compute_warmup_weight(
                        epoch=epoch,
                        start_epoch=station_quality_aux_start_epoch,
                        warmup_epochs=station_quality_aux_warmup_epochs,
                        target_weight=station_quality_aux_target_weight,
                        init_weight=station_quality_aux_init_weight,
                    )
                    if station_quality_aux_enabled_cfg
                    else 0.0
                )
                effective_station_quality_reg_weight = (
                    compute_warmup_weight(
                        epoch=epoch,
                        start_epoch=station_quality_reg_start_epoch,
                        warmup_epochs=station_quality_reg_warmup_epochs,
                        target_weight=station_quality_reg_target_weight,
                        init_weight=station_quality_reg_init_weight,
                    )
                    if station_quality_reg_enabled_cfg
                    else 0.0
                )

                warmup_scale = 1.0
                if warmup_epochs > 0:
                    warmup_scale = min(float(epoch) / float(warmup_epochs), 1.0)

                branch_schedule_state = compute_branch_schedule_state(
                    epoch, branch_freeze_schedule_cfg
                )
                effective_group_scales = {
                    "image_backbone": image_backbone_multiplier,
                    "station_backbone": station_backbone_multiplier,
                }
                if branch_optimizer_enabled:
                    effective_group_scales.update(
                        {
                            branch_group_name("satellite"): (
                                float(
                                    branch_schedule_state.get("satellite", {}).get(
                                        "lr_multiplier", 1.0
                                    )
                                )
                                * float(branch_optimizer_cfg.get("satellite_lr_multiplier", 1.0))
                            ),
                            branch_group_name("image"): (
                                float(
                                    branch_schedule_state.get("image", {}).get("lr_multiplier", 1.0)
                                )
                                * float(branch_optimizer_cfg.get("image_lr_multiplier", 1.0))
                            ),
                            branch_group_name("station"): (
                                0.0
                                if (
                                    (not bool(modalities.get("station", True)))
                                    or bool(
                                        branch_schedule_state.get("station", {}).get(
                                            "frozen", False
                                        )
                                    )
                                )
                                else (
                                    float(
                                        branch_schedule_state.get("station", {}).get(
                                            "lr_multiplier", 1.0
                                        )
                                    )
                                    * float(branch_optimizer_cfg.get("station_lr_multiplier", 1.0))
                                )
                            ),
                            "fusion_head": float(
                                branch_optimizer_cfg.get("fusion_head_lr_multiplier", 1.0)
                            ),
                        }
                    )
                effective_group_lrs = _apply_effective_group_lrs(
                    optimizer,
                    warmup_scale=warmup_scale,
                    group_scales=effective_group_scales,
                )

                _ensure_optimizer_group_names(
                    optimizer,
                    image_backbone_params=backbone_params,
                    station_backbone_params=station_params,
                )
                main_lr = effective_group_lrs.get("main", effective_group_lrs.get("fusion_head"))
                backbone_lr_now = effective_group_lrs.get("image_backbone")
                station_lr_now = effective_group_lrs.get("station_backbone")
                epoch_schedule_state = {
                    "current_epoch": int(epoch),
                    "effective_residual_reg_weight": float(effective_residual_reg_weight),
                    "effective_station_quality_aux_weight": float(
                        effective_station_quality_aux_weight
                    ),
                    "effective_station_quality_reg_weight": float(
                        effective_station_quality_reg_weight
                    ),
                    "image_backbone_lr": backbone_lr_now if backbone_lr_now is not None else "",
                    "station_backbone_lr": station_lr_now if station_lr_now is not None else "",
                    "image_backbone_frozen": bool(freeze_image),
                    "station_backbone_frozen": bool(freeze_station),
                    "station_trend_aux_target_indices": list(
                        (station_trend_aux_cfg_resolved or {}).get("resolved_target_indices", [])
                    ),
                    "branch_schedule_state": branch_schedule_state,
                }

                logger.info(
                    "[EpochStart] epoch=%d/%d best_epoch=%s best_metric=%s forward_mode=%s context_aux_enabled=%s use_film=%s legacy_forward_enabled=%s",
                    epoch,
                    total_epochs,
                    best_epoch if best_epoch is not None else "n/a",
                    _format_float(best_score, default="n/a"),
                    run_meta.get("forward_mode"),
                    run_meta.get("context_aux_enabled", run_meta.get("base_aux_enabled")),
                    run_meta.get("use_film"),
                    run_meta.get("legacy_forward_enabled"),
                )
                logger.info(
                    "[Schedule] freeze_backbone_epochs=%d station_freeze_backbone_epochs=%d station_prior_warmup_epochs=%d current_effective_residual_reg_weight=%s current_effective_station_quality_aux_weight=%s current_effective_station_quality_reg_weight=%s",
                    freeze_backbone_epochs,
                    station_freeze_epochs,
                    station_prior_warmup_epochs,
                    _format_float(
                        epoch_schedule_state.get("effective_residual_reg_weight"), default="0.0000"
                    ),
                    _format_float(
                        epoch_schedule_state.get("effective_station_quality_aux_weight"),
                        default="0.0000",
                    ),
                    _format_float(
                        epoch_schedule_state.get("effective_station_quality_reg_weight"),
                        default="0.0000",
                    ),
                )
                logger.info(
                    "[Backbone] image_backbone_frozen=%s station_backbone_frozen=%s image_backbone_lr=%s station_backbone_lr=%s",
                    freeze_image,
                    freeze_station,
                    _format_lr(backbone_lr_now, default="n/a"),
                    _format_lr(station_lr_now, default="n/a"),
                )
                model.train()
                # 记录当前 epoch 的墙钟时间，供 epoch 结束时汇总训练总耗时。
                epoch_start_ts = time.monotonic()
                total_steps = len(train_loader)
                train_window.start_epoch(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    total_steps=total_steps,
                    main_lr=main_lr,
                    img_lr=backbone_lr_now,
                    station_lr=station_lr_now,
                    freeze_image=freeze_image,
                    freeze_station=freeze_station,
                )
                running_loss = 0.0
                loss_steps = 0
                train_structured_meter = _init_structured_meter()
                recent_losses = deque(maxlen=20)
                loss_spike_warned = False
                loss_spike_message = None
                perf_window_size = max(perf_log_interval_steps, 1)
                data_time_window = deque(maxlen=perf_window_size)
                iter_time_window = deque(maxlen=perf_window_size)
                samples_window = deque(maxlen=perf_window_size)
                structured_window_rows: deque[Dict[str, Any]] = deque(maxlen=log_window_size)
                epoch_data_time = 0.0
                epoch_iter_time = 0.0
                epoch_samples = 0
                perf_measured_steps = 0
                step_end_ts = time.perf_counter()

                # sat_present 比例：每个 epoch 至少打印一次
                sat_present_logged = False
                runtime = build_supervision_runtime_view(cfg)
                require_group_complete_batches = bool(
                    runtime["has_base"]
                    and str(runtime["base_input_unit"] or "sample") == "group"
                    and str(runtime["final_output_unit"]) == "sample"
                )
                for step, batch in enumerate(train_loader, start=1):
                    global_step += 1
                    step_iter_start = time.perf_counter()
                    data_time = step_iter_start - step_end_ts
                    step_batch_size = int(batch["label"].shape[0]) if "label" in batch else 0
                    if require_group_complete_batches:
                        validate_group_complete_batch(
                            batch["group_id"],
                            batch["group_size"].detach().cpu().tolist(),
                        )
                    sat_present_logged = _maybe_log_sat_present_ratio_once(
                        logger,
                        epoch,
                        sat_present_logged,
                        batch,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    # 卫星表格特征（数值/类别/存在性）
                    sat_tab_num = batch.get("sat_tab_num")
                    sat_tab_cat = batch.get("sat_tab_cat")
                    sat_present = batch.get("sat_present")
                    station_prior_num = batch.get("station_prior_num")
                    station_prior_site_code = batch.get("station_prior_site_code")
                    station_quality_tier = batch.get("station_quality_tier")
                    station_availability_code = batch.get("station_availability_code")
                    station_quality_observed_code = batch.get("station_quality_observed_code")
                    station_recent_days = batch.get("station_recent_days_30")
                    station_last_delta = batch.get("station_last_delta_30")
                    station_observed_mask = batch.get("station_observed_mask")
                    with _autocast_context(performance_runtime, device=device):
                        outputs = model(
                            sat_tab_num=sat_tab_num.to(device, non_blocking=True)
                            if sat_tab_num is not None
                            else None,
                            sat_tab_cat=sat_tab_cat.to(device, non_blocking=True)
                            if sat_tab_cat is not None
                            else None,
                            sat_present=sat_present.to(device, non_blocking=True)
                            if sat_present is not None
                            else None,
                            station_images=batch["station_images"].to(device, non_blocking=True),
                            station_delta_days=batch["station_delta_days"].to(
                                device, non_blocking=True
                            ),
                            station_mask=batch["station_mask"].to(device, non_blocking=True),
                            station_hour=batch["station_hour"].to(device, non_blocking=True),
                            station_prior_num=station_prior_num.to(device, non_blocking=True)
                            if station_prior_num is not None
                            else None,
                            station_prior_site_code=station_prior_site_code.to(
                                device, non_blocking=True
                            )
                            if station_prior_site_code is not None
                            else None,
                            station_quality_tier=station_quality_tier.to(device, non_blocking=True)
                            if station_quality_tier is not None
                            else None,
                            station_availability_code=station_availability_code.to(
                                device, non_blocking=True
                            )
                            if station_availability_code is not None
                            else None,
                            station_quality_observed_code=station_quality_observed_code.to(
                                device, non_blocking=True
                            )
                            if station_quality_observed_code is not None
                            else None,
                            station_recent_days_30=station_recent_days.to(device, non_blocking=True)
                            if station_recent_days is not None
                            else None,
                            station_last_delta_30=station_last_delta.to(device, non_blocking=True)
                            if station_last_delta is not None
                            else None,
                            station_observed_mask=station_observed_mask.to(
                                device, non_blocking=True
                            )
                            if station_observed_mask is not None
                            else None,
                            images=batch["images"].to(device, non_blocking=True),
                            img_mask=batch["img_mask"].to(device, non_blocking=True),
                            base_group_index=batch["base_group_index"].to(
                                device, non_blocking=True
                            ),
                        )
                        assert_outputs_contract(station_role_contract, outputs)
                        loss = _compute_loss(
                            cfg,
                            outputs,
                            batch,
                            device,
                            class_weights,
                            loss_schedule=epoch_schedule_state,
                        )
                    if loss is None:
                        batch_structured_summary = _build_single_batch_summary(
                            outputs,
                            step_batch_size,
                            loss_value=0.0,
                            device=device,
                        )
                        _update_structured_meter(
                            train_structured_meter, batch_structured_summary, step_batch_size
                        )
                        avg_loss = running_loss / loss_steps if loss_steps > 0 else 0.0
                        train_window.advance(
                            step=step,
                            loss=avg_loss,
                        )
                        step_end_ts = time.perf_counter()
                        iter_time = step_end_ts - step_iter_start
                        if step > perf_warmup_steps:
                            epoch_data_time += data_time
                            epoch_iter_time += iter_time
                            epoch_samples += step_batch_size
                            perf_measured_steps += 1
                            data_time_window.append(data_time)
                            iter_time_window.append(iter_time)
                            samples_window.append(step_batch_size)
                        if (
                            perf_log_interval_steps > 0
                            and step % perf_log_interval_steps == 0
                            and perf_measured_steps > 0
                            and len(iter_time_window) > 0
                        ):
                            avg_data = float(np.mean(data_time_window))
                            avg_iter = float(np.mean(iter_time_window))
                            avg_samples = float(np.mean(samples_window))
                            total_step_time = avg_data + avg_iter
                            data_ratio = (
                                (avg_data / total_step_time)
                                if total_step_time > 0
                                else float("nan")
                            )
                            samples_per_sec = (
                                (avg_samples / avg_iter) if avg_iter > 0 else float("nan")
                            )
                            logger.info(
                                "[Perf][train] epoch=%d step=%d/%d data_time=%.4fs iter_time=%.4fs data_ratio=%.1f%% samples_per_sec=%.2f",
                                epoch,
                                step,
                                total_steps,
                                avg_data,
                                avg_iter,
                                data_ratio * 100.0 if np.isfinite(data_ratio) else float("nan"),
                                samples_per_sec,
                            )
                        structured_window_rows.append(
                            {
                                **batch_structured_summary,
                                "batch_time": iter_time,
                                "data_time": data_time,
                                "grad_norm": 0.0,
                            }
                        )
                        if (
                            perf_log_interval_steps > 0 and step % perf_log_interval_steps == 0
                        ) or step == total_steps:
                            window_row = _build_window_row(
                                epoch=epoch,
                                global_step=global_step,
                                step_in_epoch=step,
                                lr=main_lr,
                                recent_rows=list(structured_window_rows),
                                best_score=best_score,
                                best_epoch=best_epoch,
                                schedule_state=epoch_schedule_state,
                            )
                            maybe_append_record(
                                csv_path=train_window_csv,
                                fieldnames=TRAIN_WINDOW_FIELDS,
                                row=window_row,
                                save_csv=save_csv_records,
                                jsonl_path=train_window_jsonl,
                                save_jsonl=save_jsonl_records,
                            )
                            progress_pct = (float(step) / float(max(total_steps, 1))) * 100.0
                            logger.info(
                                "[Epoch %d/%d | %.0f%%] loss=%s lr(main/img/station)=%s/%s/%s",
                                epoch,
                                total_epochs,
                                progress_pct,
                                _format_float(window_row.get("loss_total"), default="n/a"),
                                _format_lr(main_lr, default="n/a"),
                                _format_lr(backbone_lr_now, default="n/a"),
                                _format_lr(station_lr_now, default="n/a"),
                            )
                        continue
                    batch_structured_summary = _build_single_batch_summary(
                        outputs,
                        step_batch_size,
                        loss_value=float(loss.item()),
                        device=device,
                    )
                    _update_structured_meter(
                        train_structured_meter, batch_structured_summary, step_batch_size
                    )
                    loss_value = float(loss.item())
                    if not np.isfinite(loss_value):
                        raise ValueError(
                            f"Loss is NaN/Inf at epoch={epoch} step={step}. "
                            "Check model numerical stability."
                        )
                    if grad_scaler.is_enabled():
                        grad_scaler.scale(loss).backward()
                        grad_scaler.unscale_(optimizer)
                    else:
                        loss.backward()
                    has_bad_grad, bad_params = _has_non_finite_grad(model)
                    if has_bad_grad:
                        raise ValueError(
                            f"Non-finite gradients at epoch={epoch} step={step}. "
                            f"Bad params: {bad_params[:5]}"  # 只显示前5个
                        )
                    # 可选梯度裁剪：防止 residual 放大导致梯度爆炸
                    if grad_clip_norm > 0:
                        grad_norm_value = float(
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), grad_clip_norm
                            ).item()
                        )
                    else:
                        grad_norm_value = _compute_grad_norm(model)
                    if grad_scaler.is_enabled():
                        grad_scaler.step(optimizer)
                        grad_scaler.update()
                    else:
                        optimizer.step()
                    if ema is not None:
                        ema.update()
                    running_loss += loss_value
                    loss_steps += 1
                    recent_losses.append(loss_value)
                    if not loss_spike_warned and len(recent_losses) == recent_losses.maxlen:
                        recent_mean = float(np.mean(recent_losses))
                        if recent_mean > 0 and loss_value > recent_mean * 3:
                            loss_spike_message = (
                                f"WARN: loss spike at step {step} "
                                f"(loss={loss_value:.4f} avg20={recent_mean:.4f})"
                            )
                            loss_spike_warned = True
                    avg_loss = running_loss / loss_steps if loss_steps > 0 else 0.0
                    train_window.advance(
                        step=step,
                        loss=avg_loss,
                    )
                    step_end_ts = time.perf_counter()
                    iter_time = step_end_ts - step_iter_start
                    if step > perf_warmup_steps:
                        epoch_data_time += data_time
                        epoch_iter_time += iter_time
                        epoch_samples += step_batch_size
                        perf_measured_steps += 1
                        data_time_window.append(data_time)
                        iter_time_window.append(iter_time)
                        samples_window.append(step_batch_size)
                    if (
                        perf_log_interval_steps > 0
                        and step % perf_log_interval_steps == 0
                        and perf_measured_steps > 0
                        and len(iter_time_window) > 0
                    ):
                        avg_data = float(np.mean(data_time_window))
                        avg_iter = float(np.mean(iter_time_window))
                        avg_samples = float(np.mean(samples_window))
                        total_step_time = avg_data + avg_iter
                        data_ratio = (
                            (avg_data / total_step_time) if total_step_time > 0 else float("nan")
                        )
                        samples_per_sec = (avg_samples / avg_iter) if avg_iter > 0 else float("nan")
                        logger.info(
                            "[Perf][train] epoch=%d step=%d/%d data_time=%.4fs iter_time=%.4fs data_ratio=%.1f%% samples_per_sec=%.2f",
                            epoch,
                            step,
                            total_steps,
                            avg_data,
                            avg_iter,
                            data_ratio * 100.0 if np.isfinite(data_ratio) else float("nan"),
                            samples_per_sec,
                        )
                    structured_window_rows.append(
                        {
                            **batch_structured_summary,
                            "batch_time": iter_time,
                            "data_time": data_time,
                            "grad_norm": grad_norm_value,
                        }
                    )
                    if (
                        perf_log_interval_steps > 0 and step % perf_log_interval_steps == 0
                    ) or step == total_steps:
                        window_row = _build_window_row(
                            epoch=epoch,
                            global_step=global_step,
                            step_in_epoch=step,
                            lr=main_lr,
                            recent_rows=list(structured_window_rows),
                            best_score=best_score,
                            best_epoch=best_epoch,
                            schedule_state=epoch_schedule_state,
                        )
                        maybe_append_record(
                            csv_path=train_window_csv,
                            fieldnames=TRAIN_WINDOW_FIELDS,
                            row=window_row,
                            save_csv=save_csv_records,
                            jsonl_path=train_window_jsonl,
                            save_jsonl=save_jsonl_records,
                        )
                        progress_pct = (float(step) / float(max(total_steps, 1))) * 100.0
                        logger.info(
                            "[Epoch %d/%d | %.0f%%] loss=%s lr(main/img/station)=%s/%s/%s",
                            epoch,
                            total_epochs,
                            progress_pct,
                            _format_float(window_row.get("loss_total"), default="n/a"),
                            _format_lr(main_lr, default="n/a"),
                            _format_lr(backbone_lr_now, default="n/a"),
                            _format_lr(station_lr_now, default="n/a"),
                        )

                train_loss = running_loss / loss_steps if loss_steps > 0 else float("nan")
                train_structured_summary = _finalize_structured_meter(train_structured_meter)
                if perf_measured_steps > 0:
                    avg_data_epoch = epoch_data_time / perf_measured_steps
                    avg_iter_epoch = epoch_iter_time / perf_measured_steps
                    total_step_epoch = avg_data_epoch + avg_iter_epoch
                    data_ratio_epoch = (
                        avg_data_epoch / total_step_epoch if total_step_epoch > 0 else float("nan")
                    )
                    samples_per_sec_epoch = (
                        epoch_samples / epoch_iter_time if epoch_iter_time > 0 else float("nan")
                    )
                    logger.info(
                        "[Perf][train][epoch=%d] avg_data_time=%.4fs avg_iter_time=%.4fs data_ratio=%.1f%% samples_per_sec=%.2f",
                        epoch,
                        avg_data_epoch,
                        avg_iter_epoch,
                        data_ratio_epoch * 100.0 if np.isfinite(data_ratio_epoch) else float("nan"),
                        samples_per_sec_epoch,
                    )

                ema_applied = False
                if ema is not None and ema_use_for_eval:
                    ema.store()
                    ema.apply_to()
                    ema_applied = True

                train_eval_seconds = 0.0
                train_metrics = {}
                if epoch % train_metrics_every_epochs == 0 or epoch == 1 or epoch == total_epochs:
                    train_eval_start = time.monotonic()
                    train_metrics, _, _ = _evaluate(
                        cfg,
                        model,
                        train_loader,
                        device,
                        "train",
                        compute_loss=False,
                        class_weights=class_weights,
                        loss_schedule=epoch_schedule_state,
                        performance_runtime=performance_runtime,
                    )
                    train_eval_seconds = time.monotonic() - train_eval_start
                else:
                    logger.info(
                        "[Perf][eval] epoch=%d skip_train_eval=true train_metrics_every_epochs=%d",
                        epoch,
                        train_metrics_every_epochs,
                    )
                val_eval_start = time.monotonic()
                val_metrics, val_pred, val_loss, val_raw = _evaluate(
                    cfg,
                    model,
                    val_loader,
                    device,
                    "val",
                    compute_loss=True,
                    class_weights=class_weights,
                    return_raw=True,
                    loss_schedule=epoch_schedule_state,
                    performance_runtime=performance_runtime,
                )
                val_eval_seconds = time.monotonic() - val_eval_start
                logger.info(
                    "[Perf][eval] epoch=%d train_eval=%.2fs val_eval=%.2fs",
                    epoch,
                    train_eval_seconds,
                    val_eval_seconds,
                )
                _log_station_tier_monitoring_file_only(
                    logger,
                    "val",
                    str(cfg.get("task_type", "")),
                    val_raw,
                )
                if (
                    save_predictions_every_n_epoch > 0
                    and epoch % save_predictions_every_n_epoch == 0
                ):
                    epoch_pred_dir = run_dir / "predictions" / f"epoch_{epoch:03d}"
                    _evaluate(
                        cfg,
                        model,
                        val_loader,
                        device,
                        f"val_epoch_{epoch:03d}",
                        save_dir=epoch_pred_dir,
                        compute_loss=False,
                        class_weights=class_weights,
                        loss_schedule=epoch_schedule_state,
                        performance_runtime=performance_runtime,
                    )
                    logger.info("[PredDump] saved val predictions: %s", epoch_pred_dir)

                val_extra = (
                    (val_metrics.get("extra", {}) or {}) if isinstance(val_metrics, dict) else {}
                )
                val_loss_breakdown = val_extra.get("loss_breakdown", {}) or {}
                val_structured_summary = val_extra.get("structured_monitoring", {}) or {}
                logger.info(
                    "[Structured][train][loss] %s",
                    _format_structured_summary_line(
                        train_structured_summary, STRUCTURED_LOSS_LOG_KEYS
                    ),
                )
                logger.info(
                    "[Structured][train][diag] %s",
                    _format_structured_summary_line(
                        train_structured_summary, STRUCTURED_DIAG_LOG_KEYS
                    ),
                )
                logger.info(
                    "[Structured][val][loss] %s",
                    _format_structured_summary_line(val_loss_breakdown, STRUCTURED_LOSS_LOG_KEYS),
                )
                logger.info(
                    "[Structured][val][diag] %s",
                    _format_structured_summary_line(
                        val_structured_summary, STRUCTURED_DIAG_LOG_KEYS
                    ),
                )

                gate_vals = _get_station_quality_gate_values(model)
                if gate_vals is not None and isinstance(val_metrics, dict):
                    val_metrics.setdefault("extra", {})
                    val_metrics["extra"]["station_quality_gate"] = gate_vals
                    logger.info(
                        "[StationQualityGate] low=%s usable=%s healthy=%s",
                        _format_float(gate_vals.get("low"), default="n/a"),
                        _format_float(gate_vals.get("usable"), default="n/a"),
                        _format_float(gate_vals.get("healthy"), default="n/a"),
                    )
                # ===== epoch end: dispersion 监控（预测幅度偏窄/塌缩）=====
                # 说明：
                # - regression：使用整体预测 y_pred（线性空间）
                # - hurdle：优先使用正样本回归分支 pred_pos（y_true>0），其次回退到 soft 预测
                disp = None
                disp_scope = "n/a"
                extra = (
                    (val_metrics.get("extra", {}) or {}) if isinstance(val_metrics, dict) else {}
                )
                if cfg["task_type"] == "regression":
                    disp_scope = "all"
                    disp = extra.get("dispersion")
                elif cfg["task_type"] == "hurdle":
                    disp = extra.get("dispersion_pos")
                    if disp is not None:
                        disp_scope = "pos_branch"
                    else:
                        disp_scope = "soft_fallback"
                        disp = extra.get("dispersion_soft")

                if isinstance(disp, dict):
                    std_true = disp.get("std_true")
                    std_pred = disp.get("std_pred")
                    std_ratio = disp.get("std_ratio")
                    logger.info(
                        "[Dispersion][val][%s] std_true=%s std_pred=%s std_ratio=%s | "
                        "P10/P50/P90 true=%s/%s/%s pred=%s/%s/%s",
                        disp_scope,
                        _format_float(std_true, default="n/a"),
                        _format_float(std_pred, default="n/a"),
                        _format_float(std_ratio, default="n/a"),
                        _format_float(disp.get("p10_true"), default="n/a"),
                        _format_float(disp.get("p50_true"), default="n/a"),
                        _format_float(disp.get("p90_true"), default="n/a"),
                        _format_float(disp.get("p10_pred"), default="n/a"),
                        _format_float(disp.get("p50_pred"), default="n/a"),
                        _format_float(disp.get("p90_pred"), default="n/a"),
                    )
                    try:
                        ratio_val = float(std_ratio)
                    except (TypeError, ValueError):
                        ratio_val = float("nan")
                    if np.isfinite(ratio_val):
                        if ratio_val < COLLAPSE_RATIO:
                            collapse_ratio_count += 1
                        else:
                            collapse_ratio_count = 0
                        if ratio_val < UNDERDISP_RATIO:
                            underdisp_count += 1
                        else:
                            underdisp_count = 0
                    else:
                        collapse_ratio_count = 0
                        underdisp_count = 0
                else:
                    logger.info("[Dispersion][val] n/a")
                    collapse_ratio_count = 0
                    underdisp_count = 0

                prev_best_score = best_score
                val_score = _select_val_score(cfg, val_metrics)
                if val_score > best_score:
                    best_score = val_score
                    best_epoch = epoch
                    best_state = {
                        "model": copy.deepcopy(model.state_dict()),
                        "optimizer": copy.deepcopy(optimizer.state_dict()),
                        "epoch": epoch,
                        "ema": {
                            "enabled": ema is not None,
                            "use_for_eval": bool(ema_applied),
                            "decay": ema_decay if ema is not None else None,
                            "num_updates": int(ema.num_updates) if ema is not None else 0,
                        },
                    }
                    torch.save(best_state, best_path)
                    logger.info(
                        "[Checkpoint] saved_best epoch=%d %s=%s path=%s",
                        epoch,
                        best_metric_name,
                        _format_float(best_score, default="n/a"),
                        best_path,
                    )
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1
                if ema_applied:
                    ema.restore()

                # 每个 epoch 都打印当前 best（即使未更新，也打印“最佳”信息）
                best_epoch_str = best_epoch if best_epoch is not None else "n/a"
                best_score_str = _format_float(best_score, default="n/a")
                best_updated = bool(val_score > prev_best_score)
                best_msg = (
                    f"[BestRecord] epoch={best_epoch_str} "
                    f"{best_metric_name}={best_score_str} "
                    f"updated={'yes' if best_updated else 'no'} "
                    f"path={best_path}"
                )
                logger.info(best_msg)

                epoch_seconds = time.monotonic() - epoch_start_ts
                is_best_epoch = bool(best_epoch == epoch and np.isfinite(best_score))
                train_epoch_row = _build_epoch_record(
                    task_type=cfg["task_type"],
                    prefix="train",
                    epoch=epoch,
                    lr=main_lr,
                    epoch_time=epoch_seconds,
                    best_epoch=best_epoch,
                    best_metric=best_score,
                    structured_summary=train_structured_summary,
                    metrics=train_metrics,
                    schedule_state=epoch_schedule_state,
                )
                val_epoch_row = _build_epoch_record(
                    task_type=cfg["task_type"],
                    prefix="val",
                    epoch=epoch,
                    lr=main_lr,
                    epoch_time=None,
                    best_epoch=best_epoch,
                    best_metric=best_score,
                    structured_summary={**val_loss_breakdown, **val_structured_summary},
                    metrics=val_metrics,
                    schedule_state=epoch_schedule_state,
                )
                val_epoch_row["best_epoch"] = best_epoch if best_epoch is not None else ""
                val_epoch_row["is_best"] = int(is_best_epoch)
                val_epoch_row["metric_name"] = best_metric_name
                val_epoch_row["metric_value"] = float(val_score) if np.isfinite(val_score) else ""
                last_train_epoch_row = dict(train_epoch_row)
                last_val_epoch_row = dict(val_epoch_row)
                maybe_append_record(
                    csv_path=epoch_train_csv,
                    fieldnames=EPOCH_TRAIN_FIELDS,
                    row=train_epoch_row,
                    save_csv=save_csv_records,
                    jsonl_path=epoch_train_jsonl,
                    save_jsonl=save_jsonl_records,
                )
                maybe_append_record(
                    csv_path=epoch_val_csv,
                    fieldnames=EPOCH_VAL_FIELDS,
                    row=val_epoch_row,
                    save_csv=save_csv_records,
                    jsonl_path=epoch_val_jsonl,
                    save_jsonl=save_jsonl_records,
                )
                if is_best_epoch:
                    best_summary_data = _build_best_summary(
                        cfg=cfg,
                        run_meta=run_meta,
                        best_epoch=best_epoch,
                        best_metric_name=best_metric_name,
                        best_metric_value=best_score,
                        best_val_row=val_epoch_row,
                        best_train_row=train_epoch_row,
                    )
                    save_json(best_summary_path, best_summary_data)

                train_loss_hist.append(train_loss)
                val_loss_hist.append(val_loss)
                gap = (
                    val_loss - train_loss
                    if np.isfinite(train_loss) and np.isfinite(val_loss)
                    else float("nan")
                )
                # loss gap 口径：支持绝对值/相对值/自动（默认采用绝对值）
                gap_cfg = (cfg.get("training", {}) or {}).get("loss_gap_warn", {}) or {}
                gap_mode = str(gap_cfg.get("mode", "auto")).lower()
                gap_abs_th = float(gap_cfg.get("abs_threshold", 0.10))
                gap_rel_th = float(gap_cfg.get("relative_threshold", 0.30))
                if gap_mode == "auto":
                    reg_loss_mode = str(
                        ((cfg.get("training", {}) or {}).get("regression", {}) or {}).get(
                            "loss_mode", "smooth_l1"
                        )
                    ).lower()
                    if cfg.get("task_type") == "regression" and reg_loss_mode == "mixed":
                        gap_mode = "relative"
                    else:
                        gap_mode = "abs"
                if gap_mode == "relative":
                    denom = max(abs(train_loss), 1.0)
                    gap_ratio = gap / denom if np.isfinite(gap) else float("nan")
                alpha_stats = _get_station_prior_alpha_values(model)
                if alpha_stats is not None:
                    logger.info(
                        "Station prior alpha: frame_raw=%s day_raw=%s frame_eff=%s day_eff=%s ratio_eff=%s",
                        _format_float(alpha_stats["frame_raw"]),
                        _format_float(alpha_stats["day_raw"]),
                        _format_float(alpha_stats["frame_eff"]),
                        _format_float(alpha_stats["day_eff"]),
                        _format_float(alpha_stats["ratio_eff"]),
                    )

                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(
                        f"{epoch},{train_loss},{val_loss},{val_metrics.get('r2', '')},{val_metrics.get('rmse', '')},{val_metrics.get('mae', '')},"
                        f"{_format_lr(main_lr, default='')},{_format_lr(backbone_lr_now, default='')},{_format_lr(station_lr_now, default='')},"
                        f"{json.dumps(val_metrics, ensure_ascii=False)}\n"
                    )

                logger.info(
                    "Epoch %d summary",
                    epoch,
                )
                logger.info(
                    "train: loss=%s %s",
                    _format_float(train_loss),
                    _format_console_metric_summary(cfg["task_type"], train_metrics),
                )
                logger.info(
                    "val  : loss=%s %s",
                    _format_float(val_loss),
                    _format_console_metric_summary(cfg["task_type"], val_metrics),
                )
                logger.info(
                    "best : epoch=%s %s=%s updated=%s",
                    best_epoch if best_epoch is not None else "n/a",
                    best_metric_name,
                    _format_float(best_score, default="n/a"),
                    "yes" if best_updated else "no",
                )
                logger.info(
                    "lr   : main=%s img=%s station=%s",
                    _format_lr(main_lr, default="n/a"),
                    _format_lr(backbone_lr_now, default="n/a"),
                    _format_lr(station_lr_now, default="n/a"),
                )
                logger.info(
                    "freeze: image_backbone_frozen=%s station_backbone_frozen=%s epoch_time=%s",
                    freeze_image,
                    freeze_station,
                    _format_float(epoch_seconds, default="n/a"),
                )
                logger.info(
                    "schedule: effective_residual_reg_weight=%s effective_station_quality_aux_weight=%s effective_station_quality_reg_weight=%s",
                    _format_float(
                        epoch_schedule_state.get("effective_residual_reg_weight"), default="0.0000"
                    ),
                    _format_float(
                        epoch_schedule_state.get("effective_station_quality_aux_weight"),
                        default="0.0000",
                    ),
                    _format_float(
                        epoch_schedule_state.get("effective_station_quality_reg_weight"),
                        default="0.0000",
                    ),
                )

                warnings = []
                if loss_spike_message:
                    warnings.append(loss_spike_message)
                if gap_mode == "abs":
                    if np.isfinite(gap) and gap > gap_abs_th:
                        warnings.append(
                            f"WARN: gap (val_loss - train_loss = {gap:.4f} > {gap_abs_th:.2f})"
                        )
                else:
                    if np.isfinite(gap_ratio) and gap_ratio > gap_rel_th:
                        warnings.append(
                            "WARN: gap_ratio "
                            f"(val_loss - train_loss = {gap:.4f}, "
                            f"ratio={gap_ratio:.3f} > {gap_rel_th:.2f})"
                        )
                if len(val_loss_hist) >= 3:
                    v1, v2, v3 = val_loss_hist[-3:]
                    t1, t2, t3 = train_loss_hist[-3:]
                    if (
                        all(np.isfinite(x) for x in (v1, v2, v3, t1, t2, t3))
                        and v1 < v2 < v3
                        and t1 > t2 > t3
                    ):
                        warnings.append("WARN: overfit (val_loss up 3 epochs, train_loss down)")
                # dispersion 告警：连续 UNDERDISP / COLLAPSE
                if underdisp_count == UNDERDISP_PATIENCE:
                    warnings.append(
                        f"WARN: underdispersion (std_ratio < {UNDERDISP_RATIO:.2f} for {UNDERDISP_PATIENCE} epochs)"
                    )
                if collapse_ratio_count == COLLAPSE_PATIENCE:
                    warnings.append(
                        f"WARN: collapse (std_ratio < {COLLAPSE_RATIO:.2f} for {COLLAPSE_PATIENCE} epochs)"
                    )
                if np.isfinite(prev_best_score) and np.isfinite(val_score):
                    drop = prev_best_score - val_score
                    if drop > 0.05:
                        warnings.append(
                            f"WARN: metric_drop (best={prev_best_score:.4f}, current={val_score:.4f})"
                        )
                if alpha_stats is not None:
                    if np.isfinite(alpha_stats["ratio_eff"]) and alpha_stats["ratio_eff"] > 2.5:
                        warnings.append(
                            f"WARN: station_prior_day/frame ratio high (effective={alpha_stats['ratio_eff']:.2f} > 2.50)"
                        )
                    if np.isfinite(alpha_stats["day_raw"]) and np.isfinite(
                        alpha_stats["frame_raw"]
                    ):
                        if alpha_stats["day_raw"] > alpha_stats["frame_raw"] * 4.0:
                            warnings.append(
                                "WARN: station_prior raw day alpha dominates frame alpha (>4x)"
                            )
                for warning in warnings:
                    logger.warning(warning)

                if scheduler is not None:
                    if warmup_epochs <= 0 or epoch >= warmup_epochs:
                        effective_lrs_before_scheduler = _prepare_optimizer_for_scheduler_step(
                            optimizer
                        )
                        before = {
                            str(group.get("name", "")): float(group.get("lr", float("nan")))
                            for group in optimizer.param_groups
                        }
                        scheduler.step(val_score)
                        after = {
                            str(group.get("name", "")): float(group.get("lr", float("nan")))
                            for group in optimizer.param_groups
                        }
                        changed = False
                        for k in set(before.keys()) | set(after.keys()):
                            if not np.isfinite(before.get(k, float("nan"))) or not np.isfinite(
                                after.get(k, float("nan"))
                            ):
                                continue
                            if not np.isclose(before[k], after[k]):
                                changed = True
                                break
                        if changed:
                            main_before, main_after = before.get("main"), after.get("main")
                            img_before, img_after = (
                                before.get("image_backbone"),
                                after.get("image_backbone"),
                            )
                            st_before, st_after = (
                                before.get("station_backbone"),
                                after.get("station_backbone"),
                            )
                            logger.info(
                                "[LR] ReduceLROnPlateau step: val_score=%s "
                                "main: %s->%s | img: %s->%s | station: %s->%s",
                                _format_float(val_score, default="n/a"),
                                _format_lr(main_before, default="n/a"),
                                _format_lr(main_after, default="n/a"),
                                _format_lr(img_before, default="n/a"),
                                _format_lr(img_after, default="n/a"),
                                _format_lr(st_before, default="n/a"),
                                _format_lr(st_after, default="n/a"),
                            )
                        _sync_optimizer_targets_after_scheduler(
                            optimizer,
                            effective_lrs=effective_lrs_before_scheduler,
                        )
                # epoch end 打印 lr（写入 train.log；不依赖训练窗口）
                _ensure_optimizer_group_names(
                    optimizer,
                    image_backbone_params=backbone_params,
                    station_backbone_params=station_params,
                )
                logger.info(
                    _format_epoch_lr_line(
                        optimizer, freeze_image=freeze_image, freeze_station=freeze_station
                    )
                )

                saved_last_this_epoch = False
                if epoch % save_last_every_epochs == 0 or epoch == total_epochs:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch,
                            "ema": {
                                "enabled": ema is not None,
                                "use_for_eval": bool(ema is not None and ema_use_for_eval),
                                "decay": ema_decay if ema is not None else None,
                                "num_updates": int(ema.num_updates) if ema is not None else 0,
                            },
                        },
                        last_path,
                    )
                    saved_last_this_epoch = True

                early_stop = early_stop_patience > 0 and no_improve_epochs >= early_stop_patience
                if early_stop and not saved_last_this_epoch:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch,
                            "ema": {
                                "enabled": ema is not None,
                                "use_for_eval": bool(ema is not None and ema_use_for_eval),
                                "decay": ema_decay if ema is not None else None,
                                "num_updates": int(ema.num_updates) if ema is not None else 0,
                            },
                        },
                        last_path,
                    )
                if early_stop:
                    msg = (
                        f"[Checkpoint] early_stop epoch={epoch} "
                        f"no_improvement_epochs={no_improve_epochs}"
                    )
                    logger.info(msg)
                if early_stop:
                    break
            if best_state and not best_path.exists():
                torch.save(best_state, best_path)

            run_meta.setdefault("ema", {})
            run_meta["ema"]["num_updates"] = int(ema.num_updates) if ema is not None else 0
            run_meta["best_epoch"] = best_epoch
            run_meta["best_val_score"] = float(best_score) if np.isfinite(best_score) else None
            save_json(run_dir / "run_meta.json", run_meta)
            logger.info("Saved best meta: %s", run_dir / "run_meta.json")
            if best_summary_data is None and last_val_epoch_row is not None:
                best_summary_data = _build_best_summary(
                    cfg=cfg,
                    run_meta=run_meta,
                    best_epoch=best_epoch,
                    best_metric_name=best_metric_name,
                    best_metric_value=best_score,
                    best_val_row=last_val_epoch_row,
                    best_train_row=last_train_epoch_row,
                )
            if best_summary_data is not None:
                save_json(best_summary_path, best_summary_data)
                logger.info("Saved best summary: %s", best_summary_path)

            logger.info("Training finished, running val/test eval in isolated subprocesses")
            if best_state:
                best_score_str = _format_float(best_score, default="n/a")
                logger.info(
                    "[BestRecord] using epoch=%s metric=%s path=%s",
                    best_epoch,
                    best_score_str,
                    best_path,
                )
            # Release persistent workers before launching eval subprocesses.
            _shutdown_loader_workers(train_loader)
            _shutdown_loader_workers(val_loader)
            _shutdown_loader_workers(test_loader)
            train_loader = None
            val_loader = None
            test_loader = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            eval_ckpt = "best" if best_state else "last"
            _run_eval_subprocess(
                run_dir=run_dir,
                split="val",
                ckpt=eval_ckpt,
                logger=logger,
                csv_path=cfg.get("csv_path"),
            )
            _run_eval_subprocess(
                run_dir=run_dir,
                split="test",
                ckpt=eval_ckpt,
                logger=logger,
                csv_path=cfg.get("csv_path"),
            )
            logs_dir = run_dir / "logs"
            logger.info("Saved auto eval metrics: %s", logs_dir / "metrics_eval_val.json")
            logger.info("Saved auto eval metrics: %s", logs_dir / "metrics_eval_test.json")
        finally:
            pass


if __name__ == "__main__":
    main()
