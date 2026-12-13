from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
import torch

from .eval_plots import save_eval_plots
from .metrics_cls import classification_metrics, confusion_matrix_df
from .metrics_hurdle import hurdle_metrics
from .metrics_reg import regression_dispersion_metrics, regression_metrics
from .supervision import (
    build_supervision_runtime_view,
    resolve_mixed_metric_view,
    resolve_primary_val_metric_key,
)


SAMPLE_VIEW_METRIC_FIELDS = [
    "sample_r2",
    "sample_rmse",
    "sample_mae",
    "sample_expected_r2",
    "sample_expected_rmse",
    "sample_expected_mae",
    "sample_acc",
    "sample_f1",
    "sample_auc",
    "sample_macro_f1",
    "sample_macro_f1_present",
    "sample_macro_f1_all",
    "sample_stage_mae",
    "sample_far_error_rate_k",
    "sample_kappa",
]

GROUP_VIEW_METRIC_FIELDS = [
    # Legacy group-final metrics. Formal sample-level runs use sample_*;
    # group aggregation from sample predictions is exported as diag_group_*.
    "group_r2",
    "group_rmse",
    "group_mae",
    "group_expected_r2",
    "group_expected_rmse",
    "group_expected_mae",
    "group_acc",
    "group_f1",
    "group_auc",
    "group_macro_f1",
    "group_macro_f1_present",
    "group_macro_f1_all",
    "group_stage_mae",
    "group_far_error_rate_k",
    "group_kappa",
]

VIEW_METRIC_FIELDS = SAMPLE_VIEW_METRIC_FIELDS + GROUP_VIEW_METRIC_FIELDS


def _tensor_to_numpy(value: torch.Tensor) -> np.ndarray:
    tensor = value.detach()
    if tensor.dtype in {torch.bfloat16, torch.float16}:
        tensor = tensor.to(dtype=torch.float32)
    return tensor.cpu().numpy()


def metric_value_from_key(
    metrics: Mapping[str, Any],
    key: str,
    *,
    task_type: str,
) -> Optional[float]:
    if not key:
        return None
    if key == "neg_stage_mae":
        value = metrics.get("stage_mae")
        if value is None:
            return None
        try:
            scalar = -float(value)
        except (TypeError, ValueError):
            return None
        return scalar if np.isfinite(scalar) else None
    value = metrics.get(key)
    if value is None and key == "f1" and str(task_type).lower() == "classification":
        value = metrics.get("macro_f1_present", metrics.get("macro_f1"))
    if value is None:
        return None
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    return scalar if np.isfinite(scalar) else None


def collect_predictions(
    cfg: Mapping[str, Any],
    outputs: Mapping[str, Any],
    batch: Mapping[str, Any],
    device: torch.device,
):
    task_type = str(cfg["task_type"]).lower()
    runtime = build_supervision_runtime_view(cfg)
    final_output_unit = str(runtime["final_output_unit"])
    labels = batch["label"].to(device)
    label_mask = batch["label_mask"].to(device)

    if task_type == "regression":
        pred = outputs["pred"]
        if cfg.get("target_transform") == "log1p":
            pred_lin = torch.expm1(pred).clamp(min=0.0)
        else:
            pred_lin = pred
        return _tensor_to_numpy(pred_lin), _tensor_to_numpy(labels), _tensor_to_numpy(label_mask)

    if task_type == "hurdle":
        if final_output_unit == "group":
            y_hat = outputs.get("y_hat")
            final_zero_logit = outputs.get("final_zero_logit")
            final_pos = outputs.get("final_pos")
            if (
                not torch.is_tensor(y_hat)
                or not torch.is_tensor(final_zero_logit)
                or not torch.is_tensor(final_pos)
            ):
                raise ValueError("Missing group hurdle prediction outputs")
            z_prob = torch.sigmoid(final_zero_logit)
            pred_pos = torch.expm1(final_pos).clamp(min=0.0)
            return (
                _tensor_to_numpy(y_hat),
                _tensor_to_numpy(labels),
                _tensor_to_numpy(label_mask),
                _tensor_to_numpy(z_prob),
                _tensor_to_numpy(pred_pos),
            )
        logit_z, pred_pos = outputs["pred"]
        prob = torch.sigmoid(logit_z)
        pred_pos_lin = torch.expm1(pred_pos).clamp(min=0.0)
        pred_pan = outputs.get("y_hat")
        if not torch.is_tensor(pred_pan):
            pred_pan = prob * pred_pos_lin
        return (
            _tensor_to_numpy(pred_pan),
            _tensor_to_numpy(labels),
            _tensor_to_numpy(label_mask),
            _tensor_to_numpy(prob),
            _tensor_to_numpy(pred_pos_lin),
        )

    if task_type == "classification":
        logits = outputs["pred"]
        pred = torch.argmax(logits, dim=1)
        return (
            _tensor_to_numpy(pred),
            _tensor_to_numpy(labels),
            _tensor_to_numpy(label_mask),
            _tensor_to_numpy(torch.softmax(logits, dim=1)),
        )

    raise ValueError(f"Unknown task_type: {task_type}")


def init_prediction_state() -> Dict[str, Any]:
    return {
        "preds": [],
        "labels": [],
        "masks": [],
        "probs": [],
        "preds_pos": [],
        "sample_ids": [],
        "plot_keys": [],
        "site_codes": [],
        "rep_nos": [],
        "obs_dates": [],
        "group_sizes": [],
        "group_ids": [],
        "group_targets": [],
        "group_zero_targets": [],
        "group_pos_target_logs": [],
        "base_preds": [],
        "base_group_preds": [],
        "residual_preds": [],
        "hurdle_base_zero_logits": [],
        "hurdle_base_pos_means": [],
        "hurdle_final_zero_logits": [],
        "hurdle_final_pos": [],
        "classification_base_probs": [],
        "residual_targets": [],
        "residual_targets_loss_space": [],
        "station_availability_codes": [],
        "station_quality_observed_codes": [],
        "station_quality_tier_codes": [],
    }


def accumulate_prediction_state(
    state: Dict[str, Any],
    cfg: Mapping[str, Any],
    outputs: Mapping[str, Any],
    batch: Mapping[str, Any],
    result: Any,
) -> None:
    task_type = str(cfg["task_type"]).lower()
    runtime = build_supervision_runtime_view(cfg)
    final_output_unit = str(runtime["final_output_unit"])
    if task_type == "regression":
        pred, label, mask = result
        base_value = outputs.get("context_pred", outputs.get("context_base", outputs.get("base")))
        base_group_value = outputs.get(
            "context_group_pred_diagnostic", outputs.get("base_group_pred")
        )
        residual_value = outputs.get(
            "visual_refinement",
            outputs.get("sample_residual", outputs.get("residual")),
        )
        if torch.is_tensor(base_value) and base_value.numel() > 0:
            state["base_preds"].append(_tensor_to_numpy(base_value))
        if torch.is_tensor(base_group_value) and base_group_value.numel() > 0:
            state["base_group_preds"].append(_tensor_to_numpy(base_group_value))
        if torch.is_tensor(residual_value) and residual_value.numel() > 0:
            state["residual_preds"].append(_tensor_to_numpy(residual_value))
    elif task_type == "hurdle":
        if final_output_unit == "group":
            pred, label, mask, prob, pred_pos = result
            state["probs"].append(prob)
            state["preds_pos"].append(pred_pos)
            for key, bucket_name in (
                ("base_zero_logit", "hurdle_base_zero_logits"),
                ("base_pos_mean", "hurdle_base_pos_means"),
                ("final_zero_logit", "hurdle_final_zero_logits"),
                ("final_pos", "hurdle_final_pos"),
            ):
                value = outputs.get(key)
                if torch.is_tensor(value) and value.numel() > 0:
                    state[bucket_name].append(_tensor_to_numpy(value))
        else:
            pred, label, mask, prob, pred_pos = result
            state["probs"].append(prob)
            state["preds_pos"].append(pred_pos)
            for key, bucket_name in (
                ("base_zero_logit", "hurdle_base_zero_logits"),
                ("base_pos_mean", "hurdle_base_pos_means"),
                ("final_zero_logit", "hurdle_final_zero_logits"),
                ("final_pos", "hurdle_final_pos"),
            ):
                value = outputs.get(key)
                if torch.is_tensor(value) and value.numel() > 0:
                    state[bucket_name].append(_tensor_to_numpy(value))
    else:
        pred, label, mask, prob = result
        state["probs"].append(prob)
        base_value = outputs.get("context_pred", outputs.get("context_base", outputs.get("base")))
        if torch.is_tensor(base_value) and base_value.numel() > 0:
            state["classification_base_probs"].append(
                _tensor_to_numpy(torch.softmax(base_value, dim=1))
            )

    batch_size = int(len(batch["sample_id"])) if "sample_id" in batch else int(len(pred))

    def _extract_int_codes(batch_key: str, default_value: int = -1) -> List[int]:
        raw = batch.get(batch_key)
        if torch.is_tensor(raw):
            values = raw.detach().cpu().view(-1).to(torch.int64).numpy().tolist()
        elif isinstance(raw, np.ndarray):
            values = np.asarray(raw).reshape(-1).tolist()
        elif isinstance(raw, (list, tuple)):
            values = list(raw)
        else:
            values = []
        if len(values) != batch_size:
            return [int(default_value)] * batch_size
        out: List[int] = []
        for item in values:
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                out.append(int(default_value))
        return out

    state["preds"].append(pred)
    state["labels"].append(label)
    state["masks"].append(mask)
    state["sample_ids"].extend(batch["sample_id"])
    state["plot_keys"].extend(batch["plot_key"])
    state["site_codes"].extend(batch["site_code"])
    state["rep_nos"].extend(batch["rep_no"])
    state["obs_dates"].extend(batch["obs_date"])
    if "group_id" in batch and isinstance(batch["group_id"], (list, tuple)):
        state["group_ids"].extend([str(v) for v in batch["group_id"]])
    if "group_target" in batch:
        group_target_batch = batch["group_target"]
        if torch.is_tensor(group_target_batch):
            state["group_targets"].extend(
                group_target_batch.detach().cpu().to(torch.float32).numpy().tolist()
            )
    if "group_zero_target" in batch:
        group_zero_target_batch = batch["group_zero_target"]
        if torch.is_tensor(group_zero_target_batch):
            state["group_zero_targets"].extend(
                group_zero_target_batch.detach().cpu().to(torch.float32).numpy().tolist()
            )
    if "group_pos_target_log" in batch:
        group_pos_target_log_batch = batch["group_pos_target_log"]
        if torch.is_tensor(group_pos_target_log_batch):
            state["group_pos_target_logs"].extend(
                group_pos_target_log_batch.detach().cpu().to(torch.float32).numpy().tolist()
            )
    if "residual_target" in batch:
        residual_target_batch = batch["residual_target"]
        if torch.is_tensor(residual_target_batch):
            state["residual_targets"].extend(
                residual_target_batch.detach().cpu().to(torch.float32).numpy().tolist()
            )
    if "residual_target_loss_space" in batch:
        residual_target_loss_space_batch = batch["residual_target_loss_space"]
        if torch.is_tensor(residual_target_loss_space_batch):
            state["residual_targets_loss_space"].extend(
                residual_target_loss_space_batch.detach().cpu().to(torch.float32).numpy().tolist()
            )
    if "group_size" in batch:
        group_size_batch = batch["group_size"]
        if torch.is_tensor(group_size_batch):
            state["group_sizes"].extend(
                group_size_batch.detach().cpu().to(torch.int64).numpy().tolist()
            )
        else:
            state["group_sizes"].extend([int(x) for x in group_size_batch])
    state["station_availability_codes"].extend(
        _extract_int_codes("station_availability_code", default_value=-1)
    )
    state["station_quality_observed_codes"].extend(
        _extract_int_codes("station_quality_observed_code", default_value=-1)
    )
    state["station_quality_tier_codes"].extend(
        _extract_int_codes("station_quality_tier", default_value=-1)
    )


def _concat_chunks(chunks: List[np.ndarray], *, dtype=None) -> Optional[np.ndarray]:
    if not chunks:
        return None
    out = np.concatenate(chunks, axis=0)
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


def _aligned_array(values: Any, expected_len: int, *, dtype=None) -> Optional[np.ndarray]:
    if values is None:
        return None
    arr = np.asarray(values)
    if arr.shape[0] != int(expected_len):
        return None
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _inverse_regression_transform(cfg: Mapping[str, Any], values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if str(cfg.get("target_transform", "identity")).strip().lower() == "log1p":
        return np.expm1(values).clip(min=0.0)
    return values


def _maybe_add_column(frame: pd.DataFrame, name: str, values: Any) -> None:
    if values is None:
        return
    if isinstance(values, list) and not values:
        return
    frame[name] = values


def _safe_mae_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not bool(mask.any()):
        return {"mae": float("nan"), "rmse": float("nan")}
    diff = y_pred[mask] - y_true[mask]
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
    }


def _frame_with_valid_y_true(frame: pd.DataFrame) -> pd.DataFrame:
    if "y_true" not in frame.columns:
        return frame
    valid = frame["y_true"].notna()
    if bool(valid.all()):
        return frame
    return frame.loc[valid].reset_index(drop=True)


def _prefixed_metrics(metrics: Mapping[str, Any], prefix: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in metrics.items():
        if key == "extra":
            continue
        out[f"{prefix}{key}"] = value
    return out


def _build_sample_frame(
    cfg: Mapping[str, Any],
    state: Mapping[str, Any],
    preds: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    task_type = str(cfg["task_type"]).lower()
    runtime = build_supervision_runtime_view(cfg)
    final_output_unit = str(runtime["final_output_unit"])
    y_true_sample = labels + 1 if task_type == "classification" else labels
    y_pred_sample = preds + 1 if task_type == "classification" else preds
    out = pd.DataFrame(
        {
            "sample_id": state["sample_ids"],
            "plot_key": state["plot_keys"],
            "site_code": state["site_codes"],
            "rep_no": state["rep_nos"],
            "obs_date": state["obs_dates"],
            "y_true_sample": y_true_sample,
            "y_pred_sample": y_pred_sample,
        }
    )
    # legacy alias：保留 y_true/y_pred 兼容旧分析脚本。
    out["y_true"] = out["y_true_sample"].to_numpy(copy=False)
    out["y_pred"] = out["y_pred_sample"].to_numpy(copy=False)
    _maybe_add_column(out, "group_id", state["group_ids"])
    _maybe_add_column(out, "group_size", state["group_sizes"])
    expected_len = int(len(out))
    _maybe_add_column(
        out,
        "station_availability_code",
        _aligned_array(state.get("station_availability_codes", []), expected_len, dtype=np.int64),
    )
    _maybe_add_column(
        out,
        "station_quality_observed_code",
        _aligned_array(
            state.get("station_quality_observed_codes", []), expected_len, dtype=np.int64
        ),
    )
    _maybe_add_column(
        out,
        "station_quality_tier_code",
        _aligned_array(state.get("station_quality_tier_codes", []), expected_len, dtype=np.int64),
    )
    if task_type == "regression":
        base_pred_loss_space = _concat_chunks(state["base_preds"])
        if base_pred_loss_space is not None:
            context_pred = _inverse_regression_transform(cfg, base_pred_loss_space)
            out["y_context_pred"] = context_pred
            out["y_context_pred_loss_space"] = np.asarray(base_pred_loss_space, dtype=np.float64)
            out["context_base_pred"] = context_pred
            out["context_base_pred_loss_space"] = out["y_context_pred_loss_space"]
            # Legacy aliases retained for old analysis notebooks.
            out["base_pred"] = context_pred
            out["base_pred_loss_space"] = out["y_context_pred_loss_space"]
        residual_pred_loss_space = _concat_chunks(state["residual_preds"])
        if residual_pred_loss_space is not None:
            residual_pred_loss_space = np.asarray(residual_pred_loss_space, dtype=np.float64)
            out["y_visual_refinement_loss_space"] = residual_pred_loss_space
            if "y_context_pred" in out.columns:
                out["y_visual_refinement"] = out["y_pred_sample"].to_numpy(
                    dtype=float, copy=False
                ) - out["y_context_pred"].to_numpy(dtype=float, copy=False)
            else:
                out["y_visual_refinement"] = residual_pred_loss_space
            out["sample_residual_pred_loss_space"] = out["y_visual_refinement_loss_space"]
            out["sample_residual_pred"] = out["y_visual_refinement"]
            out["residual_pred_loss_space"] = out["y_visual_refinement_loss_space"]
            out["residual_pred"] = out["y_visual_refinement"]
        elif "y_context_pred" in out.columns:
            out["y_visual_refinement"] = out["y_pred_sample"].to_numpy(
                dtype=float, copy=False
            ) - out["y_context_pred"].to_numpy(dtype=float, copy=False)
            out["sample_residual_pred"] = out["y_visual_refinement"]
            # Legacy aliases retained for old analysis notebooks.
        _maybe_add_column(out, "diag_group_target", state["group_targets"])
        _maybe_add_column(out, "diag_sample_residual_target", state["residual_targets"])
        _maybe_add_column(
            out, "diag_sample_residual_target_loss_space", state["residual_targets_loss_space"]
        )
        return out

    if task_type == "hurdle":
        if final_output_unit == "group":
            _maybe_add_column(out, "group_target", state["group_targets"])
            _maybe_add_column(out, "z_true", state["group_zero_targets"])
            _maybe_add_column(out, "z_prob", _concat_chunks(state["probs"], dtype=np.float64))
            _maybe_add_column(out, "pred_pos", _concat_chunks(state["preds_pos"], dtype=np.float64))
            _maybe_add_column(out, "group_pos_target_log", state["group_pos_target_logs"])
            _maybe_add_column(
                out,
                "final_zero_logit",
                _concat_chunks(state["hurdle_final_zero_logits"], dtype=np.float64),
            )
            _maybe_add_column(
                out, "final_pos", _concat_chunks(state["hurdle_final_pos"], dtype=np.float64)
            )
            return out
        out["sample_expected_pred"] = out["y_pred_sample"].to_numpy(dtype=float, copy=False)
        sample_nonzero_prob = _concat_chunks(state["probs"], dtype=np.float64)
        _maybe_add_column(out, "sample_nonzero_prob", sample_nonzero_prob)
        # Backward-compatible legacy alias. Despite the historical column name,
        # state["probs"] is the nonzero-class probability used by hurdle_metrics.
        _maybe_add_column(out, "sample_zero_prob", sample_nonzero_prob)
        _maybe_add_column(
            out, "sample_positive_pred", _concat_chunks(state["preds_pos"], dtype=np.float64)
        )
        _maybe_add_column(
            out,
            "y_context_zero_logit",
            _concat_chunks(state["hurdle_base_zero_logits"], dtype=np.float64),
        )
        _maybe_add_column(
            out,
            "y_context_pos_pred_loss_space",
            _concat_chunks(state["hurdle_base_pos_means"], dtype=np.float64),
        )
        if "y_context_pos_pred_loss_space" in out.columns:
            out["y_context_pos_pred"] = np.expm1(
                out["y_context_pos_pred_loss_space"].to_numpy(dtype=float, copy=False)
            ).clip(min=0.0)
        if "y_context_zero_logit" in out.columns and "y_context_pos_pred" in out.columns:
            out["y_context_pred"] = (
                1.0 / (1.0 + np.exp(-out["y_context_zero_logit"].to_numpy(dtype=float, copy=False)))
            ) * out["y_context_pos_pred"].to_numpy(dtype=float, copy=False)
            out["y_visual_refinement"] = out["y_pred_sample"].to_numpy(
                dtype=float, copy=False
            ) - out["y_context_pred"].to_numpy(dtype=float, copy=False)
        # legacy aliases
        if "y_context_zero_logit" in out.columns:
            out["context_base_zero_logit"] = out["y_context_zero_logit"]
        if "y_context_pos_pred_loss_space" in out.columns:
            out["context_base_pos_mean"] = out["y_context_pos_pred_loss_space"]
        _maybe_add_column(
            out,
            "final_zero_logit",
            _concat_chunks(state["hurdle_final_zero_logits"], dtype=np.float64),
        )
        _maybe_add_column(
            out, "final_pos", _concat_chunks(state["hurdle_final_pos"], dtype=np.float64)
        )
        return out

    base_probs = _concat_chunks(state["classification_base_probs"])
    final_probs = _concat_chunks(state["probs"])
    _maybe_add_column(
        out,
        "diag_group_target",
        np.asarray(state["group_targets"], dtype=np.float32) + 1.0
        if state["group_targets"]
        else None,
    )
    out["y_true_class"] = out["y_true_sample"].to_numpy(copy=False)
    out["y_pred_class"] = preds.astype(int) + 1
    if base_probs is not None:
        base_top2_idx = np.argsort(-base_probs, axis=1)[:, : min(2, base_probs.shape[1])]
        base_top2_prob = np.take_along_axis(base_probs, base_top2_idx, axis=1)
        out["y_context_pred_class"] = np.argmax(base_probs, axis=1).astype(int) + 1
        out["y_visual_refinement_class_delta"] = out["y_pred_class"].to_numpy(
            dtype=int, copy=False
        ) - out["y_context_pred_class"].to_numpy(dtype=int, copy=False)
        out["context_base_pred_class"] = out["y_context_pred_class"]
        out["context_base_top1_prob"] = np.max(base_probs, axis=1)
        out["context_base_top1_class_from_prob"] = base_top2_idx[:, 0].astype(int) + 1
        out["context_base_top1_prob_from_prob"] = base_top2_prob[:, 0]
        # Legacy aliases retained for old analysis notebooks.
        out["base_pred_class"] = out["context_base_pred_class"]
        out["base_top1_prob"] = out["context_base_top1_prob"]
        if base_top2_idx.shape[1] > 1:
            out["context_base_top2_class"] = base_top2_idx[:, 1].astype(int) + 1
            out["context_base_top2_prob"] = base_top2_prob[:, 1]
            out["base_top2_class"] = out["context_base_top2_class"]
            out["base_top2_prob"] = out["context_base_top2_prob"]
    out["final_pred_class"] = out["y_pred_class"]
    if final_probs is not None:
        final_top2_idx = np.argsort(-final_probs, axis=1)[:, : min(2, final_probs.shape[1])]
        final_top2_prob = np.take_along_axis(final_probs, final_top2_idx, axis=1)
        out["sample_confidence"] = np.max(final_probs, axis=1)
        out["final_top1_prob"] = out["sample_confidence"]
        out["final_top1_class_from_prob"] = final_top2_idx[:, 0].astype(int) + 1
        out["final_top1_prob_from_prob"] = final_top2_prob[:, 0]
        if final_top2_idx.shape[1] > 1:
            out["final_top2_class"] = final_top2_idx[:, 1].astype(int) + 1
            out["final_top2_prob"] = final_top2_prob[:, 1]
        for class_idx in range(final_probs.shape[1]):
            out[f"prob_class_{class_idx + 1}"] = final_probs[:, class_idx]
    return out


def _build_group_frame(
    cfg: Mapping[str, Any],
    state: Mapping[str, Any],
    preds: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    task_type = str(cfg["task_type"]).lower()
    runtime = build_supervision_runtime_view(cfg)
    final_output_unit = str(runtime["final_output_unit"])
    group_ids = (
        list(state["group_ids"]) if state["group_ids"] else [str(v) for v in state["sample_ids"]]
    )
    expected_len = int(len(group_ids))
    out = pd.DataFrame(
        {
            "group_id": group_ids,
            "plot_key": state["plot_keys"],
            "site_code": state["site_codes"],
            "obs_date": state["obs_dates"],
            "group_size": state["group_sizes"] if state["group_sizes"] else [1] * expected_len,
            "y_true": labels + 1 if task_type == "classification" else labels,
            "y_pred": preds + 1 if task_type == "classification" else preds,
        }
    )
    _maybe_add_column(
        out,
        "station_availability_code",
        _aligned_array(state.get("station_availability_codes", []), expected_len, dtype=np.int64),
    )
    _maybe_add_column(
        out,
        "station_quality_observed_code",
        _aligned_array(
            state.get("station_quality_observed_codes", []), expected_len, dtype=np.int64
        ),
    )
    _maybe_add_column(
        out,
        "station_quality_tier_code",
        _aligned_array(state.get("station_quality_tier_codes", []), expected_len, dtype=np.int64),
    )
    if task_type == "regression":
        base_group_pred = _aligned_array(_concat_chunks(state["base_group_preds"]), expected_len)
        base_pred = _aligned_array(_concat_chunks(state["base_preds"]), expected_len)
        if base_group_pred is not None:
            out["base_pred"] = _inverse_regression_transform(cfg, base_group_pred)
        elif base_pred is not None:
            out["base_pred"] = _inverse_regression_transform(cfg, base_pred)
        _maybe_add_column(
            out,
            "group_target",
            _aligned_array(state["group_targets"], expected_len, dtype=np.float64),
        )
        return out

    if task_type == "hurdle":
        if final_output_unit == "group":
            _maybe_add_column(
                out,
                "group_target",
                _aligned_array(state["group_targets"], expected_len, dtype=np.float64),
            )
            _maybe_add_column(
                out,
                "z_true",
                _aligned_array(state["group_zero_targets"], expected_len, dtype=np.float64),
            )
            _maybe_add_column(
                out,
                "z_prob",
                _aligned_array(
                    _concat_chunks(state["probs"], dtype=np.float64), expected_len, dtype=np.float64
                ),
            )
            _maybe_add_column(
                out,
                "pred_pos",
                _aligned_array(
                    _concat_chunks(state["preds_pos"], dtype=np.float64),
                    expected_len,
                    dtype=np.float64,
                ),
            )
            _maybe_add_column(
                out,
                "group_pos_target_log",
                _aligned_array(state["group_pos_target_logs"], expected_len, dtype=np.float64),
            )
            _maybe_add_column(
                out,
                "final_zero_logit",
                _aligned_array(
                    _concat_chunks(state["hurdle_final_zero_logits"], dtype=np.float64),
                    expected_len,
                    dtype=np.float64,
                ),
            )
            _maybe_add_column(
                out,
                "final_pos",
                _aligned_array(
                    _concat_chunks(state["hurdle_final_pos"], dtype=np.float64),
                    expected_len,
                    dtype=np.float64,
                ),
            )
            return out
        _maybe_add_column(
            out,
            "z_prob",
            _aligned_array(
                _concat_chunks(state["probs"], dtype=np.float64), expected_len, dtype=np.float64
            ),
        )
        _maybe_add_column(
            out,
            "pred_pos",
            _aligned_array(
                _concat_chunks(state["preds_pos"], dtype=np.float64), expected_len, dtype=np.float64
            ),
        )
        _maybe_add_column(
            out,
            "base_zero_logit",
            _aligned_array(
                _concat_chunks(state["hurdle_base_zero_logits"], dtype=np.float64),
                expected_len,
                dtype=np.float64,
            ),
        )
        _maybe_add_column(
            out,
            "base_pos_mean",
            _aligned_array(
                _concat_chunks(state["hurdle_base_pos_means"], dtype=np.float64),
                expected_len,
                dtype=np.float64,
            ),
        )
        _maybe_add_column(
            out,
            "final_zero_logit",
            _aligned_array(
                _concat_chunks(state["hurdle_final_zero_logits"], dtype=np.float64),
                expected_len,
                dtype=np.float64,
            ),
        )
        _maybe_add_column(
            out,
            "final_pos",
            _aligned_array(
                _concat_chunks(state["hurdle_final_pos"], dtype=np.float64),
                expected_len,
                dtype=np.float64,
            ),
        )
        return out

    base_probs = _aligned_array(_concat_chunks(state["classification_base_probs"]), expected_len)
    final_probs = _aligned_array(_concat_chunks(state["probs"]), expected_len)
    if base_probs is not None:
        out["base_pred_class"] = np.argmax(base_probs, axis=1).astype(int) + 1
        out["base_top1_prob"] = np.max(base_probs, axis=1)
    if final_probs is not None:
        out["final_pred_class"] = preds.astype(int) + 1
        out["final_top1_prob"] = np.max(final_probs, axis=1)
    return out


def _classification_metrics_for_frame(
    cfg: Mapping[str, Any], labels: np.ndarray, preds: np.ndarray
) -> Dict[str, Any]:
    labels_all = list(range(int(cfg.get("num_classes", 0)))) if cfg.get("num_classes") else None
    cls_cfg = (cfg.get("training", {}) or {}).get("classification", {}) or {}
    far_k_raw = cls_cfg.get("far_k", 2)
    try:
        far_k = max(int(far_k_raw), 1)
    except (TypeError, ValueError):
        far_k = 2
    return classification_metrics(
        labels.astype(np.int64), preds.astype(np.int64), labels_all=labels_all, far_k=far_k
    )


def _compute_sample_metrics(
    cfg: Mapping[str, Any],
    labels: np.ndarray,
    preds: np.ndarray,
    valid: np.ndarray,
    state: Mapping[str, Any],
    *,
    dump_dispersion: bool,
) -> Dict[str, Any]:
    task_type = str(cfg["task_type"]).lower()
    y_true = np.asarray(labels)[valid]
    y_pred = np.asarray(preds)[valid]
    if task_type == "regression":
        metrics = regression_metrics(y_true, y_pred)
        if dump_dispersion:
            metrics["extra"] = {"dispersion": regression_dispersion_metrics(y_true, y_pred)}
        metrics.update(_prefixed_metrics(metrics, "sample_"))
        return metrics
    if task_type == "hurdle":
        z_prob_all = _concat_chunks(state["probs"], dtype=np.float64)
        z_prob = z_prob_all[valid] if z_prob_all is not None else np.zeros_like(y_pred, dtype=float)
        z_true = (y_true > 0).astype(int)
        metrics = hurdle_metrics(y_true, y_pred, z_true, z_prob)
        if dump_dispersion:
            metrics["extra"] = {"dispersion": regression_dispersion_metrics(y_true, y_pred)}
        metrics["expected_r2"] = metrics.get("r2")
        metrics["expected_rmse"] = metrics.get("rmse")
        metrics["expected_mae"] = metrics.get("mae")
        metrics.update(_prefixed_metrics(metrics, "sample_"))
        return metrics
    metrics = _classification_metrics_for_frame(cfg, y_true, y_pred)
    metrics["f1"] = metrics.get("macro_f1_present")
    metrics.update(_prefixed_metrics(metrics, "sample_"))
    return metrics


def _compute_group_metrics_direct(
    cfg: Mapping[str, Any],
    frame: pd.DataFrame,
    *,
    dump_dispersion: bool,
) -> Dict[str, Any]:
    task_type = str(cfg["task_type"]).lower()
    runtime = build_supervision_runtime_view(cfg)
    final_output_unit = str(runtime["final_output_unit"])
    if frame.empty:
        return {}
    if task_type == "regression":
        y_true_all = frame["y_true"].to_numpy(dtype=float, copy=False)
        y_pred_all = frame["y_pred"].to_numpy(dtype=float, copy=False)
        valid = np.isfinite(y_true_all) & np.isfinite(y_pred_all)
        if not bool(valid.any()):
            return {}
        y_true = y_true_all[valid]
        y_pred = y_pred_all[valid]
        metrics = regression_metrics(y_true, y_pred)
        if dump_dispersion:
            metrics["extra"] = {"dispersion": regression_dispersion_metrics(y_true, y_pred)}
        metrics.update(_prefixed_metrics(metrics, "group_"))
        return metrics
    if task_type == "hurdle":
        expected_true_all = frame["y_true"].to_numpy(dtype=float, copy=False)
        expected_pred_all = frame["y_pred"].to_numpy(dtype=float, copy=False)
        valid = np.isfinite(expected_true_all) & np.isfinite(expected_pred_all)
        if not bool(valid.any()):
            return {}
        expected_true = expected_true_all[valid]
        expected_pred = expected_pred_all[valid]
        z_true_all = (
            frame["z_true"].to_numpy(dtype=float, copy=False)
            if "z_true" in frame.columns
            else (expected_true_all > 0.0).astype(float)
        )
        z_prob_all = (
            frame["z_prob"].to_numpy(dtype=float, copy=False)
            if "z_prob" in frame.columns
            else np.where(expected_pred_all > 0.0, 1.0, 0.0)
        )
        hurdle = hurdle_metrics(
            expected_true,
            expected_pred,
            z_true_all[valid].astype(int),
            z_prob_all[valid],
        )
        z_pred = (z_prob_all[valid] >= 0.5).astype(int)
        metrics = {
            "r2": hurdle.get("r2"),
            "rmse": hurdle.get("rmse"),
            "mae": hurdle.get("mae"),
            "expected_r2": hurdle.get("r2"),
            "expected_rmse": hurdle.get("rmse"),
            "expected_mae": hurdle.get("mae"),
            "f1": hurdle.get("f1"),
            "auc": hurdle.get("auc"),
            "acc": float(np.mean(z_pred == z_true_all[valid].astype(int)))
            if len(z_pred) > 0
            else float("nan"),
        }
        if dump_dispersion:
            metrics["extra"] = {
                "dispersion": regression_dispersion_metrics(expected_true, expected_pred)
            }
        metrics.update(_prefixed_metrics(metrics, "group_"))
        return metrics
    y_true = frame["y_true"].to_numpy(dtype=np.int64, copy=False) - 1
    y_pred = frame["y_pred"].to_numpy(dtype=np.int64, copy=False) - 1
    metrics = _classification_metrics_for_frame(cfg, y_true, y_pred)
    metrics["f1"] = metrics.get("macro_f1_present")
    metrics.update(_prefixed_metrics(metrics, "group_"))
    return metrics


def finalize_predictions(
    cfg: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    split_name: str,
    save_dir: Optional[Path] = None,
    dump_dispersion: bool = True,
) -> Dict[str, Any]:
    task_type = str(cfg["task_type"]).lower()
    preds = _concat_chunks(state["preds"])
    labels = _concat_chunks(state["labels"])
    masks = _concat_chunks(state["masks"])
    if preds is None or labels is None or masks is None:
        raise ValueError("Prediction state is empty; finalize_predictions cannot run.")

    valid = masks.astype(bool)
    output_unit = resolve_mixed_metric_view(dict(cfg))
    if output_unit == "sample":
        frame = _build_sample_frame(cfg, state, preds, labels)
        metrics = _compute_sample_metrics(
            cfg, labels, preds, valid, state, dump_dispersion=dump_dispersion
        )
    elif output_unit == "group":
        frame = _build_group_frame(cfg, state, preds, labels)
        metrics = _compute_group_metrics_direct(cfg, frame, dump_dispersion=dump_dispersion)
    else:
        raise ValueError(f"Unsupported primary output unit: {output_unit}")

    primary_metric_name = resolve_primary_val_metric_key(dict(cfg))
    primary_metric_value = metric_value_from_key(metrics, primary_metric_name, task_type=task_type)
    metrics["primary_view"] = output_unit
    metrics["primary_metric_name"] = primary_metric_name
    metrics["primary_metric_value"] = primary_metric_value
    metrics["views"] = {output_unit: {k: v for k, v in metrics.items() if k != "views"}}

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        eval_cfg = cfg.get("eval", {}) or {}
        export_frame = _frame_with_valid_y_true(frame)
        if output_unit == "sample":
            if bool(eval_cfg.get("save_sample_predictions", True)):
                sample_path = save_dir / f"{split_name}_predictions_sample.csv"
                export_frame.to_csv(sample_path, index=False)
        else:
            if bool(eval_cfg.get("save_group_predictions", True)):
                group_path = save_dir / f"{split_name}_predictions_group.csv"
                export_frame.to_csv(group_path, index=False)

        if task_type == "classification":
            labels_full = list(range(1, int(cfg["num_classes"]) + 1))
            cm_df = confusion_matrix_df(
                frame["y_true"].to_numpy(dtype=np.int64, copy=False),
                frame["y_pred"].to_numpy(dtype=np.int64, copy=False),
                labels_full,
            )
            cm_path = save_dir / f"confusion_matrix_{split_name}.csv"
            cm_df.to_csv(cm_path, index=True)

        save_eval_plots(
            task_type,
            frame["y_true"].to_numpy(copy=False),
            frame["y_pred"].to_numpy(copy=False),
            np.ones(len(frame), dtype=bool),
            split_name,
            save_dir,
        )

    raw_payload = {
        "labels": labels,
        "preds": preds,
        "masks": masks,
        "probs": _concat_chunks(state["probs"]),
        "preds_pos": _concat_chunks(state["preds_pos"]),
        "prediction_frame": frame,
        "output_unit": output_unit,
        "sample_frame": frame if output_unit == "sample" else None,
        "group_frame": frame if output_unit == "group" else None,
    }
    return {
        "metrics": metrics,
        "preds_valid": preds[valid],
        "raw": raw_payload,
    }
