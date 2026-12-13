"""Evaluation entrypoint for strong multimodal model."""

import argparse
import copy
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .constants import DEFAULT_CSV_PATH
from .data.load_csv import load_csv
from .data.feature_build import build_features
from .data.sequence_dataset import RiceSequenceDataset
from .data.preprocess import Preprocessor
from .data.station_index import StationImageIndex
from .models.ricerolenet import RiceRoleNet
from .train import (
    STRUCTURED_DIAG_LOG_KEYS,
    STRUCTURED_LOSS_LOG_KEYS,
    _apply_performance_runtime,
    _autocast_context,
    _build_loader_common_kwargs,
    _build_single_batch_summary,
    _configure_model_performance,
    _compute_class_weights,
    _compute_loss,
    _finalize_structured_meter,
    _format_console_metric_summary,
    _format_float,
    _format_structured_summary_line,
    _init_structured_meter,
    _resolve_performance_runtime,
    _resolve_loader_runtime,
    _sync_sat_tab_model_dims_from_preprocessor,
    _update_structured_meter,
)
from .utils.io import load_yaml, load_json, save_json
from .utils.logging import setup_logger
from .utils.mixed_eval import (
    accumulate_prediction_state,
    collect_predictions as collect_shared_predictions,
    finalize_predictions,
    init_prediction_state,
)
from .utils.paths import project_root
from .utils.splits import (
    apply_group_base_view,
    collapse_df_by_sample_unit,
    create_or_load_balanced_split_manifest,
    create_or_load_split_manifest,
)
from .utils.group_batching import (
    GroupCoherentBatchSampler,
    validate_group_complete_batch,
)
from .utils.supervision import (
    build_supervision_runtime_view,
    normalize_supervision_cfg,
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


def _trim_station_domain_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            str(key): _trim_station_domain_payload(value)
            for key, value in payload.items()
            if str(key) != "details"
        }
    if isinstance(payload, list):
        return [_trim_station_domain_payload(item) for item in payload]
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description="RiceRoleNet eval")
    parser.add_argument("--run_dir", required=True, help="run directory")
    parser.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="eval split"
    )
    parser.add_argument("--csv_path", default=None, help="override CSV path")
    parser.add_argument(
        "--ckpt", default="best", choices=["best", "last"], help="select checkpoint"
    )
    return parser.parse_args()


def _resolve_modalities(cfg: Dict[str, Any]) -> Dict[str, bool]:
    return normalize_modalities(cfg.get("modalities", {}))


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


def _load_manifest(
    df: pd.DataFrame, cfg: Dict[str, Any], run_dir: Path, logger=None
) -> Dict[str, Any]:
    manifest_path = run_dir / "split_manifest.json"
    if manifest_path.exists():
        return load_json(manifest_path)
    eval_cfg = cfg.get("eval", {}) or {}
    strict_manifest = bool(eval_cfg.get("strict_manifest", True))
    if strict_manifest:
        raise ValueError(
            f"[Eval] split_manifest.json 不存在：{manifest_path}。"
            "请提供正确的 run_dir 或先训练生成 manifest。"
        )
    if logger is not None:
        logger.warning(
            "[Eval][UNSAFE] split_manifest 缺失，评估期将重新切分数据（可能引入口径漂移）。"
        )
    else:
        _log_optional(logger, "warning", "[Eval][UNSAFE] split_manifest ????????????????????????")
    split_cfg = cfg["split"]
    split_strategy = str(split_cfg.get("strategy", "group_shuffle")).lower()
    if split_strategy == "balanced":
        balanced_cfg = split_cfg.get("balanced", {})
        stratify_cfg = dict(balanced_cfg)
        stratify_cfg["task_type"] = cfg.get("task_type")
        stratify_cfg["label_col"] = cfg.get("label_col")
        split_path = run_dir / "split_manifest.json"
        return create_or_load_balanced_split_manifest(df, split_cfg, split_path, stratify_cfg)
    split_path = run_dir / "split_manifest.json"
    return create_or_load_split_manifest(df, split_cfg, split_path)


def _split_df(df: pd.DataFrame, manifest: Dict[str, Any]):
    train_df = df[df["sample_id"].isin(manifest["train_ids"])].copy()
    val_df = df[df["sample_id"].isin(manifest["val_ids"])].copy()
    test_df = df[df["sample_id"].isin(manifest["test_ids"])].copy()
    return train_df, val_df, test_df


def _print_model_summary(cfg: Dict[str, Any], model: RiceRoleNet, logger) -> None:
    """打印评估期关键口径信息（用于复现对照）。"""
    img_bb = model.image_backbone
    st_bb = model.station_backbone
    base_aux_cfg = (cfg.get("training", {}) or {}).get("base_aux", {}) or {}
    logger.info(
        "[eval] Image backbone: "
        f"name={getattr(img_bb, 'name', 'unknown')} "
        f"pretrained_loaded={getattr(img_bb, 'pretrained_loaded', False)} "
        f"freeze_effective={getattr(img_bb, 'freeze', False)}"
    )
    logger.info(
        "[eval] Station backbone: "
        f"name={getattr(st_bb, 'name', 'unknown')} "
        f"pretrained_loaded={getattr(st_bb, 'pretrained_loaded', False)} "
        f"freeze_effective={getattr(st_bb, 'freeze', False)}"
    )
    logger.info(
        "[eval] View: "
        f"encoding={getattr(model, 'view_encoding', 'none')} "
        f"pooling={getattr(model, 'view_pooling', 'mean')} "
        f"angles={getattr(model, 'view_angles_deg', [])} "
        f"source={getattr(model, 'view_angles_source', 'path_cols')}"
    )
    logger.info(
        "[eval] Forward: "
        f"mode={getattr(model, 'forward_mode', 'structured_base_residual')} "
        f"legacy_forward_enabled={getattr(model, 'legacy_forward_enabled', False)} "
        f"base_aux_enabled={bool(base_aux_cfg.get('enabled', False))}"
    )
    branch_plan = getattr(model, "structured_branch_plan", {}) or {}
    logger.info(
        "[eval] Structured path: primary_predictor=%s branch_roles=%s",
        branch_plan.get("primary_predictor", "satellite"),
        branch_plan.get("branch_roles", {}),
    )
    logger.info(
        "[eval] Structured path: prediction_form=%s station_provider_channels=%s",
        branch_plan.get("prediction_form", "pred = active_head(exec_context)"),
        branch_plan.get("station_provider_channels", {}),
    )
    logger.info(
        "[eval] Residual: "
        f"mode={getattr(model, 'resid_scale_mode', 'none')} "
        f"init={getattr(model, 'resid_scale_init', 0.0)} "
        f"max={getattr(model, 'resid_scale_max', 0.0)} "
        f"head={getattr(model, 'resid_head_type', 'linear')} "
        f"prenorm={getattr(model, 'resid_prenorm_enabled', False)}"
    )


def _build_loader(
    cfg: Dict[str, Any],
    df: pd.DataFrame,
    split: str,
    manifest: Dict[str, Any],
    *,
    run_dir: Path,
    logger=None,
) -> Tuple[DataLoader, Optional[Dict[str, Any]]]:
    model_cfg = cfg["model"]
    image_cfg = dict(model_cfg.get("image", {}))
    modalities = _resolve_modalities(cfg)
    use_images = bool(model_cfg.get("enable_images", True)) and modalities.get("image", True)
    if not use_images:
        image_cfg["path_cols"] = []
        image_cfg["missing_cols"] = []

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
            "[StationDomain][eval] mode=%s csv=%s raw(train/val/test)=%d/%d/%d "
            "kept(train/val/test)=%d/%d/%d excluded(train/val/test)=%d/%d/%d",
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
            "[StationDomain][eval][GOnlyHardExclude] csv=%s raw(train/val/test)=%d/%d/%d "
            "kept(train/val/test)=%d/%d/%d excluded(train/val/test)=%d/%d/%d",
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
    sample_unit = supervision_view["display_sample_unit"]
    base_input_unit = str(supervision_view["base_input_unit"] or "sample")
    final_output_unit = str(supervision_view["final_output_unit"])
    has_base = bool(supervision_view["has_base"])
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
    _log_optional(
        logger,
        "info",
        "[EvalProtocol] dataset_unit=%s base_input_unit=%s final_output_unit=%s framework=%s group_unit=%s(context key, not final group prediction) raw_rows(train/val/test)=%d/%d/%d effective_units(train/val/test)=%d/%d/%d",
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
    if split == "train":
        split_df = train_df
        split_unit_meta = train_unit_meta
    elif split == "val":
        split_df = val_df
        split_unit_meta = val_unit_meta
    else:
        split_df = test_df
        split_unit_meta = test_unit_meta

    sat_cfg = cfg.get("satellite", {}) or {}
    tab_cfg = sat_cfg.get("tabular", {}) or {}
    sat_tab_preprocessor = None
    if modalities.get("satellite", True):
        stats_path = tab_cfg.get("preprocess_stats_path")
        stats_path_resolved = None
        if stats_path:
            stats_path_resolved = _resolve_data_path(str(stats_path), cfg["csv_path"])
        else:
            candidate = run_dir / "artifacts" / "sat_tab_preprocess.json"
            if candidate.exists():
                stats_path_resolved = candidate
        if stats_path_resolved is None or not Path(stats_path_resolved).exists():
            raise FileNotFoundError(
                "[SatTab] Missing sat_tab_preprocess stats. "
                "Please provide satellite.tabular.preprocess_stats_path or valid run_dir."
            )
        stats = load_json(stats_path_resolved)
        sat_tab_preprocessor = Preprocessor.from_stats(stats)

        numeric_cols = list(tab_cfg.get("numeric_cols") or [])
        categorical_cols = list(tab_cfg.get("categorical_cols") or [])
        num_dim = len(numeric_cols) + len(sat_tab_preprocessor.missing_indicator_cols)
        cat_dim = len(categorical_cols)
        cat_cardinalities = [len(sat_tab_preprocessor.cat_maps[c]) for c in categorical_cols]
        tab_cfg["num_dim"] = int(tab_cfg.get("num_dim", num_dim))
        tab_cfg["cat_dim"] = int(tab_cfg.get("cat_dim", cat_dim))
        tab_cfg["cat_cardinalities"] = tab_cfg.get("cat_cardinalities", cat_cardinalities)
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
    station_prior_stats = None
    if modalities["station"]:
        station_root = station_cfg.get("root")
        if station_root:
            station_index = StationImageIndex(_resolve_data_path(station_root, cfg["csv_path"]))
        station_prior_cfg = station_cfg.get("temporal_prior", {}) or {}
        station_prior_stats_path = station_prior_cfg.get("preprocess_stats_path")
        stats_path_resolved = None
        if station_prior_stats_path:
            candidate = _resolve_data_path(str(station_prior_stats_path), cfg["csv_path"])
            if Path(candidate).exists():
                stats_path_resolved = candidate
            else:
                if logger is not None:
                    logger.warning(
                        "[StationPrior][warn] configured preprocess_stats_path not found, fallback to split-fitted stats: %s",
                        candidate,
                    )
                else:
                    _log_optional(
                        logger,
                        "warning",
                        "[StationPrior][warn] configured preprocess_stats_path not found, fallback to split-fitted stats: %s",
                        candidate,
                    )
        else:
            candidate = run_dir / "artifacts" / "station_prior_preprocess.json"
            if candidate.exists():
                stats_path_resolved = candidate
        if stats_path_resolved is not None and Path(stats_path_resolved).exists():
            station_prior_stats = load_json(stats_path_resolved)

    dataset_cfg = build_supervision_runtime_view(cfg, logger=logger)["dataset_cfg"]

    dataset = RiceSequenceDataset(
        split_df,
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
    dataset.sample_unit_meta = dict(split_unit_meta)
    training_cfg = cfg.get("training", {}) or {}
    eval_loader_runtime = _resolve_loader_runtime(training_cfg, for_eval=True)
    eval_loader_common_kwargs = _build_loader_common_kwargs(
        num_workers=int(eval_loader_runtime["num_workers"]),
        pin_memory=bool(eval_loader_runtime["pin_memory"]),
        persistent_workers=bool(eval_loader_runtime["persistent_workers"]),
        prefetch_factor=eval_loader_runtime["prefetch_factor"],
        base_seed=int(cfg.get("seed", 42)),
    )
    batch_size = int(training_cfg["batch_size"])
    group_coherent_base_mode = bool(
        has_base and base_input_unit == "group" and final_output_unit == "sample"
    )
    if group_coherent_base_mode:
        batch_sampler = GroupCoherentBatchSampler(
            dataset.group_ids,
            batch_size=batch_size,
            shuffle=False,
            seed=int(cfg.get("seed", 42)),
            drop_last=False,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            **eval_loader_common_kwargs,
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            **eval_loader_common_kwargs,
        )
    return loader, domain_filter_summary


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
                    sat_tab_num=sat_tab_num.to(device) if sat_tab_num is not None else None,
                    sat_tab_cat=sat_tab_cat.to(device) if sat_tab_cat is not None else None,
                    sat_present=sat_present.to(device) if sat_present is not None else None,
                    station_images=batch["station_images"].to(device),
                    station_delta_days=batch["station_delta_days"].to(device),
                    station_mask=batch["station_mask"].to(device),
                    station_hour=batch["station_hour"].to(device),
                    station_prior_num=station_prior_num.to(device)
                    if station_prior_num is not None
                    else None,
                    station_prior_site_code=station_prior_site_code.to(device)
                    if station_prior_site_code is not None
                    else None,
                    station_quality_tier=station_quality_tier.to(device)
                    if station_quality_tier is not None
                    else None,
                    station_availability_code=station_availability_code.to(device)
                    if station_availability_code is not None
                    else None,
                    station_quality_observed_code=station_quality_observed_code.to(device)
                    if station_quality_observed_code is not None
                    else None,
                    station_recent_days_30=station_recent_days.to(device)
                    if station_recent_days is not None
                    else None,
                    station_last_delta_30=station_last_delta.to(device)
                    if station_last_delta is not None
                    else None,
                    station_observed_mask=station_observed_mask.to(device)
                    if station_observed_mask is not None
                    else None,
                    images=batch["images"].to(device),
                    img_mask=batch["img_mask"].to(device),
                    base_group_index=batch["base_group_index"].to(device),
                )
                assert_outputs_contract(role_contract, outputs)
                if compute_loss:
                    loss = _compute_loss(cfg, outputs, batch, device, class_weights)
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

    return metrics


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    logger = setup_logger(
        run_dir / "console.log",
        name=f"ricerolenet.eval.{run_dir.name}.{args.split}",
    )

    cfg_path = run_dir / "resolved_config.yaml"
    if not cfg_path.exists():
        legacy_cfg_path = run_dir / "config_resolved.yaml"
        if legacy_cfg_path.exists():
            cfg_path = legacy_cfg_path
        else:
            raise FileNotFoundError(f"Missing resolved_config.yaml in {run_dir}")
    cfg = normalize_supervision_cfg(load_yaml(cfg_path), logger=logger)
    logger.info("[eval] Loaded config: %s", cfg_path)

    if args.csv_path:
        cfg["csv_path"] = args.csv_path
    if not cfg.get("csv_path"):
        cfg["csv_path"] = DEFAULT_CSV_PATH
    station_role_contract = attach_station_role(cfg)

    df = load_csv(cfg["csv_path"])
    modalities = _resolve_modalities(cfg)
    model_cfg = cfg["model"]
    image_cfg = dict(model_cfg.get("image", {}))
    use_images = bool(model_cfg.get("enable_images", True)) and modalities.get("image", True)
    if not use_images:
        image_cfg["path_cols"] = []
        image_cfg["missing_cols"] = []
    # Use the same feature construction order as training.
    df = build_features(
        df,
        image_cfg.get("path_cols", []),
        image_cfg.get("missing_cols", []),
        cfg["csv_path"],
    )
    manifest = _load_manifest(df, cfg, run_dir, logger=logger)
    loader, domain_filter_summary = _build_loader(
        cfg, df, args.split, manifest, run_dir=run_dir, logger=logger
    )
    loader_unit_meta = getattr(loader.dataset, "sample_unit_meta", {}) or {}
    supervision_mode = supervision_framework(cfg)
    dataset_unit_mode = (
        str(loader_unit_meta.get("sample_unit", resolve_effective_loader_unit(cfg))).strip().lower()
    )
    logger.info(
        "[eval] dataset_unit=%s supervision_framework=%s split=%s raw_rows=%s effective_units=%d",
        dataset_unit_mode,
        supervision_mode,
        args.split,
        loader_unit_meta.get("raw_rows"),
        len(loader.dataset),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    performance_runtime = _resolve_performance_runtime(cfg, device=device)
    _apply_performance_runtime(performance_runtime)
    sat_tab_preprocessor = getattr(loader.dataset, "sat_tab_preprocessor", None)
    _sync_sat_tab_model_dims_from_preprocessor(cfg, sat_tab_preprocessor)
    # The checkpoint already contains both image encoders.
    for branch in ("image", "station"):
        cfg["model"][branch].update(pretrained=False, pretrained_required=False)
    model = RiceRoleNet(cfg).to(device)
    assert_model_contract(station_role_contract, model)
    _configure_model_performance(model, performance_runtime)
    _print_model_summary(cfg, model, logger)
    logger.info(
        "[eval] StationRole: mode=%s station_enabled=%s station_context_enabled=%s station_direct_prediction_allowed=%s",
        station_role_contract.mode,
        station_role_contract.station_enabled,
        station_role_contract.station_context_enabled,
        station_role_contract.station_direct_prediction_allowed,
    )

    present = getattr(loader.dataset, "sat_present_array", None)
    if present is not None:
        ratio = float(np.mean(present > 0))
        logger.info("[SatTab] %s sat_present_ratio=%.4f", args.split, ratio)

    ckpt_path = run_dir / "checkpoints" / ("best.pt" if args.ckpt == "best" else "last.pt")
    if not ckpt_path.exists():
        ckpt_path = run_dir / "checkpoints" / "best.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state["model"])
    except RuntimeError as exc:
        incompatible = model.load_state_dict(state["model"], strict=False)
        logger.warning("load_state_dict(strict=True) failed: %s", exc)
        logger.warning("missing_keys=%s", incompatible.missing_keys)
        logger.warning("unexpected_keys=%s", incompatible.unexpected_keys)

    class_weights = None
    if cfg["task_type"] == "classification":
        cls_cfg = (cfg.get("training", {}) or {}).get("classification", {}) or {}
        class_weights = _compute_class_weights(
            loader.dataset,
            int(cfg["num_classes"]),
            device,
            mode=str(cls_cfg.get("class_weighting", "inv_freq")),
            effective_num_beta=float(cls_cfg.get("effective_num_beta", 0.999)),
        )

    pred_dir = run_dir / "predictions"
    metrics = _evaluate(
        cfg,
        model,
        loader,
        device,
        args.split,
        save_dir=pred_dir,
        compute_loss=True,
        class_weights=class_weights,
        performance_runtime=performance_runtime,
    )
    extra = metrics.get("extra", {}) or {}
    loss_breakdown = extra.get("loss_breakdown", {}) or {}
    structured_monitoring = extra.get("structured_monitoring", {}) or {}
    logger.info(
        "[eval][loss] %s", _format_structured_summary_line(loss_breakdown, STRUCTURED_LOSS_LOG_KEYS)
    )
    logger.info(
        "[eval][diag] %s",
        _format_structured_summary_line(structured_monitoring, STRUCTURED_DIAG_LOG_KEYS),
    )
    logger.info("[eval][metrics] %s", metrics)
    logger.info(
        "[EvalSummary] split=%s ckpt=%s loss=%s %s",
        args.split,
        args.ckpt,
        _format_float(loss_breakdown.get("loss_total"), default="n/a"),
        _format_console_metric_summary(cfg.get("task_type", ""), metrics),
    )
    # 评估指标落盘（便于复现与对比）
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = {
        "split": args.split,
        "ckpt": args.ckpt,
        "metrics": metrics,
    }
    if isinstance(domain_filter_summary, dict):
        split_summary = (domain_filter_summary.get("splits", {}) or {}).get(args.split, {})
        metrics_out["station_domain"] = {
            "mode": domain_filter_summary.get("mode"),
            "csv_path": domain_filter_summary.get("csv_path"),
            "split_summary": _trim_station_domain_payload(split_summary),
        }
    metrics_path = logs_dir / f"metrics_eval_{args.split}.json"
    save_json(metrics_path, metrics_out)
    pred_metrics_path = pred_dir / f"{args.split}_metrics.json"
    save_json(pred_metrics_path, metrics_out)
    if isinstance(domain_filter_summary, dict):
        domain_filter_path = run_dir / f"domain_filter_{args.split}.json"
        save_json(domain_filter_path, domain_filter_summary)
        logger.info("[EvalArtifacts] station_domain=%s", domain_filter_path)
    logger.info("[EvalArtifacts] saved_metrics=%s", metrics_path)
    logger.info("[EvalArtifacts] prediction_metrics=%s", pred_metrics_path)


if __name__ == "__main__":
    main()
