"""层次化多模态序列数据集。

本次重构与 station 分支相关的保留输出：
- `station_id` 继续按 `plot_key` / 子目录名对齐。
- `station_hour` 继续作为数据集输出保留，便于后续实验使用。
"""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from .preprocess import Preprocessor
from .station_index import StationImageIndex
from ..utils.classification_labels import (
    reduce_group_class_label as _shared_reduce_group_class_label,
    validate_classification_label_series,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class _RandomGamma:
    def __init__(self, gamma_range: Tuple[float, float], p: float = 1.0) -> None:
        self.gamma_min = float(gamma_range[0])
        self.gamma_max = float(gamma_range[1])
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        gamma_min = min(self.gamma_min, self.gamma_max)
        gamma_max = max(self.gamma_min, self.gamma_max)
        gamma = random.uniform(gamma_min, gamma_max)
        return TF.adjust_gamma(img, gamma=gamma)


def _resolve_color_jitter_cfg(cfg: Any) -> Optional[Dict[str, float]]:
    """把 ColorJitter 配置解析成标准字典格式。"""
    if not cfg:
        return None
    if isinstance(cfg, dict):
        return {
            "brightness": float(cfg.get("brightness", 0.0)),
            "contrast": float(cfg.get("contrast", 0.0)),
            "saturation": float(cfg.get("saturation", 0.0)),
            "hue": float(cfg.get("hue", 0.0)),
        }
    values = list(cfg)
    while len(values) < 4:
        values.append(0.0)
    return {
        "brightness": float(values[0]),
        "contrast": float(values[1]),
        "saturation": float(values[2]),
        "hue": float(values[3]),
    }


class StationHourAwareAugment:
    """站点图像增强：先做几何扰动，再按 hour 做颜色增强。"""

    def __init__(
        self,
        *,
        img_size: int,
        geom_transform: Optional[T.Compose],
        color_jitter_cfg: Optional[Dict[str, float]],
        hour_aware_cfg: Dict[str, Any],
        extra_cfg: Dict[str, Any],
    ) -> None:
        self.img_size = int(img_size)
        self.geom_transform = geom_transform
        self.color_jitter_cfg = color_jitter_cfg or None

        self.hour_aware_enabled = bool(hour_aware_cfg.get("enabled", False))
        self.hour_bins = list(hour_aware_cfg.get("hour_bins", []))
        self.jitter_scale = list(hour_aware_cfg.get("jitter_scale", []))
        self.min_scale = hour_aware_cfg.get("min_scale")
        self.max_scale = hour_aware_cfg.get("max_scale")
        if self.hour_aware_enabled:
            valid = (
                isinstance(self.hour_bins, list)
                and isinstance(self.jitter_scale, list)
                and len(self.hour_bins) >= 2
                and len(self.jitter_scale) == len(self.hour_bins) - 1
            )
            if not valid:
                print("[StationAug] WARNING: hour_aware_color 配置无效，已回退到普通 color_jitter")
                self.hour_aware_enabled = False

        self.gamma_range = None
        gamma_cfg = extra_cfg.get("gamma")
        if gamma_cfg:
            if isinstance(gamma_cfg, (list, tuple)) and len(gamma_cfg) >= 2:
                self.gamma_range = (float(gamma_cfg[0]), float(gamma_cfg[1]))
            else:
                gamma_val = float(gamma_cfg)
                self.gamma_range = (gamma_val, gamma_val)
        self.gamma_p = float(extra_cfg.get("gamma_p", 0.0))
        self.autocontrast_p = float(extra_cfg.get("autocontrast_p", 0.0))
        self.equalize_p = float(extra_cfg.get("equalize_p", 0.0))
        self.sharpness_p = float(extra_cfg.get("sharpness_p", 0.0))
        self.sharpness_factor = float(extra_cfg.get("sharpness_factor", 1.0))
        self.grayscale_p = float(extra_cfg.get("grayscale_p", 0.0))

    @staticmethod
    def _clamp_prob(value: float) -> float:
        return float(min(max(value, 0.0), 1.0))

    def _hour_scale(self, hour: int) -> float:
        if not self.hour_aware_enabled or hour is None or hour < 0:
            return 1.0
        for idx in range(len(self.hour_bins) - 1):
            start = int(self.hour_bins[idx])
            end = int(self.hour_bins[idx + 1])
            if start <= hour < end:
                scale = float(self.jitter_scale[idx])
                if self.min_scale is not None:
                    scale = max(scale, float(self.min_scale))
                if self.max_scale is not None:
                    scale = min(scale, float(self.max_scale))
                return float(scale)
        return 1.0

    @staticmethod
    def _apply_color_jitter(
        img: Image.Image,
        *,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float,
    ) -> Image.Image:
        ops = []
        if brightness > 0:
            ops.append(("brightness", float(brightness)))
        if contrast > 0:
            ops.append(("contrast", float(contrast)))
        if saturation > 0:
            ops.append(("saturation", float(saturation)))
        if hue > 0:
            ops.append(("hue", float(hue)))
        if not ops:
            return img
        random.shuffle(ops)
        for name, mag in ops:
            if name == "brightness":
                factor = random.uniform(max(0.0, 1.0 - mag), 1.0 + mag)
                img = TF.adjust_brightness(img, factor)
            elif name == "contrast":
                factor = random.uniform(max(0.0, 1.0 - mag), 1.0 + mag)
                img = TF.adjust_contrast(img, factor)
            elif name == "saturation":
                factor = random.uniform(max(0.0, 1.0 - mag), 1.0 + mag)
                img = TF.adjust_saturation(img, factor)
            else:
                hue_mag = min(mag, 0.5)
                factor = random.uniform(-hue_mag, hue_mag)
                img = TF.adjust_hue(img, factor)
        return img

    def __call__(self, img: Image.Image, hour: int) -> Image.Image:
        # 先做几何增强，再做 hour-aware 颜色增强。
        if self.geom_transform is not None:
            img = self.geom_transform(img)
        elif img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)

        hour_scale = self._hour_scale(int(hour) if hour is not None else -1)

        if self.color_jitter_cfg:
            jitter_cfg = dict(self.color_jitter_cfg)
            jitter_cfg["brightness"] *= hour_scale
            jitter_cfg["contrast"] *= hour_scale
            jitter_cfg["saturation"] *= hour_scale
            jitter_cfg["hue"] *= hour_scale
            img = self._apply_color_jitter(
                img,
                brightness=jitter_cfg.get("brightness", 0.0),
                contrast=jitter_cfg.get("contrast", 0.0),
                saturation=jitter_cfg.get("saturation", 0.0),
                hue=jitter_cfg.get("hue", 0.0),
            )

        if self.gamma_range and self.gamma_p > 0:
            p = self._clamp_prob(self.gamma_p * hour_scale)
            if random.random() < p:
                gmin, gmax = self.gamma_range
                gmin = 1.0 + (gmin - 1.0) * hour_scale
                gmax = 1.0 + (gmax - 1.0) * hour_scale
                g_low = max(min(gmin, gmax), 0.1)
                g_high = max(max(gmin, gmax), 0.1)
                gamma = random.uniform(g_low, g_high)
                img = TF.adjust_gamma(img, gamma=gamma)

        if self.autocontrast_p > 0 and random.random() < self._clamp_prob(
            self.autocontrast_p * hour_scale
        ):
            img = TF.autocontrast(img)
        if self.equalize_p > 0 and random.random() < self._clamp_prob(self.equalize_p * hour_scale):
            img = TF.equalize(img)
        if self.sharpness_p > 0 and random.random() < self._clamp_prob(
            self.sharpness_p * hour_scale
        ):
            factor = 1.0 + (self.sharpness_factor - 1.0) * hour_scale
            img = TF.adjust_sharpness(img, sharpness_factor=max(factor, 0.1))
        if self.grayscale_p > 0 and random.random() < self._clamp_prob(
            self.grayscale_p * hour_scale
        ):
            img = TF.rgb_to_grayscale(img, num_output_channels=3)
        return img


def _parse_missing_flag(value) -> bool:
    if value is None or pd.isna(value):
        return True
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "nan", "none"):
            return True
        if text in ("0", "false", "no", "n"):
            return False
        if text in ("1", "true", "yes", "y"):
            return True
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        return True


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) != 0.0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return bool(default)


def _reduce_group_class_label(series: pd.Series) -> Tuple[float, bool]:
    """按组聚合 classification 标签。

    规则：
    - 只统计有效标签；
    - 先取出现次数最多的类别；
    - 若众数并列，取类别值更大的那个。

    显式实现 tie-break，避免依赖 pandas `mode()` 的默认返回顺序。
    对有序生育期标签，平票取更大类别也更符合阶段向前推进的业务偏好。
    """
    return _shared_reduce_group_class_label(series)


class RiceSequenceDataset(Dataset):
    """返回 sample-level 监督样本及其 plot-date context。

    plot-date/group 仅用于 satellite/station context 索引、split 防泄漏和
    optional diagnostic aggregation；不是正式 final group-level prediction。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        task_cfg: Dict,
        image_cfg: Dict,
        csv_path: str,
        rep_weighting: str,
        is_train: bool,
        modalities: Dict[str, bool],
        satellite_cfg: Dict,
        station_cfg: Dict,
        station_index: Optional[StationImageIndex],
        sat_tab_preprocessor: Optional[Preprocessor] = None,
        station_prior_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.df = df.copy()
        self.task_cfg = dict(task_cfg)
        self.protocol_runtime = dict(self.task_cfg.get("_protocol_runtime", {}) or {})
        self.group_unit = (
            str(
                self.protocol_runtime.get(
                    "group_unit", self.task_cfg.get("group_unit", "plot_date")
                )
            )
            .strip()
            .lower()
        )
        self.base_input_unit = (
            str(self.protocol_runtime.get("base_input_unit", "sample") or "sample").strip().lower()
        )
        self.final_output_unit = (
            str(self.protocol_runtime.get("final_output_unit", "sample") or "sample")
            .strip()
            .lower()
        )
        self.raw_sample_unit = (
            str(self.protocol_runtime.get("dataset_row_unit", "sample")).strip().lower()
        )
        self.sample_unit = self.raw_sample_unit
        if self.sample_unit not in ("sample", "plot_date"):
            raise ValueError(f"Unsupported sample_unit: {self.sample_unit}")
        if self.group_unit != "plot_date":
            raise ValueError(f"Unsupported group_unit: {self.group_unit}")
        diagnostic_cfg = dict(self.task_cfg.get("diagnostic", {}) or {})
        legacy_cfg = dict(self.task_cfg.get("legacy", {}) or {})
        # sample-level 主流程默认不把 group/residual 诊断字段送入训练 batch。
        # 仅 legacy group-final 或显式 diagnostic 开关时输出。
        self.emit_group_diagnostic_fields = bool(
            self.final_output_unit == "group"
            or _as_bool(diagnostic_cfg.get("emit_group_diagnostic_fields", False))
        )
        self.emit_legacy_residual_targets = bool(
            _as_bool(diagnostic_cfg.get("emit_legacy_residual_targets", False))
            or _as_bool(legacy_cfg.get("emit_sample_group_residual_target", False))
        )
        self.image_cfg = image_cfg
        self.csv_dir = Path(csv_path).parent
        self.is_train = is_train
        self.modalities = modalities
        self.satellite_cfg = satellite_cfg
        self.station_cfg = station_cfg
        self.station_index = station_index

        # Station quality tier 可选列。
        self.station_quality_col = (
            "st_quality_tier" if "st_quality_tier" in self.df.columns else None
        )
        self.station_quality_map = {
            "no_dir": -1,
            "no_image_in_window": -1,
            "low": 0,
            "usable": 1,
            "healthy": 2,
            "low_observed": 0,
            "usable_observed": 1,
            "healthy_observed": 2,
        }
        self.station_quality_default = 1  # usable
        self.station_availability_col = (
            "station_availability" if "station_availability" in self.df.columns else None
        )
        self.station_quality_observed_col = (
            "station_quality_observed" if "station_quality_observed" in self.df.columns else None
        )
        self.station_recent_days_col = (
            "station_recent_days_30" if "station_recent_days_30" in self.df.columns else None
        )
        self.station_last_delta_col = (
            "station_last_delta_30" if "station_last_delta_30" in self.df.columns else None
        )
        self.station_availability_map = {
            "no_dir": 0,
            "no_image_in_window": 1,
            "observed": 2,
        }
        self.station_availability_default = 2
        self.station_quality_observed_map = {
            "low_observed": 0,
            "usable_observed": 1,
            "healthy_observed": 2,
        }
        self.station_quality_observed_default = -1
        availability_cfg = dict(station_cfg.get("availability", {}) or {})
        self.station_presence_window_days = int(
            availability_cfg.get("window_days_for_presence", station_cfg.get("window_days", 30))
        )
        self.station_max_days = int(station_cfg.get("max_days", 60))
        self.station_frames_per_day = int(station_cfg.get("frames_per_day", 1))
        prior_cfg = dict(station_cfg.get("temporal_prior", {}) or {})
        default_station_prior_num_cols = ["sin_doy", "cos_doy", "st_delta_days"]
        self.station_prior_enabled = bool(prior_cfg.get("enabled", True))
        self.station_prior_num_cols = list(
            prior_cfg.get("numeric_cols") or default_station_prior_num_cols
        )
        self.station_prior_delta_col = str(prior_cfg.get("st_delta_col", "st_delta_days"))
        self.station_prior_delta_cap_days = float(prior_cfg.get("st_delta_cap_days", 30.0))
        if (
            not np.isfinite(self.station_prior_delta_cap_days)
            or self.station_prior_delta_cap_days <= 0.0
        ):
            self.station_prior_delta_cap_days = 30.0
        self.station_prior_delta_add_missing_flag = bool(
            prior_cfg.get("st_delta_add_missing_flag", True)
        )
        self.station_prior_delta_norm_eps = float(prior_cfg.get("st_delta_norm_eps", 1e-6))
        if (
            not np.isfinite(self.station_prior_delta_norm_eps)
            or self.station_prior_delta_norm_eps <= 0.0
        ):
            self.station_prior_delta_norm_eps = 1e-6
        self.station_prior_site_col = str(prior_cfg.get("site_code_col", "site_code"))
        self.station_prior_site_buckets = int(prior_cfg.get("site_code_hash_buckets", 256))
        if self.station_prior_site_buckets < 1:
            self.station_prior_site_buckets = 1
        self.station_prior_num_dim = int(len(self.station_prior_num_cols))
        if (
            self.station_prior_delta_add_missing_flag
            and self.station_prior_delta_col in self.station_prior_num_cols
        ):
            self.station_prior_num_dim += 1
        # 先按标签过滤，再构建任何逐行特征数组，保证行索引全程一致。
        self._prepare_labels()
        self.station_prior_stats = self._resolve_station_prior_stats(station_prior_stats)
        self.station_prior_num_array = self._build_station_prior_num_array()
        self.station_prior_site_array = self._build_station_prior_site_array()

        # 卫星输入模式：仅保留 tabular，与当前主路径保持一致。
        tab_cfg = self.satellite_cfg.get("tabular", {}) or {}
        self.sat_tab_num_cols = list(tab_cfg.get("numeric_cols") or [])
        self.sat_tab_cat_cols = list(tab_cfg.get("categorical_cols") or [])
        self.sat_tab_preprocessor = sat_tab_preprocessor
        # 预计算 tabular 特征数组：num / miss / cat。
        self.sat_num_array = None
        self.sat_miss_array = None
        self.sat_cat_array = None
        self.sat_present_array = None
        if self.modalities.get("satellite", True):
            if self.sat_tab_preprocessor is None:
                raise ValueError("卫星 tabular 模式需要 sat_tab_preprocessor，但当前为空")
            num_array, miss_array, cat_array = self.sat_tab_preprocessor.transform(self.df)
            self.sat_num_array = num_array.astype(np.float32)
            self.sat_miss_array = miss_array.astype(np.float32)
            self.sat_cat_array = cat_array.astype(np.int64)
            self.sat_present_array = self._compute_sat_present(self.df, miss_array)

        if rep_weighting not in ("inv_nrep", "none"):
            raise ValueError(f"Unknown rep_weighting: {rep_weighting}")
        self.rep_weighting = rep_weighting

        self.image_path_cols = image_cfg.get("path_cols", [])
        self.image_missing_cols = image_cfg.get("missing_cols", [])
        if self.image_missing_cols and len(self.image_missing_cols) != len(self.image_path_cols):
            raise ValueError("image_missing_cols length mismatch with path_cols")
        self.img_size = int(image_cfg.get("img_size", 512))
        self.hflip = bool(image_cfg.get("hflip", False)) and is_train

        self.station_img_size = int(station_cfg.get("img_size", self.img_size))
        self.station_hflip = bool(station_cfg.get("hflip", False)) and is_train
        station_day_slot_mode_raw = station_cfg.get("day_slot_mode", "compact_observed_days")
        self.station_day_slot_mode = str(station_day_slot_mode_raw).strip().lower()
        if self.station_day_slot_mode not in {"compact_observed_days", "recent_calendar_days"}:
            raise ValueError(
                "station_images.day_slot_mode must be one of: "
                "compact_observed_days, recent_calendar_days"
            )
        self.station_hour_filter = dict(station_cfg.get("hour_filter", {}) or {})
        per_station_csv = self.station_hour_filter.get("per_station_csv")
        if per_station_csv:
            self.station_hour_filter["per_station_csv"] = str(
                self._resolve_path(str(per_station_csv))
            )
        self.station_geom_augment = self._build_station_geom_augment()
        self.station_augmenter = self._build_station_augmenter()

        self._prepare_group_targets()
        self.base_group_indices = pd.factorize(pd.Index(self.group_ids))[0].astype(
            np.int64, copy=False
        )

        self.sample_ids = self.df["sample_id"].astype(str).tolist()
        self.weights = self._compute_rep_weights()
        self._prepare_mixed_supervision_arrays()

        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def _parse_station_quality_tier(self, value: Any) -> int:
        if value is None or pd.isna(value):
            return int(self.station_quality_default)
        if isinstance(value, (int, np.integer)):
            parsed = int(value)
            if parsed < 0:
                return -1
            return int(min(max(parsed, 0), 2))
        if isinstance(value, (float, np.floating)):
            parsed = int(value)
            if parsed < 0:
                return -1
            return int(min(max(parsed, 0), 2))
        text = str(value).strip().lower()
        if text in self.station_quality_map:
            return int(self.station_quality_map[text])
        if text.isdigit():
            return int(min(max(int(text), 0), 2))
        return int(self.station_quality_default)

    def _parse_station_availability(self, value: Any) -> int:
        if value is None or pd.isna(value):
            return int(self.station_availability_default)
        if isinstance(value, (int, np.integer)):
            return int(min(max(int(value), 0), 2))
        text = str(value).strip().lower()
        if text in self.station_availability_map:
            return int(self.station_availability_map[text])
        if text.isdigit():
            return int(min(max(int(text), 0), 2))
        return int(self.station_availability_default)

    def _parse_station_quality_observed(self, value: Any) -> int:
        if value is None or pd.isna(value):
            return int(self.station_quality_observed_default)
        if isinstance(value, (int, np.integer)):
            parsed = int(value)
            if parsed < 0:
                return int(self.station_quality_observed_default)
            return int(min(max(parsed, 0), 2))
        text = str(value).strip().lower()
        if text in self.station_quality_observed_map:
            return int(self.station_quality_observed_map[text])
        if text.isdigit():
            parsed = int(text)
            if parsed < 0:
                return int(self.station_quality_observed_default)
            return int(min(max(parsed, 0), 2))
        return int(self.station_quality_observed_default)

    @staticmethod
    def _safe_float(value: Any, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not np.isfinite(parsed):
            return float(default)
        return float(parsed)

    def _fit_station_delta_stats_from_raw(self, raw: np.ndarray) -> Tuple[float, float, int]:
        if raw.size == 0:
            return 0.0, 1.0, 0
        missing = ~np.isfinite(raw)
        valid = raw[~missing].astype(np.float32, copy=False)
        if valid.size == 0:
            return 0.0, 1.0, 0

        valid = np.clip(valid, 0.0, float(self.station_prior_delta_cap_days))
        denom = float(np.log1p(self.station_prior_delta_cap_days))
        if not np.isfinite(denom) or denom <= 0.0:
            denom = 1.0
        valid = np.log1p(valid) / denom
        mean = float(np.mean(valid))
        std = float(np.std(valid))
        if not np.isfinite(std) or std < self.station_prior_delta_norm_eps:
            std = 1.0
        return mean, std, int(valid.size)

    def _resolve_station_prior_stats(
        self, station_prior_stats: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not self.station_prior_enabled:
            return {
                "enabled": False,
                "st_delta_col": self.station_prior_delta_col,
                "st_delta_cap_days": float(self.station_prior_delta_cap_days),
                "st_delta_mean": 0.0,
                "st_delta_std": 1.0,
                "st_delta_valid_count": 0,
                "st_delta_add_missing_flag": bool(self.station_prior_delta_add_missing_flag),
                "numeric_cols": list(self.station_prior_num_cols),
                "num_dim": int(self.station_prior_num_dim),
            }

        stats_in = dict(station_prior_stats or {})
        provided_cap = stats_in.get("st_delta_cap_days")
        if provided_cap is not None:
            try:
                provided_cap_f = float(provided_cap)
                if np.isfinite(provided_cap_f) and provided_cap_f > 0.0:
                    self.station_prior_delta_cap_days = provided_cap_f
            except (TypeError, ValueError):
                pass

        mean = stats_in.get("st_delta_mean")
        std = stats_in.get("st_delta_std")
        valid_count = stats_in.get("st_delta_valid_count")
        has_provided = mean is not None and std is not None

        if has_provided:
            try:
                mean_f = float(mean)
                std_f = float(std)
                if not np.isfinite(mean_f) or not np.isfinite(std_f):
                    raise ValueError("non-finite station prior stats")
                if std_f < self.station_prior_delta_norm_eps:
                    std_f = 1.0
                mean = mean_f
                std = std_f
            except (TypeError, ValueError):
                has_provided = False

        if not has_provided:
            if self.station_prior_delta_col in self.df.columns:
                raw = pd.to_numeric(
                    self.df[self.station_prior_delta_col], errors="coerce"
                ).to_numpy(dtype=np.float32, copy=False)
            else:
                raw = np.empty((0,), dtype=np.float32)
            mean, std, valid_count = self._fit_station_delta_stats_from_raw(raw)
        else:
            if valid_count is None:
                valid_count = int(stats_in.get("st_delta_valid_count", 0) or 0)
            else:
                valid_count = int(valid_count)

        source = (
            "provided" if has_provided else ("train_split" if self.is_train else "fallback_split")
        )
        return {
            "enabled": True,
            "source": source,
            "st_delta_col": self.station_prior_delta_col,
            "st_delta_cap_days": float(self.station_prior_delta_cap_days),
            "st_delta_mean": float(mean),
            "st_delta_std": float(std),
            "st_delta_valid_count": int(max(valid_count, 0)),
            "st_delta_add_missing_flag": bool(self.station_prior_delta_add_missing_flag),
            "numeric_cols": list(self.station_prior_num_cols),
            "num_dim": int(self.station_prior_num_dim),
        }

    def _transform_station_delta(self, raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        values = raw.astype(np.float32, copy=False)
        missing = ~np.isfinite(values)

        clipped = np.clip(
            np.where(missing, 0.0, values), 0.0, float(self.station_prior_delta_cap_days)
        )
        denom = float(np.log1p(self.station_prior_delta_cap_days))
        if not np.isfinite(denom) or denom <= 0.0:
            denom = 1.0
        transformed = np.log1p(clipped) / denom

        mean = float(self.station_prior_stats.get("st_delta_mean", 0.0))
        std = float(self.station_prior_stats.get("st_delta_std", 1.0))
        if not np.isfinite(std) or std < self.station_prior_delta_norm_eps:
            std = 1.0
        transformed = (transformed - mean) / std
        transformed = np.where(missing, 0.0, transformed).astype(np.float32, copy=False)
        missing_flag = missing.astype(np.float32)
        return transformed, missing_flag

    def _build_station_prior_num_array(self) -> np.ndarray:
        num_cols = list(self.station_prior_num_cols)
        out = np.zeros((len(self.df), int(self.station_prior_num_dim)), dtype=np.float32)
        if not self.station_prior_enabled or self.station_prior_num_dim <= 0 or len(self.df) == 0:
            return out

        write_idx = 0
        for col in num_cols:
            if write_idx >= self.station_prior_num_dim:
                break

            if col == self.station_prior_delta_col:
                if col in self.df.columns:
                    raw = pd.to_numeric(self.df[col], errors="coerce").to_numpy(
                        dtype=np.float32, copy=False
                    )
                else:
                    raw = np.full((len(self.df),), np.nan, dtype=np.float32)
                delta_norm, delta_missing = self._transform_station_delta(raw)
                out[:, write_idx] = delta_norm
                write_idx += 1
                if (
                    self.station_prior_delta_add_missing_flag
                    and write_idx < self.station_prior_num_dim
                ):
                    out[:, write_idx] = delta_missing
                    write_idx += 1
                continue

            if col in self.df.columns:
                raw = pd.to_numeric(self.df[col], errors="coerce").to_numpy(
                    dtype=np.float32, copy=False
                )
                out[:, write_idx] = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            write_idx += 1
        return out

    @staticmethod
    def _hash_site_code_to_bucket(value: Any, num_buckets: int) -> int:
        if num_buckets <= 0:
            return 0
        if value is None or pd.isna(value):
            return 0
        text = str(value).strip()
        if text == "":
            return 0
        text_l = text.lower()
        if text_l in ("nan", "none", "null", "__missing__"):
            return 0
        digest = hashlib.sha1(text.encode("utf-8")).digest()
        return int(int.from_bytes(digest[:8], "big") % num_buckets + 1)

    def _build_station_prior_site_array(self) -> np.ndarray:
        out = np.zeros(len(self.df), dtype=np.int64)
        if not self.station_prior_enabled or len(self.df) == 0:
            return out

        if self.station_prior_site_col in self.df.columns:
            series = self.df[self.station_prior_site_col]
        elif "site_code" in self.df.columns:
            series = self.df["site_code"]
        else:
            series = pd.Series([""] * len(self.df), index=self.df.index)

        values = series.to_list()
        for i, value in enumerate(values):
            out[i] = self._hash_site_code_to_bucket(value, self.station_prior_site_buckets)
        return out

    def _build_station_geom_augment(self) -> Optional[T.Compose]:
        """构建 station 几何增强，仅在训练期生效。"""
        aug_cfg = self.station_cfg.get("augment", {}) or {}
        if not self.is_train or not aug_cfg or not bool(aug_cfg.get("enabled", False)):
            return None
        transforms: List[T.Transform] = []
        crop_cfg = aug_cfg.get("random_resized_crop")
        if crop_cfg:
            if isinstance(crop_cfg, dict):
                scale = tuple(crop_cfg.get("scale", (0.85, 1.0)))
                ratio = tuple(crop_cfg.get("ratio", (0.9, 1.1)))
            else:
                scale = (0.85, 1.0)
                ratio = (0.9, 1.1)
            transforms.append(T.RandomResizedCrop(self.station_img_size, scale=scale, ratio=ratio))
        else:
            transforms.append(T.Resize((self.station_img_size, self.station_img_size)))

        affine_cfg = aug_cfg.get("random_affine", {}) or {}
        if isinstance(affine_cfg, dict) and bool(affine_cfg.get("enabled", False)):
            degrees = affine_cfg.get("degrees", 0.0)
            if isinstance(degrees, (list, tuple)) and len(degrees) >= 2:
                degrees = (float(degrees[0]), float(degrees[1]))
            else:
                degrees = float(degrees)
            translate = affine_cfg.get("translate")
            scale = affine_cfg.get("scale")
            shear = affine_cfg.get("shear")
            transforms.append(
                T.RandomAffine(
                    degrees=degrees,
                    translate=translate,
                    scale=scale,
                    shear=shear,
                    interpolation=Image.BILINEAR,
                )
            )
        if not transforms:
            return None
        return T.Compose(transforms)

    def _build_station_augmenter(self) -> Optional[StationHourAwareAugment]:
        """构建 station 图像增强器，包含几何增强和按小时感知的颜色增强。"""
        aug_cfg = self.station_cfg.get("augment", {}) or {}
        if not self.is_train or not aug_cfg or not bool(aug_cfg.get("enabled", False)):
            return None
        color_jitter_cfg = _resolve_color_jitter_cfg(aug_cfg.get("color_jitter"))
        hour_aware_cfg = dict(aug_cfg.get("hour_aware_color", {}) or {})
        extra_cfg = {
            "gamma": aug_cfg.get("gamma"),
            "gamma_p": aug_cfg.get("gamma_p", 0.0),
            "autocontrast_p": aug_cfg.get("autocontrast_p", 0.0),
            "equalize_p": aug_cfg.get("equalize_p", 0.0),
            "sharpness_p": aug_cfg.get("sharpness_p", 0.0),
            "sharpness_factor": aug_cfg.get("sharpness_factor", 1.0),
            "grayscale_p": aug_cfg.get("grayscale_p", 0.0),
        }
        return StationHourAwareAugment(
            img_size=self.station_img_size,
            geom_transform=self.station_geom_augment,
            color_jitter_cfg=color_jitter_cfg,
            hour_aware_cfg=hour_aware_cfg,
            extra_cfg=extra_cfg,
        )

    def _prepare_labels(self) -> None:
        label_col = self.task_cfg["label_col"]
        if label_col not in self.df.columns:
            raise KeyError(f"Missing label column: {label_col}")

        task_type = self.task_cfg["task_type"]
        if task_type == "classification":
            self.df = self.df[~self.df[label_col].isna()].copy()
            cls_series = validate_classification_label_series(
                self.df[label_col],
                sample_ids=self.df["sample_id"].astype(str).tolist(),
            )
            cls = cls_series.to_numpy(dtype=np.int64, copy=False)
            self.labels = (cls - 1).astype(np.int64)
            self.label_mask = np.ones_like(self.labels, dtype=bool)
        else:
            # regression/hurdle 与 classification 统一：进模型前先丢弃空标签行。
            self.df = self.df[~self.df[label_col].isna()].copy()
            raw = self.df[label_col].to_numpy(dtype=float)
            self.labels = raw.astype(np.float32)
            self.label_mask = np.isfinite(self.labels)

        if "obs_date" in self.df.columns:
            self.df["obs_date"] = pd.to_datetime(self.df["obs_date"])

    def _prepare_group_targets(self) -> None:
        task_type = str(self.task_cfg.get("task_type", "")).lower()
        n_rows = int(len(self.df))
        if n_rows <= 0:
            self.group_ids = []
            self.group_sizes = np.zeros((0,), dtype=np.int32)
            self.group_target = np.zeros((0,), dtype=np.float32)
            self.group_mask = np.zeros((0,), dtype=bool)
            self.group_zero_target = np.zeros((0,), dtype=np.float32)
            self.group_pos_target_log = np.zeros((0,), dtype=np.float32)
            self.group_pos_mask = np.zeros((0,), dtype=bool)
            return

        if "plot_key" in self.df.columns:
            plot_series = self.df["plot_key"]
        else:
            plot_series = pd.Series(["plot_unknown"] * n_rows, index=self.df.index)
        plot_series = plot_series.where(plot_series.notna(), "plot_unknown").astype(str)

        obs_day = (
            pd.to_datetime(self.df["obs_date"], errors="coerce").dt.normalize()
            if "obs_date" in self.df.columns
            else pd.Series(pd.NaT, index=self.df.index)
        )
        obs_day_str = obs_day.dt.strftime("%Y-%m-%d").where(obs_day.notna(), "date_unknown")
        default_group_id_series = plot_series + "__" + obs_day_str
        if "group_id" in self.df.columns:
            group_id_series = self.df["group_id"].astype("string")
            group_id_series = group_id_series.where(
                group_id_series.notna() & (group_id_series.str.strip() != ""),
                default_group_id_series.astype("string"),
            ).astype(str)
        else:
            group_id_series = default_group_id_series.astype(str)
        self.group_ids = group_id_series.astype(str).tolist()

        if "group_size" in self.df.columns and self.sample_unit == "plot_date":
            # 仅对已经 collapse 成 plot_date 的 dataframe 复用上游写入的真实组大小。
            # sample-final 路径可能在当前 dataset 内做过图像/标签过滤，此时必须按
            # 过滤后的当前 dataframe 重新回算组大小，否则会把完整 batch 误判为缺组。
            group_size_series = pd.to_numeric(self.df["group_size"], errors="coerce")
            derived_group_sizes = group_id_series.map(group_id_series.value_counts(dropna=False))
            group_size_series = group_size_series.where(
                group_size_series.notna() & (group_size_series > 0),
                derived_group_sizes,
            )
            self.group_sizes = group_size_series.fillna(1).astype(np.int32).to_numpy(copy=False)
        else:
            group_sizes = group_id_series.value_counts(dropna=False)
            self.group_sizes = (
                group_id_series.map(group_sizes).fillna(1).astype(np.int32).to_numpy(copy=False)
            )

        self.group_zero_target = np.zeros((n_rows,), dtype=np.float32)
        self.group_pos_target_log = np.full((n_rows,), np.nan, dtype=np.float32)
        self.group_pos_mask = np.zeros((n_rows,), dtype=bool)

        if task_type == "classification":
            label_series = pd.Series(self.labels.astype(np.float32), index=self.df.index)
            # classification 组标签按众数聚合；若众数并列，取更大的类别值。
            group_mode = (
                pd.DataFrame({"group_id": group_id_series, "_label": label_series})
                .groupby("group_id", sort=False)["_label"]
                .apply(lambda x: _reduce_group_class_label(x)[0])
            )
            self.group_target = group_id_series.map(group_mode).to_numpy(
                dtype=np.float32, copy=False
            )
            self.group_mask = np.isfinite(self.group_target)
            return

        if task_type == "hurdle":
            # direct-group / group-final hurdle 使用“谁作为样本，就学习谁”的标准 hurdle 语义：
            # - group_zero_target = 1(group_target > 0)
            # - group_pos_target_log = log1p(group_target) on positive groups
            # 当前主线已彻底删除旧 rate/mean style group supervision，
            # legacy direct-group hurdle 只能生产这一套 contract；正式主线仍是 sample-level。
            if (
                self.final_output_unit == "group"
                and self.sample_unit == "plot_date"
                and {"group_zero_target", "group_pos_target_log", "group_pos_mask"}.issubset(
                    self.df.columns
                )
            ):
                self.group_target = pd.to_numeric(
                    self.df[self.task_cfg["label_col"]],
                    errors="coerce",
                ).to_numpy(dtype=np.float32, copy=False)
                self.group_mask = np.isfinite(self.group_target)
                self.group_zero_target = pd.to_numeric(
                    self.df["group_zero_target"],
                    errors="coerce",
                ).to_numpy(dtype=np.float32, copy=False)
                self.group_pos_target_log = pd.to_numeric(
                    self.df["group_pos_target_log"],
                    errors="coerce",
                ).to_numpy(dtype=np.float32, copy=False)
                group_pos_mask_series = self.df["group_pos_mask"]
                if pd.api.types.is_bool_dtype(group_pos_mask_series):
                    self.group_pos_mask = group_pos_mask_series.to_numpy(dtype=bool, copy=False)
                else:
                    self.group_pos_mask = (
                        pd.to_numeric(group_pos_mask_series, errors="coerce")
                        .fillna(0.0)
                        .astype(np.float32)
                        .to_numpy(copy=False)
                        > 0.0
                    )
                self.group_zero_target = np.where(
                    self.group_mask,
                    self.group_zero_target.astype(np.float32, copy=False),
                    np.nan,
                ).astype(np.float32, copy=False)
                self.group_pos_target_log = np.where(
                    self.group_pos_mask,
                    self.group_pos_target_log.astype(np.float32, copy=False),
                    np.nan,
                ).astype(np.float32, copy=False)
                return

            label_series = pd.Series(self.labels.astype(np.float32), index=self.df.index)
            valid_label = pd.Series(self.label_mask.astype(bool), index=self.df.index)
            label_valid_series = label_series.where(valid_label, np.nan)
            group_stats = (
                pd.DataFrame(
                    {
                        "group_id": group_id_series,
                        "_label": label_valid_series,
                    }
                )
                .groupby("group_id", sort=False)
                .agg(
                    _group_target=("_label", "mean"),
                    _group_valid_count=("_label", "count"),
                )
            )
            self.group_target = group_id_series.map(group_stats["_group_target"]).to_numpy(
                dtype=np.float32,
                copy=False,
            )
            self.group_mask = (
                group_id_series.map(group_stats["_group_valid_count"])
                .fillna(0)
                .to_numpy(copy=False)
                > 0
            )
            self.group_zero_target = np.where(
                self.group_mask,
                (self.group_target > 0.0).astype(np.float32),
                np.nan,
            ).astype(np.float32, copy=False)
            self.group_pos_mask = (
                self.group_mask & np.isfinite(self.group_target) & (self.group_target > 0.0)
            )
            self.group_pos_target_log = np.where(
                self.group_pos_mask,
                np.log1p(np.clip(self.group_target.astype(np.float32), a_min=0.0, a_max=None)),
                np.nan,
            ).astype(np.float32, copy=False)
            return

        # regression: 组级标签 = 组内有效 label 均值（忽略 NaN）。
        # 该字段默认仅用于 context indexing 相关的 auxiliary/diagnostic，
        # 不是 sample-level 主监督目标。
        label_series = pd.Series(self.labels.astype(np.float32), index=self.df.index)
        valid_label = pd.Series(self.label_mask.astype(bool), index=self.df.index)
        label_valid_series = label_series.where(valid_label, np.nan)
        group_mean = (
            pd.DataFrame({"group_id": group_id_series, "_label": label_valid_series})
            .groupby("group_id", sort=False)["_label"]
            .mean()
        )
        self.group_target = group_id_series.map(group_mean).to_numpy(dtype=np.float32, copy=False)
        self.group_mask = np.isfinite(self.group_target)

    def _prepare_mixed_supervision_arrays(self) -> None:
        """预计算混合监督所需张量。

        说明：
        - 图像分支始终保持 sample 级输入，不做组内图像融合；
        - group_target/base_target 默认不进入 batch，仅在 legacy/diagnostic 开关下输出；
        - 正式主标签仍是 sample label，satellite/station 不是 final group-level prediction。
        """
        n_rows = int(len(self.df))
        if n_rows <= 0:
            self.base_weights = np.zeros((0,), dtype=np.float32)
            self.residual_weights = np.zeros((0,), dtype=np.float32)
            self.residual_targets = np.zeros((0,), dtype=np.float32)
            self.residual_targets_loss_space = np.zeros((0,), dtype=np.float32)
            self.residual_masks = np.zeros((0,), dtype=bool)
            self.zero_targets = np.zeros((0,), dtype=np.float32)
            self.pos_target_logs = np.zeros((0,), dtype=np.float32)
            self.pos_masks = np.zeros((0,), dtype=bool)
            self.pos_residual_targets = np.zeros((0,), dtype=np.float32)
            self.pos_residual_masks = np.zeros((0,), dtype=bool)
            return

        group_size_arr = np.asarray(self.group_sizes, dtype=np.float32)
        if group_size_arr.shape[0] != n_rows:
            group_size_arr = np.ones((n_rows,), dtype=np.float32)
        group_size_arr = np.maximum(group_size_arr, 1.0)
        self.group_sizes = group_size_arr.astype(np.int32)
        self.base_weights = (1.0 / group_size_arr).astype(np.float32)
        if self.sample_unit == "plot_date" and "group_size" in self.df.columns:
            expected_base_weights = (1.0 / np.maximum(group_size_arr, 1.0)).astype(np.float32)
            if not np.allclose(self.base_weights, expected_base_weights, atol=1e-6, rtol=1e-6):
                raise AssertionError(
                    "plot_date Dataset base_weight must be computed from the preserved group_size"
                )

        residual_weights = np.asarray(self.weights, dtype=np.float32)
        if residual_weights.shape[0] != n_rows:
            residual_weights = np.ones((n_rows,), dtype=np.float32)
        self.residual_weights = residual_weights

        self.residual_targets = np.full((n_rows,), np.nan, dtype=np.float32)
        self.residual_targets_loss_space = np.full((n_rows,), np.nan, dtype=np.float32)
        self.residual_masks = np.zeros((n_rows,), dtype=bool)
        self.zero_targets = np.zeros((n_rows,), dtype=np.float32)
        self.pos_target_logs = np.full((n_rows,), np.nan, dtype=np.float32)
        self.pos_masks = np.zeros((n_rows,), dtype=bool)
        self.pos_residual_targets = np.full((n_rows,), np.nan, dtype=np.float32)
        self.pos_residual_masks = np.zeros((n_rows,), dtype=bool)
        task_type = str(self.task_cfg.get("task_type", "")).lower()
        if task_type == "regression":
            valid = (
                self.label_mask.astype(bool)
                & self.group_mask.astype(bool)
                & np.isfinite(self.labels)
                & np.isfinite(self.group_target)
            )
            self.residual_masks = (
                valid if self.emit_legacy_residual_targets else np.zeros((n_rows,), dtype=bool)
            )
            if self.emit_legacy_residual_targets and bool(valid.any()):
                raw_residual = self.labels[valid].astype(np.float32) - self.group_target[
                    valid
                ].astype(np.float32)
                self.residual_targets[valid] = raw_residual
                target_transform = (
                    str(self.task_cfg.get("target_transform", "identity")).strip().lower()
                )
                if target_transform == "log1p":
                    # 导出一份与 mixed regression loss 完全一致的 residual 监督口径，
                    # 避免日志/CSV 里只看到原始空间差值而误判训练目标。
                    self.residual_targets_loss_space[valid] = np.log1p(
                        self.labels[valid].astype(np.float32).clip(min=0.0)
                    ) - np.log1p(self.group_target[valid].astype(np.float32).clip(min=0.0))
                else:
                    self.residual_targets_loss_space[valid] = raw_residual
            return

        if task_type == "hurdle":
            valid = self.label_mask.astype(bool) & np.isfinite(self.labels)
            pos_mask = valid & (self.labels > 0.0)
            self.zero_targets[valid] = (self.labels[valid] > 0.0).astype(np.float32)
            self.pos_masks = pos_mask
            if bool(pos_mask.any()):
                self.pos_target_logs[pos_mask] = np.log1p(self.labels[pos_mask].astype(np.float32))
            # 旧 rate/mean style 正残差监督已经从主线删除；
            # hurdle 仅保留样本级 zero/positive target 与组级 direct-group target。
            self.pos_residual_targets.fill(np.nan)
            self.pos_residual_masks.fill(False)
            self.residual_targets.fill(np.nan)
            self.residual_targets_loss_space.fill(np.nan)
            self.residual_masks.fill(False)

    def _compute_rep_weights(self) -> np.ndarray:
        if self.rep_weighting == "none":
            return np.ones(len(self.df), dtype=np.float32)
        if self.sample_unit == "plot_date":
            # plot_date 模式下每行已是组级样本，inv_nrep 自然退化为全 1。
            return np.ones(len(self.df), dtype=np.float32)
        counts = self.df.groupby(["plot_key", "obs_date"]).size()
        keys = list(zip(self.df["plot_key"].tolist(), self.df["obs_date"].tolist()))
        n_rep = np.array([counts.get(k, 1) for k in keys], dtype=np.float32)
        return 1.0 / np.maximum(n_rep, 1.0)

    def _resolve_path(self, path_str: str) -> Path:
        path = Path(path_str)
        if not path.is_absolute():
            path = self.csv_dir / path
        return path

    def _image_missing_flags(self, row) -> List[bool]:
        flags = []
        use_missing_cols = self.image_missing_cols and all(
            col in self.df.columns for col in self.image_missing_cols
        )
        for i, col in enumerate(self.image_path_cols):
            if use_missing_cols:
                miss_col = self.image_missing_cols[i]
                miss_val = row.get(miss_col, np.nan)
                missing = _parse_missing_flag(miss_val)
            else:
                path_val = row.get(col, "")
                if pd.isna(path_val) or str(path_val).strip() == "":
                    missing = True
                else:
                    path = self._resolve_path(str(path_val))
                    missing = not path.exists()
            flags.append(missing)
        return flags

    def _load_image(
        self,
        path: Path,
        img_size: int,
        hflip: bool,
        augment: Optional[T.Compose] = None,
    ) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        if augment is not None:
            img = augment(img)
        elif img.size != (img_size, img_size):
            img = img.resize((img_size, img_size), Image.BILINEAR)
        if hflip and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        tensor = self.to_tensor(img)
        tensor = self.normalize(tensor)
        return tensor

    def _load_station_image(self, path: Path, hour: int) -> torch.Tensor:
        """加载单帧 station 图像，并在训练期应用按小时感知的增强。"""
        img = None
        # 转成字符串以兼容 PIL 的文件打开逻辑。
        path_str = str(path)

        # 先确认文件存在。
        if not path.exists():
            raise FileNotFoundError(f"Station image not found: {path_str}")

        # 再检查文件大小是否合法。
        try:
            stat = path.stat()
            if stat.st_size == 0:
                raise OSError(f"Station image is empty (0 bytes): {path_str}")
        except OSError as e:
            raise OSError(f"Cannot stat station image {path_str}: {e}")

        # 对临时性文件错误做有限次重试，例如 OneDrive 未完成拉取或文件被短暂占用。
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                img = Image.open(path_str).convert("RGB")
                break
            except OSError as e:
                # [Errno 22] Invalid argument 常见于 OneDrive 占位文件尚未就绪。
                if attempt == max_attempts - 1:
                    print(
                        f"\n[CRITICAL ERROR] Failed to open station image after {max_attempts} attempts: {path_str}"
                    )
                    print(f"  File size: {stat.st_size} bytes")
                    print(f"  Error: {e}")
                    raise e
                # 指数退避：0.2s、0.4s、0.8s、1.6s。
                time.sleep(0.2 * (2**attempt))

        if self.station_augmenter is not None:
            img = self.station_augmenter(img, int(hour))
        elif img.size != (self.station_img_size, self.station_img_size):
            img = img.resize((self.station_img_size, self.station_img_size), Image.BILINEAR)
        if self.station_hflip and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        tensor = self.to_tensor(img)
        tensor = self.normalize(tensor)
        return tensor

    def __len__(self) -> int:
        return len(self.df)

    def _load_ground_images(self, row) -> Tuple[torch.Tensor, torch.Tensor]:
        view_count = len(self.image_path_cols) if self.image_path_cols else 4
        if not self.modalities.get("image", True):
            images = torch.zeros(view_count, 3, self.img_size, self.img_size)
            img_mask = torch.zeros(view_count, dtype=torch.float32)
            return images, img_mask

        images = []
        mask = []
        if self.image_path_cols:
            flags = self._image_missing_flags(row)
            for col, missing in zip(self.image_path_cols, flags):
                if missing:
                    images.append(torch.zeros(3, self.img_size, self.img_size))
                    mask.append(0.0)
                else:
                    path = self._resolve_path(str(row[col]))
                    images.append(self._load_image(path, self.img_size, self.hflip))
                    mask.append(1.0)
        else:
            for _ in range(4):
                images.append(torch.zeros(3, self.img_size, self.img_size))
                mask.append(0.0)
        images = torch.stack(images, dim=0)
        img_mask = torch.tensor(mask, dtype=torch.float32)
        return images, img_mask

    def _load_station_images(
        self, station_id: str, obs_date: pd.Timestamp
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """加载 station 图像序列，并返回对应的时间信息。

        返回值：
        - images: `(T, 3, H, W)` 的图像张量。
        - mask: `(T,)`，1 表示有效帧，0 表示 padding。
        - delta: `(T,)`，表示 `obs_date - frame_day` 的天数差。
        - hour: `(T,)`，表示每帧的小时标签，padding 位置为默认占位值。
        """
        max_days = int(self.station_cfg.get("max_days", 60))
        window_days = int(self.station_cfg.get("window_days", 60))
        frames_per_day = int(self.station_cfg.get("frames_per_day", 1))
        fpd = max(frames_per_day, 1)
        total_slots = max_days * fpd
        images = torch.zeros(total_slots, 3, self.station_img_size, self.station_img_size)
        mask = torch.zeros(total_slots, dtype=torch.float32)
        delta = torch.zeros(total_slots, dtype=torch.float32)
        hour = torch.full((total_slots,), -1, dtype=torch.long)

        if self.station_day_slot_mode == "recent_calendar_days" and max_days > 0:
            # recent_calendar_days: 以最近 `max_days` 个自然日作为固定槽位。
            # 这能保留“连续缺图”的时间结构，避免把稀疏观测压缩成紧凑序列。
            calendar_days = min(max_days, max(int(window_days), 0) + 1)
            slot_offset = max_days - calendar_days
            for local_day_index in range(calendar_days):
                day_index = slot_offset + local_day_index
                d_days = calendar_days - 1 - local_day_index
                start = day_index * fpd
                end = start + fpd
                delta[start:end] = float(d_days)

        if not self.modalities.get("station", True) or self.station_index is None:
            return images, mask, delta, hour

        # `get_day_tokens` 返回的 hours 与 paths 一一对应，小时范围为 0 到 23。
        paths, deltas, hours = self.station_index.get_day_tokens(
            station_id,
            obs_date,
            window_days,
            max_days,
            frames_per_day,
            self.is_train,
            hour_filter=self.station_hour_filter,
        )
        day_fill_count: Dict[int, int] = {}

        if self.station_day_slot_mode == "recent_calendar_days" and max_days > 0:
            calendar_days = min(max_days, max(int(window_days), 0) + 1)
            slot_offset = max_days - calendar_days
            for path, d_days, h in zip(paths, deltas, hours):
                day_key = int(d_days)
                if day_key < 0 or day_key >= calendar_days:
                    continue

                day_index = slot_offset + (calendar_days - 1 - day_key)
                frame_index = day_fill_count.get(day_index, 0)
                if frame_index >= fpd:
                    continue

                flat_index = day_index * fpd + frame_index
                if flat_index >= total_slots:
                    continue

                images[flat_index] = self._load_station_image(path, int(h))
                mask[flat_index] = 1.0
                delta[flat_index] = float(d_days)
                hour[flat_index] = int(h)
                day_fill_count[day_index] = frame_index + 1
            return images, mask, delta, hour

        # compact_observed_days: 保持历史行为，仅按实际观测到的日子紧凑打包。
        day_to_index: Dict[int, int] = {}
        next_day_index = 0
        for path, d_days, h in zip(paths, deltas, hours):
            day_key = int(d_days)
            if day_key not in day_to_index:
                if next_day_index >= max_days:
                    continue
                day_to_index[day_key] = next_day_index
                day_fill_count[day_key] = 0
                next_day_index += 1

            frame_index = day_fill_count[day_key]
            if frame_index >= fpd:
                continue

            flat_index = day_to_index[day_key] * fpd + frame_index
            if flat_index >= total_slots:
                continue

            images[flat_index] = self._load_station_image(path, int(h))
            mask[flat_index] = 1.0
            delta[flat_index] = float(d_days)
            hour[flat_index] = int(h)
            day_fill_count[day_key] = frame_index + 1
        return images, mask, delta, hour

    def _compute_sat_present(self, df: pd.DataFrame, miss_array: np.ndarray) -> np.ndarray:
        """计算 `sat_present`，只要数值特征或类别特征存在任一有效项就记为 1。"""
        num_present = np.zeros(len(df), dtype=bool)
        if miss_array.shape[1] > 0:
            num_present = miss_array.sum(axis=1) < miss_array.shape[1]

        cat_present = np.zeros(len(df), dtype=bool)
        for col in self.sat_tab_cat_cols:
            if col not in df.columns:
                raise KeyError(f"缺少卫星类别列: {col}")
            series = df[col].astype("string").fillna("__MISSING__")
            valid = ~series.isin(["", "nan", "none", "null", "__MISSING__"])
            cat_present = cat_present | valid.to_numpy()

        present = (num_present | cat_present).astype(np.float32)
        return present.reshape(-1, 1)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        weight = torch.tensor(self.weights[idx], dtype=torch.float32)
        group_id_val = str(self.group_ids[idx]) if idx < len(self.group_ids) else ""
        group_size_val = int(self.group_sizes[idx]) if idx < len(self.group_sizes) else 1
        group_target_val = (
            float(self.group_target[idx]) if idx < len(self.group_target) else float("nan")
        )
        group_mask_val = bool(self.group_mask[idx]) if idx < len(self.group_mask) else False
        group_zero_target_val = (
            float(self.group_zero_target[idx])
            if idx < len(self.group_zero_target)
            else float("nan")
        )
        group_pos_target_log_val = (
            float(self.group_pos_target_log[idx])
            if idx < len(self.group_pos_target_log)
            else float("nan")
        )
        group_pos_mask_val = (
            bool(self.group_pos_mask[idx]) if idx < len(self.group_pos_mask) else False
        )
        residual_target_val = (
            float(self.residual_targets[idx]) if idx < len(self.residual_targets) else float("nan")
        )
        residual_target_loss_space_val = (
            float(self.residual_targets_loss_space[idx])
            if idx < len(self.residual_targets_loss_space)
            else float("nan")
        )
        residual_mask_val = (
            bool(self.residual_masks[idx]) if idx < len(self.residual_masks) else False
        )
        zero_target_val = float(self.zero_targets[idx]) if idx < len(self.zero_targets) else 0.0
        pos_target_log_val = (
            float(self.pos_target_logs[idx]) if idx < len(self.pos_target_logs) else float("nan")
        )
        pos_mask_val = bool(self.pos_masks[idx]) if idx < len(self.pos_masks) else False
        base_weight_val = float(self.base_weights[idx]) if idx < len(self.base_weights) else 1.0
        residual_weight_val = (
            float(self.residual_weights[idx])
            if idx < len(self.residual_weights)
            else float(weight.item())
        )

        rep_val = ""
        if "rep_no" in self.df.columns:
            rep_raw = row.get("rep_no")
            rep_val = "" if pd.isna(rep_raw) else str(rep_raw)

        obs_val = row.get("obs_date")
        if pd.isna(obs_val):
            obs_ts = pd.Timestamp("1970-01-01")
            obs_str = ""
        elif isinstance(obs_val, pd.Timestamp):
            obs_ts = obs_val
            obs_str = obs_val.strftime("%Y-%m-%d")
        else:
            obs_ts = pd.Timestamp(obs_val)
            obs_str = str(obs_val)

        plot_raw = row.get("plot_key", "")
        site_raw = row.get("site_code", "")
        plot_val = "" if pd.isna(plot_raw) else str(plot_raw)
        site_val = "" if pd.isna(site_raw) else str(site_raw)
        # `station_id` 默认与 `plot_key` 对齐，保持原始值不再额外改写下划线。
        # 只有当 CSV 显式提供 `station_id` 时，才使用该列并仅执行基础 strip。
        station_id = row.get("station_id")
        if pd.isna(station_id) or station_id is None or str(station_id).strip() == "":
            station_id = plot_val
        else:
            station_id = str(station_id).strip()

        images, img_mask = self._load_ground_images(row)
        station_images, station_mask, station_delta, station_hour = self._load_station_images(
            station_id, obs_ts
        )
        station_prior_num = torch.from_numpy(self.station_prior_num_array[idx]).float()
        station_prior_site_code = torch.tensor(
            int(self.station_prior_site_array[idx]), dtype=torch.long
        )
        station_quality_tier = None
        if self.station_quality_col:
            station_quality_tier = self._parse_station_quality_tier(
                row.get(self.station_quality_col)
            )
        station_observed_mask_val = bool(float(station_mask.sum().item()) > 0.0)
        station_recent_days_default = 0.0
        if self.station_max_days > 0 and self.station_frames_per_day > 0:
            try:
                station_day_mask = station_mask.view(
                    self.station_max_days, self.station_frames_per_day
                )
                station_recent_days_default = float(station_day_mask.gt(0).any(dim=1).sum().item())
            except RuntimeError:
                station_recent_days_default = float(station_observed_mask_val)
        station_last_delta_default = float(self.station_presence_window_days)
        if station_observed_mask_val:
            valid_delta = station_delta[station_mask > 0]
            if valid_delta.numel() > 0:
                station_last_delta_default = float(valid_delta.min().item())
        station_availability_code = self._parse_station_availability(
            row.get(self.station_availability_col) if self.station_availability_col else None
        )
        if self.station_availability_col is None and not station_observed_mask_val:
            station_availability_code = int(self.station_availability_map["no_image_in_window"])
        station_quality_observed_code = self._parse_station_quality_observed(
            row.get(self.station_quality_observed_col)
            if self.station_quality_observed_col
            else None
        )
        if (
            station_quality_observed_code < 0
            and station_availability_code == int(self.station_availability_map["observed"])
            and station_quality_tier is not None
        ):
            station_quality_observed_code = int(min(max(int(station_quality_tier), 0), 2))
        station_recent_days_val = self._safe_float(
            row.get(self.station_recent_days_col) if self.station_recent_days_col else None,
            station_recent_days_default,
        )
        station_last_delta_val = self._safe_float(
            row.get(self.station_last_delta_col) if self.station_last_delta_col else None,
            station_last_delta_default,
        )
        # 卫星 tabular：保持与预处理阶段一致的 num/miss/cat 输入格式。
        if not self.modalities.get("satellite", True):
            sat_tab_num = torch.zeros(0, dtype=torch.float32)
            sat_tab_cat = torch.zeros(0, dtype=torch.long)
            sat_present = torch.zeros(1, dtype=torch.float32)
        else:
            sat_num = torch.from_numpy(self.sat_num_array[idx])
            sat_miss = torch.from_numpy(self.sat_miss_array[idx])
            sat_tab_num = torch.cat([sat_num, sat_miss], dim=0).float()
            sat_tab_cat = torch.from_numpy(self.sat_cat_array[idx])
            sat_present = torch.from_numpy(self.sat_present_array[idx]).float()

        item = {
            "sample_id": str(row["sample_id"]),
            "plot_key": plot_val,
            "site_code": site_val,
            "rep_no": rep_val,
            "obs_date": obs_str,
            "group_id": group_id_val,
            "base_group_index": torch.tensor(int(self.base_group_indices[idx]), dtype=torch.long),
            "group_size": torch.tensor(group_size_val, dtype=torch.int64),
            "weight": weight,
            "label": torch.tensor(self.labels[idx]),
            "label_mask": torch.tensor(self.label_mask[idx]),
            # 主监督只使用 sample label。context 分支辅助监督也默认对齐 sample label。
            "context_aux_target": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "context_aux_mask": torch.tensor(bool(self.label_mask[idx]), dtype=torch.bool),
            "zero_target": torch.tensor(zero_target_val, dtype=torch.float32),
            "pos_target_log": torch.tensor(pos_target_log_val, dtype=torch.float32),
            "pos_mask": torch.tensor(pos_mask_val, dtype=torch.bool),
            "base_weight": torch.tensor(base_weight_val, dtype=torch.float32),
            "residual_weight": torch.tensor(residual_weight_val, dtype=torch.float32),
            "images": images,
            "img_mask": img_mask,
            # 卫星 tabular 仍按样本输出，不再保留旧 token 相关接口。
            "sat_tab_num": sat_tab_num,
            "sat_tab_cat": sat_tab_cat,
            "sat_present": sat_present,
            "station_images": station_images.float(),
            "station_mask": station_mask.float(),
            "station_delta_days": station_delta.float(),
            "station_hour": station_hour.long(),
            "station_prior_num": station_prior_num,
            "station_prior_site_code": station_prior_site_code,
            "station_availability_code": torch.tensor(
                int(station_availability_code), dtype=torch.long
            ),
            "station_quality_observed_code": torch.tensor(
                int(station_quality_observed_code), dtype=torch.long
            ),
            "station_recent_days_30": torch.tensor(
                float(station_recent_days_val), dtype=torch.float32
            ),
            "station_last_delta_30": torch.tensor(
                float(station_last_delta_val), dtype=torch.float32
            ),
            "station_observed_mask": torch.tensor(
                bool(station_availability_code == int(self.station_availability_map["observed"])),
                dtype=torch.bool,
            ),
            **(
                {"station_quality_tier": torch.tensor(station_quality_tier, dtype=torch.long)}
                if station_quality_tier is not None
                else {}
            ),
        }
        if self.emit_group_diagnostic_fields:
            # group 字段仅用于 legacy/diagnostic，不进入默认 sample-level 主监督语义。
            item["group_target"] = torch.tensor(group_target_val, dtype=torch.float32)
            item["group_mask"] = torch.tensor(group_mask_val, dtype=torch.bool)
            # legacy alias：保留给旧 base_aux 路径兼容，不表示 final group prediction。
            item["base_target"] = torch.tensor(group_target_val, dtype=torch.float32)
            item["base_mask"] = torch.tensor(group_mask_val, dtype=torch.bool)
        if self.emit_legacy_residual_targets:
            # legacy/diagnostic only：sample - group 聚合残差不再是正式训练目标。
            item["residual_target"] = torch.tensor(residual_target_val, dtype=torch.float32)
            item["residual_target_loss_space"] = torch.tensor(
                residual_target_loss_space_val,
                dtype=torch.float32,
            )
            item["residual_mask"] = torch.tensor(residual_mask_val, dtype=torch.bool)
        if self.task_cfg.get("task_type") == "hurdle":
            # 当前主线中 group hurdle 只有 direct-group contract 合法：
            # group_zero_target / group_pos_target_log / group_pos_mask。
            # 同时删除分桶均衡聚合依赖，不再输出任何分桶监督字段。
            if self.emit_group_diagnostic_fields:
                item["group_zero_target"] = torch.tensor(group_zero_target_val, dtype=torch.float32)
                item["group_pos_target_log"] = torch.tensor(
                    group_pos_target_log_val, dtype=torch.float32
                )
                item["group_pos_mask"] = torch.tensor(group_pos_mask_val, dtype=torch.bool)
        return item
