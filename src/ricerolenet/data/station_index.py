"""基站（station）图像索引与按日取帧工具。

本模块的 station 分支重点解决 4 个问题：
1) station_id 以子文件夹名为准（与 plot_key 对齐），不再从文件名解析；
2) 文件名时间戳解析更鲁棒：仅在文件名中搜索第一个 `YYYYMMDD-HHMMSS` 片段；
3) 构建索引时输出解析统计，便于快速定位数据命名问题；
4) 训练/评估统一为确定性抽样，避免分布不一致（仅保留数据增强的随机性）。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import re
import hashlib
import random

import pandas as pd


# 注意：我们不再从文件名解析 station_id，station_id 以子文件夹名为准。
# 文件名只用于解析时间戳；不同数据源的文件名格式可能不一致，因此只做“正则搜索”。
_TS_RE = re.compile(r"(\d{8}-\d{6})")


def _clamp_hour(value: Any, default: int) -> int:
    """把 hour 安全裁剪到 [0, 23]，无效值回退 default。"""
    try:
        hour = int(value)
    except (TypeError, ValueError):
        return int(default)
    return int(min(max(hour, 0), 23))


def _hour_in_window(hour: int, start_hour: int, end_hour: int) -> bool:
    """判断 hour 是否落在闭区间窗口；支持跨午夜（如 22~2）。"""
    if start_hour <= end_hour:
        return start_hour <= hour <= end_hour
    return hour >= start_hour or hour <= end_hour


def _extract_dt_from_filename(name: str) -> datetime:
    """从文件名（不含后缀）中解析时间戳。

    规则：在 `Path(name).stem` 中搜索第一个 `YYYYMMDD-HHMMSS` 片段，例如：
    - camera_20000101-120000.jpg
    - station-20000102-110000.jpg

    若找不到或格式非法，将抛出 ValueError，调用方负责跳过并统计。
    """
    stem = Path(name).stem
    match = _TS_RE.search(stem)
    if not match:
        raise ValueError(f"未找到时间戳片段 YYYYMMDD-HHMMSS: {name}")
    try:
        return datetime.strptime(match.group(1), "%Y%m%d-%H%M%S")
    except ValueError as e:
        raise ValueError(f"时间戳解析失败: {name}") from e


class StationImageIndex:
    """Index station images by station_id and date."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Station image root not found: {self.root}")
        self.by_station: Dict[str, Dict[datetime.date, List[Tuple[datetime, Path]]]] = {}
        # hour 过滤配置缓存：per_station_csv -> {station_id: (start_hour, end_hour)}
        self._hour_filter_cache: Dict[Path, Dict[str, Tuple[int, int]]] = {}
        self._build_index()

    def _load_hour_filter_map(self, csv_path: Path) -> Dict[str, Tuple[int, int]]:
        """加载 per-station hour 窗口映射，并缓存到内存。"""
        if csv_path in self._hour_filter_cache:
            return self._hour_filter_cache[csv_path]
        if not csv_path.exists():
            print(f"[StationImageIndex] WARNING: per_station_csv not found: {csv_path}")
            self._hour_filter_cache[csv_path] = {}
            return self._hour_filter_cache[csv_path]
        df = pd.read_csv(csv_path)
        required = {"station_id", "start_hour", "end_hour"}
        if not required.issubset(set(df.columns)):
            print(
                f"[StationImageIndex] WARNING: per_station_csv missing columns {required}; got={list(df.columns)}"
            )
            self._hour_filter_cache[csv_path] = {}
            return self._hour_filter_cache[csv_path]
        mapping: Dict[str, Tuple[int, int]] = {}
        for _, row in df.iterrows():
            station_id = str(row.get("station_id", "")).strip()
            if not station_id:
                continue
            start = _clamp_hour(row.get("start_hour"), 0)
            end = _clamp_hour(row.get("end_hour"), 23)
            mapping[station_id] = (start, end)
            alias = station_id.replace("_", "")
            if alias and alias not in mapping:
                mapping[alias] = (start, end)
        self._hour_filter_cache[csv_path] = mapping
        return mapping

    def _resolve_hour_window(self, station_id: str, hour_filter: Dict[str, Any]) -> Tuple[int, int]:
        """解析 station_id 对应的 hour 窗口；per_station 优先，否则回退 global。"""
        start_hour = _clamp_hour(hour_filter.get("start_hour", 0), 0)
        end_hour = _clamp_hour(hour_filter.get("end_hour", 23), 23)
        mode = str(hour_filter.get("mode", "global")).lower()
        if mode != "per_station":
            return start_hour, end_hour
        per_csv = hour_filter.get("per_station_csv")
        if not per_csv:
            return start_hour, end_hour
        try:
            csv_path = Path(per_csv)
        except TypeError:
            return start_hour, end_hour
        mapping = self._load_hour_filter_map(csv_path)
        if not mapping:
            return start_hour, end_hour
        key = str(station_id).strip()
        if key in mapping:
            return mapping[key]
        alias = key.replace("_", "")
        return mapping.get(alias, (start_hour, end_hour))

    def _stable_seed(
        self,
        station_id: str,
        obs_date: datetime.date,
        day: datetime.date,
        frames_per_day: int,
        window_days: int,
        max_days: int,
    ) -> int:
        key = f"{station_id}|{obs_date.isoformat()}|{day.isoformat()}|{frames_per_day}|{window_days}|{max_days}"
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    def _select_frames_near_noon(
        self,
        items: List[Tuple[datetime, Path]],
        frames_per_day: int,
        seed: int,
    ) -> List[Tuple[datetime, Path]]:
        if not items:
            return []
        if frames_per_day <= 0:
            frames_per_day = 1
        if len(items) <= frames_per_day:
            return list(items)

        day = items[0][0].date()
        noon = datetime.combine(day, time(12, 0, 0))
        rng = random.Random(seed)

        # frames_per_day == 1: choose the closest frame to 12:00 (tie -> deterministic random)
        if frames_per_day == 1:
            diffs = [abs((dt - noon).total_seconds()) for dt, _ in items]
            min_diff = min(diffs)
            candidates = [items[i] for i, d in enumerate(diffs) if d == min_diff]
            if len(candidates) == 1:
                return [candidates[0]]
            return [rng.choice(candidates)]

        # frames_per_day > 1: symmetric selection around noon
        left: List[Tuple[datetime, Path]] = []
        right: List[Tuple[datetime, Path]] = []
        for dt, path in items:
            if dt <= noon:
                left.append((dt, path))
            else:
                right.append((dt, path))

        left.sort(key=lambda x: abs((x[0] - noon).total_seconds()))
        right.sort(key=lambda x: abs((x[0] - noon).total_seconds()))

        chosen: List[Tuple[datetime, Path]] = []
        li = 0
        ri = 0

        if left and right:
            left_d = abs((left[0][0] - noon).total_seconds())
            right_d = abs((right[0][0] - noon).total_seconds())
            if left_d < right_d:
                next_side = "left"
            elif right_d < left_d:
                next_side = "right"
            else:
                next_side = rng.choice(["left", "right"])
        elif left:
            next_side = "left"
        else:
            next_side = "right"

        while len(chosen) < frames_per_day and (li < len(left) or ri < len(right)):
            if next_side == "left":
                if li < len(left):
                    chosen.append(left[li])
                    li += 1
                    next_side = "right"
                elif ri < len(right):
                    chosen.append(right[ri])
                    ri += 1
                    next_side = "left"
                else:
                    break
            else:
                if ri < len(right):
                    chosen.append(right[ri])
                    ri += 1
                    next_side = "left"
                elif li < len(left):
                    chosen.append(left[li])
                    li += 1
                    next_side = "right"
                else:
                    break

        chosen.sort(key=lambda x: x[0])
        return chosen

    def _build_index(self) -> None:
        # 解析统计：便于快速确认“station 真的进来了”，也便于定位命名异常文件。
        total_files = 0
        parsed_files = 0
        skipped_files = 0
        skipped_examples: List[str] = []

        # 先按“子文件夹”构建 day_map，然后把同一个 day_map 注册到多个 station_id key。
        # 这样 CSV 里 station_id 是否带下划线都能命中（向后兼容）。
        by_station: Dict[str, Dict[datetime.date, List[Tuple[datetime, Path]]]] = {}

        for station_dir in self.root.iterdir():
            if not station_dir.is_dir():
                continue

            # station_id 以子文件夹名为准；raw 保留原样，norm 仅去除首尾空白。
            station_id_raw = station_dir.name
            station_id_norm = station_id_raw.strip()

            day_map = defaultdict(list)
            for path in station_dir.glob("*.jpg"):
                total_files += 1
                try:
                    dt = _extract_dt_from_filename(path.name)
                except ValueError:
                    skipped_files += 1
                    if len(skipped_examples) < 5:
                        skipped_examples.append(path.name)
                    continue
                parsed_files += 1
                day_map[dt.date()].append((dt, path))

            # 按 dt 排序，保持索引结构不变：by_station[station_id][day] = list[(dt, path)]
            sorted_map: Dict[datetime.date, List[Tuple[datetime, Path]]] = {}
            for day, items in day_map.items():
                items.sort(key=lambda x: x[0])
                sorted_map[day] = items

            # 注册键：优先 raw（与文件夹名/plot_key 对齐），并兼容去下划线版本。
            keys = [station_id_raw]
            if station_id_norm and station_id_norm != station_id_raw:
                keys.append(station_id_norm)
            alias = station_id_raw.replace("_", "")
            if alias and alias != station_id_raw:
                keys.append(alias)

            # 若出现键冲突（极少见：两个不同文件夹映射到同一 alias），保留首次注册并打印提示。
            for key in keys:
                if key in by_station and by_station[key] is not sorted_map:
                    print(
                        f"[StationImageIndex] 警告：station_id key 冲突，忽略后续映射: "
                        f"key={key!r} dir={station_dir}"
                    )
                    continue
                by_station[key] = sorted_map

        self.by_station = by_station

        # 构建完成后输出解析统计（最多展示 5 个跳过样例文件名）。
        print(
            "[StationImageIndex] 索引构建完成："
            f"总文件数={total_files} 解析成功={parsed_files} 跳过={skipped_files}"
        )
        if skipped_files > 0 and skipped_examples:
            print(f"[StationImageIndex] 跳过样例（最多5个）：{skipped_examples}")

    def get_day_tokens(
        self,
        station_id: str,
        obs_date: pd.Timestamp,
        window_days: int,
        max_days: int,
        frames_per_day: int,
        is_train: bool,
        hour_filter: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Path], List[int], List[int]]:
        """???????? station ????????????/??????
        ???
        - paths: ?????????
        - deltas: ????? delta_days?obs_date - frame_day?
        - hours: ????????????0~23???? hour nuisance ??

        hour_filter??????????????????????
        - enabled: bool
        - mode: global | per_station
        - start_hour/end_hour: ??????????
        - per_station_csv: station_id,start_hour,end_hour

        ??????
        - ?? is_train ??????????????????????
        """
        obs_ts = pd.Timestamp(obs_date)
        obs_date = obs_ts.date()
        start = (obs_ts - pd.Timedelta(days=int(window_days))).date()
        frames_per_day = int(frames_per_day)
        if frames_per_day <= 0:
            frames_per_day = 1
        day_map = self.by_station.get(station_id, {})
        days = [day for day in day_map.keys() if start <= day <= obs_date]
        if not days:
            return [], [], []

        days.sort()
        if len(days) > max_days:
            days = days[-max_days:]

        paths: List[Path] = []
        deltas: List[int] = []
        hours: List[int] = []
        hour_filter_cfg = hour_filter or {}
        use_hour_filter = bool(hour_filter_cfg.get("enabled", False))
        if use_hour_filter:
            start_hour, end_hour = self._resolve_hour_window(station_id, hour_filter_cfg)
        for day in days:
            items = day_map[day]
            if not items:
                continue
            if use_hour_filter:
                # ????????? 10-14??????? ?2 ????? 8-16?????????
                items_filtered = [
                    x for x in items if _hour_in_window(int(x[0].hour), start_hour, end_hour)
                ]
                if not items_filtered:
                    start_exp = _clamp_hour(start_hour - 2, 0)
                    end_exp = _clamp_hour(end_hour + 2, 23)
                    items_filtered = [
                        x for x in items if _hour_in_window(int(x[0].hour), start_exp, end_exp)
                    ]
                if items_filtered:
                    items = items_filtered

            # ? 12:00 ???????????????????
            seed = self._stable_seed(
                station_id=str(station_id),
                obs_date=obs_date,
                day=day,
                frames_per_day=frames_per_day,
                window_days=window_days,
                max_days=max_days,
            )
            chosen = self._select_frames_near_noon(items, frames_per_day, seed)
            for dt, path in chosen:
                paths.append(path)
                deltas.append((obs_date - day).days)
                hours.append(int(dt.hour))

        return paths, deltas, hours
