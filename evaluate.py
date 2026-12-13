"""Evaluate a trained model on a new season, using frozen training statistics."""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from ricerolenet.data.load_csv import load_csv
from ricerolenet.data.feature_build import build_features
from ricerolenet.data.preprocess import Preprocessor
from ricerolenet.data.sequence_dataset import RiceSequenceDataset
from ricerolenet.data.station_index import StationImageIndex
from ricerolenet.models.ricerolenet import RiceRoleNet
from ricerolenet.utils.supervision import build_supervision_runtime_view, normalize_supervision_cfg
from ricerolenet.utils.station_role import (
    attach_station_role,
    assert_model_contract,
    assert_outputs_contract,
)
from ricerolenet.utils.station_observed_only import (
    normalize_station_domain_cfg,
    apply_station_observed_filter_to_split,
    G_ONLY_HARD_EXCLUDE_CATEGORIES,
)
from ricerolenet.utils.mixed_eval import (
    init_prediction_state,
    collect_predictions,
    accumulate_prediction_state,
    finalize_predictions,
    _classification_metrics_for_frame,
)
from ricerolenet.utils.metrics_reg import regression_metrics
from ricerolenet.utils.metrics_hurdle import hurdle_metrics
from ricerolenet.train import (
    _sync_sat_tab_model_dims_from_preprocessor,
    _resolve_performance_runtime,
    _apply_performance_runtime,
    _configure_model_performance,
    _autocast_context,
)

KEYS = [
    "sat_tab_num",
    "sat_tab_cat",
    "sat_present",
    "station_images",
    "station_delta_days",
    "station_mask",
    "station_hour",
    "station_prior_num",
    "station_prior_site_code",
    "station_quality_tier",
    "station_availability_code",
    "station_quality_observed_code",
    "station_recent_days_30",
    "station_last_delta_30",
    "station_observed_mask",
    "images",
    "img_mask",
    "base_group_index",
]


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save(p, x):
    Path(p).write_text(json.dumps(clean(x), ensure_ascii=False, indent=2), encoding="utf-8")


def frame_metrics(cfg, f):
    y = f.y_true.to_numpy()
    p = f.y_pred.to_numpy()
    if cfg["task_type"] == "classification":
        return _classification_metrics_for_frame(cfg, y.astype(int) - 1, p.astype(int) - 1)
    if cfg["task_type"] == "hurdle":
        return hurdle_metrics(y, p, (y > 0).astype(int), f["sample_nonzero_prob"].to_numpy())
    return regression_metrics(y, p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--stations", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, workers, sub = args.run.resolve(), args.workers, args.out
    if sub.exists():
        raise FileExistsError(f"Choose a new output directory: {sub}")
    df = load_csv(str(args.csv))
    cfg = normalize_supervision_cfg(
        yaml.safe_load((source / "resolved_config.yaml").read_text(encoding="utf-8"))
    )

    cfg["csv_path"] = str(args.csv.resolve())
    station_dir = args.stations or args.csv.resolve().parent / "station_images"
    cfg["station_images"]["root"] = str(station_dir)
    index = StationImageIndex(station_dir) if cfg["modalities"]["station"] else None
    for branch in ["image", "station"]:
        cfg["model"][branch]["pretrained"] = False
        cfg["model"][branch]["pretrained_required"] = False
    cfg["training"]["num_workers"] = workers
    cfg["training"]["batch_size"] = 8
    role = attach_station_role(cfg)
    runtime = build_supervision_runtime_view(cfg)
    assert runtime["final_output_unit"] == "sample" and (
        not runtime["has_base"] or runtime["base_input_unit"] == "sample"
    ), {k: runtime.get(k) for k in ["final_output_unit", "base_input_unit", "has_base"]}
    image_cfg = copy.deepcopy(cfg["model"]["image"])
    if not cfg["modalities"]["image"]:
        image_cfg["path_cols"] = []
        image_cfg["missing_cols"] = []
    features = build_features(
        df, image_cfg.get("path_cols", []), image_cfg.get("missing_cols", []), cfg["csv_path"]
    )
    domain_cfg = normalize_station_domain_cfg(cfg)
    if domain_cfg.get("enabled"):
        excludes = set(domain_cfg.get("exclude_from_eval") or [])
        if role.mode == "g_only":
            excludes.update(G_ONLY_HARD_EXCLUDE_CATEGORIES)
        features, _ = apply_station_observed_filter_to_split(
            features,
            split_name="external",
            use_eval_eligibility=True,
            mode=domain_cfg["mode"],
            exclude_categories=sorted(excludes),
        )
    tabstats = source / "artifacts/sat_tab_preprocess.json"
    priorstats = source / "artifacts/station_prior_preprocess.json"
    tab = (
        Preprocessor.from_stats(json.loads(tabstats.read_text(encoding="utf-8")))
        if cfg["modalities"]["satellite"]
        else None
    )
    prior = json.loads(priorstats.read_text(encoding="utf-8")) if priorstats.is_file() else None
    if cfg["modalities"]["station"] and cfg["station_images"]["temporal_prior"].get(
        "enabled", False
    ):
        assert prior is not None
    dataset = RiceSequenceDataset(
        features,
        runtime["dataset_cfg"],
        image_cfg,
        cfg["csv_path"],
        cfg["rep_weighting"],
        is_train=False,
        modalities=cfg["modalities"],
        satellite_cfg=cfg.get("satellite", {}),
        station_cfg=cfg["station_images"],
        station_index=index if cfg["modalities"]["station"] else None,
        sat_tab_preprocessor=tab,
        station_prior_stats=prior,
    )
    assert dataset.is_train is False
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        **({"prefetch_factor": 2} if workers else {}),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perf = _resolve_performance_runtime(cfg, device=device)
    _apply_performance_runtime(perf)
    _sync_sat_tab_model_dims_from_preprocessor(cfg, tab)
    model = RiceRoleNet(cfg).to(device)
    assert_model_contract(role, model)
    _configure_model_performance(model, perf)

    state = torch.load(source / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    torch.manual_seed(int(cfg["seed"]))
    np.random.seed(int(cfg["seed"]))
    ps = init_prediction_state()
    coverage = []
    start = time.time()
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            kwargs = {k: batch[k].to(device, non_blocking=True) for k in KEYS if k in batch}
            with _autocast_context(perf, device=device):
                pred = model(**kwargs)
            assert_outputs_contract(role, pred)
            collected = collect_predictions(cfg, pred, batch, device)
            accumulate_prediction_state(ps, cfg, pred, batch, collected)
            sm = batch["station_mask"]
            im = batch["img_mask"]
            ids = batch["sample_id"]
            for j, sid in enumerate(ids):
                coverage.append(
                    {
                        "sample_id": str(sid),
                        "station_frames_used": int(sm[j].sum()),
                        "phone_views_used": int(im[j].sum()),
                        "sat_present": float(batch["sat_present"][j].item())
                        if "sat_present" in batch
                        else 0,
                    }
                )
            if i == 0 or (i + 1) % 20 == 0:
                print(
                    f"Evaluating {i + 1}/{len(loader)} elapsed={time.time() - start:.1f}s",
                    flush=True,
                )
    final = finalize_predictions(cfg, ps, split_name="external", save_dir=None)
    frame = final["raw"]["prediction_frame"]
    cover = pd.DataFrame(coverage)
    frame = frame.merge(cover, on="sample_id", how="left", validate="one_to_one")
    excluded = frame.iloc[:0].copy()
    if role.mode == "g_only":
        excluded = frame[frame.station_frames_used.eq(0)].copy()
        frame = frame[frame.station_frames_used.gt(0)].copy()
    assert frame.sample_id.is_unique and np.isfinite(frame.y_pred).all()
    metrics = frame_metrics(cfg, frame)
    sub.mkdir(parents=True, exist_ok=False)
    frame.to_csv(sub / "predictions.csv", index=False, encoding="utf-8-sig")

    save(sub / "metrics.json", metrics)
    print(f"Saved {len(frame)} predictions to {sub}")


if __name__ == "__main__":
    main()
