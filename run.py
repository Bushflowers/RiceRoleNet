"""Train one RiceRoleNet configuration on a prepared, sample-level CSV."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ricerolenet.utils.io import load_yaml, merge_dicts, save_yaml, load_json, save_json

CONFIG = ROOT / "configs"
MODES = sorted(p.stem for p in CONFIG.glob("*.yaml") if p.stem != "base")
TRAITS = sorted(load_yaml(CONFIG / "SC-05.yaml")["traits"])


def settings(mode, trait, seed):
    layer = load_yaml(CONFIG / f"{mode}.yaml")
    cfg = merge_dicts(load_yaml(CONFIG / "base.yaml"), layer["shared"])
    cfg = merge_dicts(cfg, layer["traits"][trait])
    cfg["seed"] = seed
    return cfg


def split(csv, path, manifest):
    from ricerolenet.data.load_csv import load_csv
    from ricerolenet.data.feature_build import build_features
    from ricerolenet.utils.splits import create_or_load_balanced_split_manifest

    df = load_csv(str(csv))
    if not df.sample_id.is_unique or df.sample_id.isna().any() or df.plot_key.isna().any():
        raise ValueError("Expected unique sample IDs and nonempty field identifiers.")
    if manifest or path.exists():
        s = load_json(manifest or path)
        if path.exists() and s != load_json(path):
            raise ValueError("Use a new --work directory for a different split.")
    else:
        c = settings("SC-05", "agb_total", 42)
        image = c["model"]["image"]
        df = build_features(df, image["path_cols"], image["missing_cols"], str(csv))
        opts = dict(c["split"]["balanced"], task_type=c["task_type"], label_col=c["label_col"])
        with tempfile.TemporaryDirectory() as tmp:
            s = create_or_load_balanced_split_manifest(
                df, c["split"], Path(tmp) / "split.json", opts
            )
    seen, fields = set(), set()
    for name in ("train", "val", "test"):
        ids = set(s[f"{name}_ids"])
        plots = set(df.loc[df.sample_id.isin(ids), "plot_key"])
        if not plots or seen & ids or fields & plots:
            raise ValueError("Empty partition or shared samples/fields between partitions.")
        seen.update(ids)
        fields.update(plots)
    if seen != set(df.sample_id):
        raise ValueError(
            "Split and CSV IDs differ. Use the matching data or a new --work directory."
        )
    if not path.exists():
        save_json(path, s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("data/train.csv"))
    p.add_argument("--mode", choices=MODES, default="SC-05")
    p.add_argument("--trait", choices=TRAITS, default="agb_total")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument(
        "--manifest", type=Path, help="Fixed split JSON with train_ids, val_ids, test_ids"
    )
    p.add_argument("--stations", type=Path, help="Defaults to station_images beside the CSV")
    p.add_argument("--epochs", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument(
        "--scratch", action="store_true", help="Disable all pretrained weights for a local test"
    )
    p.add_argument("--show", action="store_true", help="Print the merged preset and stop")
    a = p.parse_args()
    cfg = settings(a.mode, a.trait, a.seed)
    if a.show:
        import yaml

        print(yaml.safe_dump(cfg, sort_keys=False))
        return
    work = a.work.resolve()
    csv = a.csv.resolve(strict=True)
    os.environ["RICEROLENET_WORKDIR"] = str(work)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    )
    cfg["csv_path"] = str(csv)
    cfg["station_images"]["root"] = str((a.stations or csv.parent / "station_images").resolve())
    if a.workers is not None:
        cfg["training"]["num_workers"] = a.workers
    if a.epochs is not None:
        cfg["training"]["epochs"] = a.epochs
    registry = work / "artifacts" / "baselines" / "registry.yaml"
    records = load_yaml(registry)["records"] if registry.exists() else []
    families = {"INIT-SAT": "repopt_satellite", "SC-02": "repopt_image"}
    if a.scratch:
        for key in ("image", "station"):
            cfg["model"][key].update(pretrained=False, pretrained_required=False)
        for entry in cfg.get("pretrained_init", {}).values():
            entry["enabled"] = False
    else:
        for mode, family in families.items():
            active = any(
                b["family"] == family and b["enabled"]
                for b in cfg.get("pretrained_init", {}).values()
            )
            if active and not any(
                x["baseline_family"] == family
                and x["task_name"] == a.trait
                and (work / x["archived_checkpoint_path"]).is_file()
                for x in records
            ):
                p.error(f"First train --mode {mode} --trait {a.trait} --seed 42 in this workspace.")
    split(csv, work / "artifacts" / "splits" / "split.json", a.manifest)
    parent = work / "runs" / cfg["task_name"]
    before = set(parent.glob("*"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "task.yaml"
        save_yaml(path, cfg)
        subprocess.run([sys.executable, "-m", "ricerolenet.train", "--task", str(path)], check=True)
    (run,) = set(parent.glob("*")) - before
    if a.mode in families and a.seed == 42 and not a.scratch:
        ckpt = run / "checkpoints" / "best.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        family = families[a.mode]
        records = [
            x for x in records if (x["baseline_family"], x["task_name"]) != (family, a.trait)
        ]
        records.append(
            dict(
                baseline_family=family,
                task_name=a.trait,
                status="ready",
                archived_checkpoint_path=ckpt.relative_to(work).as_posix(),
            )
        )
        save_yaml(registry, {"records": records})
    print("Run directory:", run)


if __name__ == "__main__":
    main()
