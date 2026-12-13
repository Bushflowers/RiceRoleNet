# RiceRoleNet

Code for **Multisource remote sensing for rice trait retrieval: Complementarity and fusion effects across growing seasons**.

RiceRoleNet uses satellite observations for a field-scale prediction, multiview smartphone images for a sample-specific correction, and fixed-station image sequences for temporal conditioning. Each model estimates one trait.

## Setup

Use Python 3.13 in a virtual environment. Install the PyTorch 2.9.0 and torchvision 0.24.0 wheels for your platform, then run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py --mode SC-05 --trait agb_total --show
```

The second command prints the full configuration without loading data. The field data, images and trained checkpoints are excluded from this repository.

## Inputs

Prepare one CSV row per sample. Use unique `sample_id` values, a field identifier `plot_key`, a `site_code`, an ISO `obs_date` and a target column.

| Trait | Argument | Column |
| --- | --- | --- |
| Leaf nitrogen concentration | `lnc` | `y_lnc` |
| Total aboveground biomass | `agb_total` | `y_agb_total` |
| Leaf biomass | `agb_leaf` | `y_agb_leaf` |
| Stem biomass | `agb_stem` | `y_agb_stem` |
| Panicle biomass | `agb_panicle_hurdle` | `y_agb_panicle` |
| BBCH principal growth stage | `bbch_main_cls` | `y_bbch` (1–9) |

- Satellite inputs are pre-extracted features. See [the optical columns](src/ricerolenet/data/feature_build.py) and [the base configuration](configs/base.yaml) for sensor, acquisition and missingness fields. Keep the same column schema across model comparisons.
- Smartphone image paths in `img_path_0`, `img_path_25`, `img_path_50` and `img_path_75` are relative to the CSV directory.
- Station images follow `station_images/<station_id>/YYYYMMDD-HHMMSS.jpg` beside the CSV. The default station identifier is `plot_key`. Supply `st_delta_days` and station-quality fields when available. The station-only reference also uses `st_quality_tier`, `station_availability`, `station_train_eligible` and `station_eval_eligible`.

## Train and evaluate

Train the satellite initializer and the smartphone model first. Their seed-42 checkpoints are registered automatically for fusion runs in the same workspace. The image encoders use ImageNet weights.

```bash
python run.py --csv data/train.csv --mode INIT-SAT --trait agb_total
python run.py --csv data/train.csv --mode SC-02 --trait agb_total
python run.py --csv data/train.csv --mode SC-05 --trait agb_total
```

The first run creates a field-level split under `work/`. Use `--manifest split.json` to supply the original split with `train_ids`, `val_ids` and `test_ids`. Use a separate `--work` directory for each dataset. The study uses training seeds 42, 2026 and 3407 with a fixed split. A new split will not reproduce the original sample assignments.

Training saves validation and test predictions and prints the run directory. To evaluate a labeled second season, replace `RUN_DIR` below with that directory. Evaluation loads the best checkpoint and reuses training-season preprocessing statistics.

```bash
python evaluate.py --run RUN_DIR --csv data/next_season.csv --out work/next_season
```

For a short offline check on prepared inputs, add `--scratch --epochs 1 --workers 0` to the training command. This disables pretrained initialization.

## Experiment codes

| Codes | Configuration |
| --- | --- |
| SC-01, SC-02, REF-G | Satellite, smartphone and station single-source models |
| SC-03, SC-04, SC-05 | Satellite + smartphone, satellite + station, and full RiceRoleNet |
| FS-01, FS-02 | Concatenation and equal-role attention |
| STA-P | Parallel station fusion |
| UP-0, UP-I, UP-G, UP-IG | No update, smartphone-to-satellite, station-to-satellite, and both updates |

[Model implementation](src/ricerolenet/models/ricerolenet.py) · [Training](src/ricerolenet/train.py) · [Configurations](configs)
