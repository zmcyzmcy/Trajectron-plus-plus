# Path Sync Inspection Report

Inspection date: 2026-05-28

Scope: read-only inspection of code, configs, and current data/output layout. No training was started. No data files were moved, deleted, or renamed. This report is the only intended content change.

## 1. Current Local Project Structure

Key structure observed under `E:\HKU\dissertation\week4\Trajectron-plus-plus - codex2`:

```text
Trajectron-plus-plus - codex2/
├── .conda/
├── .git/
├── checkpoints/
├── checkpoints_archive/
├── config/
│   ├── config.json
│   └── nuScenes.json
├── configs/
│   ├── train_baseline.json
│   ├── train_full_dranet.json
│   ├── train_int_ee.json
│   ├── train_int_ee_me.json
│   └── ... 48 training config files total
├── experiments/
│   ├── nuScenes/
│   │   ├── devkit/
│   │   ├── icons/
│   │   ├── models/
│   │   │   ├── int_ee/
│   │   │   ├── int_ee_me/
│   │   │   ├── robot/
│   │   │   └── vel_ee/
│   │   ├── results/
│   │   ├── v1.0-mini/
│   │   │   ├── maps/
│   │   │   ├── samples/
│   │   │   ├── sweeps/
│   │   │   └── v1.0-mini/
│   │   │       ├── category.json
│   │   │       ├── scene.json
│   │   │       ├── sample.json
│   │   │       └── ...
│   │   ├── evaluate.py
│   │   ├── helper.py
│   │   └── process_data.py
│   ├── pedestrians/
│   │   ├── models/
│   │   ├── plots/
│   │   ├── raw/
│   │   │   ├── eth/
│   │   │   ├── hotel/
│   │   │   ├── univ/
│   │   │   ├── zara1/
│   │   │   └── zara2/
│   │   ├── results/
│   │   ├── evaluate.py
│   │   └── process_data.py
│   └── processed/
│       ├── eth_train.pkl
│       ├── hotel_train.pkl
│       ├── nuScenes_train_mini_full.pkl
│       ├── nuScenes_val_mini_full.pkl
│       ├── nuScenes_test_mini_full.pkl
│       ├── nuScenes_train_mini_full_semantic_polygon_ped_lane_cached.pkl
│       └── ... 26 .pkl files total
├── logs/
├── results/
├── scripts/
├── trajectron/
│   ├── argument_parser.py
│   ├── train.py
│   └── ...
├── .gitignore
├── README.md
└── requirements.txt
```

`experiments/pedestrians` is both an experiment/code directory and a data directory. It contains `process_data.py`, `evaluate.py`, model/result folders, and raw pedestrian dataset folders. Treating the whole directory as disposable data would risk hiding useful code unless the repo is reorganized later.

Root-level `train.py`, `evaluate.py`, and `processdata.py` were not found. Main entry points found are:

- `trajectron/train.py`
- `experiments/nuScenes/process_data.py`
- `experiments/nuScenes/evaluate.py`
- `experiments/pedestrians/process_data.py`
- `experiments/pedestrians/evaluate.py`
- several analysis/debug scripts under `scripts/`

## 2. Current Path Sources In Code And Config

### Absolute Paths

No active Python source or JSON config, excluding generated outputs and archives, appears to hard-code `E:\HKU`, `C:\`, `D:\`, `/root/`, or `/root/autodl-tmp`.

Absolute Windows paths do exist in historical/generated artifacts such as `results/**`, `recovery_backups/**`, `checkpoints/*.manifest.json`, and older Markdown reports such as `ENV_SETUP_PLAN.md:119`. These are not necessarily runtime path dependencies, but they should not be used as portable configs.

Risk: generated result JSON/CSV files record machine-local paths. They are useful provenance, but should not be copied into future config logic.

### Training Data, Checkpoint, Log, And Result Paths

`trajectron/train.py` already uses config values or command-line overrides for the main training paths:

| File | Line | Current snippet | Risk / meaning |
| --- | ---: | --- | --- |
| `trajectron/argument_parser.py` | 90-93 | `--data_dir` | CLI can override processed data directory. |
| `trajectron/argument_parser.py` | 95-103 | `--train_data_dict`, `--eval_data_dict` | CLI can override pkl filenames. |
| `trajectron/argument_parser.py` | 105-115 | `--log_dir`, `--checkpoint_dir`, `--results_dir` | CLI can override outputs. |
| `trajectron/train.py` | 916-925 | defaults from config or `experiments/processed`, `logs`, `checkpoints`, `results` | Good: relative defaults. Risk: defaults are mini-oriented unless config changes filenames. |
| `trajectron/train.py` | 1035-1036 | `train_data_path = os.path.join(args.data_dir, args.train_data_dict)` | Training consumes processed pkl only; raw nuScenes dataroot is not needed for normal pkl training unless semantic map API is used. |
| `trajectron/train.py` | 1088-1089 | `eval_data_path = os.path.join(args.data_dir, args.eval_data_dict)` | Same for validation/evaluation pkl. |
| `trajectron/train.py` | 1010-1013 | `results_dir`, best/last checkpoint paths | Output roots are config/CLI controlled. |

Representative configs hard-code relative project paths and mini pkl names:

| File | Line | Current snippet | Risk / meaning |
| --- | ---: | --- | --- |
| `configs/train_baseline.json` | 4-9 | `data_dir: experiments/processed`, `nuScenes_train_mini_full.pkl`, `logs`, `checkpoints`, `results` | Portable paths, but tied to mini processed filenames. |
| `configs/train_full_dranet.json` | 4-9 | same pattern | Portable paths, mini filenames. |
| `configs/train_int_ee.json` | 2, 4-9 | `base_config: experiments/nuScenes/models/int_ee/config.json` plus mini pkl names | Base config is relative and portable if `experiments/nuScenes/models` exists on both machines. |
| `configs/train_int_ee_me.json` | 2, 4-9 | `base_config: experiments/nuScenes/models/int_ee_me/config.json` plus mini pkl names | Same. |
| many risk configs | 4-5 | `nuScenes_train_mini_full_semantic...pkl` | Full AutoDL pkl names must not accidentally reuse mini names unless intentionally generated with those names. |

### nuScenes Raw Data Reading

`experiments/nuScenes/process_data.py` defines raw nuScenes paths via required CLI args:

| File | Line | Current snippet | Risk / meaning |
| --- | ---: | --- | --- |
| `experiments/nuScenes/process_data.py` | 589-592 | `--data`, `--version`, `--output_path` are required | Good: no hard-coded version/path in preprocessing entry point. |
| `experiments/nuScenes/process_data.py` | 511-514 | `process_data(data_path, version, output_path, ...)`; `NuScenes(version=version, dataroot=data_path)` | Raw data location and version are parameterized. |
| `experiments/nuScenes/process_data.py` | 93-99 | `_resolve_nuscenes_dataroot` accepts either parent dataroot or nested version dir | Helpful compatibility, but the canonical dataroot should still be the parent containing `v1.0-mini` or `v1.0-trainval`. |
| `experiments/nuScenes/process_data.py` | 569-572 | output filename `nuScenes_<split>[_mini]_full[_semantic].pkl` | Full trainval outputs will omit `_mini`; mini outputs include `_mini`. |

Current README examples:

| File | Line | Current snippet | Risk / meaning |
| --- | ---: | --- | --- |
| `README.md` | 50 | `python process_data.py --data=./v1.0-mini --version="v1.0-mini" --output_path=../processed` | Works with current nested mini layout because resolver handles it, but canonical dataroot should be parent. |
| `README.md` | 53 | `python process_data.py --data=./v1.0 --version="v1.0-trainval" --output_path=../processed` | Old full example may not match planned AutoDL symlink name. Prefer `--data experiments/nuScenes --version v1.0-trainval`. |

### Semantic Map / nuScenesMap Dataroot

Semantic map logic has its own dataroot path source:

| File | Line | Current snippet | Risk / meaning |
| --- | ---: | --- | --- |
| `trajectron/model/components/risk/anomaly_quantification.py` | 742-743 | `semantic_nuscenes_dataroot`, fallback `nuscenes_dataroot`, fallback `experiments/nuScenes` | Good relative fallback. Add explicit config field for local/AutoDL to avoid ambiguity. |
| `trajectron/model/components/risk/anomaly_quantification.py` | 27-34 | `_get_nuscenes_map` checks `maps`, then special-cases `v1.0-mini` | Helpful for mini, but not symmetrical for `v1.0-trainval` nested layouts. Better keep symlink target with `maps/` at dataroot root. |
| `configs/train_risk_attention_only_int_ee_me_semantic_polygon.json` | 12 | `"semantic_nuscenes_dataroot": "experiments/nuScenes"` | Portable relative path. Good model for new configs. |
| `scripts/precompute_polygon_semantic_scores.py` | 110 | `--dataroot default='experiments/nuScenes/v1.0-mini'` | Mini-specific default points to version folder. Make explicit in future configs/commands. |
| `scripts/precompute_polygon_vehicle_pedestrian_semantic_scores.py` | 559 | `--dataroot default='experiments/nuScenes/v1.0-mini'` | Same risk. |
| `scripts/debug_global_xy_metadata.py` | 148-151 | defaults `data_dir=experiments/processed`, `eval_data_dict=nuScenes_val_mini_full_semantic.pkl`, `dataroot=experiments/nuScenes`, `version=v1.0-mini` | Debug defaults are mini-specific; okay for local, but use explicit args on AutoDL. |
| `scripts/debug_nuscenes_map_api.py` | 48 | `--dataroot default='experiments/nuScenes'` | Portable relative default. |

### Environment Variables

The project-specific training/preprocessing path logic does not currently use environment variables such as `NUSCENES_DATA`, `NUSCENES_VERSION`, `PROCESSED_DIR`, `RESULTS_DIR`, or `CHECKPOINT_DIR`.

The bundled nuScenes devkit tests use `os.environ['NUSCENES']`, but those are devkit tests/examples, not this project's training workflow.

## 3. Recommended Unified Path Strategy

### Recommended Option A: Project-Relative Paths + Local/AutoDL Configs

Use the same project-relative paths on both machines:

Local Windows:

```text
dataroot = experiments/nuScenes
version = v1.0-mini
processed_dir = experiments/processed
results_dir = results
checkpoint_dir = checkpoints
log_dir = logs
```

AutoDL Linux:

```text
dataroot = experiments/nuScenes
version = v1.0-trainval
processed_dir = experiments/processed
results_dir = results
checkpoint_dir = checkpoints
log_dir = /root/autodl-tmp/logs
```

On AutoDL, create symlinks so the project still sees the same relative paths:

```bash
experiments/nuScenes  -> /root/autodl-tmp/data/nuscenes-full
experiments/processed -> /root/autodl-tmp/data/processed
experiments/pedestrians -> /root/autodl-tmp/data/pedestrians  # optional, only if pedestrian data is externalized
```

Pros:

- Minimal code changes.
- Keeps JSON configs readable and version-controlled.
- Works with current `resolve_repo_path` behavior.
- Avoids hard-coded Windows/Linux absolute paths inside code.
- Makes commands nearly identical across Windows and Linux.

Cons:

- Requires correct symlink setup on AutoDL.
- Windows symlink behavior is different, so do not rely on Windows symlinks unless needed.
- `experiments/pedestrians` currently contains code plus data, so symlinking the whole folder would hide tracked scripts unless it is reorganized first.

Recommendation: use Option A as the primary strategy.

### Backup Option B: Environment Variables

Potential fields:

```text
NUSCENES_DATA
NUSCENES_VERSION
PROCESSED_DIR
RESULTS_DIR
CHECKPOINT_DIR
LOG_DIR
```

Pros:

- Very flexible for clusters and temporary storage.
- Can keep configs machine-agnostic if code reads env vars.
- Useful for one-off experiments.

Cons:

- Requires code changes because current project-specific code does not read these env vars.
- Harder to reproduce from a saved JSON config alone.
- Easy to launch with a stale shell environment.

Recommendation: add env-var support only as a secondary fallback later, after local/AutoDL config files are stable.

## 4. Recommended Target Directory Structure

### Windows Local Target

Keep current data in place:

```text
E:\HKU\dissertation\week4\Trajectron-plus-plus - codex2\
└── experiments/
    ├── nuScenes/
    │   └── v1.0-mini/
    │       ├── maps/
    │       ├── samples/
    │       ├── sweeps/
    │       └── v1.0-mini/
    ├── processed/
    │   ├── nuScenes_train_mini_full*.pkl
    │   ├── nuScenes_val_mini_full*.pkl
    │   └── pedestrian pkl files
    └── pedestrians/
        ├── raw/
        ├── process_data.py
        └── evaluate.py
```

No data move is needed for Windows in the first implementation stage.

### AutoDL Linux Target

```text
/root/autodl-tmp/projects/Trajectron-plus-plus-codex2/
├── configs/
├── config/
├── experiments/
│   ├── nuScenes -> /root/autodl-tmp/data/nuscenes-full
│   ├── processed -> /root/autodl-tmp/data/processed
│   └── pedestrians/
├── results/
├── checkpoints/
└── trajectron/

/root/autodl-tmp/data/
├── nuscenes-full/
│   ├── maps/
│   ├── samples/
│   ├── sweeps/
│   └── v1.0-trainval/
├── processed/
│   ├── nuScenes_train_full*.pkl
│   ├── nuScenes_val_full*.pkl
│   └── nuScenes_test_full*.pkl
└── pedestrians/  # optional external copy if needed

/root/autodl-tmp/logs/
```

Important: because `experiments/pedestrians` contains scripts, do not replace it with a symlink until pedestrian code/data are separated or those scripts are also available in the symlink target.

## 5. Recommended New Or Modified Config Files

Do not edit existing configs yet. Add new machine/dataset configs in a later implementation step:

### `configs/local_mini.json`

Suggested fields:

```json
{
  "base_config": "configs/train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json",
  "experiment_name": "local_mini_smoke",
  "data_root": "experiments/nuScenes",
  "version": "v1.0-mini",
  "data_dir": "experiments/processed",
  "processed_dir": "experiments/processed",
  "train_data_dict": "nuScenes_train_mini_full_semantic_polygon_ped_lane_cached.pkl",
  "eval_data_dict": "nuScenes_val_mini_full_semantic_polygon_ped_lane_cached.pkl",
  "semantic_nuscenes_dataroot": "experiments/nuScenes",
  "semantic_cache_dir": "results/semantic_polygon_debug",
  "results_dir": "results",
  "checkpoint_dir": "checkpoints",
  "log_dir": "logs"
}
```

### `configs/autodl_full_trainval.json`

Suggested fields:

```json
{
  "base_config": "configs/train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json",
  "experiment_name": "autodl_full_trainval",
  "data_root": "experiments/nuScenes",
  "version": "v1.0-trainval",
  "data_dir": "experiments/processed",
  "processed_dir": "experiments/processed",
  "train_data_dict": "nuScenes_train_full_semantic_polygon_ped_lane_cached.pkl",
  "eval_data_dict": "nuScenes_val_full_semantic_polygon_ped_lane_cached.pkl",
  "semantic_nuscenes_dataroot": "experiments/nuScenes",
  "semantic_cache_dir": "results/semantic_polygon_debug",
  "results_dir": "results",
  "checkpoint_dir": "checkpoints",
  "log_dir": "/root/autodl-tmp/logs"
}
```

Notes:

- `data_root` and `version` are not currently consumed by `trajectron/train.py`; they are recommended for preprocessing scripts and future consistency.
- Current training consumes `data_dir`, `train_data_dict`, and `eval_data_dict`.
- Full pkl filenames should use `nuScenes_train_full...pkl` and `nuScenes_val_full...pkl`, matching `process_data.py` behavior when version does not contain `mini`.
- `log_dir` may intentionally be absolute on AutoDL if logs must live outside the repo. If strict portability is preferred, symlink `logs -> /root/autodl-tmp/logs` and keep `"log_dir": "logs"`.

## 6. Recommended `.gitignore` Additions

Current `.gitignore` includes `logs/`, `processed/`, `__pycache__/`, and `*.log`, but it does not explicitly ignore:

- `experiments/nuScenes/`
- `experiments/processed/`
- `experiments/pedestrians/raw/`
- `results/`
- `checkpoints/`
- model checkpoint extensions such as `*.pt`, `*.pth`, `*.ckpt`
- processed pickle files `*.pkl`

Recommended additions for a later patch:

```gitignore
# Large/local datasets
experiments/nuScenes/
experiments/processed/
experiments/pedestrians/raw/

# Training outputs
results/
checkpoints/
logs/

# Model/data artifacts
*.pkl
*.pt
*.pth
*.ckpt
*.log

# Python cache
__pycache__/
*.py[cod]
```

Caution: ignoring all of `experiments/pedestrians/` is not recommended right now because it contains source files. Prefer `experiments/pedestrians/raw/`, `experiments/pedestrians/results/`, and possibly `experiments/pedestrians/models/`.

## 7. Recommended Sync Workflow

### Git-Based Code Sync

Use Git for source code, configs, scripts, and docs:

```powershell
git status --short
git add trajectron scripts experiments configs config docs README.md .gitignore
git commit -m "path sync config preparation"
git push
```

On AutoDL:

```bash
cd /root/autodl-tmp/projects
git clone <repo-url> Trajectron-plus-plus-codex2
# or, if already cloned:
cd /root/autodl-tmp/projects/Trajectron-plus-plus-codex2
git pull
```

Sync these through Git:

- `trajectron/`
- `scripts/`
- `config/`
- `configs/`
- `experiments/nuScenes/*.py`, `experiments/nuScenes/models/**/config.json`, devkit code if intentionally vendored
- `experiments/pedestrians/*.py`
- `docs/`
- `README.md`
- dependency files

Do not sync these through Git:

- raw nuScenes full dataset
- raw/processed pkl data
- checkpoints
- results
- TensorBoard logs
- local `.conda/`

### `scp` / `rsync` Alternative

If Git is not available for a quick transfer, sync only code-like files:

```bash
rsync -av --delete \
  --exclude ".git/" \
  --exclude ".conda/" \
  --exclude "experiments/nuScenes/v1.0-mini/" \
  --exclude "experiments/processed/" \
  --exclude "results/" \
  --exclude "checkpoints/" \
  --exclude "logs/" \
  ./ root@<autodl-host>:/root/autodl-tmp/projects/Trajectron-plus-plus-codex2/
```

### AutoDL Symlink Setup

Run from project root on AutoDL:

```bash
cd /root/autodl-tmp/projects/Trajectron-plus-plus-codex2
mkdir -p /root/autodl-tmp/data/processed /root/autodl-tmp/logs
mkdir -p experiments

# Only run these when the target directories already contain the intended data.
ln -sfn /root/autodl-tmp/data/nuscenes-full experiments/nuScenes
ln -sfn /root/autodl-tmp/data/processed experiments/processed
```

For pedestrians, prefer leaving `experiments/pedestrians` as repo code unless it is separated later.

### AutoDL Path Check

```bash
pwd
readlink -f experiments/nuScenes
readlink -f experiments/processed
test -d experiments/nuScenes/maps
test -d experiments/nuScenes/samples
test -d experiments/nuScenes/sweeps
test -d experiments/nuScenes/v1.0-trainval
ls -lh experiments/processed
```

## 8. Safety Check Commands

### Windows PowerShell

Run from local project root:

```powershell
Get-Location

Get-ChildItem -Force
Get-ChildItem -Force experiments
Get-ChildItem -Force experiments\nuScenes
Get-ChildItem -Force experiments\nuScenes\v1.0-mini
Test-Path experiments\nuScenes\v1.0-mini\maps
Test-Path experiments\nuScenes\v1.0-mini\samples
Test-Path experiments\nuScenes\v1.0-mini\sweeps
Test-Path experiments\nuScenes\v1.0-mini\v1.0-mini

Get-ChildItem experiments\processed -File |
  Where-Object { $_.Extension -in ".pkl", ".json", ".csv" } |
  Select-Object Name, Length, LastWriteTime

rg -n "E:\\HKU|C:\\|D:\\|/root/|/root/autodl-tmp|experiments[\\/]+nuScenes|v1\.0-mini|v1\.0-trainval|processed|checkpoints|results" `
  -S -g "*.py" -g "*.json" -g "*.md" `
  -g "!results/**" -g "!logs/**" -g "!checkpoints/**" -g "!recovery_backups/**" -g "!snapshots/**"
```

### AutoDL Linux Bash

Run from AutoDL:

```bash
df -h /root/autodl-tmp

cd /root/autodl-tmp/projects/Trajectron-plus-plus-codex2
pwd

ls -lah /root/autodl-tmp/data/nuscenes-full
test -d /root/autodl-tmp/data/nuscenes-full/maps
test -d /root/autodl-tmp/data/nuscenes-full/samples
test -d /root/autodl-tmp/data/nuscenes-full/sweeps
test -d /root/autodl-tmp/data/nuscenes-full/v1.0-trainval

mkdir -p experiments
ln -sfn /root/autodl-tmp/data/nuscenes-full experiments/nuScenes
ln -sfn /root/autodl-tmp/data/processed experiments/processed

readlink -f experiments/nuScenes
readlink -f experiments/processed
ls -lah experiments/nuScenes/maps | head
ls -lah experiments/nuScenes/v1.0-trainval | head
ls -lah experiments/processed

python - <<'PY'
import os
for p in [
    "experiments/nuScenes/maps",
    "experiments/nuScenes/samples",
    "experiments/nuScenes/sweeps",
    "experiments/nuScenes/v1.0-trainval",
    "experiments/processed",
]:
    print(p, os.path.exists(p), os.path.realpath(p))
PY
```

## 9. Risks And Notes

- nuScenes devkit `dataroot` should usually be the directory containing `v1.0-mini` or `v1.0-trainval`, not the version directory itself. The current local layout has `experiments/nuScenes/v1.0-mini/v1.0-mini/*.json`; the project resolver tolerates this, but the cleaner target is `experiments/nuScenes/v1.0-mini/*.json` or a parent dataroot whose child is `v1.0-mini`.
- Full nuScenes data should not be synced back to local Windows.
- Mini processed pkl and full processed pkl must not be mixed. Keep names explicit: `*_mini_full*.pkl` for mini, `*_full*.pkl` without `mini` for trainval full.
- Windows path separators (`\`) and Linux path separators (`/`) should not be embedded in code. Use `os.path.join`, `pathlib`, JSON relative paths, and CLI args.
- AutoDL `/root/autodl-pub` is a public/read-only style data path. Do not write training outputs there.
- Training outputs should go under `/root/autodl-tmp`, not the system disk.
- Do not symlink over `experiments/pedestrians` until its source scripts are separated from raw data.
- Generated result files may contain absolute provenance paths. That is acceptable as historical metadata but should not be reused as config input.
- `scripts/precompute_polygon_semantic_scores.py` and `scripts/precompute_polygon_vehicle_pedestrian_semantic_scores.py` have mini-specific dataroot defaults. On AutoDL, always pass `--dataroot experiments/nuScenes` explicitly unless these defaults are refactored.

## 10. Next Implementation Plan

Step 1: Confirm this report.

Step 2: Back up existing `configs/` before changes.

Step 3: Add `configs/local_mini.json` and `configs/autodl_full_trainval.json`.

Step 4: Refactor path reading logic only where needed:

- optionally add env-var fallback after JSON/CLI paths;
- make semantic precompute script defaults dataset-neutral;
- keep `trajectron/train.py` command-line overrides as the top priority.

Step 5: Run a local mini smoke test with explicit config and tiny batch limits.

Step 6: Upload/sync code to AutoDL, excluding data, pkl, logs, results, and checkpoints.

Step 7: Create AutoDL symlinks for `experiments/nuScenes` and `experiments/processed`.

Step 8: Run an AutoDL full smoke test after full processed pkl files exist.

Step 9: Start formal full training only after path checks and smoke test pass.
