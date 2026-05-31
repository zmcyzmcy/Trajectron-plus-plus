# Cleanup Inventory Report

Inspection date: 2026-05-28

Scope: inventory only. No files were deleted, moved, renamed, or trained. This report is the only new artifact intended by this pass.

## Current Clutter Summary

The project is currently mixing several layers in one working tree:

- Core source code: `trajectron/`, core config under `config/`, and experiment entry scripts under `experiments/nuScenes/` and `experiments/pedestrians/`.
- Research iteration scripts: many one-off analysis, debug, calibration, semantic precompute, and audit scripts under `scripts/`.
- Mini data and processed artifacts: local nuScenes mini data under `experiments/nuScenes/v1.0-mini/` and pkl files under `experiments/processed/`.
- Training outputs: root `results/`, `checkpoints/`, and `logs/` contain many local mini runs, TensorBoard run folders, per-epoch JSON/CSV, attention debug `.pt` tensors, and best/last checkpoint files.
- Archives and recovery folders: `checkpoints_archive/`, `results_archive/`, `logs_archive/`, `recovery_backups/`, and `snapshots/` preserve previous experiments and recovery states.
- Local environment/editor/cache: `.conda/`, `.pytest_cache/`, `.vscode/`, `__pycache__/`.
- Top-level Markdown reports from previous phases, which are useful provenance but not needed for a clean AutoDL runtime sync.

The main cleanup principle should be: keep source, reproducible configs, and small docs in Git; keep data, checkpoints, logs, and generated results outside Git and outside code sync.

## File Classification Table

| Category | Current locations | Examples / count | AutoDL sync recommendation |
| --- | --- | --- | --- |
| Core source code | `trajectron/` | `train.py`, `argument_parser.py`, `model/`, `environment/`, `evaluation/`, `utils/`, tests | Sync through Git. |
| Training entry files | `trajectron/train.py`, `trajectron/test_online.py` | Main training uses `--config`, `--data_dir`, `--checkpoint_dir`, `--results_dir` | Sync. |
| nuScenes experiment code | `experiments/nuScenes/` | `process_data.py`, `evaluate.py`, `helper.py`, `kalman_filter.py` | Sync these `.py` files and model config folders; do not sync raw mini data. |
| Pedestrian experiment code | `experiments/pedestrians/` | `process_data.py`, `evaluate.py`, `eval_vel_cmds.txt` | Sync code; do not sync `raw/`, `models/`, `results/`, `plots/` unless explicitly needed. |
| Base model configs | `config/` | `config.json`, `nuScenes.json` | Sync. |
| Training configs | `configs/` | 48 JSON files | Sync candidate/active configs; archive/debug configs can remain in repo short-term but should be separated later. |
| Analysis/debug scripts | `scripts/` | 23 scripts, including semantic precompute, calibration, audits, diagnostics | Sync only scripts needed to reproduce the formal workflow; archive one-off scripts later. |
| Local raw data | `experiments/nuScenes/v1.0-mini/`, `experiments/pedestrians/raw/` | maps/samples/sweeps and raw ETH/UCY-style pedestrian data | Do not sync to AutoDL through Git. Keep local only. |
| Processed pkl files | `experiments/processed/` | 26 `.pkl` files, including mini nuScenes and pedestrian splits | Do not sync through Git. Recreate or copy intentionally as data artifacts. |
| Checkpoints/models | `checkpoints/`, `checkpoints_archive/`, `experiments/*/models/` | many `.pt` files; root checkpoint dir includes formal and ablation checkpoints | Do not sync through Git. Keep selected checkpoints only if needed for warm start. |
| Results/logs/TensorBoard | `results/`, `logs/`, `experiments/*/results/` | per-run JSON/CSV, attention debug `.pt`, TensorBoard log dirs | Do not sync to clean AutoDL repo. Preserve locally or archive. |
| Archive/backup/recovery | `checkpoints_archive/`, `results_archive/`, `logs_archive/`, `recovery_backups/`, `snapshots/` | smoke archives, recovery backups, previous snapshots | Do not sync to AutoDL. Keep locally until thesis results are frozen. |
| Local environment/cache | `.conda/`, `.pytest_cache/`, `.vscode/`, `__pycache__/` | environment and IDE/cache files | Never sync to AutoDL through Git. |
| Documentation/provenance | `docs/`, root `*_REPORT.md`, `*_PLAN.md` | previous reports and current path/cleanup reports | Sync only current docs needed for reproducibility; old reports can be archived later. |

Observed generated artifact counts from the working tree scan:

- `experiments/processed/`: 26 `.pkl` files.
- Whole tree approximate artifact counts: 39 `.pkl`, 3063 `.pt`, 2 `.pth`, 71 `.log`.
- The recursive artifact count produced path-length / missing-item warnings under deep `attention_debug` archive paths; that itself is evidence that generated debug tensors should not be part of a clean sync path.

## Config Inventory

Interpretation notes:

- Fields are effective values after resolving `base_config` inheritance.
- `mini` means current pkl names are mini-oriented or the config name refers to mini-derived artifacts.
- `semantic` means semantic, polygon, pedestrian/lane cached semantic data, or semantic risk settings are present.
- `risk_attention` means the effective config enables risk attention or is named as a risk-attention experiment.
- `residual_gated` means residual/gate/gated variants are present.
- `smoke_debug` means the config appears to be calibration, debug, ablation, variant, restored, robot/vel-only, risk-field, or other exploratory work.
- `classification` is a recommendation, not a file operation.

| Config | Experiment | Base config | Data dir | Train pkl | Eval pkl | mini | semantic | risk_attention | residual/gated | smoke/debug | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `train_baseline.json` | `baseline_trajectronpp` | `config/nuScenes.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | no | no | no | active |
| `train_full_dranet.json` | `full_dranet` | `config/nuScenes.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | yes | yes | no | no | active |
| `train_full_dranet_no_risk_loss_int_ee_me.json` | `full_dranet_no_risk_loss_int_ee_me` | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | yes | no | no | unknown |
| `train_full_dranet_stable.json` | `full_dranet_stable` | `configs/train_full_dranet.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | yes | yes | no | no | unknown |
| `train_full_dranet_stable_int_ee_me.json` | `full_dranet_stable_int_ee_me` | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | yes | yes | no | no | unknown |
| `train_full_dranet_stable_int_ee_me_calibrated.json` | `full_dranet_stable_int_ee_me_calibrated` | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | yes | no | yes | archive |
| `train_int_ee.json` | `baseline_int_ee` | `experiments/nuScenes/models/int_ee/config.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | no | no | no | active |
| `train_int_ee_me.json` | `baseline_int_ee_me` | `experiments/nuScenes/models/int_ee_me/config.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | no | no | no | candidate |
| `train_risk_attention_gated_init15_int_ee_me_semantic_polygon_ped_lane_cached.json` | `risk_attention_gated_init15_int_ee_me_semantic_polygon_ped_lane_cached` | gated base | `experiments/processed` | `nuScenes_train_mini_full_semantic_polygon_ped_lane_cached.pkl` | `nuScenes_val_mini_full_semantic_polygon_ped_lane_cached.pkl` | yes | yes | yes | yes | yes | archive |
| `train_risk_attention_gated_init2_int_ee_me_semantic_polygon_ped_lane_cached.json` | `risk_attention_gated_init2_int_ee_me_semantic_polygon_ped_lane_cached` | gated base | `experiments/processed` | same ped-lane cached mini pkl | same ped-lane cached mini pkl | yes | yes | yes | yes | yes | archive |
| `train_risk_attention_gated_int_ee_me_semantic_polygon_ped_lane_cached.json` | `risk_attention_gated_int_ee_me_semantic_polygon_ped_lane_cached` | `train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | yes | no | unknown |
| `train_risk_attention_only.json` | `risk_attention_only` | `configs/train_full_dranet.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | yes | yes | no | no | unknown |
| `train_risk_attention_only_int_ee_me.json` | `risk_attention_only_int_ee_me` | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | yes | no | no | unknown |
| `train_risk_attention_only_int_ee_me_calibrated.json` | `risk_attention_only_int_ee_me_calibrated` | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | yes | no | yes | archive |
| `train_risk_attention_only_int_ee_me_semantic.json` | `risk_attention_only_int_ee_me_semantic` | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | yes | yes | no | no | unknown |
| `train_risk_attention_only_int_ee_me_semantic_calibrated_blend025_cached.json` | calibrated blend 0.25 | ped-lane cached base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_attention_only_int_ee_me_semantic_calibrated_blend050_cached.json` | calibrated blend 0.50 | ped-lane cached base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_attention_only_int_ee_me_semantic_calibrated_cached.json` | calibrated cached | ped-lane cached base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_attention_only_int_ee_me_semantic_polygon.json` | semantic polygon | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full_semantic.pkl` | `nuScenes_val_mini_full_semantic.pkl` | yes | yes | yes | no | no | unknown |
| `train_risk_attention_only_int_ee_me_semantic_polygon_cached.json` | semantic polygon cached | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full_semantic_polygon_cached.pkl` | `nuScenes_val_mini_full_semantic_polygon_cached.pkl` | yes | yes | yes | no | no | unknown |
| `train_risk_attention_only_int_ee_me_semantic_polygon_ped_cached.json` | semantic polygon ped cached | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full_semantic_polygon_ped_cached.pkl` | `nuScenes_val_mini_full_semantic_polygon_ped_cached.pkl` | yes | yes | yes | no | no | unknown |
| `train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json` | raw semantic risk attention | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full_semantic_polygon_ped_lane_cached.pkl` | `nuScenes_val_mini_full_semantic_polygon_ped_lane_cached.pkl` | yes | yes | yes | no | no | candidate |
| `train_risk_attention_only_int_ee_semantic_polygon_ped_lane_cached.json` | int_ee ped-lane cached | `configs/train_int_ee.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | no | unknown |
| `train_risk_attention_only_robot_semantic_polygon_ped_lane_cached.json` | robot variant | `configs/train_robot.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_attention_only_vel_ee_semantic_polygon_ped_lane_cached.json` | vel_ee variant | `configs/train_vel_ee.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_attention_residual_gate_attention_ft_int_ee_me_semantic_polygon_ped_lane_cached.json` | residual gated attention ft | raw semantic risk attention base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | yes | no | candidate |
| `train_risk_attention_residual_gate_attention_ft_restored_20ep_int_ee_me_semantic_polygon_ped_lane_cached.json` | restored 20ep residual gate | restored residual base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | yes | yes | archive |
| `train_risk_attention_residual_gate_attention_ft_restored_int_ee_me_semantic_polygon_ped_lane_cached.json` | restored residual gate | residual gate base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | yes | yes | archive |
| `train_risk_attention_residual_gate_gateonly_int_ee_me_semantic_polygon_ped_lane_cached.json` | gate-only residual | raw semantic risk attention base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | yes | no | unknown |
| `train_risk_attention_residual_gate_gateonly_restored_int_ee_me_semantic_polygon_ped_lane_cached.json` | restored gate-only | raw semantic risk attention base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | yes | yes | archive |
| `train_risk_embedding_only.json` | risk embedding only | `configs/train_full_dranet.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | yes | no | no | yes | archive |
| `train_risk_embedding_only_int_ee_me.json` | risk embedding int_ee_me | `configs/train_int_ee_me.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | no | no | yes | archive |
| `train_risk_feature_attention_int_ee_me_semantic_polygon_ped_cached.json` | risk feature attention | `configs/train_int_ee_me.json` | `experiments/processed` | polygon ped cached mini pkl | polygon ped cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_feature_only_int_ee_me_semantic_polygon_ped_cached.json` | risk feature only | `configs/train_int_ee_me.json` | `experiments/processed` | polygon ped cached mini pkl | polygon ped cached mini pkl | yes | yes | no | no | yes | archive |
| `train_risk_field_attention_beta01_int_ee_me_semantic_polygon_ped_lane_cached.json` | risk field beta01 | `configs/train_int_ee_me.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_beta03_int_ee_me_semantic_polygon_ped_lane_cached.json` | risk field beta03 | `configs/train_int_ee_me.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered risk field | risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_norm_p95_442_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered norm p95 442 | centered risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_norm_p95_451_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered norm p95 451 | centered risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_norm_p95_sem_dom_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered norm semantic dominant | centered risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_sem_dom_tiny_prox_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered semantic dominant tiny proximity | centered risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_sem_dyn_no_prox_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered semantic/dynamic no proximity | centered risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_centered_sem_only_v2_int_ee_me_semantic_polygon_ped_lane_cached.json` | centered semantic only v2 | centered risk-field base | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached.json` | risk field attention | `configs/train_int_ee_me.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_no_prox_int_ee_me_semantic_polygon_ped_lane_cached.json` | risk field no proximity | `configs/train_int_ee_me.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_risk_field_attention_sem_only_int_ee_me_semantic_polygon_ped_lane_cached.json` | risk field semantic only | `configs/train_int_ee_me.json` | `experiments/processed` | ped-lane cached mini pkl | ped-lane cached mini pkl | yes | yes | yes | no | yes | archive |
| `train_robot.json` | `baseline_robot` | `experiments/nuScenes/models/robot/config.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | no | no | yes | archive |
| `train_vel_ee.json` | `baseline_vel_ee` | `experiments/nuScenes/models/vel_ee/config.json` | `experiments/processed` | `nuScenes_train_mini_full.pkl` | `nuScenes_val_mini_full.pkl` | yes | no | no | no | yes | archive |

## Formal AutoDL Full Configs To Preserve

For full 4090D experiments, the current mini configs should be treated as templates. The likely formal set is:

| Formal purpose | Current source config to preserve | Required full-data adjustment |
| --- | --- | --- |
| Full baseline `int_ee_me` | `configs/train_int_ee_me.json` | New full config should use `nuScenes_train_full.pkl` and `nuScenes_val_full.pkl`, keep base `experiments/nuScenes/models/int_ee_me/config.json`. |
| Full raw semantic risk attention | `configs/train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json` | New full config should use `nuScenes_train_full_semantic_polygon_ped_lane_cached.pkl` and `nuScenes_val_full_semantic_polygon_ped_lane_cached.pkl`; keep raw semantic settings. |
| Full residual gated risk attention | `configs/train_risk_attention_residual_gate_attention_ft_int_ee_me_semantic_polygon_ped_lane_cached.json` | New full config should use full semantic cached pkl names and ensure `load_checkpoint` points to an AutoDL-available checkpoint or is intentionally unset. |

Recommended future names:

- `configs/autodl_full_baseline_int_ee_me.json`
- `configs/autodl_full_raw_semantic_risk_attention.json`
- `configs/autodl_full_residual_gated_risk_attention.json`

Do not modify the existing mini configs until the new full configs are created and tested.

## Recommended Keep List

Sync to AutoDL through Git:

- `.gitignore`, `.gitmodules`, `README.md`, `requirements.txt`
- `config/config.json`, `config/nuScenes.json`
- `configs/` candidate and active configs, plus newly created AutoDL full configs later
- `trajectron/` source code, including `trajectron/train.py`
- `experiments/nuScenes/process_data.py`, `evaluate.py`, `helper.py`, `kalman_filter.py`
- `experiments/nuScenes/models/*/config.json`
- `experiments/pedestrians/process_data.py`, `evaluate.py`, `eval_vel_cmds.txt` if pedestrian baselines remain relevant
- selected `scripts/` needed for formal pipeline: semantic precompute scripts, `collect_results.py`, high-risk evaluation, and diagnostics that are part of the final reproducibility story
- `docs/path_sync_inspection_report.md` and this cleanup report

Keep locally but do not put in Git:

- `experiments/nuScenes/v1.0-mini/`
- `experiments/processed/*.pkl`
- `experiments/pedestrians/raw/`
- root `results/`, `checkpoints/`, `logs/`
- `checkpoints_archive/`, `results_archive/`, `logs_archive/`, `recovery_backups/`, `snapshots/`
- `.conda/`, `.pytest_cache/`, `.vscode/`, all `__pycache__/`

Absolutely do not delete:

- raw mini data and processed pkl files until full reproducibility is confirmed
- best checkpoints used by reports, especially residual gate and raw semantic risk attention checkpoints
- archive/recovery folders until all thesis tables and final runs have been frozen
- `experiments/nuScenes/devkit/` unless dependency installation is deliberately changed

## Recommended Archive List

Archive means "leave out of clean AutoDL sync and keep locally or in a separate storage location"; it does not mean delete.

- Top-level historical phase reports: `FIRST_PRIORITY_*`, `SECOND_PRIORITY_*`, `THIRD_PRIORITY_*`, `AQM_*`, `SEMANTIC_*`, `RISK_*`, `UPDATED_RESULTS_*`, `PROJECT_WORK_PLAN.md`, `ENV_SETUP_PLAN.md`
- `results/*` run folders from local mini experiments
- `logs/*` TensorBoard folders
- `checkpoints/*` old local mini checkpoints, except any explicitly needed warm-start checkpoint
- `checkpoints_archive/`, `results_archive/`, `logs_archive/`
- `recovery_backups/`, `snapshots/`
- debug-heavy config families: calibrated blends, risk field beta/centered variants, feature-only/embedding-only variants, restored variants, robot/vel-only variants, init2/init15 gated variants

## Recommended `.gitignore` Changes

Current `.gitignore` already includes:

- `logs/`
- `__pycache__/`
- `.conda/`
- `.venv`
- `*.log`

Recommended additions:

```gitignore
# Local datasets and processed data
experiments/nuScenes/v1.0-mini/
experiments/processed/
experiments/pedestrians/raw/

# Generated experiment outputs
results/
checkpoints/
logs/
checkpoints_archive/
results_archive/
logs_archive/
recovery_backups/
snapshots/

# Binary model/data artifacts
*.pkl
*.pt
*.pth
*.ckpt

# Local editor/cache
.vscode/
.pytest_cache/
```

Important: do not ignore all of `experiments/nuScenes/`, because it contains `process_data.py`, `evaluate.py`, `helper.py`, model config folders, and the vendored devkit. Do not ignore all of `experiments/pedestrians/`, because it contains `process_data.py` and `evaluate.py`.

## AutoDL Sync Rules

### Git Workflow

Preferred clean path:

```bash
git status --short
git add trajectron scripts config configs experiments/nuScenes/*.py experiments/pedestrians/*.py docs README.md requirements.txt .gitignore
git commit -m "prepare clean autodl experiment structure"
git push
```

On AutoDL:

```bash
cd /root/autodl-tmp/projects
git clone <repo-url> Trajectron-plus-plus-codex2
# or:
cd /root/autodl-tmp/projects/Trajectron-plus-plus-codex2
git pull
```

### rsync Exclude Rules

Use only if Git is not enough:

```bash
rsync -av --delete \
  --exclude ".git/" \
  --exclude ".conda/" \
  --exclude ".venv/" \
  --exclude ".pytest_cache/" \
  --exclude ".vscode/" \
  --exclude "__pycache__/" \
  --exclude "experiments/nuScenes/v1.0-mini/" \
  --exclude "experiments/processed/" \
  --exclude "experiments/pedestrians/raw/" \
  --exclude "results/" \
  --exclude "checkpoints/" \
  --exclude "logs/" \
  --exclude "checkpoints_archive/" \
  --exclude "results_archive/" \
  --exclude "logs_archive/" \
  --exclude "recovery_backups/" \
  --exclude "snapshots/" \
  --exclude "*.pkl" \
  --exclude "*.pt" \
  --exclude "*.pth" \
  --exclude "*.ckpt" \
  ./ root@<autodl-host>:/root/autodl-tmp/projects/Trajectron-plus-plus-codex2/
```

AutoDL should supply full data through external storage/symlinks:

```bash
cd /root/autodl-tmp/projects/Trajectron-plus-plus-codex2
mkdir -p /root/autodl-tmp/data/processed /root/autodl-tmp/logs
ln -sfn /root/autodl-tmp/data/nuscenes-full experiments/nuScenes
ln -sfn /root/autodl-tmp/data/processed experiments/processed
```

If `experiments/nuScenes` is synced as code, do not blindly replace the whole directory with a symlink unless the code files are also available. A safer long-term layout is to keep code in `experiments/nuScenes/` and symlink only `experiments/nuScenes/v1.0-trainval` or use a project-relative `data_root` that points to a symlinked data folder.

## Next Safe Implementation Plan

Step 1: Review this report and agree on the three formal AutoDL configs.

Step 2: Update `.gitignore` only after confirming which generated outputs are intentionally tracked or untracked.

Step 3: Add new full configs instead of editing existing mini configs:

- `configs/autodl_full_baseline_int_ee_me.json`
- `configs/autodl_full_raw_semantic_risk_attention.json`
- `configs/autodl_full_residual_gated_risk_attention.json`

Step 4: Create a clean sync branch and commit only source, configs, scripts, docs, and dependency files.

Step 5: On AutoDL, clone/pull into `/root/autodl-tmp/projects/Trajectron-plus-plus-codex2`.

Step 6: Attach full data and processed dirs using symlinks or explicit config paths.

Step 7: Run path-only checks first; do not start formal training until paths, pkl names, and checkpoint warm-start references are verified.

Step 8: Run a tiny smoke test on AutoDL only after full processed pkl files exist.

Step 9: Start formal full experiments and keep logs/checkpoints/results under `/root/autodl-tmp`, not the system disk.
