# AutoDL Cleanup Implementation Summary

Implementation date: 2026-05-28

## 1. Files Changed

Modified:

- `.gitignore`

Added:

- `configs/autodl_full_baseline_int_ee_me.json`
- `configs/autodl_full_raw_semantic_risk_attention.json`
- `configs/autodl_full_residual_gated_risk_attention.json`
- `docs/autodl_cleanup_implementation_summary.md`

No existing mini config was modified.

## 2. `.gitignore` Rules Added

Added missing low-risk ignore rules:

```gitignore
# Local datasets and processed data
experiments/nuScenes/v1.0-mini/
experiments/processed/
experiments/pedestrians/raw/

# Generated experiment outputs
results/
checkpoints/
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
```

Not duplicated because they already existed:

- `logs/`
- `.pytest_cache/`

The rules do not ignore all of `experiments/nuScenes/`, all of `experiments/pedestrians/`, `experiments/nuScenes/models/`, or `experiments/nuScenes/*.py`.

## 3. New AutoDL Full Configs

| New config | Template | Purpose |
| --- | --- | --- |
| `configs/autodl_full_baseline_int_ee_me.json` | `configs/train_int_ee_me.json` | Full baseline `int_ee_me`. |
| `configs/autodl_full_raw_semantic_risk_attention.json` | `configs/train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json` | Full raw semantic risk attention. |
| `configs/autodl_full_residual_gated_risk_attention.json` | `configs/train_risk_attention_residual_gate_attention_ft_int_ee_me_semantic_polygon_ped_lane_cached.json` | Full residual gated risk attention. |

## 4. Full Data Files In New Configs

| Config | `train_data_dict` | `eval_data_dict` |
| --- | --- | --- |
| `autodl_full_baseline_int_ee_me.json` | `nuScenes_train_full.pkl` | `nuScenes_val_full.pkl` |
| `autodl_full_raw_semantic_risk_attention.json` | `nuScenes_train_full_semantic_polygon_ped_lane_cached.pkl` | `nuScenes_val_full_semantic_polygon_ped_lane_cached.pkl` |
| `autodl_full_residual_gated_risk_attention.json` | `nuScenes_train_full_semantic_polygon_ped_lane_cached.pkl` | `nuScenes_val_full_semantic_polygon_ped_lane_cached.pkl` |

## 5. Absolute Path Check

Checked the three new AutoDL configs for:

- `E:\`
- `C:\`
- `D:\`
- `/root/`
- `/root/autodl-tmp`

Result: no local Windows absolute paths and no hard-coded Linux absolute paths were found in the new configs.

The template configs did not contain `semantic_nuscenes_dataroot`, `data_root`, or `version`, so those fields were not added during this low-risk pass.

## 6. Checkpoint Risk

`configs/autodl_full_residual_gated_risk_attention.json` no longer defaults to loading the old mini/local checkpoint. Its warm-start field is now blank:

```json
"load_checkpoint": ""
```

For formal residual gated full training, wait until the raw semantic full training has completed on AutoDL, then explicitly specify the full raw semantic checkpoint, for example:

```bash
--load_checkpoint checkpoints/autodl_full_raw_semantic_risk_attention_best.pt
```

Alternatively, first confirm the exact `train.py` / config checkpoint naming rule and then specify the real AutoDL checkpoint path.

Do not start the residual gated full run until this is confirmed.

## 7. Suggested Git Add Commands

Use explicit paths, not `git add .`:

```bash
git add .gitignore
git add configs/autodl_full_baseline_int_ee_me.json
git add configs/autodl_full_raw_semantic_risk_attention.json
git add configs/autodl_full_residual_gated_risk_attention.json
git add docs/autodl_cleanup_implementation_summary.md
git add docs/path_sync_inspection_report.md
git add docs/cleanup_inventory_report.md
```

Review `git status --short` before staging because this working tree already contains many unrelated modified/untracked files.

## 8. Explicit Non-Actions

This implementation did not:

- delete files;
- move files;
- replace directories with symlinks;
- modify existing mini configs;
- start training;
- run `git add .`;
- run `git commit`;
- run destructive commands such as `rm`, `del`, `rmdir`, or `Remove-Item`.
