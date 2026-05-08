# 第三阶段论文结果表格草稿

说明：本阶段结果基于 nuScenes mini，是 development-scale formal run，不是 full-dataset final conclusion。`full_dranet_stable_int_ee_me` 的 `semantic_risk_fallback_ratio=1.0`，说明 semantic map rule 尚未真实接入，当前 risk-aware 效果主要反映 dynamic/proximity risk。

## Table A: Original Trajectron++ Variants

| Variant | Experiment | Epochs | ADE | FDE | minADE | minFDE | Val Loss | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| vel_ee | not run | NA | NA | NA | NA | NA | NA | 配置已准备，未训练 |
| int_ee | baseline_trajectronpp | 20 | NA | NA | NA | NA | -1.623966 | preliminary reference，旧 `train_baseline.json` 对应此 variant |
| int_ee_me | baseline_int_ee_me | 20 | 0.868116 | 1.663675 | 0.285834 | 0.459011 | -1.599954 | selected baseline |
| robot | not run | NA | NA | NA | NA | NA | NA | 配置已准备，未训练 |

## Table B: Risk-Aware Ablation On Selected Baseline int_ee_me

| Model | Epochs | ADE | FDE | minADE | minFDE | Val Loss | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| Trajectron++ baseline int_ee_me | 20 | 0.868116 | 1.663675 | 0.285834 | 0.459011 | -1.599954 | risk mask from AQM eval only |
| Risk Embedding Only | 20 | 0.887068 | 1.701994 | 0.285295 | 0.462195 | -1.643922 | risk distribution heavily high-risk |
| Risk Attention Only | 20 | 0.793957 | 1.548144 | 0.285453 | 0.484530 | -1.876360 | best epoch=10 |
| Full DRA-Net Stable | 20 | 0.972424 | 1.899570 | 0.302551 | 0.510443 | -0.151536 | semantic risk fallback，threshold 0.2 样本很少 |

## Table C: High-Risk Prediction Performance @ threshold=0.2

| Model | HR-ADE@0.2 | HR-FDE@0.2 | HR-minADE@0.2 | HR-minFDE@0.2 | High-risk Count | HR Metric Status |
|---|---:|---:|---:|---:|---:|---|
| Trajectron++ baseline int_ee_me | 0.868727 | 1.665834 | 0.290402 | 0.466539 | 1128 | computed |
| Risk Embedding Only | 0.881660 | 1.693705 | 0.288782 | 0.468504 | 1123 | computed |
| Risk Attention Only | 0.798676 | 1.559504 | 0.290364 | 0.493991 | 1125 | computed |
| Full DRA-Net Stable | 2.500551 | 4.868693 | 0.744041 | 1.258351 | 22 | computed, high-risk count small |

## Table D: Threshold Sensitivity For Full DRA-Net Stable

| Threshold | High-risk Ratio | High-risk Count | HR-ADE | HR-FDE | HR-minADE | HR-minFDE |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.971279 | 1116 | 0.975485 | 1.907761 | 0.306196 | 0.518805 |
| 0.2 | 0.019147 | 22 | 2.500551 | 4.868693 | 0.744041 | 1.258351 |
| 0.3 | 0.009574 | 11 | 2.223616 | 4.284051 | 0.717186 | 1.210143 |
| 0.5 | 0.000000 | 0 | null | null | null | null |

## Table E: Attention Interpretability

| Model | Correlation Mode | Attention-Risk Correlation | Median Corr | High-risk Attention Mean | Low-risk Attention Mean | Num High-risk Edges | Num Low-risk Edges | Num Files | Num Edges |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Risk Attention Only | batch_grouped | 0.612315 | 0.973529 | 0.240705 | 0.180042 | 61 | 5656 | 80 | 5717 |
| Full DRA-Net Stable | batch_grouped | 0.411567 | 0.541976 | 0.182178 | 0.189893 | 53 | 5289 | 80 | 5342 |

解释限制：`batch_grouped` 只提供 preliminary evidence，不是严格 per-target attention causality。Full DRA-Net Stable 的高风险边只有 53 条，解释性分析需要在更大 validation set 上复核。

## Calibration Note

当前表格仍是第三阶段 development-scale diagnostic result。AQM 校准检查发现：baseline / embedding / attention-only 由于未显式设置 risk 权重，使用了默认 `semantic=0, dynamic=1, proximity=1`；full stable 使用 `semantic=0.4, dynamic=0.4, proximity=0.2`。因此 risk_score 分布不完全公平。详见 `AQM_CALIBRATION_REPORT.md`。

已新增后续诊断配置：

- `configs/train_full_dranet_no_risk_loss_int_ee_me.json`
