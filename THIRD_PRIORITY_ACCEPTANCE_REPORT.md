# 第三阶段验收报告

## 总体结论

状态：`[完成]`

第三阶段已经完成基于 nuScenes mini 的 development-scale formal run、统一 HR evaluation、risk distribution、attention analysis、summary CSV 汇总和论文表格草稿生成。可以进入第四阶段论文写作与图表整理，但当前结果不能作为 full-dataset final conclusion。

关键限制：

- `configs/train_baseline.json` 的 `baseline_variant=int_ee`，不是主实验最终 selected baseline。
- 主 DRA-Net 消融已切换到 `selected_baseline_variant=int_ee_me`。
- `risk_attention_only_int_ee_me` 已重新完成 20 epoch；best epoch 为 10。
- `full_dranet_stable_int_ee_me` 的 `semantic_risk_fallback_ratio=1.0`，semantic map rule 尚未真实接入，当前风险效果主要反映 dynamic/proximity risk。

## Baseline Variant 记录

- `configs/train_baseline.json`: `baseline_variant=int_ee`
- `selected_baseline_variant`: `int_ee_me`
- `selected_baseline_config`: `configs/train_int_ee_me.json`
- `baseline_checkpoint_used_by_risk_models`: `checkpoints/baseline_int_ee_me_best.pt`
- `baseline_best_epoch`: 11
- `baseline_best_val_loss`: -1.5999537935623755
- `baseline_checkpoint_mtime`: 2026-05-07 15:32:36

旧 `baseline_trajectronpp` 与 `full_dranet_stable` 属于 `int_ee preliminary reference`，不作为主 selected-baseline 消融结论。

## 训练完成状态

| Experiment | Config | Epochs | Best Epoch | Best Val Loss | Checkpoint | Loss Finite | Notes |
|---|---|---:|---:|---:|---|---|---|
| baseline_int_ee_me | `configs/train_int_ee_me.json` | 20 | 11 | -1.599954 | `checkpoints/baseline_int_ee_me_best.pt` | yes | selected baseline |
| risk_embedding_only_int_ee_me | `configs/train_risk_embedding_only_int_ee_me.json` | 20 | 13 | -1.643922 | `checkpoints/risk_embedding_only_int_ee_me_best.pt` | yes | loaded selected baseline |
| risk_attention_only_int_ee_me | `configs/train_risk_attention_only_int_ee_me.json` | 20 | 10 | -1.876360 | `checkpoints/risk_attention_only_int_ee_me_best.pt` | yes | attention warnings |
| full_dranet_stable_int_ee_me | `configs/train_full_dranet_stable_int_ee_me.json` | 20 | 19 | -0.151536 | `checkpoints/full_dranet_stable_int_ee_me_best.pt` | yes | semantic fallback active |

加载 baseline checkpoint：

- `risk_embedding_only_int_ee_me`: baseline 权重可部分加载，risk embedding missing keys 为 expected，risk embedding 相关 shape mismatch 被跳过。
- `risk_attention_only_int_ee_me`: baseline 权重可部分加载，risk attention missing keys 为 expected。
- `full_dranet_stable_int_ee_me`: baseline 权重可部分加载，risk embedding / risk attention missing keys 为 expected。

## HR Metrics 状态

所有四个 selected-baseline 实验的 `hr_metric_status=computed`，均基于逐 agent prediction/ground truth/risk 对齐。

| Experiment | risk_mask_source | HR-ADE@0.2 | HR-FDE@0.2 | HR-minADE@0.2 | HR-minFDE@0.2 | high_risk_count@0.2 | high_risk_count@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | AQM_eval_only | 0.868727 | 1.665834 | 0.290402 | 0.466539 | 1128 | 1128 |
| risk_embedding_only_int_ee_me | model_aqm | 0.881660 | 1.693705 | 0.288782 | 0.468504 | 1123 | 1123 |
| risk_attention_only_int_ee_me | model_aqm | 0.798676 | 1.559504 | 0.290364 | 0.493991 | 1125 | 1125 |
| full_dranet_stable_int_ee_me | model_aqm | 2.500551 | 4.868693 | 0.744041 | 1.258351 | 22 | 0 |

解释：

- `risk_attention_only_int_ee_me` 在 HR-ADE/FDE 上最好，且已补齐 20 epoch；但 AQM 分数仍高度集中，需谨慎解释。
- `full_dranet_stable_int_ee_me` 在 threshold=0.2 下只有 22 个高风险 agent，HR 指标方差可能较大；threshold=0.5 无高风险 agent。
- baseline / embedding / attention-only 的 AQM 风险分数整体偏高，0.2 和 0.5 都覆盖约 97% agent，阈值区分度不足。

推荐论文主阈值：暂用 `0.2` 做 mini 分析，但必须说明 threshold 需要在完整 validation set 上重新校准。

## Risk Distribution 状态

所有分布均来自 per-agent eval risk score，`source=per_agent_eval`。

| Experiment | mean | max | std | P90 | P95 | P99 | high_ratio@0.2 | high_ratio@0.5 | semantic_fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 0.864589 | 1.000000 | 0.170748 | 0.968340 | 0.970891 | 1.000000 | 0.972414 | 0.972414 | 0.0 |
| risk_embedding_only_int_ee_me | 0.863870 | 1.000000 | 0.170893 | 0.968351 | 0.970891 | 1.000000 | 0.972294 | 0.972294 | 0.0 |
| risk_attention_only_int_ee_me | 0.862578 | 1.000000 | 0.174375 | 0.968338 | 0.970891 | 1.000000 | 0.970664 | 0.970664 | 0.0 |
| full_dranet_stable_int_ee_me | 0.175484 | 0.477620 | 0.044279 | 0.193668 | 0.194178 | 0.256258 | 0.019147 | 0.000000 | 1.0 |

注意：

- Full DRA-Net Stable 的 semantic fallback 为 1.0；实验不能声称完整 semantic risk 已生效。
- Full DRA-Net Stable 的风险分布更适合做 threshold sensitivity；0.5 对 mini val 过严。
- 其他三个实验的风险分数明显偏高，说明 AQM calibration 仍需进一步检查。

## Attention Analysis

| Experiment | mode | corr | median corr | high attention | low attention | high edges | low edges | files | edges | stale risk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| risk_attention_only_int_ee_me | batch_grouped | 0.612315 | 0.973529 | 0.240705 | 0.180042 | 61 | 5656 | 80 | 5717 | false |
| full_dranet_stable_int_ee_me | batch_grouped | 0.411567 | 0.541976 | 0.182178 | 0.189893 | 53 | 5289 | 80 | 5342 | false |

解释：

- 两个模型的 attention-risk correlation 为正，但 `correlation_mode=batch_grouped`，不是 per-target correlation。
- 高风险边数量较少，尤其 full stable 只有 53 条，因此解释性证据是 preliminary。
- `attention_alpha_max=1.0` 出现，说明部分 batch attention 较集中，需要在第四阶段图表中谨慎展示。

## 结果文件

- `results/summary_general.csv`
- `results/summary_high_risk.csv`
- `results/summary_attention.csv`
- `THIRD_PRIORITY_RESULTS_TABLES.md`
- `THIRD_PRIORITY_WORK_PLAN.md`
- `THIRD_PRIORITY_PREVIOUS_RESULTS_NOTE.md`
- `AQM_CALIBRATION_REPORT.md`

## 已发现并修复的问题

- `train.py` 曾用 CLI 默认值覆盖 JSON boolean，导致 `use_map_encoding` / `incl_robot_node` 等配置不能按 JSON 生效；已修复为 CLI 显式传参优先，否则使用 JSON。
- `NullSummaryWriter` 缺少 `add_images`，导致 map encoder 训练中断；已补 no-op 方法。
- `analyze_risk_distribution.py` 原来只写全局 `results/risk_distribution.json`，多实验会互相覆盖；已改为同时写入 `results/<experiment>/risk_distribution.json/csv`。
- `evaluate_high_risk_metrics.py` 已加入 general ADE/FDE/minADE/minFDE 和 `risk_mask_source`。
- 已新增 `configs/train_full_dranet_no_risk_loss_int_ee_me.json`，用于检查 full stable 表现差是否由 risk-weighted loss 引起。

## 仍需注意的问题

- 当前仍是 nuScenes mini，不能作为 full dataset final conclusion。
- semantic map rule 尚未真实接入，full DRA-Net Stable 的 semantic fallback 为 1.0。
- `risk_attention_only_int_ee_me` 曾有 10 epoch partial 产物；现已归档并补齐 20 epoch。最新 rerun 日志在 `logs/risk_attention_only_int_ee_me_20epoch_rerun.log`。
- AQM 校准检查发现：baseline / embedding / attention-only 使用默认 `semantic=0, dynamic=1, proximity=1`，full stable 使用 `semantic=0.4, dynamic=0.4, proximity=0.2`。因此当前 risk_score 分布不完全公平，详见 `AQM_CALIBRATION_REPORT.md`。
- AQM 在 baseline / embedding / attention-only 中风险分数过高，阈值区分度不足。
- TensorBoardX 仍有 Windows PermissionError，但已 fallback 到 CSV/JSON/checkpoint，不阻断训练。
- `augment=false` 是为了避开当前 mini pkl 的 `scene.augment()` unknown opcode 兼容问题；这不是原始 full recipe 的完全复现。
- `node_freq_mult_train=false` 是 mini-scale controlled comparison 设置，不是原始 nuScenes full recipe。

## 第四阶段建议

建议进入第四阶段，但定位为“论文实验草稿与可视化整理”，不是最终 full-dataset 结论。

建议下一步：

- 绘制 train/val loss 曲线。
- 绘制 risk distribution 和 threshold sensitivity。
- 绘制 high-risk qualitative cases。
- 对 `full_dranet_stable_int_ee_me` 重点说明 semantic fallback 和小样本 high-risk limitation。
- 若时间允许，在完整 validation set 或更多 epoch 上重训 selected baseline 与 full DRA-Net。
- 若论文需要强结论，应补充真实 semantic map rule 或明确作为 limitation。
