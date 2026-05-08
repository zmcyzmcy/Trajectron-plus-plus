# 第三阶段正式训练与消融实验计划

## 总体状态

状态：`[已完成]`

本阶段是基于 nuScenes mini 的 development-scale formal run，不是 full-dataset final conclusion。正式 risk-aware 消融已切换到选定 baseline variant：`int_ee_me`。

## Baseline Variant 检查

状态：`[已完成]`

- `configs/train_baseline.json` 对应 `baseline_variant=int_ee`。
- 判断依据：
  - `pred_state` 是位置预测，不是 velocity-only，因此不是 `vel_ee`。
  - 使用 `VEHICLE: Unicycle` 与 `PEDESTRIAN: SingleIntegrator` dynamics integration，因此对应 `int_ee`。
  - 未开启 map encoder，因此不是 `int_ee_me`。
  - 未开启 robot future conditioning，因此不是 `robot`。

结论：旧 `baseline_trajectronpp` 与旧 `full_dranet_stable` 20 epoch 结果作为 `int_ee preliminary reference`，不作为主 DRA-Net 公平消融。

## A. Original Trajectron++ Baseline Reproduction

状态：`[部分完成]`

已新增/校验配置：

- `configs/train_vel_ee.json`
- `configs/train_int_ee.json`
- `configs/train_int_ee_me.json`
- `configs/train_robot.json`

已正式训练：

- `baseline_int_ee_me`，20 epoch，作为 selected baseline。

未完整训练：

- `vel_ee`
- `int_ee` 独立命名配置
- `robot`

说明：时间有限，本阶段未完整复现全部原始 Trajectron++ variants。论文表格中会将未运行项标为 `not run`，不伪造结果。

## B. Risk-Aware DRA-Net Ablation On Selected Baseline

状态：`[已完成，risk_attention 为 partial run]`

selected baseline:

- `selected_baseline_variant=int_ee_me`
- `selected_baseline_checkpoint=checkpoints/baseline_int_ee_me_best.pt`
- `baseline_best_epoch=11`
- `baseline_best_val_loss=-1.5999537935623755`
- `baseline_checkpoint_mtime=2026-05-07 15:32:36`

已训练：

- `risk_embedding_only_int_ee_me`：20 epoch，加载 `baseline_int_ee_me_best.pt`
- `full_dranet_stable_int_ee_me`：20 epoch，加载 `baseline_int_ee_me_best.pt`
- `risk_attention_only_int_ee_me`：20 epoch，加载 `baseline_int_ee_me_best.pt`

说明：`risk_attention_only_int_ee_me` 曾临时完成 10 epoch partial run；该产物已归档到 `results_archive/risk_attention_only_int_ee_me_10ep_*` 与 `checkpoints_archive/risk_attention_only_int_ee_me_10ep_*`，随后已使用 `python -u` 重新完成 20 epoch 正式 run。最新日志为 `logs/risk_attention_only_int_ee_me_20epoch_rerun.log`。

新增诊断配置：

- `configs/train_full_dranet_no_risk_loss_int_ee_me.json`

用途：保留 AQM + risk embedding + risk attention，关闭 risk-weighted loss，用于判断 full stable 表现差是否由 risk-weighted loss 引起。

## 评估与分析

状态：`[已完成]`

已生成：

- `results/<experiment>/hr_eval.json`
- `results/<experiment>/hr_eval.csv`
- `results/<experiment>/risk_scores_eval.csv`
- `results/<experiment>/risk_distribution.json`
- `results/<experiment>/risk_distribution.csv`
- `results/risk_attention_only_int_ee_me/attention_analysis.json`
- `results/full_dranet_stable_int_ee_me/attention_analysis.json`
- `results/summary_general.csv`
- `results/summary_high_risk.csv`
- `results/summary_attention.csv`

HR mask source:

- baseline: `risk_mask_source=AQM_eval_only`
- risk-aware models: `risk_mask_source=model_aqm`

Attention correlation mode:

- `risk_attention_only_int_ee_me`: `batch_grouped`
- `full_dranet_stable_int_ee_me`: `batch_grouped`

说明：attention debug 中没有严格 target node grouping，因此不能解释为严格 per-target causal attention evidence。

## 重要限制

状态：`[需在论文中说明]`

- 当前仍为 nuScenes mini development-scale formal run。
- `semantic_risk_fallback_ratio=1.0` 出现在 full DRA-Net stable 结果中，说明 semantic map rule 尚未真实接入；当前风险效果主要反映 dynamic/proximity risk。
- `attention_alpha_max=1.0` 在 attention 模型中出现，说明部分 batch attention 很集中。
- high-risk threshold 需要在 full validation 或 full dataset 上重新校准。
- AQM 校准检查发现不同 ablation 的 risk 权重不一致：baseline / embedding / attention-only 使用默认 `semantic=0, dynamic=1, proximity=1`，full stable 使用 `semantic=0.4, dynamic=0.4, proximity=0.2`。详见 `AQM_CALIBRATION_REPORT.md`。

## 产物

状态：`[已完成]`

- `THIRD_PRIORITY_PREVIOUS_RESULTS_NOTE.md`
- `THIRD_PRIORITY_WORK_PLAN.md`
- `THIRD_PRIORITY_RESULTS_TABLES.md`
- `THIRD_PRIORITY_ACCEPTANCE_REPORT.md`
- `AQM_CALIBRATION_REPORT.md`
