# AQM 校准版补充实验报告

## 总体结论

`recommended_main_model_for_thesis = risk_attention_only_int_ee_me_calibrated`

`recommended_claim = 在 nuScenes mini 的 development-scale 实验中，统一 AQM 权重后，risk-aware attention 相比 int_ee_me baseline 在 average-case ADE/FDE 和 threshold=0.18 的 high-risk ADE/FDE 上均有改善；full DRA-Net 组合在当前实现下不如 risk-attention-only，尤其 risk embedding 与 risk-weighted loss 可能扰动了原 Trajectron++ 表征。`

本报告的主结论只基于 calibrated ablation results。previous uncalibrated diagnostic results 只用于说明为什么需要校准：旧实验中 baseline/risk_attention 与 full stable 的 AQM 权重不一致，导致 risk_score 分布不可直接公平比较。

## 校准设置

所有 calibrated risk-aware 实验，以及 baseline 的 calibrated HR mask，统一使用：

```json
{
  "aqm_weight_source": "cli_override_calibrated",
  "risk_semantic_weight": 0.0,
  "risk_dynamic_weight": 0.4,
  "risk_proximity_weight": 0.2
}
```

semantic map rule 当前仍未真实接入，`semantic_score=0`。因此 calibrated risk 主要反映 dynamic/proximity risk，不能声称完整 semantic risk 已经生效。

训练代码实际生效的 warmup 字段为 `risk_warmup_epochs=10`。本轮 calibrated configs 未使用旧字段 `risk_attention_warmup_epochs`。

## 完成状态

| Experiment | 20 Epoch | HR Eval | Risk Distribution | Attention Analysis | Notes |
|---|---:|---:|---:|---:|---|
| baseline_int_ee_me | 复用既有 20 epoch checkpoint | 完成 | 完成 | NA | baseline 未重训，仅用 calibrated AQM 重新评估 |
| risk_attention_only_int_ee_me_calibrated | 完成 | 完成 | 完成 | 完成 | 推荐主模型 |
| full_dranet_no_risk_loss_int_ee_me | 完成 | 完成 | 完成 | 完成 | full 组合但关闭 risk-weighted loss |
| full_dranet_stable_int_ee_me_calibrated | 完成 | 完成 | 完成 | 完成 | full 组合且开启 risk-weighted loss |

三个 calibrated smoke results 已归档到：

- `results_archive/risk_attention_only_int_ee_me_calibrated_smoke_20260508_030315`
- `results_archive/full_dranet_no_risk_loss_int_ee_me_smoke_20260508_030315`
- `results_archive/full_dranet_stable_int_ee_me_calibrated_smoke_20260508_030315`

三个 20 epoch 训练命令均返回非零 shell exit code，但日志尾部显示 epoch 20 evaluation、risk export 和 checkpoint 保存完成，未发现 Python traceback。产物完整，因此按正式 20 epoch run 记录。

## General Metrics

| Model | ADE | FDE | minADE | minFDE | Best Eval Epoch | Best Val Loss |
|---|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 0.8829 | 1.6904 | 0.2826 | 0.4510 | 11 | -1.6000 |
| risk_attention_only_int_ee_me_calibrated | **0.8398** | **1.6210** | **0.2823** | 0.4732 | 20 | **-2.1312** |
| full_dranet_no_risk_loss_int_ee_me | 0.9509 | 1.8600 | 0.3017 | 0.4915 | 19 | -0.5720 |
| full_dranet_stable_int_ee_me_calibrated | 1.0163 | 1.9852 | 0.3016 | 0.4886 | 19 | -0.6747 |

结论：calibrated risk attention only 是唯一在 ADE/FDE 上优于 baseline 的 risk-aware 变体。full variants 明显退化。

## High-Risk Metrics

### threshold = 0.18

| Model | High-Risk Count | High-Risk Ratio | HR-ADE | HR-FDE | HR-minADE | HR-minFDE |
|---|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 685 | 0.5936 | 0.6359 | 1.1807 | 0.2187 | **0.3113** |
| risk_attention_only_int_ee_me_calibrated | 676 | 0.5935 | **0.5938** | **1.1125** | **0.2164** | 0.3350 |
| full_dranet_no_risk_loss_int_ee_me | 678 | 0.5958 | 0.6991 | 1.3401 | 0.2322 | 0.3503 |
| full_dranet_stable_int_ee_me_calibrated | 685 | 0.5967 | 0.7388 | 1.4153 | 0.2330 | 0.3455 |

threshold=0.18 下 high-risk count 稳定在约 676-685，适合作为 nuScenes mini development-scale 的主要 high-risk threshold。

### threshold = 0.2

| Model | High-Risk Count | High-Risk Ratio | HR-ADE | HR-FDE | HR-minADE | HR-minFDE |
|---|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 20 | 0.0173 | **2.4591** | **4.6604** | **0.5341** | **0.7809** |
| risk_attention_only_int_ee_me_calibrated | 20 | 0.0176 | 2.4807 | 4.7832 | 0.7405 | 1.1797 |
| full_dranet_no_risk_loss_int_ee_me | 22 | 0.0193 | 2.6625 | 5.1770 | 0.8177 | 1.5106 |
| full_dranet_stable_int_ee_me_calibrated | 20 | 0.0174 | 2.9971 | 5.8189 | 0.9013 | 1.6048 |

threshold=0.2 下 high-risk count 只有约 20-22，样本太少，结果波动较大。建议论文主表用 threshold=0.18，threshold=0.2 作为 sensitivity 或 stricter-risk subset。

threshold=0.5 下所有模型 high-risk count 为 0，不适合当前 mini split。

## Risk Distribution

| Model | Mean | Std | P50 | P95 | P99 | HR Ratio @0.18 | HR Ratio @0.2 | HR Ratio @0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 0.1752 | 0.0436 | 0.1851 | 0.1942 | 0.2492 | 0.5936 | 0.0173 | 0.0000 |
| risk_attention_only_int_ee_me_calibrated | 0.1750 | 0.0436 | 0.1849 | 0.1942 | 0.2482 | 0.5935 | 0.0176 | 0.0000 |
| full_dranet_no_risk_loss_int_ee_me | 0.1751 | 0.0448 | 0.1849 | 0.1942 | 0.2576 | 0.5958 | 0.0193 | 0.0000 |
| full_dranet_stable_int_ee_me_calibrated | 0.1751 | 0.0432 | 0.1851 | 0.1942 | 0.2493 | 0.5967 | 0.0174 | 0.0000 |

校准后 risk distribution 已经对齐，说明后续 HR 对比使用了公平的 high-risk mask。

## Attention Analysis

| Model | Correlation Mode | Corr | Median Corr | Files | Edges | High-Risk Edges | Low-Risk Edges | High Attn Mean | Low Attn Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| risk_attention_only_int_ee_me_calibrated | batch_grouped | **0.5625** | **0.9372** | 80 | 5717 | 55 | 5662 | **0.2113** | 0.1804 |
| full_dranet_no_risk_loss_int_ee_me | batch_grouped | 0.4166 | 0.5633 | 80 | 5342 | 53 | 5289 | 0.1820 | 0.1899 |
| full_dranet_stable_int_ee_me_calibrated | batch_grouped | 0.4227 | 0.5698 | 80 | 5342 | 53 | 5289 | 0.1821 | 0.1899 |

attention correlation mode 是 `batch_grouped`，不是严格 per-target correlation。因此解释性结论应谨慎表述为 preliminary evidence。risk_attention_only 的 high-risk attention mean 高于 low-risk attention mean；full variants 中高风险边平均注意力没有更高。

## 问题回答

1. calibrated risk_attention_only 是否仍优于 baseline_int_ee_me？
   - 是。General ADE/FDE 从 0.8829/1.6904 改善到 0.8398/1.6210。
   - threshold=0.18 HR-ADE/HR-FDE 从 0.6359/1.1807 改善到 0.5938/1.1125。
   - threshold=0.2 因样本只有约 20，不作为主结论。

2. full_dranet_no_risk_loss 是否优于 full_dranet_stable_calibrated？
   - 是。General ADE/FDE 为 0.9509/1.8600，优于 stable calibrated 的 1.0163/1.9852。
   - threshold=0.18 HR-ADE/HR-FDE 为 0.6991/1.3401，优于 stable calibrated 的 0.7388/1.4153。

3. full_dranet_stable calibrated 是否改善？
   - 相比旧 uncalibrated full stable，校准后 risk distribution 更公平，但预测指标仍弱于 baseline 和 risk_attention_only。
   - full stable 的退化不只来自 semantic fallback；risk embedding + risk attention + risk-weighted loss 的组合仍可能扰乱原模型。

4. AQM risk distribution 是否变得更合理？
   - 是。四个模型 mean 都约 0.175，P50 约 0.185，P95 约 0.194。
   - semantic fallback 不再作为权重来源，`semantic_risk_fallback_ratio=0.0`。

5. threshold=0.18/0.2 下 high-risk count 是否稳定？
   - 0.18 稳定，约 59%-60% agents。
   - 0.2 只有约 1.7%-1.9% agents，太稀疏。

6. 论文中应该主推 risk_attention_only，还是 full DRA-Net？
   - 推荐主推 `risk_attention_only_int_ee_me_calibrated`。
   - full DRA-Net 可作为 negative/diagnostic ablation：说明简单叠加 risk embedding 与 risk-weighted loss 不一定带来收益，当前最有效机制是 source-risk attention bias。

## 产物路径

- Configs:
  - `configs/train_risk_attention_only_int_ee_me_calibrated.json`
  - `configs/train_full_dranet_no_risk_loss_int_ee_me.json`
  - `configs/train_full_dranet_stable_int_ee_me_calibrated.json`
- Checkpoints:
  - `checkpoints/risk_attention_only_int_ee_me_calibrated_best.pt`
  - `checkpoints/full_dranet_no_risk_loss_int_ee_me_best.pt`
  - `checkpoints/full_dranet_stable_int_ee_me_calibrated_best.pt`
- Results:
  - `results/*/hr_eval.json`
  - `results/*/risk_distribution.json`
  - `results/*/risk_scores_eval.csv`
  - `results/*/attention_analysis.json`
- Summary:
  - `results/summary_general.csv`
  - `results/summary_high_risk.csv`
  - `results/summary_attention.csv`
- Tables:
  - `UPDATED_RESULTS_TABLES_CALIBRATED.md`

## 限制

- 当前仍是 nuScenes mini development-scale formal run，不是 full dataset final conclusion。
- semantic map rule 仍未真实接入；当前 calibrated risk 主要来自 dynamic/proximity risk。
- attention analysis 是 batch_grouped，不是严格 per-target attention causality。
- TensorBoardX 仍有 PermissionError，但 CSV/JSON/checkpoint 正常写出。
