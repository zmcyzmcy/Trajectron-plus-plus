# AQM 校准检查报告

## 结论

状态：`[已完成检查，需后续重训校准版 ablation]`

当前第三阶段结果存在 AQM 权重不一致问题：

- `baseline_int_ee_me`、`risk_embedding_only_int_ee_me`、`risk_attention_only_int_ee_me` 没有在 config 中显式设置 `risk_semantic_weight/risk_dynamic_weight/risk_proximity_weight`。
- 因此 AQM 使用代码默认值：`semantic=0.0, dynamic=1.0, proximity=1.0`。
- `full_dranet_stable_int_ee_me` 显式设置：`semantic=0.4, dynamic=0.4, proximity=0.2`。
- 这导致不同实验的 risk_score 分布不可直接公平比较。

## 分项统计

统计来源：`results/<experiment>/risk_scores_eval.csv`

| Experiment | semantic_mean | dynamic_mean | proximity_mean | risk_mean | risk_p50 | risk_p95 | fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 0.000000 | 0.008129 | 0.862062 | 0.864589 | 0.926998 | 0.970891 | 0.0 |
| risk_embedding_only_int_ee_me | 0.000000 | 0.008164 | 0.861332 | 0.863870 | 0.926627 | 0.970891 | 0.0 |
| risk_attention_only_int_ee_me | 0.000000 | 0.008084 | 0.860102 | 0.862578 | 0.926627 | 0.970891 | 0.0 |
| full_dranet_stable_int_ee_me | 0.000000 | 0.008206 | 0.861006 | 0.175484 | 0.185171 | 0.194178 | 1.0 |

## 根因分析

1. `semantic_score` 全部为 0。
   - 当前 semantic map rule 仍是 fallback，没有真实 nuScenes drivable/lane/crosswalk rule。

2. `semantic_risk_fallback_ratio` 的差异来自配置，而不是 semantic risk 真正生效。
   - 当 `risk_semantic_weight > 0` 时，AQM 将 `semantic_risk_fallback_ratio` 记录为 1.0。
   - full stable 配置里 `risk_semantic_weight=0.4`，所以 fallback=1.0。
   - 其他实验没有显式 semantic weight，默认 semantic=0.0，所以 fallback=0.0。

3. risk_score 分布差异主要来自权重。
   - 默认 `dynamic + proximity` 使 risk_score 约为 0.86。
   - full stable 的 `0.4*dynamic + 0.2*proximity` 使 risk_score 约为 0.175。

## 校准建议

为了公平 ablation，建议所有 selected-baseline 实验统一使用同一组 AQM 权重：

```json
"risk_semantic_weight": 0.0,
"risk_dynamic_weight": 0.4,
"risk_proximity_weight": 0.2
```

理由：

- 当前 semantic rule 未真实接入，因此建议校准版实验暂时设置 `risk_semantic_weight=0.0`。
- 这样不会把 fallback semantic 当作真实风险来源。
- `dynamic=0.4, proximity=0.2` 与 full stable 的实际有效权重保持一致。

如果希望保留论文方法中的 semantic 接口，可以在文字中说明：

> The semantic risk interface is implemented but currently uses fallback scores on nuScenes mini; calibrated ablation disables semantic weight and evaluates dynamic/proximity risk.

## Threshold 建议

对于当前 full stable 分布：

- `risk_score_mean=0.175`
- `P50=0.185`
- `P95=0.194`
- `P99=0.256`

因此：

- `threshold=0.5` 对 nuScenes mini 过高。
- `threshold=0.2` 可用于少量高风险样本分析，但样本数只有 22 左右。
- 若要有更稳定 high-risk subset，可考虑 `threshold=0.18~0.2`，并在完整 validation set 上重新确定。

## 对当前第三阶段结果的影响

当前第三阶段表格可以保留为 development-scale diagnostic result，但必须标注：

- AQM 权重在 risk_embedding / risk_attention / full stable 之间不完全一致。
- Full DRA-Net Stable 与 Risk Attention Only 的 HR 指标不能只按数值直接下结论。
- 下一轮建议重训 calibrated ablation，至少包括：
  - `risk_attention_only_int_ee_me_calibrated`
  - `full_dranet_no_risk_loss_int_ee_me`
  - `full_dranet_stable_int_ee_me_calibrated`
