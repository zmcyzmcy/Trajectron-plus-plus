# 第三阶段正式训练前旧产物说明

生成时间：2026-05-07

## 目的

第三阶段正式 run 会使用与 smoke / 5 epoch 小规模训练相同的 `experiment_name`，因此同名 checkpoint、result JSON/CSV、train log 和 attention debug 可能被更新。该文件用于在覆盖前明确记录风险，避免后续把旧 smoke 结果误认为正式实验结果。

## 可能被更新的 checkpoint

- `checkpoints/baseline_trajectronpp_best.pt`
- `checkpoints/baseline_trajectronpp_last.pt`
- `checkpoints/full_dranet_stable_best.pt`
- `checkpoints/full_dranet_stable_last.pt`
- `checkpoints/risk_embedding_only_best.pt`
- `checkpoints/risk_embedding_only_last.pt`
- `checkpoints/risk_attention_only_best.pt`
- `checkpoints/risk_attention_only_last.pt`

当前检查到的旧 checkpoint：
- `baseline_trajectronpp_best.pt` / `baseline_trajectronpp_last.pt`
- `risk_embedding_only_best.pt` / `risk_embedding_only_last.pt`
- `risk_attention_only_best.pt` / `risk_attention_only_last.pt`
- `full_dranet_best.pt` / `full_dranet_last.pt`

说明：`full_dranet_stable` checkpoint 当前未在检查中发现；如果训练后出现，应视为第三阶段产物。

## 可能被更新的 results

- `results/baseline_trajectronpp/`
- `results/full_dranet_stable/`
- `results/risk_embedding_only/`
- `results/risk_attention_only/`
- `results/summary_general.csv`
- `results/summary_high_risk.csv`
- `results/summary_attention.csv`
- `results/risk_distribution.json`
- `results/risk_distribution.csv`

当前检查到的旧 results 目录：
- `results/baseline_trajectronpp/`
- `results/full_dranet/`
- `results/risk_embedding_only/`
- `results/risk_attention_only/`

注意：`results/full_dranet/` 是第二阶段 full 模型 smoke/analysis 产物；第三阶段主 full 模型使用 `full_dranet_stable`。

## 可能被更新或混用的 attention debug

- `results/risk_attention_only/attention_debug/`
- `results/full_dranet_stable/attention_debug/`

当前检查：
- `results/risk_attention_only/attention_debug/` 存在旧 `.pt` 文件。
- `results/full_dranet_stable/attention_debug/` 当前未发现旧 `.pt` 文件。

第三阶段会在训练前尽量归档旧 attention debug。若归档失败，后续 `THIRD_PRIORITY_ACCEPTANCE_REPORT.md` 必须标注 `attention_debug_source_maybe_stale=true` 或记录具体 warning。

## 归档策略

计划归档路径：
- `results_archive/third_priority_pre_20260507/`
- `checkpoints_archive/third_priority_pre_20260507/`

归档失败处理：
- 只记录 warning。
- 不阻断正式训练。
- 不删除原始文件。
