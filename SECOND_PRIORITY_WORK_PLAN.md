# 第二优先级工作计划：Evaluation、Risk Analysis、Attention Analysis

> 状态说明：`[未完成]` 尚未实现或未验收；`[进行中]` 正在修改或验证；`[已完成]` 已实现并通过当前阶段验收。

## 总体目标

- 在不重写 Trajectron++ / DRA-Net 模型主体的前提下，补齐第二阶段论文实验所需的评估、风险分析、注意力分析和最小 ablation 准备。
- 已确认现有 evaluation pipeline 能保留逐 agent `prediction / ground truth / node_type / node_id / timestep`，因此 HR-ADE / HR-FDE 默认应尝试真实计算。
- 若某项因为数据或 pipeline 限制只能做 coverage/debug，需要在输出 JSON 和最终验收报告中明确标注，不假装核心指标已完成。

## Task 1：AQM 数值稳定性与分项风险统计 `[已完成]`

### 计划修改

- 修改 `trajectron/model/components/risk/anomaly_quantification.py`：
  - 为 semantic / dynamic / proximity / final risk 加入 `torch.nan_to_num`、finite 检查、eps 防除零、clamp。
  - 记录 component non-finite warning 和每个 component 的 min/max/mean/std。
- 修改 `trajectron/model/mgcvae.py`：
  - 保存 target batch 的 `last_aqm_debug`，避免 neighbor scoring 覆盖 target 统计。
- 修改 `trajectron/train.py`：
  - 在 epoch CSV/JSON 中加入 semantic/dynamic/proximity score 的 mean/max 和 warning 计数。
  - baseline 关闭 risk module 时字段写 null。

### 验收命令

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 1 --max_train_batches 5 --max_val_batches 2
```

### 产物

- `results/full_dranet/train_log.csv`
- `results/full_dranet/eval_epoch_*.json`
- 验收结果：full DRA-Net smoke test 成功；`risk_score_nonfinite_count=0`，semantic/dynamic/proximity 分项统计已写入 JSON/CSV。

## Task 2：Per-agent Risk Score 导出与分布分析 `[已完成]`

### 计划修改

- 优先从 validation/evaluation 阶段导出 per-agent risk：
  - `results/<experiment_name>/risk_scores_eval.pt`
  - `results/<experiment_name>/risk_scores_eval.csv`
- CSV 至少包含：
  - `experiment_name, source, epoch, split, batch_index, node_type, risk_score, semantic_score, dynamic_score, proximity_score, semantic_risk_fallback_ratio`
  - 若可用，额外保存 `scene_id, node_id, timestep`；不可用写 null。
- 新增 `scripts/analyze_risk_distribution.py`：
  - 优先读取 per-agent risk。
  - fallback 才读取 epoch-level `train_log.csv`，并写 `source=aggregated_log_stats`。

### 验收命令

```powershell
.\.conda\trajectronpp-risk\python.exe scripts\analyze_risk_distribution.py --experiment_name full_dranet
```

### 产物

- `results/full_dranet/risk_scores_eval.pt`
- `results/full_dranet/risk_scores_eval.csv`
- `results/risk_distribution.json`
- `results/risk_distribution.csv`
- 验收结果：risk distribution 来源为 `per_agent_eval`，当前 `num_scores=1140`。

## Task 3：真实 HR-ADE / HR-FDE 多阈值评估 `[已完成]`

### 计划修改

- 新增 `scripts/evaluate_high_risk_metrics.py`。
- 复用现有 prediction pipeline：
  - `Trajectron.predict()`
  - `prediction_output_to_trajectories()`
  - `evaluation.compute_ade / compute_fde`
- 使用 `scene.name + timestep + node.id + node.type` 对齐 risk。
- 输出多阈值 `[0.1, 0.2, 0.3, 0.5]`：
  - `high_risk_count`
  - `high_risk_ratio`
  - `HR-ADE`
  - `HR-FDE`
  - `HR-minADE`
  - `HR-minFDE`
- `hr_eval.json` 必须包含：
  - `hr_metric_status = computed / coverage_only / unavailable`
  - `reason`

### 验收命令

```powershell
.\.conda\trajectronpp-risk\python.exe scripts\evaluate_high_risk_metrics.py --experiment_name full_dranet --thresholds 0.1 0.2 0.3 0.5
```

### 产物

- `results/full_dranet/hr_eval.json`
- `results/full_dranet/hr_eval.csv`
- 验收结果：`hr_metric_status=computed`，逐 agent prediction/GT/risk 对齐成功。

## Task 4：Attention Debug Analysis `[已完成]`

### 计划修改

- 新增 `scripts/analyze_attention_debug.py`。
- 读取 `results/full_dranet/attention_debug/*.pt`。
- 严格记录 correlation mode：
  - `per_target`：有 dst/target/node id。
  - `batch_grouped`：只有 batch_index。
  - `global_flatten`：无法分组。
- 输出：
  - `attention_risk_correlation`
  - `high_risk_attention_mean`
  - `low_risk_attention_mean`
  - `num_high_risk_edges`
  - `num_low_risk_edges`

### 验收命令

```powershell
.\.conda\trajectronpp-risk\python.exe scripts\analyze_attention_debug.py --input_dir results\full_dranet\attention_debug --threshold 0.2
```

### 产物

- `results/full_dranet/attention_analysis.json`
- `results/full_dranet/attention_analysis.csv`
- 验收结果：`correlation_mode=batch_grouped`，`num_high_risk_edges=16`，`num_low_risk_edges=1611`。

## Task 5：Collect Results 汇总 `[已完成]`

### 计划修改

- 升级 `scripts/collect_results.py`：
  - 只收集主结果 JSON：`best_eval.json`、`eval_epoch_*.json`、`hr_eval.json`、`attention_analysis.json`、`risk_distribution.json`。
  - 输出 general / high-risk / attention 三类 summary。
  - 保留 `semantic_risk_fallback_ratio`。

### 验收命令

```powershell
.\.conda\trajectronpp-risk\python.exe scripts\collect_results.py --results_dir results
```

### 产物

- `results/summary_general.csv`
- `results/summary_high_risk.csv`
- `results/summary_attention.csv`
- 验收结果：已汇总 `baseline_trajectronpp, full_dranet, risk_attention_only, risk_embedding_only`。

## Task 6：Ablation 配置与 smoke test `[已完成]`

### 计划检查

- 校验配置：
  - `configs/train_risk_embedding_only.json`
  - `configs/train_risk_attention_only.json`
  - `configs/train_full_dranet_stable.json`
- 只做 smoke test，不跑完整 ablation。
- embedding-only / attention-only 均测试从头和加载 baseline checkpoint。

### 验收命令

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_embedding_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_attention_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_embedding_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_attention_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
```

### 产物

- `results/risk_embedding_only/*`
- `results/risk_attention_only/*`
- 验收结果：embedding-only / attention-only 从头和加载 baseline checkpoint 的 smoke test 均成功。

## 最终验收报告 `[已完成]`

- 生成 `SECOND_PRIORITY_ACCEPTANCE_REPORT.md`。
- 明确记录：
  - AQM 稳定性是否改善。
  - risk distribution 关键统计。
  - HR metrics 是否为 `computed`，若不是，说明 reason。
  - attention correlation mode 与高/低风险边数量。
  - semantic fallback 是否仍为 1.0。
  - 是否建议进入第三阶段正式训练。
