# 第二优先级验收报告：Evaluation、Risk Analysis、Attention Analysis

## 1. 总体结论

第二优先级已完成。当前项目已经从“能训练”推进到“能导出 per-agent risk、能计算真实 HR-ADE / HR-FDE、能分析 risk-aware attention、能汇总 baseline/full/ablation smoke 结果”的状态。

可以进入第三阶段正式训练，但需要注意：`semantic_risk_fallback_ratio = 1.0`，说明 semantic map rule 仍未真实接入。当前 risk-aware 结果主要反映 dynamic risk 与 proximity risk，论文实验中不能把它表述为完整 semantic risk 已生效。

## 2. 新增/修改文件

### 新增文件

- `SECOND_PRIORITY_WORK_PLAN.md`
- `SECOND_PRIORITY_ACCEPTANCE_REPORT.md`
- `scripts/analyze_risk_distribution.py`
- `scripts/evaluate_high_risk_metrics.py`
- `scripts/analyze_attention_debug.py`

### 修改文件

- `trajectron/model/components/risk/anomaly_quantification.py`
- `trajectron/model/mgcvae.py`
- `trajectron/train.py`
- `scripts/collect_results.py`

## 3. Task 1：AQM 数值稳定性

状态：已完成。

核心改动：

- semantic / dynamic / proximity / final risk 都加入了 finite 检查、`torch.nan_to_num`、clamp 和 eps 防除零。
- AQM 现在记录分项统计：`semantic_score_*`、`dynamic_score_*`、`proximity_score_*`、`risk_score_nonfinite_count`。
- `mgcvae.py` 保存 target batch 的 `last_aqm_debug`，避免 neighbor risk scoring 覆盖 target 分项统计。

验收结果：

- full DRA-Net smoke test 成功。
- 最新 `results/full_dranet/eval_epoch_1.json` 中：
  - `risk_score_nonfinite_count = 0`
  - `semantic_score_mean = 0.0`
  - `dynamic_score_mean = 0.02743615210056305`
  - `proximity_score_mean = 0.8431413173675537`
  - `semantic_risk_fallback_ratio = 1.0`

## 4. Task 2：Risk Score Distribution

状态：已完成。

产物：

- `results/full_dranet/risk_scores_eval.pt`
- `results/full_dranet/risk_scores_eval.csv`
- `results/risk_distribution.json`
- `results/risk_distribution.csv`

`risk_scores_eval.csv` 字段包含：

- `experiment_name`
- `source`
- `epoch`
- `split`
- `batch_index`
- `scene_id`
- `node_id`
- `timestep`
- `node_type`
- `risk_score`
- `semantic_score`
- `dynamic_score`
- `proximity_score`
- `semantic_risk_fallback_ratio`

关键统计，来源为 `per_agent_eval`：

- `num_scores = 1140`
- `risk_score_min = 0.0`
- `risk_score_max = 0.4776201546192169`
- `risk_score_mean = 0.17482672711801633`
- `risk_score_std = 0.043648034606733256`
- `P50 = 0.18487105518579483`
- `P75 = 0.19100217521190643`
- `P90 = 0.19364708364009858`
- `P95 = 0.19417829811573029`
- `P99 = 0.2493485501408576`

High-risk ratio：

- `threshold 0.1`: `0.9701754385964912`
- `threshold 0.2`: `0.017543859649122806`
- `threshold 0.3`: `0.008771929824561403`
- `threshold 0.5`: `0.0`

解释：

- 当前 mini eval 下 `high_risk_threshold=0.5` 过高，因此 high-risk ratio 为 0。
- 建议第三阶段 debug / ablation 阶段优先观察 `0.2` 或 `0.3` 阈值；正式论文实验阈值需要基于完整 val/test 分布重新定。

## 5. Task 3：真实 HR-ADE / HR-FDE

状态：已完成。

产物：

- `results/full_dranet/hr_eval.json`
- `results/full_dranet/hr_eval.csv`

验收结果：

- `hr_metric_status = computed`
- 逐 agent prediction / ground truth / risk_score 对齐成功。
- `num_agents_with_prediction_gt_risk = 1140`
- `reason = null`

多阈值 HR 指标：

| threshold | high_risk_count | high_risk_ratio | HR-ADE | HR-FDE | HR-minADE | HR-minFDE |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 1106 | 0.9701754385964912 | 2.274925071197118 | 3.941407955763242 | 0.9502212288487505 | 1.398886940684449 |
| 0.2 | 20 | 0.017543859649122806 | 3.039536036296588 | 6.175364905426372 | 1.213703011519365 | 1.9463266384029225 |
| 0.3 | 10 | 0.008771929824561403 | 2.4007665870666566 | 4.824546158125633 | 0.8201226915688608 | 1.3802795917037511 |
| 0.5 | 0 | 0.0 | null | null | null | null |

说明：

- `threshold=0.5` 对应 HR 指标为 null 的原因是 `no agents above high-risk threshold`。
- 本阶段 HR 指标不是 coverage-only，已经满足论文实验指标的代码路径要求。

## 6. Task 4：Attention Debug Analysis

状态：已完成。

产物：

- `results/full_dranet/attention_analysis.json`
- `results/full_dranet/attention_analysis.csv`

关键统计：

- `num_files = 20`
- `num_edges = 1627`
- `skipped_count = 0`
- `correlation_mode = batch_grouped`
- `attention_risk_correlation = 0.36067294253356696`
- `attention_risk_correlation_median = 0.4419121399239777`
- `attention_alpha_mean = 0.18192993104457855`
- `attention_alpha_max = 1.0`
- `risk_bias_mean = 0.0011867776047438383`
- `risk_bias_max = 0.2777605354785919`
- `num_high_risk_edges = 16`
- `num_low_risk_edges = 1611`
- `high_risk_attention_mean = 0.1685163527727127`
- `low_risk_attention_mean = 0.18206314742565155`

解释：

- 当前 attention debug 只有 `batch_index`，没有真实 target node id，因此 correlation 严格标记为 `batch_grouped`，没有写成 `per_target`。
- 高风险边数量只有 16，均值解释需要谨慎。

## 7. Task 5：Collect Results

状态：已完成。

产物：

- `results/summary_general.csv`
- `results/summary_high_risk.csv`
- `results/summary_attention.csv`

验收结果：

- 已汇总实验：
  - `baseline_trajectronpp`
  - `full_dranet`
  - `risk_embedding_only`
  - `risk_attention_only`
- summary 过滤了 `checkpoint_load_report.json` 等非主结果文件。
- summary 中保留了 `semantic_risk_fallback_ratio` 和 semantic fallback note。

## 8. Task 6：Ablation Smoke Test

状态：已完成。

已验证配置：

- `configs/train_risk_embedding_only.json`
- `configs/train_risk_attention_only.json`
- `configs/train_full_dranet_stable.json`

Smoke test 结果：

- `risk_embedding_only` 从头 smoke test 成功。
- `risk_attention_only` 从头 smoke test 成功。
- `risk_embedding_only` 加载 `checkpoints/baseline_trajectronpp_best.pt` 成功。
  - loaded compatible tensors: 91
  - missing keys: 8，均为 expected risk embedding keys
  - shape mismatch keys: 9，均被跳过
- `risk_attention_only` 加载 `checkpoints/baseline_trajectronpp_best.pt` 成功。
  - loaded compatible tensors: 100
  - missing keys: 20，均为 expected risk attention keys
  - shape mismatch keys: 0

## 9. 运行过的关键命令

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 1 --max_train_batches 5 --max_val_batches 2
.\.conda\trajectronpp-risk\python.exe scripts\evaluate_high_risk_metrics.py --experiment_name full_dranet --thresholds 0.1 0.2 0.3 0.5
.\.conda\trajectronpp-risk\python.exe scripts\analyze_risk_distribution.py --experiment_name full_dranet
.\.conda\trajectronpp-risk\python.exe scripts\analyze_attention_debug.py --input_dir results\full_dranet\attention_debug --threshold 0.2
.\.conda\trajectronpp-risk\python.exe scripts\collect_results.py --results_dir results
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_embedding_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_attention_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_embedding_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_risk_attention_only.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
```

## 10. 仍需注意的问题

1. `semantic_risk_fallback_ratio = 1.0`
   - semantic map rule 仍未真实接入。
   - 当前实验不能声称实现了完整 semantic risk，只能说保留接口且当前风险主要来自 dynamic/proximity。

2. `attention_alpha_max = 1.0`
   - attention 仍可能高度集中。
   - 第三阶段正式训练建议优先使用 `configs/train_full_dranet_stable.json` 或增大 warmup。

3. `threshold=0.5` 在 mini eval 下无高风险 agent
   - 当前更适合分析 `0.2` 或 `0.3`。
   - 正式阈值应基于完整 validation distribution 决定。

4. TensorBoardX 在当前 Windows 环境仍有 `PermissionError`
   - 训练已自动 fallback 到 `NullSummaryWriter`。
   - CSV / JSON / checkpoint 正常写入。

## 11. 是否建议进入第三阶段

建议进入第三阶段正式训练，但建议按以下顺序：

1. 先用 `configs/train_full_dranet_stable.json` 跑更稳的 full DRA-Net 小规模训练。
2. 在完整 validation set 上重新生成 `risk_scores_eval.csv` 和 `risk_distribution.json`。
3. 根据完整分布重新确定 high-risk threshold。
4. 正式 ablation 前明确论文表述：semantic risk 当前为 fallback，dynamic/proximity risk 是主要有效来源。
