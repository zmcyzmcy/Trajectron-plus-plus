# 第一优先级训练闭环验收报告

验收时间：2026-05-07

## 1. Mini Validation 文件状态

- `[x]` `experiments/processed/nuScenes_val_mini_full.pkl` 已存在。
- `[x]` `scripts/create_mini_val_alias.py` 检测到目标文件已存在，因此未覆盖。
- `[x]` `experiments/processed/nuScenes_train_mini_full.pkl` 保留。
- `[x]` `experiments/processed/nuScenes_test_mini_full.pkl` 保留。

文件大小：

- `nuScenes_train_mini_full.pkl`: `72208818` bytes
- `nuScenes_test_mini_full.pkl`: `7405114` bytes
- `nuScenes_val_mini_full.pkl`: `7405114` bytes

## 2. Baseline Smoke Test

命令：

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_baseline.json --epochs 1 --max_train_batches 5 --max_val_batches 2
```

结果：

- `[x]` 成功读取 `nuScenes_train_mini_full.pkl`。
- `[x]` 成功读取 `nuScenes_val_mini_full.pkl`。
- `[x]` model forward 正常。
- `[x]` loss finite。
- `[x]` validation 限制为最多 2 个 batch。
- train loss: `18.989380264282225`
- val loss: `19.2988338470459`
- checkpoint:
  - `checkpoints/baseline_trajectronpp_best.pt`
  - `checkpoints/baseline_trajectronpp_last.pt`
- 日志：
  - `results/baseline_trajectronpp/train_log.csv`
  - `results/baseline_trajectronpp/eval_epoch_1.json`
- baseline risk 字段为 `NA`，没有因为 risk module 关闭而崩溃。

## 3. Full DRA-Net Smoke Test，从头运行

命令：

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 1 --max_train_batches 5 --max_val_batches 2
```

结果：

- `[x]` full DRA-Net forward 正常。
- `[x]` AQM 输出 risk score。
- `[x]` 非有限 risk score 被替换为 0，训练未中断。
- `[x]` loss finite。
- `[x]` risk debug 字段写入日志。
- `[x]` semantic fallback 字段写入日志。
- train loss: `18.952145552635194`
- val loss: `17.765846967697144`
- risk score min: `0.0`
- risk score max: `0.5794806480407715`
- risk score mean: `0.127813458442688`
- risk score std: `0.10424903780221939`
- high risk ratio: `0.015625`
- semantic risk enabled: `True`
- semantic risk fallback ratio: `1.0`
- risk bias mean: `0.001233003567904234`
- risk bias max: `0.05547019839286804`
- checkpoint:
  - `checkpoints/full_dranet_best.pt`
  - `checkpoints/full_dranet_last.pt`
- attention debug:
  - `results/full_dranet/attention_debug/*.pt`

观察：

- 出现 `risk_score contains NaN/inf; replacing non-finite values with 0` warning，属于当前保护逻辑生效。
- 出现 `attention_alpha_max > 0.98` warning，说明某些 batch 中 attention 较集中；当前 smoke test 仍满足流程跑通要求。
- semantic risk 当前为 fallback，`semantic_risk_fallback_ratio = 1.0`，后续正式实验需要实现 nuScenes map rule。

## 4. Full DRA-Net Smoke Test，加载 Baseline Checkpoint

命令：

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
```

结果：

- `[x]` baseline checkpoint 存在。
- `[x]` 支持 `strict=False`。
- `[x]` 只加载 key 存在且 shape 一致的权重。
- `[x]` shape mismatch 参数被跳过，没有崩溃。
- `[x]` 继续完成 5 个 train batch 和 2 个 val batch。
- loaded compatible tensors: `91`
- missing keys: `28`
- expected risk-module missing keys: `28`
- unexpected keys: `0`
- skipped shape mismatch keys: `9`

shape mismatch 主要来自 risk embedding 拼接后输入维度变化：

- `VEHICLE/p_z_x.weight`
- `VEHICLE/hxy_to_z.weight`
- `VEHICLE/decoder/rnn_cell.weight_ih`
- `VEHICLE/decoder/initial_h.weight`
- `VEHICLE/unicycle_initializer.weight`
- `PEDESTRIAN/p_z_x.weight`
- `PEDESTRIAN/hxy_to_z.weight`
- `PEDESTRIAN/decoder/rnn_cell.weight_ih`
- `PEDESTRIAN/decoder/initial_h.weight`

## 5. Baseline 5 Epoch 小规模训练

命令：

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_baseline.json --epochs 5
```

结果：

- `[x]` 5 epoch 成功完成。
- `[x]` train loss finite。
- `[x]` val loss finite。
- `[x]` last checkpoint 每轮更新。
- `[x]` best checkpoint 根据 val loss 更新。
- `[x]` baseline risk 字段保持 `NA`。

最后 5 epoch 记录：

| epoch | train_loss | val_loss |
| --- | ---: | ---: |
| 1 | `11.28585908116575` | `6.158644223824526` |
| 2 | `4.497119975323118` | `4.31952289205331` |
| 3 | `1.8991540911810358` | `2.3807503283023834` |
| 4 | `0.6901108519325043` | `2.1034662005228872` |
| 5 | `1.1503307992519614` | `1.4050202558223062` |

- final train loss: `1.1503307992519614`
- best val loss: `1.4050202558223062`
- best epoch: `5`
- best checkpoint: `checkpoints/baseline_trajectronpp_best.pt`
- 日志：`results/baseline_trajectronpp/train_log.csv`
- best eval JSON：`results/baseline_trajectronpp/best_eval.json`

## 6. Full DRA-Net 5 Epoch 小规模训练

命令：

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 5 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
```

结果：

- `[x]` baseline checkpoint 部分加载正常。
- `[x]` shape mismatch 被跳过。
- `[x]` 5 epoch 成功完成。
- `[x]` train loss finite。
- `[x]` val loss finite。
- `[x]` risk stats 正常记录。
- `[x]` semantic fallback 字段正常记录。
- `[x]` `full_dranet_last.pt` 和 `full_dranet_best.pt` 保存成功。

最后 5 epoch 记录：

| epoch | train_loss | val_loss | risk_score_mean | risk_score_max | high_risk_ratio | risk_bias_max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `17.977096900427142` | `5.853466749191284` | `0.12205040454864502` | `0.4000000059604645` | `0.0` | `0.05547184497117996` |
| 2 | `1.9440049415860097` | `2.7453525826717033` | `0.11054638773202896` | `0.380315899848938` | `0.0` | `0.11109236627817154` |
| 3 | `-0.13721703833707885` | `2.0435693875337257` | `0.14353047311306` | `0.4000000059604645` | `0.0` | `0.16699039936065674` |
| 4 | `0.18379852958231666` | `1.2825553325506358` | `0.11141806095838547` | `0.1948542445898056` | `0.0` | `0.0900929793715477` |
| 5 | `0.9380105034599091` | `1.50916077540471` | `0.09530725330114365` | `0.3553491532802582` | `0.0` | `0.2777605354785919` |

- final train loss: `0.9380105034599091`
- final val loss: `1.50916077540471`
- best val loss: `1.2825553325506358`
- best epoch: `4`
- final risk score min: `0.0`
- final risk score max: `0.3553491532802582`
- final risk score mean: `0.09530725330114365`
- final risk score std: `0.10479368269443512`
- final high risk ratio: `0.0`
- final risk bias mean: `0.0020681433379650116`
- final risk bias max: `0.2777605354785919`
- semantic risk enabled: `True`
- semantic risk fallback ratio: `1.0`
- best checkpoint: `checkpoints/full_dranet_best.pt`
- last checkpoint: `checkpoints/full_dranet_last.pt`
- 日志：`results/full_dranet/train_log.csv`
- best eval JSON：`results/full_dranet/best_eval.json`

## 7. 发现的问题和处理

1. TensorBoardX 在当前 Windows 环境中报 `PermissionError: [WinError 5] 拒绝访问`。
   - 已使用 `NullSummaryWriter` fallback。
   - CSV、JSON 和 checkpoint 正常写入。

2. PowerShell 启动时提示 `profile.ps1` 被执行策略禁止。
   - 这是 shell profile 警告，不是训练脚本错误。
   - 所有 Python 命令均正常完成。

3. Full DRA-Net 中出现 risk score 非有限值 warning。
   - 已由模型保护逻辑替换为 0。
   - loss 仍为 finite。
   - 后续建议继续检查 AQM dynamic risk 的除零/缺失状态来源。

4. Full DRA-Net 中出现 `attention_alpha_max > 0.98` warning。
   - 当前 smoke/小规模训练未崩溃。
   - 后续正式训练如不稳定，可使用 conservative 配置降低 `risk_attention_bias_max` 或增大 warmup。

5. semantic risk 当前为 fallback。
   - `semantic_risk_fallback_ratio = 1.0` 已写入日志。
   - 后续正式实验前需要接入 nuScenes map rule，否则论文中不能声称 semantic rule 已完整生效。

## 8. 是否进入第二优先级

可以进入第二优先级。

满足条件：

- `[x]` baseline smoke test 成功。
- `[x]` full DRA-Net smoke test 成功。
- `[x]` full DRA-Net 可从 baseline checkpoint 部分加载。
- `[x]` baseline 5 epoch 成功。
- `[x]` full DRA-Net 5 epoch 成功。
- `[x]` loss 全程 finite。
- `[x]` risk debug 日志正常。

建议下一步：

1. 接入正式 evaluation JSON 和 HR-ADE / HR-FDE。
2. 整理 attention debug 数据和 attention-risk correlation。
3. 收紧 `collect_results.py` 的 JSON 过滤规则。
4. 再准备 ablation 运行，不急着一次性全跑。
