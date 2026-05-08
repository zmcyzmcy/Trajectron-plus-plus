# Risk-Aware Trajectron++ / DRA-Net 项目工作计划

更新时间：2026-05-07

## 状态说明

- `[x]` 已完成
- `[~]` 进行中
- `[ ]` 未完成
- `[!]` 阻塞或需要人工确认

---

## 0. 当前目标

在不重写 Trajectron++ 主体模型的前提下，完成 Risk-Aware Trajectron++ / DRA-Net 的可复现实验流程：

1. 保持原 Trajectron++ baseline 可关闭 risk 后运行。
2. 支持 AQM、Risk Attention、Risk Embedding、Risk-weighted Loss。
3. 支持 baseline 与 full DRA-Net 的 smoke test 和小规模训练。
4. 统一从项目根目录运行训练命令，避免路径混乱。
5. 使用项目本地 Conda 环境，不污染 base 环境。
6. 使用官方 nuScenes mini_train 训练、mini_val 验证；不把 test split 用于调参。

---

## 1. 环境隔离计划

1. `[x]` 创建项目本地 Conda 环境。
   - 路径：`.conda/trajectronpp-risk`
   - Python：3.9.25

2. `[x]` 安装 CUDA 版 PyTorch。
   - 当前版本：`torch==2.5.1+cu121`
   - CUDA 可用：`torch.cuda.is_available() == True`

3. `[x]` 安装 `requirements.txt`。
   - 不使用 `requirements - 副本.txt`，因为其中包含较老 TensorFlow 1.x 依赖。

4. `[x]` 检查依赖完整性。
   - `pip check` 通过。
   - `numpy/pandas/scipy/sklearn/cv2/dill/tqdm/tensorboardX/pyquaternion/ncls/nuscenes` import 通过。
   - `model.mgcvae` import 通过。

5. `[x]` `.gitignore` 忽略本地环境。
   - 已加入 `.conda/`
   - 已加入 `pytest-cache-files-*/`

---

## 2. Risk-Aware / DRA-Net 模型实现

### 2.1 仓库探索与 baseline 定位

1. `[x]` 确认 Trajectron++ 主模型位置。
   - 主 CVAE：`trajectron/model/mgcvae.py`
   - Trajectron wrapper：`trajectron/model/trajectron.py`
   - 训练入口：`trajectron/train.py`
   - 评估工具：`trajectron/evaluation/evaluation.py`

2. `[x]` 确认 interaction / edge aggregation 位置。
   - `mgcvae.py::encode_edge()`
   - `mgcvae.py::encode_total_edge_influence()`
   - 当前仓库使用 target-centric neighbor list，不是标准全局 `edge_index` GAT batch。

3. `[x]` 确认 training loss 位置。
   - `mgcvae.py::train_loss()`
   - 原结构：reconstruction log likelihood + KL + mutual information。

4. `[x]` 确认 map encoder 与 evaluation 位置。
   - map encoder：`trajectron/model/components/map_encoder.py`
   - ADE/FDE/KDE/obs violation：`trajectron/evaluation/evaluation.py`

### 2.2 新增 risk 模块

1. `[x]` 新增目录：`trajectron/model/components/risk/`

2. `[x]` 新增 `AnomalyQuantificationModule`。
   - 文件：`trajectron/model/components/risk/anomaly_quantification.py`
   - rule-based，不参与反向传播。
   - 输出 `risk_score`，范围 `[0, 1]`。

3. `[x]` 动态风险 dynamic risk。
   - acceleration violation
   - jerk violation
   - yaw rate violation 可选，heading 可用时启用。

4. `[x]` proximity / collision risk。
   - 使用历史最后一帧目标与邻居距离。
   - 使用 `exp(-distance / proximity_sigma)`。

5. `[x]` semantic risk fallback。
   - 当前 map channel 语义未完全接入。
   - map 不可用或语义不明确时返回 0。
   - 已保留 TODO：后续接入 nuScenes drivable area / lane boundary / crosswalk rule。

6. `[x]` 新增 `RiskAwareGraphAttention`。
   - 文件：`trajectron/model/components/risk/risk_aware_attention.py`
   - 对每个 target agent，在其 incoming source neighbors 上做 softmax。
   - risk bias 使用 source node 的 `risk_score_j`，不使用 target node 的风险。
   - `gamma = softplus(gamma_raw)`。
   - risk bias clamp 到 `[0, risk_attention_bias_max]`。
   - 支持 warmup ratio。

7. `[x]` 新增 `RiskEmbeddingMLP`。
   - 将 `risk_score_i` 映射为 risk embedding。
   - 拼接进 CVAE condition representation。

8. `[x]` 新增 HR metrics。
   - 文件：`trajectron/evaluation/risk_metrics.py`
   - 支持 ADE/FDE/minADE/minFDE/HR-ADE/HR-FDE。

### 2.3 接入 mgcvae / trajectron / train

1. `[x]` 在 `mgcvae.py` 中接入 AQM。
   - 仅 `use_risk_module=true` 时启用。
   - 关闭时尽量保持 baseline 行为。

2. `[x]` 在 interaction 位置接入 Risk-Aware Attention。
   - 仅 `use_risk_module=true && use_risk_attention=true` 时启用。
   - 关闭时走原 Trajectron++ edge encoder 逻辑。

3. `[x]` 在 final node representation 中拼接 risk embedding。
   - 仅 `use_risk_module=true && use_risk_embedding=true` 时启用。
   - 已同步修改后续输入维度。

4. `[x]` 接入 risk-weighted loss。
   - 仅 `use_risk_module=true && use_risk_weighted_loss=true` 时启用。
   - risk score detach。
   - 原 KL / InfoVAE 结构保留。

5. `[x]` 接入 risk warmup。
   - `mgcvae.py::set_risk_warmup_ratio`
   - `trajectron.py::set_risk_warmup_ratio`
   - `train.py` 按 epoch 设置 warmup ratio。

6. `[x]` 配置开关已加入。
   - `config/config.json`
   - `config/nuScenes.json`

7. `[x]` 基础 smoke test 已通过。
   - risk module import 通过。
   - AQM tensor smoke test 通过。
   - attention weights softmax 通过。
   - baseline-off train_loss fake batch 通过。
   - risk-on train_loss fake batch 通过。

8. `[!]` 仓库原 pytest 暂未修复。
   - `pytest trajectron/test` 失败原因是旧测试 `from data import ...`。
   - 与 DRA-Net 新增代码无直接关系。

---

## 3. nuScenes mini 数据计划

1. `[x]` 检查现有 `nuScenes_test_mini_full.pkl` 来源。
   - 文件：`experiments/processed/nuScenes_test_mini_full.pkl`
   - scene ids：`103`, `916`
   - 与官方 `mini_val` 完全一致。

2. `[x]` 创建 validation alias。
   - 脚本：`scripts/create_mini_val_alias.py`
   - 已验证并复制：
     - source：`experiments/processed/nuScenes_test_mini_full.pkl`
     - target：`experiments/processed/nuScenes_val_mini_full.pkl`

3. `[x]` 修改 `experiments/nuScenes/process_data.py`。
   - 新增参数：`--mini_val_as_val`
   - 默认行为保持原仓库兼容：
     - official mini_val 仍默认输出为 `nuScenes_test_mini_full.pkl`
   - 开启 `--mini_val_as_val` 时：
     - official mini_val 输出为 `nuScenes_val_mini_full.pkl`

4. `[x]` 训练配置使用：
   - train：`nuScenes_train_mini_full.pkl`
   - val：`nuScenes_val_mini_full.pkl`

5. `[x]` 保留 `nuScenes_test_mini_full.pkl`。
   - 仅用于兼容旧评估脚本或 final sanity evaluation。
   - 不用于 early stopping 或调参。

---

## 4. 训练落地计划

### 4.1 参数与路径兼容

1. `[x]` 修改 `trajectron/argument_parser.py`。
   - 保留旧参数：
     - `--conf`
     - `--train_epochs`
   - 新增参数：
     - `--config`
     - `--epochs`
     - `--max_train_batches`
     - `--max_val_batches`
     - `--load_checkpoint`
     - `--checkpoint_dir`
     - `--results_dir`

2. `[x]` 配置路径优先级。
   - `--config` > `--conf` > 默认配置。
   - 两者同时出现时打印 warning。

3. `[x]` 训练 epoch 优先级。
   - CLI `--epochs`
   - JSON 中 `train_epochs` 或 `epochs`
   - 旧 CLI `--train_epochs`
   - 原默认值

4. `[x]` 数据字段保持旧命名。
   - `data_dir`
   - `train_data_dict`
   - `eval_data_dict`
   - 没有新增 `train_data` / `val_data`。

5. `[x]` 支持从项目根目录运行。
   - 新命令形式：
     - `.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_baseline.json`
   - 同时保留旧方式：
     - `cd trajectron`
     - `python train.py --conf ..\config\nuScenes.json ...`

### 4.2 checkpoint 与日志

1. `[x]` checkpoint 命名与 `experiment_name` 对齐。
   - `checkpoints/<experiment_name>_last.pt`
   - `checkpoints/<experiment_name>_best.pt`

2. `[x]` `--load_checkpoint` 支持 strict=False。
   - 用于 baseline checkpoint 加载到 full DRA-Net。
   - 打印：
     - missing keys
     - unexpected keys
     - shape mismatch keys
   - risk module 相关 missing keys 视为 expected。

3. `[x]` `--load_checkpoint` 不是 full DRA-Net smoke test 硬依赖。
   - 不传时可从头跑。
   - 传入但路径不存在时给清晰错误，提醒可省略该参数。

4. `[x]` 训练 CSV/JSON 日志。
   - CSV：`results/<experiment_name>/train_log.csv`
   - 每 epoch JSON：`results/<experiment_name>/eval_epoch_<epoch>.json`
   - best JSON：`results/<experiment_name>/best_eval.json`

5. `[x]` risk debug 字段缺失时写 `NA` / `null`。
   - baseline 不启用 risk module 时不会崩溃。

6. `[x]` 记录 semantic fallback。
   - `semantic_risk_enabled`
   - `semantic_risk_fallback_ratio`

7. `[x]` TensorBoardX fallback。
   - 已发现 Windows 上 TensorBoardX 初始化可能触发 `PermissionError: [WinError 5] 拒绝访问`。
   - 已新增 `NullSummaryWriter` 类。
   - 已将 `SummaryWriter(...)` 初始化包装为 try/except，失败时自动使用 `NullSummaryWriter`。

### 4.3 smoke test 控制

1. `[x]` 新增 `--max_train_batches`。
   - 用于每个 node type 每个 epoch 只跑前 N 个训练 batch。

2. `[x]` 新增 `--max_val_batches`。
   - 用于每个 node type 每个 epoch 只跑前 N 个验证 batch。

3. `[x]` 开启 `--max_val_batches` 时跳过完整 trajectory sampling metrics。
   - smoke test 只检查 dataloader / forward / loss / checkpoint。

4. `[x]` baseline smoke test。
   - 已完成 1 epoch / 5 train batches / 2 val batches。
   - checkpoint 已生成。

5. `[x]` full DRA-Net smoke test。
   - 已完成从头运行 1 epoch / 5 train batches / 2 val batches。
   - checkpoint 与 attention debug 已生成。

6. `[x]` full DRA-Net strict=False checkpoint 加载 smoke test。
   - 已使用 `checkpoints/baseline_trajectronpp_best.pt` 初始化 full DRA-Net。
   - risk module missing keys 被标记为 expected。
   - risk embedding 引起的 shape mismatch 已打印并跳过。

---

## 5. 实验配置文件

1. `[x]` 新增 `configs/train_baseline.json`。
   - `experiment_name`: `baseline_trajectronpp`
   - risk 开关全部关闭。
   - train 使用 `nuScenes_train_mini_full.pkl`
   - val 使用 `nuScenes_val_mini_full.pkl`

2. `[x]` 新增 `configs/train_full_dranet.json`。
   - `experiment_name`: `full_dranet`
   - 开启：
     - `use_risk_module`
     - `use_risk_attention`
     - `use_risk_embedding`
     - `use_risk_weighted_loss`

3. `[x]` 新增 `configs/train_full_dranet_stable.json`。
   - 更保守学习率。
   - 更小 risk loss lambda。
   - 更小 attention bias max。
   - 更长 warmup。

4. `[x]` 新增 `configs/train_risk_embedding_only.json`。

5. `[x]` 新增 `configs/train_risk_attention_only.json`。

6. `[x]` 配置继承机制。
   - 训练脚本支持 `base_config`。
   - 例如 `configs/train_baseline.json` 继承 `config/nuScenes.json`，只覆盖实验相关字段。

---

## 6. 第二优先级计划

1. `[x]` attention debug 导出。
   - 已在 `RiskAwareGraphAttention` 中保存：
     - `attention_weights`
     - `source_risk_score`
     - `risk_bias`
     - `gamma`
   - 已在 `train.py` 中增加导出函数。
   - full DRA-Net smoke test 已验证 `.pt` 文件写入。

2. `[x]` 新增 `scripts/collect_results.py`。
   - 汇总 `results/**/*.json`
   - 输出：
     - `results/summary_general.csv`
     - `results/summary_high_risk.csv`
   - 缺失指标写 `NA`。

3. `[ ]` HR metrics 接入正式 evaluation JSON。
   - `risk_metrics.py` 已有独立函数。
   - 训练 smoke 阶段暂不强制计算 HR-ADE/HR-FDE。

4. `[ ]` 根目录 `evaluate.py` 轻量入口。
   - 还未实现。
   - 当前仍可用旧的 `experiments/nuScenes/evaluate.py`。

5. `[ ]` ablation 自动运行脚本。
   - 当前阶段不强制实现。
   - 先保证 baseline 与 full DRA-Net smoke test、小规模训练成功。

---

## 7. 推荐运行命令

所有命令从项目根目录运行。

### 7.1 创建 mini val alias

```powershell
.\.conda\trajectronpp-risk\python.exe scripts\create_mini_val_alias.py
```

### 7.2 Baseline smoke test

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_baseline.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --vis_every 0
```

### 7.3 Full DRA-Net smoke test，从头跑

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --vis_every 0
```

### 7.4 Full DRA-Net smoke test，从 baseline checkpoint 初始化

如果 `checkpoints/baseline_trajectronpp_best.pt` 存在：

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 1 --max_train_batches 5 --max_val_batches 2 --vis_every 0 --load_checkpoint checkpoints\baseline_trajectronpp_best.pt
```

如果 checkpoint 不存在，则不要加 `--load_checkpoint`，直接从头 smoke test。

### 7.5 Baseline 小规模训练

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_baseline.json --epochs 5 --vis_every 0
```

### 7.6 Full DRA-Net 小规模训练

```powershell
.\.conda\trajectronpp-risk\python.exe trajectron\train.py --config configs\train_full_dranet.json --epochs 5 --vis_every 0
```

### 7.7 结果汇总

```powershell
.\.conda\trajectronpp-risk\python.exe scripts\collect_results.py --results_dir results
```

---

## 8. 验收标准

1. `[x]` 新根目录命令可解析。
2. `[x]` 旧 `cd trajectron; python train.py --conf ...` 入口仍保留。
3. `[x]` `nuScenes_val_mini_full.pkl` 已创建。
4. `[x]` baseline smoke test。
5. `[x]` full DRA-Net smoke test。
6. `[x]` baseline checkpoint 生成：
   - `checkpoints/baseline_trajectronpp_last.pt`
   - `checkpoints/baseline_trajectronpp_best.pt`
7. `[x]` full DRA-Net checkpoint 生成：
   - `checkpoints/full_dranet_last.pt`
   - `checkpoints/full_dranet_best.pt`
8. `[x]` baseline 日志中 risk 字段为 `NA/null`。
9. `[x]` full DRA-Net 日志中 risk stats 与 semantic fallback 字段存在。
10. `[x]` full DRA-Net attention debug `.pt` 可导出。

---

## 9. 当前未完成 TODO

1. `[x]` 将 `SummaryWriter` 初始化包装为 try/except。
   - 失败时使用 `NullSummaryWriter`。
   - 继续写 CSV/JSON/checkpoint。

2. `[x]` 重跑 baseline smoke test。

3. `[x]` 跑 full DRA-Net smoke test。

4. `[x]` 检查 strict=False checkpoint 加载。
   - 已使用 baseline best checkpoint 初始化 full DRA-Net 测试。

5. `[ ]` 接入正式 evaluation JSON 和 HR metrics。

6. `[ ]` 完善 semantic risk。
   - 当前 semantic risk 是 fallback。
   - 后续需要基于 nuScenes map channel 明确实现 drivable area / lane boundary / crosswalk violation。

7. `[ ]` 可选：修复旧 pytest import。
   - `trajectron/test/test_data_structures.py` 的 `from data import ...` 是历史问题。

8. `[ ]` 可选：ablation 自动运行脚本。
   - 当前先不跑完整 ablation。

---

## 10. 本次训练阶段已新增或修改的文件

### 已新增

- `configs/train_baseline.json`
- `configs/train_full_dranet.json`
- `configs/train_full_dranet_stable.json`
- `configs/train_risk_embedding_only.json`
- `configs/train_risk_attention_only.json`
- `scripts/create_mini_val_alias.py`
- `scripts/collect_results.py`
- `experiments/processed/nuScenes_val_mini_full.pkl`

### 已修改

- `trajectron/argument_parser.py`
- `trajectron/train.py`
- `trajectron/model/model_registrar.py`
- `trajectron/model/mgcvae.py`
- `trajectron/model/components/risk/risk_aware_attention.py`
- `experiments/nuScenes/process_data.py`
- `PROJECT_WORK_PLAN.md`

---

## 11. 注意事项

1. 不要删除或覆盖：
   - `experiments/processed/nuScenes_train_mini_full.pkl`
   - `experiments/processed/nuScenes_test_mini_full.pkl`
   - 你的报告文件、notebook、旧评估 CSV。

2. 当前 `nuScenes_test_mini_full.pkl` 实际来自 official `mini_val`，但实验记录中应使用 `nuScenes_val_mini_full.pkl` 作为 validation，避免命名误导。

3. Full DRA-Net smoke test 的 `--load_checkpoint` 是推荐项，不是硬依赖。

4. 所有正式命令优先从项目根目录运行。
