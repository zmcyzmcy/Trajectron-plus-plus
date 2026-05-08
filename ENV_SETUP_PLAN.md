# Trajectron++ 风险感知项目环境隔离计划

最后更新：2026-05-06

## 目标

为当前仓库创建并使用项目本地 Conda 环境，确保依赖不会安装到 base 环境，也不会影响其他项目。

目标环境：

- 环境路径：`.\.conda\trajectronpp-risk`
- Python 版本：`3.9`
- PyTorch：CUDA 版本
- 依赖文件：`requirements.txt`
- 不使用：`requirements - 副本.txt`

## 状态说明

- `[x]` 已完成
- `[~]` 进行中或部分完成
- `[ ]` 未开始
- `[!]` 阻塞或需要人工确认

## 顺序清单

1. `[x]` 确认 Conda 可用。
   - 已观察到：`conda 24.11.3`

2. `[x]` 确认 GPU / CUDA 条件。
   - 已观察到 GPU：NVIDIA GeForce RTX 3060 Laptop GPU
   - 已观察到驱动支持：CUDA 12.8

3. `[x]` 创建前确认项目本地环境路径是否已存在。
   - 初始结果：`.\.conda\trajectronpp-risk` 不存在。

4. `[x]` 将本地 Conda 环境加入 git 忽略。
   - 已在 `.gitignore` 中加入 `.conda/`。

5. `[x]` 创建项目本地 Conda 环境。
   - 已执行命令：

     ```powershell
     $env:CONDA_NO_PLUGINS='true'
     conda create --solver classic -p .\.conda\trajectronpp-risk python=3.9 -y
     ```

   - 结果：环境创建成功。
   - 当前基础包包括 Python `3.9.25` 和 pip `26.0.1`。

6. `[x]` 将 CUDA 版 PyTorch 安装到项目本地环境。
   - 计划命令：

     ```powershell
     $env:CONDA_NO_PLUGINS='true'
     conda install --solver classic -p .\.conda\trajectronpp-risk pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
     ```

   - Conda solver 方案曾超时，已停止卡住的后台进程。
   - 已改用项目环境内 pip 安装 CUDA 12.1 wheel。
   - 当前 PyTorch：`2.5.1+cu121`
   - CUDA 验证：`torch.cuda.is_available()` 输出 `True`。

7. `[x]` 升级项目本地环境中的 pip。
   - 命令：

     ```powershell
     .\.conda\trajectronpp-risk\python.exe -m pip install --upgrade pip
     ```

8. `[x]` 将仓库 Python 依赖安装到项目本地环境。
   - 命令：

     ```powershell
     .\.conda\trajectronpp-risk\python.exe -m pip install -r requirements.txt
     ```

   - 注意：
     - 使用 `requirements.txt`。
     - 不使用 `requirements - 副本.txt`，除非后续明确需要复现旧历史环境。

9. `[x]` 验证环境隔离。
   - 命令：

     ```powershell
     .\.conda\trajectronpp-risk\python.exe -c "import sys; print(sys.executable)"
     ```

   - 预期：
     - 输出路径应指向 `.\.conda\trajectronpp-risk` 内部。

10. `[x]` 验证 PyTorch 和 CUDA。
    - 命令：

      ```powershell
      .\.conda\trajectronpp-risk\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
      ```

    - 预期：
      - `torch.cuda.is_available()` 输出 `True`。

11. `[x]` 验证核心依赖。
    - 命令：

      ```powershell
      .\.conda\trajectronpp-risk\python.exe -c "import numpy, pandas, scipy, nuscenes; print('deps ok')"
      ```

12. `[x]` 验证 Trajectron++ 代码导入。
    - 命令：

      ```powershell
      .\.conda\trajectronpp-risk\python.exe -c "import sys; sys.path.append('trajectron'); import model.mgcvae; print('trajectron import ok')"
      ```

13. `[x]` 记录最终激活命令。
    - 命令：

      ```powershell
      conda activate "E:\HKU\dissertation\week4\Trajectron-plus-plus - codex2\.conda\trajectronpp-risk"
      ```

    - 注意：
      - 仓库路径中有空格，因此激活时需要使用引号。

## 备选方案

如果 Conda 安装 PyTorch 仍然过慢或卡住：

1. 优先确认当前后台 Conda 进程是否已经结束。
2. 如果进程卡死，只有在用户明确同意后才终止该进程。
3. 然后选择以下方案之一重试：
   - 安装 Conda CPU-only PyTorch，用于快速 smoke test。
   - 在同一个 Conda 环境中使用 pip 安装 CUDA wheel。
   - 如果 `nuscenes-devkit` 或 `ncls` 在 Python `3.9` 下失败，则重建为 Python `3.8` 环境。

## 当前未解决问题

- 暂无环境安装阻塞。
