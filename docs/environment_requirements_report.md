# Environment Requirements Report

Generated: 2026-05-31

## 1. 当前 Python/conda 环境摘要

当前 PowerShell 的 `python` 指向 Anaconda base；项目实际训练更常用仓库内 `.conda/trajectronpp-risk`。两者需要区分。

| Item | Result |
|---|---|
| `where.exe python` | `D:\soft\Anaconda\Anaconda\python.exe` |
| `python --version` | `Python 3.11.7` |
| `where.exe pip` | `D:\soft\Anaconda\Anaconda\Scripts\pip.exe` |
| `pip --version` | `pip 23.3.1 from D:\soft\Anaconda\Anaconda\Lib\site-packages\pip (python 3.11)` |
| current conda env | `base` at `D:\soft\Anaconda\Anaconda` |
| project env | `.conda/trajectronpp-risk`, Python 3.9.25 |
| project pip | `pip 26.0.1` |
| project pip check | `No broken requirements found.` |

`conda info --envs` shows several environments, including `base`, `trajectron++`, `trajectron_modern`, and the project-local environment:

```text
E:\HKU\dissertation\week4\Trajectron-plus-plus - codex2\.conda\trajectronpp-risk
```

### `pip check` 结果

Active base environment has conflicts:

```text
conda-repo-cli 1.0.75 requires requests-mock, which is not installed.
gensim 4.3.0 requires fuzzytm, which is not installed.
astropy 5.3.4 has requirement numpy<2,>=1.21, but you have numpy 2.4.4.
conda-repo-cli 1.0.75 has requirement clyent==1.2.1, but you have clyent 1.2.2.
contourpy 1.2.0 has requirement numpy<2.0,>=1.20, but you have numpy 2.4.4.
matplotlib 3.8.0 has requirement numpy<2,>=1.21, but you have numpy 2.4.4.
numba 0.59.0 has requirement numpy<1.27,>=1.22, but you have numpy 2.4.4.
pandas 2.1.4 has requirement numpy<2,>=1.23.2; python_version == "3.11", but you have numpy 2.4.4.
pywavelets 1.5.0 has requirement numpy<2.0,>=1.22.4, but you have numpy 2.4.4.
scipy 1.11.4 has requirement numpy<1.28.0,>=1.21.6, but you have numpy 2.4.4.
streamlit 1.30.0 has requirement numpy<2,>=1.19.3, but you have numpy 2.4.4.
streamlit 1.30.0 has requirement pillow<11,>=7.1.0, but you have pillow 11.1.0.
streamlit 1.30.0 has requirement protobuf<5,>=3.20, but you have protobuf 7.34.1.
```

Project environment `.conda/trajectronpp-risk`:

```text
No broken requirements found.
```

Because base is inconsistent, `requirements_local_detected.txt` uses package versions from the project-local environment, not from Anaconda base.

## 2. 原 requirements.txt 的问题

- 原文件较短，缺少多个实际 import 到的包，例如 `shapely`, `Pillow`, `cachetools`, `motmetrics`, `descartes`, `fire`, `torchvision`。
- 原文件包含 `notebook`, `pytest`，它们不是训练/评估复现的必要依赖。
- 原文件写了 `opencv-python`，AutoDL/headless Linux 更推荐 `opencv-python-headless`。
- 原文件没有明确 PyTorch/CUDA 安装策略。AutoDL 4090D 上 PyTorch 应按 CUDA 镜像单独安装。
- 原文件中 `nuscenes-devkit==1.0.6` 和 `pyquaternion==0.9.5` 是合理的 nuScenes 相关固定项。

## 3. 项目 import 扫描结果

扫描目录：

- `trajectron/`
- `experiments/nuScenes/`
- `experiments/pedestrians/`
- `scripts/`
- `config/`
- `configs/`

扫描到 187 个 Python 文件。识别出的第三方 import 如下。

| import | pip/conda 包名 | 分类 | 示例文件 |
|---|---|---|---|
| `cachetools` | `cachetools` | data/eval | `experiments/nuScenes/devkit/python-sdk/nuscenes/utils/map_mask.py` |
| `PIL` | `Pillow` | data/eval | `experiments/nuScenes/devkit/python-sdk/nuscenes/map_expansion/map_api.py` |
| `cv2` | `opencv-python` | data/eval | `experiments/nuScenes/devkit/python-sdk/nuscenes/map_expansion/map_api.py` |
| `descartes` | `descartes` | optional/debug | `experiments/nuScenes/devkit/python-sdk/nuscenes/map_expansion/map_api.py` |
| `dill` | `dill` | core training | `experiments/nuScenes/evaluate.py` |
| `fire` | `fire` | optional/debug | `experiments/nuScenes/devkit/python-sdk/nuscenes/scripts/export_kitti.py` |
| `matplotlib` | `matplotlib` | data/eval | `trajectron/evaluation/evaluation.py` |
| `motmetrics` | `motmetrics` | optional/debug | `experiments/nuScenes/devkit/python-sdk/nuscenes/eval/tracking/mot.py` |
| `ncls` | `ncls` | core training | `trajectron/environment/node.py` |
| `numpy` | `numpy` | core training | many files |
| `nuscenes` | `nuscenes-devkit` | data/eval | `experiments/nuScenes/process_data.py` |
| `orjson` | `orjson` | core training | `trajectron/environment/environment.py` |
| `pandas` | `pandas` | data/eval | nuScenes devkit tracking/eval files |
| `pyquaternion` | `pyquaternion` | data/eval | nuScenes devkit common utils |
| `scipy` | `scipy` | core training | `trajectron/evaluation/evaluation.py` |
| `seaborn` | `seaborn` | optional/debug | `trajectron/visualization/visualization.py` |
| `shapely` | `shapely` | data/eval | nuScenes map expansion |
| `sklearn` | `scikit-learn` | data/eval | `experiments/nuScenes/process_data.py` |
| `tensorboardX` | `tensorboardX` | core training | `trajectron/train.py` |
| `torch` | `torch` | core training | `trajectron/model/*`, nuScenes prediction models |
| `torchvision` | `torchvision` | optional/debug | nuScenes prediction backbone/tests |
| `tqdm` | `tqdm` | core training | train/eval/devkit scripts |

标准库不写入 requirements。项目内部模块不写入 requirements，例如：

```text
model, environment, evaluation, utils, visualization, kalman_filter, data
```

特殊项：

- `mpl_toolkits` 属于 `matplotlib`。
- `kalman_filter` 是 `experiments/nuScenes/kalman_filter.py`。
- `data` 是测试内部导入。
- `setuptools` 只在 devkit `setup.py` 中出现，不作为运行依赖写入。

## 4. 本地环境版本对照表

`当前本地版本` 采用项目环境 `.conda/trajectronpp-risk`。`active base 版本` 只用于说明当前 shell 环境风险。

| import 名称 | pip/conda 包名 | 当前本地版本 | active base 版本 | 是否在原 requirements.txt 中 | 核心训练依赖 | 数据处理依赖 | 可选分析/debug 依赖 | AutoDL 建议安装 | 备注 |
|---|---|---:|---:|---|---|---|---|---|---|
| `cachetools` | `cachetools` | 6.2.6 | 4.2.2 | no | no | yes | no | yes | nuScenes map mask utility |
| `PIL` | `Pillow` | 11.3.0 | 11.1.0 | no | no | yes | no | yes | pip 包名是 `Pillow` |
| `cv2` | `opencv-python` | 4.13.0.92 | headless 4.13.0.92 | yes | no | yes | no | yes | AutoDL 推荐 `opencv-python-headless` |
| `descartes` | `descartes` | 1.1.0 | not installed | no | no | no | yes | yes | nuScenes map visualization |
| `dill` | `dill` | 0.4.1 | 0.3.7 | yes | yes | no | no | yes | pkl loading/saving |
| `fire` | `fire` | 0.7.1 | not installed | no | no | no | yes | no | devkit export scripts only |
| `matplotlib` | `matplotlib` | 3.9.4 | 3.8.0 | yes | no | yes | no | yes | visualization/eval |
| `motmetrics` | `motmetrics` | 1.4.0 | not installed | no | no | no | yes | yes | nuScenes tracking eval |
| `ncls` | `ncls` | 0.0.70 | not installed | yes | yes | no | no | yes | node interval search |
| `numpy` | `numpy` | 2.0.2 | 2.4.4 | yes | yes | no | no | yes | base env version is incompatible |
| `nuscenes` | `nuscenes-devkit` | 1.0.6 | not installed | yes | no | yes | no | yes | nuScenes data processing |
| `orjson` | `orjson` | 3.11.5 | not installed | yes | yes | no | no | yes | environment serialization |
| `pandas` | `pandas` | 2.3.3 | 2.1.4 | yes | no | yes | no | yes | data/devkit |
| `pyquaternion` | `pyquaternion` | 0.9.5 | not installed | yes | no | yes | no | yes | nuScenes transforms |
| `scipy` | `scipy` | 1.13.1 | 1.11.4 | yes | yes | no | no | yes | eval/KDE/interpolation |
| `seaborn` | `seaborn` | 0.13.2 | 0.12.2 | yes | no | no | yes | yes | plots |
| `shapely` | `shapely` | 2.0.7 | not installed | no | no | yes | no | yes | map polygons |
| `sklearn` | `scikit-learn` | 1.6.1 | 1.2.2 | yes | no | yes | no | yes | clustering/calibration |
| `tensorboardX` | `tensorboardX` | 2.6.5 | not installed | yes | yes | no | no | yes | training logs |
| `torch` | `torch` | 2.5.1+cu121 | not installed | no | yes | no | no | separate | AutoDL 单独安装 CUDA 版 |
| `torchvision` | `torchvision` | 0.20.1+cu121 | not installed | no | no | no | yes | separate | 随 PyTorch 单独安装 |
| `tqdm` | `tqdm` | 4.67.3 | 4.65.0 | yes | yes | no | no | yes | progress bars |

## 5. `requirements_local_detected.txt` 的生成依据

- 只包含扫描到的第三方 import 对应包。
- 版本来自项目 `.conda/trajectronpp-risk` 环境，而不是冲突较多的 Anaconda base。
- 未包含 Windows-only 包、Jupyter/notebook/ipykernel、Anaconda 管理包、未被项目 import 的大批包。
- 包含 `torch` 和 `torchvision` 是因为项目/nuScenes devkit 代码实际 import 到它们；但 AutoDL 推荐文件中不固定 PyTorch。

## 6. `requirements_autodl_recommended.txt` 的生成依据

- 面向 AutoDL 4090D Linux，保持保守和干净。
- 不固定 Windows 本地 PyTorch 版本；PyTorch/CUDA 单独安装。
- 使用 `opencv-python-headless` 替代 `opencv-python`，更适合服务器无 GUI 环境。
- 包含 nuScenes 数据处理/评估所需的 `nuscenes-devkit`, `pyquaternion`, `shapely`, `Pillow`, `cachetools`, `descartes`, `motmetrics` 等。
- 对跨平台或可能受 Python 版本影响的包使用范围约束，而不是盲目固定本地版本。

## 7. AutoDL 推荐安装步骤

```bash
conda create -n trajectronpp python=3.9 -y
conda activate trajectronpp
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_autodl_recommended.txt
pip check
```

如果 AutoDL 镜像已预装匹配 CUDA 的 PyTorch，可以先检查：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

再决定是否重装 PyTorch。

## 8. 风险提醒

- 本地 Windows 环境和 AutoDL Linux 环境不同，不要直接搬运完整 `pip freeze`。
- 当前 PowerShell base 环境存在依赖冲突，不适合作为复现基准。
- PyTorch/CUDA 应根据 AutoDL 4090D 镜像单独安装，推荐 CUDA 12.1 wheel 或使用镜像自带版本。
- nuScenes full 数据处理可能还需要系统库或编译依赖，尤其是 OpenCV/Shapely/GEOS 相关。
- Linux 下 `shapely`/`opencv` 的行为和 Windows 可能略有差异，应做 smoke test。
- requirements 生成后仍需要在 AutoDL 上跑 import smoke test 和小 batch training/eval smoke test。

## 9. 缺失依赖与冲突

- 项目 `.conda/trajectronpp-risk` 环境中未发现扫描依赖缺失。
- 原 `requirements.txt` 未覆盖的扫描依赖：`cachetools`, `Pillow`, `descartes`, `fire`, `motmetrics`, `shapely`, `torch`, `torchvision`。
- Active base 环境存在依赖冲突，详见上方 `pip check`。

