# CoCitation is All You Need

**时序图交互预测 · Jittor / JittorGeometric**

EdgeBank 记住用户曾经交互过的目标。如果再记住一种共引结构，能否区分用户尚未接触过的候选？这个项目实现了两种无参数共引方法，并将共引证据加入 CRAFT 的注意力和打分函数。

仓库提供六种方法的源码、环境配置、复现脚本和测试。**所有权重由本地训练生成。** 复测无参数方法只需要课程数据和 CPU 环境。

[数据准备](data/README.md) · [主实验参数](configs/experiments.json) · [参考指标](configs/expected.csv) · [依赖与来源](THIRD_PARTY_NOTICES.md)

## 八个数据集的测试 MRR

单位为 %，数值越高越好。每行的最高分用粗体标出，`-` 表示该方法在该数据集上没有实验结果。

| 数据集 | EdgeBank | CoCitationMemory | CoCitationCount | CRAFT | 冻结版 CoCRAFT | 重新训练版 CoCRAFT |
|---|---:|---:|---:|---:|---:|---:|
| Taobao | 20.277 | 61.781 | 59.820 | 67.106 | **74.527** | 72.354 |
| Yelp | 9.766 | 63.848 | 64.177 | 71.085 | **73.406** | 72.950 |
| YouTube | 1.952 | 41.584 | 60.741 | 56.182 | **61.994** | 60.642 |
| Patent | 1.961 | 61.859 | 61.700 | 6.506 | 62.892 | **63.053** |
| GoogleLocal | 1.960 | 52.207 | 51.338 | **59.022** | - | - |
| ML-20M | 1.817 | 24.042 | 19.653 | **33.984** | - | - |
| Flickr | 1.958 | **65.092** | 59.748 | 61.760 | - | - |
| WikiLink | 1.961 | **76.919** | 71.248 | 74.440 | - | - |

CRAFT 列的前四行使用 RTX 4090 上的主实验结果，冻结版 CoCRAFT 复用相应的 CRAFT 权重。后四行使用 A100 上的基线结果。[参考表](configs/expected.csv)分别以 `CRAFT` 和 `CRAFT-archive` 标记这两次实验，并保留全部 44 条记录。

## 环境配置

六种方法共用 [requirements.txt](requirements.txt)。在仓库根目录安装依赖，需先安装 Git。两种共引方法首次运行时会编译 C++17 和 OpenMP 内核。Windows 使用可调用 `cl.exe` 的 x64 开发者终端，Linux 使用 g++。

```bash
conda create -n cocraft python=3.10 -y
conda activate cocraft
python -X utf8 -m pip install -r requirements.txt
```

训练和评测 CRAFT 与 CoCRAFT 还需要 NVIDIA GPU 和 CUDA 工具链。主实验使用 Python 3.10.21、Jittor 1.3.11.0、JittorGeometric 2.0.0、RTX 4090 和 CUDA 11.2。

在 Windows 上首次运行神经模型前，请在 PowerShell 中执行下面两条命令。准备脚本仅处理仓库内 `.runtime/` 的 Jittor 副本，适配 MSVC 和显存统计。Linux 使用原生 Jittor，跳过这一步。

```powershell
$env:PYTHONUTF8 = "1"
python scripts/prepare_windows.py
```

## 训练与评测

### 1. 快速运行

先核对实验配置和任务清单。以下两条命令只使用 Python 标准库，无需数据集。

```bash
python verify.py
python reproduce.py main --datasets YouTube --dry-run
```

按[数据说明](data/README.md)准备 YouTube，再运行三个无参数方法。

```bash
python verify.py --data YouTube
python evaluate.py EdgeBank YouTube --limit 512
python reproduce.py cpu --datasets YouTube
```

`--limit 512` 只检查前 512 个测试查询。最后一条命令对三个无参数方法执行完整测试，验证逐查询排名的 SHA-256，并生成 `runs/summary-cpu-YouTube.csv`。

### 2. 按方法复现

以 YouTube 为例，原版训练和重新训练结束时会自动评测最佳模型。

```bash
python run.py CRAFT YouTube
python run.py CoCRAFT YouTube --phase select
python run.py CoCRAFT YouTube --phase test
python run.py CoCRAFT YouTube --scratch
```

- **原版 CRAFT** 以 BPR 损失训练，按验证 AP 保存 `best.npz`。
- **冻结版 CoCRAFT** 加载同一数据集的本地 CRAFT，在验证集选择系数，再使用锁定的配置测试。`python run.py CoCRAFT YouTube` 可合并选参与测试。
- **重新训练版 CoCRAFT** 从随机初始化开始训练。若本地已有验证选择，使用该次的系数。单独执行 `--scratch` 时使用[主实验配置](configs/experiments.json)记录的系数。

训练输出默认位于 `runs/training/`。原版、冻结版和重新训练版分别写入 `fresh/CRAFT/`、`fresh/CoCRAFT/` 和 `scratch/CoCRAFT/`。中断后重新执行同一命令，会读取已有的 `resume.npz`。如需新的独立实验，将环境变量 `GRAPH_RESULTS` 设为新的绝对路径，并在各阶段保留相同设置。

训练使用随机种子 0、Adam、学习率 0.0001、隐藏维度 128、2 个注意力头和批量 400。最多训练 100 轮，累计 5 轮验证 AP 未提高时停止。Patent 使用 1 层，其他主数据集使用 2 层。YouTube 的历史长度为 90，其余三组为 60。

### 3. 批量运行

| 命令 | 范围 |
|---|---|
| `python reproduce.py main --datasets YouTube` | 依次执行 YouTube 的六种方法 |
| `python reproduce.py main` | 六种方法在 Taobao、Yelp、YouTube 和 Patent 上共 24 组实验 |
| `python reproduce.py neural` | 四个主数据集的 CRAFT 和两种 CoCRAFT |
| `python reproduce.py cpu` | 三个无参数模型在八个数据集上共 24 组实验 |

批处理顺序启动独立进程。每完成一组，更新 `runs/summary-*.csv`，记录本次 MRR、与参考值的百分点差、训练时间、推理时间和峰值显存。CPU 方法另列历史建库耗时。冻结版复用原版训练成本，额外梯度训练时间为 0。所有命令支持通过 `GRAPH_DATA` 指定数据路径。

### 4. 重新评测本地模型

神经模型完成训练和测试后，可再次加载本地最佳权重。`--strict` 对神经模型逐条比较本次排名与同一次本地训练产生的排名，对无参数方法核对完整测试集排名摘要。

```bash
python evaluate.py CRAFT YouTube --strict
python evaluate.py CoCRAFT-frozen YouTube --strict
python evaluate.py CoCRAFT-scratch YouTube --strict
python evaluate.py CoCitationMemory GoogleLocal --strict
python evaluate.py CoCitationCount Flickr --strict
```

输出位于 `runs/eval/<方法>/<数据集>/`，完整测试与前缀检查分目录保存。Windows 上可加 `--profile-rss`，用约 10 毫秒的采样间隔测量测试工作集峰值。`process_peak_rss_mib` 为进程高水位，`test_peak_rss_mib` 为推理阶段工作集峰值。不同设备的计时和内存占用可能变化。

### 5. 八数据集 CRAFT 基线

[scripts/archive/](scripts/archive/) 提供原始八组基线的训练与评测流程，使用上游 JittorGeometric 模型及数据加载器。在支持符号链接的 Linux 环境执行。第一个命令用两批训练数据检查流程，第二个命令训练全部八组。

```bash
python scripts/archive/reproduce.py --datasets YouTube --seeds 0 --model-config paper --gpu 0 --smoke
python scripts/archive/reproduce.py --seeds 0 --model-config paper --epochs 100 --gpu 0
```

输出位于 `runs/archive/`。这组基线的参考结果来自 A100，测试批量为 20。GoogleLocal 训练批量为 200，其余为 400，Patent 沿用 WikiLink 的设置。主实验的 CRAFT 使用另一套本机训练记录和 256 的测试批量。参考表用 `CRAFT-archive` 和 `CRAFT` 区分两个实验。原始 WikiLink 实验曾从第 22 轮恢复，从零重跑时结果可能略有差异。

## 方法与指标

整个流程只使用查询时刻之前的边。同一时间戳内先预测，再更新历史。对每个查询，用课程提供的 100 个负例和 1 个正例进行排序，并列分数采用平均名次。测试 MRR 取各查询倒数名次的平均值。

令 $u$ 为查询源， $h_j$ 为第 $j$ 个历史邻居， $v$ 为候选。共引证据来自 $h_j\leftarrow x\rightarrow v$。令 $I(a)$ 为排除 $u$ 的去重入邻居集合， $d_a=|I(a)|$。当 $h_j=v$ 时该位置贡献为 0，其余位置的共同来源数为 $C_{vj}=|I(h_j)\cap I(v)|$。

| 方法 | 计算方式 |
|---|---|
| [EdgeBank](Models/EdgeBank/model.py) | 判断有向边 $u\to v$ 是否出现过 |
| [CoCitationMemory](Models/CoCitationMemory/memory.cpp) | 累加按两端度数归一化的共引强度 $P_{vj}=C_{vj}/\sqrt{(1+d_{h_j})(1+d_v)}$ |
| [CoCitationCount](Models/CoCitationCount/scorers.cpp) | 直接累加 $C_{vj}$，检验归一化分母的影响 |
| [CRAFT](Models/CRAFT/model.py) | 由候选引导历史注意力，并结合时间信息计算分数 |
| [冻结版 CoCRAFT](Models/CoCRAFT/experiment.py) | 复用原版权重，在验证集选择共引系数 |
| [重新训练版 CoCRAFT](Models/CoCRAFT/scratch.py) | 固定共引系数，让共引项参与训练与预测 |

[CoCRAFT](Models/CoCRAFT/model.py) 在 softmax 前对有效位置加入 $\beta\log(1+100P_{vj})$，在最终分数上加入 $\lambda\log(1+100\sum_j w_j P_{vj})$。当 $H>0$ 时， $w_j=2^{-a_j/H}$， $a_j$ 为距最近一次交互的位置数。 $H=0$ 表示不衰减。比例 100 使 0.01 的共引强度映射到 $\log 2$。

[验证选择](Models/CoCRAFT/selection.py) 在首个测试时刻之前等距采样至多 16,384 条验证查询。每条从训练目的节点中抽取 100 个互异负例并排除正例。比较 294 组配置，按验证 MRR 选择 $\beta,\lambda,H$。主实验中，Taobao、Yelp、YouTube 和 Patent 对应的三元组分别为 $(1,4,4)$、 $(0,1,4)$、 $(0,1,16)$ 和 $(2,8,0)$。

## 测试

```bash
python -m unittest discover -s tests -p test_reproduction.py -v
python -m unittest discover -s tests -v
```

第一条检查任务编排、配置和排名规则。完整测试需要 Jittor 及编译环境。[GitHub Actions](.github/workflows/tests.yml) 在 CPU 环境使用合成样例检查时间边界、共引计数和评测逻辑，无需下载课程数据或权重。
