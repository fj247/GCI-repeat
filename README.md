# TEXBAT 前导码提取与 GCI 构图

这套工具复现 GCI-GANomaly 的数据准备流程。两个命令分别从 TEXBAT 原始录波提取逐 PRN 的前导码 I/Q，以及从一次提取结果批量生成 GCI。数据格式固定为 25 Msps、小端、交错有符号 int16（I 在前，Q 在后，零文件头偏移）。当前工作流用于真实录波的离线研究，输出清单中的 PRN 表示接收通道。

[论文](https://doi.org/10.1109/TIFS.2026.3673573) · [TEXBAT 数据集](https://radionavlab.ae.utexas.edu/texbat/)

## 安装

使用 Python 3.10 或更新版本。在 PowerShell 进入包含本 README 和 `texbat_gci` 的源码目录。

```powershell
py -m pip install -r requirements.txt
```

如果电脑上的命令是 `python`，把示例里的 `py` 换成 `python`。完整录波可留在现有数据目录。命令接受带引号的 Windows 绝对路径。

## 1. 提取前导码 I/Q

先试跑开头 25 秒：

```powershell
$recording = 'D:\2030\GCI复现\数据集\cleanStatic80.bin'
py -m texbat_gci.extract $recording --seconds 25
```

省略 `--seconds` 会读取整个文件。程序以约 100 ms 为一批处理原始录波，跟踪和子帧校验状态跨批保留。控制台每处理 5 秒录波报告一次进度。原始录波以只读方式打开。25 秒表示录波时长，实际运行时间取决于 CPU 和同时跟踪的 PRN 数。

同一 PRN 每 6 秒出现一次前导码。需要 `目标张数 × k` 个通过校验的前导码才能达到目标。起点不一定在子帧边界，完整校验还需要读到相应子帧末尾。以下时长是估算：

| 用途 | 建议先读取 |
|---|---|
| 确认流程并拿到少量前导码 | 20–30 秒；已有 PRN 23 的 25 秒参考输出含 3 个合格前导码 |
| 每个 PRN 生成 6 张、每张用 3 个前导码 | 每个 PRN 需要 18 个合格前导码，可先准备约 120–135 秒录波 |
| 试跑整个 `cleanStatic80.bin` | 省略时长，按该录波的实际大小约 80.16 秒 |

按一次 **Ctrl+C** 可正常停止。程序会完成手头已经读入的块，保存所有已通过校验的完整前导码，再写出标为 `interrupted` 的运行摘要。识别到 TLM 和 HOW、但剩余位不足以校验整个子帧的候选会单独计数；更短或尚无法识别的尾部直接舍弃。强制结束进程或关闭窗口可能来不及写出摘要。CSV 完整写入后才更名为正式文件。

默认目录为 `iq_runs\<运行时间>`，可用 `--output-root` 指定其他位置。每个 PRN 独立保存，**一个 CSV 对应一个合格前导码**，每行是 `i,q`。运行摘要记录录波路径、实际处理时长、通道事件、各 PRN 数量，以及每个前导码的起始样本、录波内时间和输出间隔。GPS 周内时间计数来自 HOW。绝对时间戳来自电脑时钟，仅用于区分各次运行。

```text
iq_runs/
  <运行时间>/
    run_summary.json
    PRN_23/
      preamble_000001.csv
      preamble_000002.csv
```

### 定期扫描和重新捕获

程序在录波开头扫描 PRN 1–32。**定期扫描默认关闭**。长录波中若希望加入后来出现的 PRN，或找回已判定失锁的通道，使用：

```powershell
py -m texbat_gci.extract $recording --periodic-scan
py -m texbat_gci.extract $recording --periodic-scan --scan-interval 30
```

启用后默认每 **15 秒录波时间**扫描一次，已跟踪的通道继续处理。新捕获和重捕获通道从扫描时刻之后的首个估计码周期开始跟踪。扫描使用内存中最近 58 ms 的已有数据，前导码提取从当前处理位置继续。运行摘要记录捕获、失锁、重捕获和定期扫描时间，可用来比较开启前后的产出。

### 修改每个前导码的 I/Q 对数

默认 `--subdivisions 1`，每毫秒输出一对 Prompt I/Q，所以每个 160 ms 前导码有 **160 对**。若要尝试已讨论的半毫秒诊断方式，重新从原始录波运行：

```powershell
py -m texbat_gci.extract $recording --seconds 25 --subdivisions 2
```

此时每 1 ms 的 Prompt 相关乘积均分为两段，各自取平均，输出间隔为 0.5 ms，每前导码有 **320 对**。跟踪和导航比特判决仍使用原来的 1 ms 平均。支持的等分数为 1、2、4、5、8、10。构图按提取摘要中记录的实际点数计算白色阈值，并核对每个输入 CSV 的行数。

## 2. 用某一次提取结果构图

使用提取命令打印的运行目录。下面先选择最近创建的一次默认输出，若要使用更早的结果，把 `$iqRun` 改成其实际路径。

```powershell
$iqRun = Get-ChildItem -LiteralPath .\iq_runs -Directory |
    Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
py -m texbat_gci.build $iqRun --k 3 --count 6 --t 0.5
```

目标张数 `--count` **对每个 PRN 各执行一次**。默认 `k=1`。程序按前导码时间排序，使用每组 `k` 个合格前导码且组间无重叠，允许跨过漏掉的子帧。每组来自同一次提取中的同一个 PRN，清单记录所有来源文件、起始时间和相邻间隔。若某个 PRN 有 17 个前导码，`k=3`、目标 6 张，会生成 **5 张**，并报告 2 个未用的前导码。原始 CSV 可供后续用其他设置重新分组。

每张 PNG 是 **64×64、8 位灰度**，同时保存一个同尺寸的整数计数矩阵。默认输出目录为 `gci_runs\<运行时间>_k3_n6_a1_t0.5`，可用 `--output-root` 设置。清单记录各 PRN 的目标和实际张数、未使用数和对应原因。

### 灰度规则与修改位置

若每个前导码有 `N_p` 对 I/Q，一张 GCI 共 `N = N_p × k` 个点。默认 `--t 0.5`，允许 `0 < t ≤ 1`。一个格子有 `c` 个点时，先把 `c / (t × N)` 限制在 [0,1]，再乘 255 并四舍五入。灰度 0 为黑色，达到 `t × N` 为白色，超过阈值时仍是白色。

例如 `N_p=160`、`k=2`、`t=0.5`，0 点为黑色、80 点为灰度 128、160 点及以上为白色。降低 `t` 会提高相同计数的亮度。若要修改映射公式，修改 [`texbat_gci/images.py`](texbat_gci/images.py) 的 `to_grayscale`。白色阈值由各构图命令按输入点数计算。整数矩阵保留完整计数。

### 构图前固定增益 `--a`

两个构图命令都支持 `--a`，默认 `1`。同一运行中所有 I、Q 都乘同一个有限正数，再按该数据集的固定边界裁剪和分箱。TEXBAT 的边界为 ±15,000，自采数据为 ±1,000,000。`a` 影响点落入哪一格，`t` 影响每格计数显示为多亮。`a=1` 保持原分箱结果。其他增益用于幅值敏感性实验，论文没有指定该增益。

```powershell
py -m texbat_gci.build $iqRun --k 3 --count 6 --t 0.5 --a 4
```

摘要记录 `a`、`t`、每张图的非空格数、中心四格的点数，以及乘 `a` 后至少有一个分量超出边界的 I/Q 对数。

## 3. 直接用作者自采的 DAT 文件构图

自采文件已经提供解扩后的 `Preamble prompt IQ`。使用独立命令 `texbat_gci.build_self_collected`，直接指定一个 DAT 文件或一个目录。给目录时只读取该目录直属的 `prn_<编号>_<YYYYMMDD>.dat`，无需先运行 TEXBAT 提取命令。

合法样本请指定**单个 PRN 的目录**：

```powershell
$authentic = 'D:\实际路径\合法数据\PRN_1'
py -m texbat_gci.build_self_collected $authentic --mode authentic --k 3 --count 6 --t 0.5 --a 1
```

欺骗样本请指定**某个场景的目录**，其中可以有多个 PRN：

```powershell
$spoofed = 'D:\实际路径\欺骗数据\场景目录'
py -m texbat_gci.build_self_collected $spoofed --mode spoofed --k 3 --n 6 --a 2 --output-root 'D:\GCI结果'
```

`--n` 与 `--count` 等效，表示每个 PRN 的目标张数。模式由运行者明确指定，程序依据文件名识别 PRN。

- **合法数据**按文件名日期安排文件顺序，并在各文件内按记录时间排序。同一 PRN 可以从多个文件累计到目标张数。每张 GCI 的 `k` 个前导码只来自**一个文件**。比如两个文件分别有 5 和 7 个合格前导码，`k=3` 时最多生成 **3 张**。
- **欺骗数据**每个 PRN 独立组图，按同样的文件边界规则运行。某个 PRN 数量不足时会报告实际张数，剩余 PRN 照常处理。
- 每条有效记录需有 **160 对有限 I/Q**。截断、缺字段或数值无效的记录会跳过，行号、记录时间和原因写入摘要。生成的每张图附有来源文件、记录行号及时间。

Windows 默认输出到：

```text
D:\2030\GCI复现\数据集\Post-despreading preamble data of GPS satellites\Post-despreading preamble data of GPS satellites\gci_runs
```

Linux/macOS 默认在输入目录（单文件时为其父目录）下写入 `gci_runs`。可以用 `--output-root` 指定其他位置。每次运行创建自己的目录，例如 `20261202_143000_123456_authentic_k3_n6_a1_t0.5`。目录内按 PRN 存放 PNG 和整数计数 CSV，并有 `run_summary.json` 记录各文件尾部不足 `k` 的余数、达到目标后未使用的记录和最终生成张数。

## 论文依据和本工具的设置

- **论文依据**为公式 (9) 的 1 ms 平均相关、公式 (14) 的前导码组合、公式 (15)–(16) 的分箱与计数，以及 TEXBAT 实验的 I/Q 固定边界 ±15,000 和 64×64 网格。160 对是按一个 160 ms 前导码和每毫秒一对推导出的实现值。
- **本工具的设置**包括捕获搜索格和峰判据、跟踪参数与失锁判据、按 PRN 和时间组成无重叠分组、定期扫描及用 `t` 做灰度映射。PRN 只能标识接收通道；将来处理攻击录波时，应先根据评估所用时间线划分样本，再进行带标签的分组。
- 默认增益下，构图使用论文固定边界、原始整数计数及输入文件记录的 I/Q 幅值。作者实验是否额外转换 TEXBAT I/Q 幅值、训练张量采用何种缩放，仍待核实。

## 4. 训练和评估 GCI-GANomaly

模型模块 `gci_ganomaly` 独立读取构图产生的计数 CSV 和运行清单，训练时无需读取原始录波。在仓库根目录安装模型依赖：

```powershell
py -m pip install -r requirements-model.txt
```

`--device auto`（默认）会优先使用可用的 CUDA，否则使用 CPU。可以通过 `--device cpu` 在 Windows 上先验证流程。有 NVIDIA GPU 时按 [PyTorch 安装选项](https://pytorch.org/get-started/locally/) 安装支持 CUDA 的版本。论文报告使用 PyTorch 1.13.1，本工具使用 2.6 或更新版本，配置会记录实际版本。

### 4.1 指定训练、验证和测试样本

准备一个 UTF-8 的 `selection.csv`。`run` 填写包含构图 `run_summary.json` 的**单次 GCI 输出目录**。下面的路径是占位示例，使用时换成实际目录。可重复添加同一个集合和标签的行，以纳入多次构图。

```csv
split,label,run
train,authentic,D:\GCI结果\真实训练集运行目录
validation,authentic,D:\GCI结果\真实验证集运行目录
validation,spoofed,D:\GCI结果\欺骗验证集运行目录
test,authentic,D:\GCI结果\真实测试集运行目录
test,spoofed,D:\GCI结果\欺骗测试集运行目录
```

如果只想试跑训练，保留表头和至少一行 `train,authentic,...` 即可。正式评估需要验证集和测试集各包含两类。只想给新样本打分时，可另建清单并使用 `test,unlabeled,...`。自采数据的已知标签须与构图模式一致。TEXBAT 标签按实际场景及时间段从外部确定。程序无法从 PRN 或 GCI 自动推断真实性。

- 优先按源文件或录制时段划分。论文报告的比例为 **8:1:1**；在源文件大小不等时以避免数据泄漏为先，`prepare` 会打印各集合实际样本数。TEXBAT 的构图清单会回查原提取目录以确定原始录波路径，需保留该目录的 `run_summary.json`。
- 需要在同一录波内划分时，可以加上 `start,end` 两列，两个值须同时填写。TEXBAT 用录波开头起算的秒数，自采数据用文件记录里的本地时间，写成如 `2023-09-25T13:04:24` 的 ISO 格式。不同集合只能使用明确且不相交的时间范围，GCI 的全部前导码都须完整落入该范围。若自采数据按攻击场景或采集批次组织，优先把整个场景或批次留在同一集合。
- 同一清单内的所有 GCI 必须使用相同的数据集、固定边界、`k`、`a` 与每前导码点数。每张图保留 PRN 和来源时间供复查。构图用的 `t` 只影响 PNG，可变而不影响模型输入。

```powershell
py -m gci_ganomaly prepare .\selection.csv --output .\model_dataset.json
```

### 4.2 训练、评分和评估

先做小批量的命令验证：

```powershell
py -m gci_ganomaly train .\model_dataset.json --epochs 1 --batch-size 2 --device cpu
```

默认完整训练使用 **100 个 epoch、batch size 128、Adam、学习率 0.0002**，直接运行 `py -m gci_ganomaly train .\model_dataset.json` 即可。训练只使用清单中的 `train,authentic`。输出中的 `config.json` 保存实际参数，`data_manifest.json` 保存样本清单，`losses.csv` 记录每个 epoch 的损失，`model.pt` 保存最终权重。日志会显示实际检查点路径。

**逐轮验证与早停（本项目扩展）**  在训练命令末尾加 `--validate`，每轮用包含正常和欺骗样本的完整验证集计算 ROC AUC，按最高 AUC 保存 `best.pt`，并生成 `validation.csv`、`training_summary.json` 和 `training_curves.png`。最高 AUC 并列时保留最早一轮。默认跑满设定轮数，`model.pt` 始终对应最后完成的一轮。两份权重都支持下面的 `score` 和 `evaluate`。

```bash
# Mac 或 Linux，在项目根目录、已激活的模型环境中运行
python -m gci_ganomaly train model_dataset.json --validate --epochs 100 --batch-size 16 --device cpu
```

可选的 `--patience 20 --min-delta 0.005` 会启用逐轮验证，在连续 20 轮未达到最小 AUC 提升时停止。验证集用于选权重和阈值，模型参数只由正常训练样本更新。测试集在 `evaluate` 阶段使用。详见[使用说明](docs/gci-ganomaly-user-guide.md)。

将训练日志的 `Checkpoint:` 路径填入下面的变量：

```powershell
$checkpoint = '.\model_runs\train\替换为实际运行目录\model.pt'
py -m gci_ganomaly score .\model_dataset.json $checkpoint --split test --output .\scores.csv
py -m gci_ganomaly evaluate .\model_dataset.json $checkpoint
```

`score` 可对兼容清单中的任意 `--split` 输出逐图余弦异常分数、平均重建误差和原图非空格重建误差。仅试跑训练时可选 `--split train`，确认权重能加载和打分。正式 `evaluate` 使用训练时的同一清单，在验证集取最大 F1 的阈值，再报告测试集的 AUC、准确率、TPR、FPR、F1 和混淆计数。默认按固定随机种子对测试两类做等量抽样，使用 `--unbalanced-test` 可报告全部测试样本。输出包括实际参与计算的分数 CSV 和 `metrics.json`。

### 4.3 论文设定和复现约定

- **按论文实现**：表 I 的编码器、解码器、第二编码器及潜变量 `256×1×1`；公式 (19)–(24) 的重建、潜变量余弦、判别器特征与异常评分；生成器损失权重 **50、1、1**；上述训练默认参数和按验证集 F1 选阈值。生成器按图 11 由首个编码器、解码器、第二编码器依次计算；公式 (20) 下方的潜变量表达式与图 11 不一致时，采用图与正文流程。
- **模型输入约定**：直接读 64×64 整数计数。用 `x = 2*c/N - 1` 将每格计数 `c` 映射到解码器 Tanh 的范围，`N` 为本图总点数。训练输入不经过 PNG 灰度映射。实验按相同构图参数比较。
- **表 I 判别器歧义的处理**：保留前四个卷积块和末层卷积参数，将末层输出通道从 256 改为 2。对两个 logits 直接计算交叉熵，以符合图 11 与公式 (23) 的原图／重建图二分类。公式 (21) 从倒数第二层取特征，计算每张原图特征与本批重建图平均特征的 L2 距离，再做批次平均。
- **其他实现约定**：重建项取逐像素绝对误差的均值；余弦相似度用 `epsilon=1e-8`，输出数值限制在数学取值范围 `[0,2]`。两网络分别用 Adam，`betas=(0.5, 0.999)`，默认随机种子 42，采用 DCGAN 常用的正态初始化，LeakyReLU 负半轴斜率 0.2。每批先更新判别器，再固定判别器及其 BN 统计更新生成器。F1 并列时选择较高的阈值，按公式 (13) 使用严格大于阈值判为欺骗。小规模冒烟测试的轮数与批大小用于验证流程。
