# D1 自采数据集准备与服务器迁移

这个命令从已解压的作者自采 D1 DAT 文件挑前导码、生成 GCI，并写出当前模型可读的 JSON 清单。基线固定为 `k=1`、`a=1`、每图 160 对 I/Q、64×64 网格，自采数据 I/Q 边界均为 ±1,000,000。此流程到数据准备为止。

## 1. 要搬到服务器的东西

| 方式 | 把什么放到服务器 | 服务器上做什么 |
|---|---|---|
| **推荐先在服务器准备数据** | 同一版本的项目代码、选中的合法和欺骗 DAT、划分计划 JSON | 在服务器运行构图和清单命令。模型权重将由后续训练生成。只搬这轮计划需要的 DAT 即可，保留文件名和目录层次。 |
| **也可在本地先构图** | 同一版本的项目代码、完整的本次输出目录 | 在服务器用输出目录里的 `selection.csv` 重新运行 `prepare`。选择 CSV 中的运行路径是相对路径，计数矩阵和运行摘要一起复制。DAT 的绝对路径在这种方式下只用于来源记录。 |

原始文件和实验数据放课题组批准的数据目录。本文默认将生成结果放进已被 Git 忽略的 `datasets/`，也可以用外部路径。只准备数据不需要旧 `model.pt`。模型阶段应使用服务器上实际生成的同一份清单完成训练和评估。

## 2. 先盘点 DAT，再定计划

在仓库根目录运行。本节用题组服务器常见的 Linux shell 举例，替换两个数据路径：

```bash
AUTH='/实际路径/D1/真实数据'
SPOOF='/实际路径/D1/欺骗数据'
mkdir -p datasets
python -m gci_ganomaly.build_d1 inventory \
  --authentic-root "$AUTH" --spoofed-root "$SPOOF" \
  --output datasets/d1-inventory.csv
```

两个输入目录应分别装合法和欺骗文件。可包含 `prn1/prn1/` 等多级目录，程序会递归找到已解压的 `prn_编号_YYYYMMDD.dat`，不能直接打开 ZIP。盘点结果每行一份 DAT，给出相对路径、PRN、文件名日期、首末内部时间和可解析的时间记录数。这里的计数是时间记录数；确认每条 I/Q 是否完整，要看正式构建的 `audit.json`。

将 [示例计划](../examples/d1-dataset-plan.json) 复制成这次的计划。它是一个**待核对的候选计划**，示例日期和窗口并不意味着所有 PRN 都有足量数据。

```bash
cp examples/d1-dataset-plan.json datasets/d1-plan.json
```

| 计划字段 | 如何设定 |
|---|---|
| `prns` | 要参与的 PRN。可以先用示例的 10 个候选。也可以增减；删除该字段表示允许所有可选 PRN。训练可以包含只出现在合法数据中的 PRN。 |
| `targets` | 默认训练 2,400 张真实，验证和测试**各类**各 300 张，共 3,600 张。这里的 `validation: 300` 表示 300 张真实加 300 张欺骗。 |
| `authentic_dates` | 分别指定训练、验证和测试可用的 `YYYYMMDD`。依据盘点选有覆盖的多个采集日；同一日期不能放入不同集合。脚本只采用内部记录日期与该文件名日期相符的前导码。 |
| `spoofed.validation/test` | 每项使用 `path`（相对于欺骗根目录、可填文件或场景目录）和 `batch`（你依据采集来源定义的批次名）。不同独立批次可以分别选目录并省略时段。同批次要指定不重叠的 `start,end`，使用 DAT 内部的 ISO 时间，例如 `2023-03-31T11:10:00`。 |
| `seed` | 默认 42。达到配额前按 PRN 轮流取样，并在 PRN 内尽量分散到源文件；同文件内使用固定种子抽样。 |

同次录制中不同 PRN 的文件应使用同一个 `batch`。文件夹不同或文件被复制，并不能证明是独立录制。示例保留同一欺骗批次的两个时间窗，并避开了之前单 PRN 试跑的两个窗口。若只用这个批次，本轮仍是同批次时间留出。

## 3. 生成并验收数据

```bash
python -m gci_ganomaly.build_d1 build \
  --authentic-root "$AUTH" --spoofed-root "$SPOOF" \
  --plan datasets/d1-plan.json --output-root datasets
```

程序不会为每个 DAT 生成全部 GCI。它先解析有效记录、按来源和时间筛选，再只生成入选的图。验证、测试分别在两个类别都存在的 PRN 上**按相同的每星配额取样**。这样既保持类别数量相同，也让这两个集合内部的真实和欺骗 PRN 分布一致。某个 PRN 的样本不足时可由其他匹配 PRN 补足。

每次新建带时间戳的输出目录。主要文件如下：

- `audit.json`　记录计划、可用／入选数量、各集合的 PRN 分布、源文件数、各 DAT 的坏记录情况及计划的欺骗批次。
- `selection.csv`　使用相对路径记录这次构图和划分，可随本次输出目录整体迁移。
- `*_authentic/` 和 `*_spoofed_*/`　存放入选的计数 CSV、PNG 和构图摘要，摘要保留每图的 DAT 来源、行号和时间。
- `model_dataset.json`　给当前训练模块的清单，计数路径是生成机器上的绝对路径。

如果达不到目标，默认只写审计报告并停止。检查哪个集合缺日期、时间窗或匹配 PRN。确认允许少于目标时，可在原构建命令末尾加 `--allow-shortfall`。它仍要求五类集合条目均非空，并保持验证、测试中的每星两类等量。

## 4. 如果选择从本地复制生成结果

在服务器仓库根目录运行：

```bash
RUN='/服务器路径/复制过来的某次构图输出目录'
python -m gci_ganomaly prepare "$RUN/selection.csv" --output "$RUN/model_dataset.server.json"
```

后面的训练和评估使用 `model_dataset.server.json`。若本来就在服务器执行构建而且目录未移动，直接使用生成的 `model_dataset.json` 即可。更多参数见 [项目使用说明](./gci-ganomaly-user-guide.md)。
