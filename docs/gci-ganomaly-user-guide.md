# GCI-GANomaly 使用说明｜从自采 DAT 到模型评估

本文面向在 Windows 上运行项目的同学。以已跑通的 PRN 1 小样本实验为例，重点说明如何构建训练、验证和测试数据，怎样调整具体参数，以及怎样核对每一步的产物。网络结构与论文公式另见开发交接文档。[模型开发与交接](./gci-ganomaly-development.md) · [项目 README](../README.md)

## 1. 先分清三步

| 操作 | 输入 | 输出 | 负责的事 |
|---|---|---|---|
| 构图 `texbat_gci.build_self_collected` | 作者自采的 DAT | PNG、整数计数 CSV、构图 `run_summary.json` | 把前导码 I/Q 转成 GCI。构图模式 `authentic/spoofed` 表示真假类别。 |
| 准备数据 `gci_ganomaly prepare` | `selection.csv`、构图摘要和计数文件 | `model_dataset.json` | 按选择规则给具体 GCI 分配 `train/validation/test`，核对来源、范围、重复及构图参数。 |
| 模型操作 `train/score/evaluate` | 模型数据清单；评分和评估另需 `model.pt` | 权重、训练损失、逐图分数、评估指标 | 训练使用真实训练图，评估在验证集上选阈值，并固定阈值在测试集上算指标。 |

**生成到硬盘上的图不一定进入模型。** 上次一份欺骗 DAT 生成了 1,476 张图，选择清单只让两个窗口各入选 25 张。各集合最终数量以 `prepare` 的输出为准。

## 2. Windows 上从哪里开始

先进入能看到 `README.md`、`texbat_gci` 和 `gci_ganomaly` 的仓库根目录：

```powershell
Set-Location -LiteralPath 'D:\2030\GCI复现\生成GCI\GCI-repeat'
git status --short --branch
```

路径替换为你的实际仓库位置。引号把整个路径作为一个字符串。若已经在 `dev/gci-ganomaly` 且程序可运行，可以直接进入下一节。需要同步开发分支时才运行 `git pull --ff-only origin dev/gci-ganomaly`。本地已有分支可用 `git switch dev/gci-ganomaly`；首次创建跟踪分支才需要 `git fetch origin` 和 `git switch --track origin/dev/gci-ganomaly`。

首次安装依赖用 `py -m pip install -r requirements.txt -r requirements-model.txt`。两份清单分别是构图和模型依赖，已安装且无更新时可跳过。电脑若用 `python`，将本文的 `py` 都换成 `python`。

本例基于这样的本地布局：

```text
<合法数据根目录>/
  prn1.zip
  prn1/
    prn1/
      prn_1_20230407.dat
      prn_1_20230410.dat
      ...
  prn22/
    prn22/
      prn_22_YYYYMMDD.dat
      ...
<欺骗场景目录>/
  prn_1_20230331.dat
  prn_3_20230331.dat
  ...
```

合法根目录填能看到 `prn1`、`prn22` 等顶层目录的那一层。欺骗目录填直接能看到各 PRN 的 DAT 的那一层。真假类别取自原始发布目录或采集记录，文件名中的 PRN 和日期不能用于判真伪。合法日期按 DAT **文件名**，欺骗时间窗按 DAT **内部记录**。两者都无需参考资源管理器的修改时间。

## 3. 完整脚本：生成 GCI 和选择清单

先改 A 段前两行路径，把整块粘贴到仓库根目录的 PowerShell 执行。这里沿用上次的试跑日期和欺骗窗口。相比试跑时的命令，这份脚本把公用参数移到了开头，并在设置 `k>1` 时检查 GCI 的所有前导码都在指定窗口内。它只准备数据，训练另行启动。

```powershell
# A. 输入目录、构图参数与划分规则
$authRoot = 'D:\替换为合法数据根目录'
$spoofRoot = 'D:\替换为欺骗场景目录'
$prns = @(1, 22)
$spoofDate = '20230331'
$k = 1
$a = 1
$t = 0.5
$spoofCap = 100000

$plan = @(
    @{ Split = 'train';      Dates = @('20230407','20230410','20230411','20230417'); Cap = 60 }
    @{ Split = 'validation'; Dates = @('20230418'); Cap = 30 }
    @{ Split = 'test';       Dates = @('20230419'); Cap = 30 }
)
$windows = @(
    @{ Split = 'validation'; Start = '2023-03-31T10:45:00'; End = '2023-03-31T10:48:00' }
    @{ Split = 'test';       Start = '2023-03-31T12:15:00'; End = '2023-03-31T12:18:00' }
)
$experiment = Join-Path (Get-Location).Path ('d1-pilot-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Path $experiment -ErrorAction Stop | Out-Null

# B. 对单个 DAT 构图并读回摘要
function Build-GciRun($dat, $mode, $cap, $outputRoot) {
    py -m texbat_gci.build_self_collected $dat --mode $mode --k $k --count $cap --a $a --t $t --output-root $outputRoot | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "构图失败：$dat" }

    $run = Get-ChildItem -LiteralPath $outputRoot -Directory | Select-Object -First 1
    $summaryPath = Join-Path $run.FullName 'run_summary.json'
    $summary = Get-Content -LiteralPath $summaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $images = @($summary.prns.PSObject.Properties | ForEach-Object { $_.Value.images } | Where-Object { $null -ne $_ })
    [pscustomobject]@{ Run = $run.FullName; Images = $images }
}

# C. 按 PRN 和采集日期建立合法样本选择行
$rows = @(foreach ($prn in $prns) {
    $authDir = Join-Path $authRoot "prn$prn\prn$prn"
    $spoofDat = Join-Path $spoofRoot ("prn_{0}_{1}.dat" -f $prn, $spoofDate)
    if (-not (Test-Path -LiteralPath $spoofDat -PathType Leaf)) {
        Write-Warning "PRN $prn 缺少欺骗 DAT，跳过。"
        continue
    }

    $authRows = @(foreach ($part in $plan) {
        foreach ($date in $part.Dates) {
            $dat = Join-Path $authDir ("prn_{0}_{1}.dat" -f $prn, $date)
            if (-not (Test-Path -LiteralPath $dat -PathType Leaf)) { continue }

            $root = Join-Path $experiment "authentic\PRN_$prn\$date"
            $output = Build-GciRun $dat 'authentic' $part.Cap $root
            if ($output.Images.Count -gt 0) {
                [pscustomobject]@{
                    split = $part.Split
                    label = 'authentic'
                    run = $output.Run
                    start = ''
                    end = ''
                }
            }
        }
    })

    if (@($authRows.split | Sort-Object -Unique).Count -lt 3) {
        Write-Warning "PRN $prn 在指定日期未凑齐合法训练、验证和测试数据，跳过。"
        continue
    }

    # D. 对欺骗 DAT 构图，再按内部时间选择两个窗口
    $output = Build-GciRun $spoofDat 'spoofed' $spoofCap (Join-Path $experiment "spoofed\PRN_$prn")
    $spoofRows = @(foreach ($window in $windows) {
        $start = [datetime]$window.Start
        $end = [datetime]$window.End
        $matchesInWindow = @($output.Images | Where-Object {
            $starts = @($_.start_times)
            $inside = @($starts | Where-Object {
                $time = [datetime]$_
                $time -ge $start -and $time.AddMilliseconds(160) -le $end
            })
            $starts.Count -gt 0 -and $inside.Count -eq $starts.Count
        })

        Write-Host "PRN $prn $($window.Split) 欺骗窗口：$($matchesInWindow.Count) 张"
        if ($matchesInWindow.Count -gt 0) {
            [pscustomobject]@{
                split = $window.Split
                label = 'spoofed'
                run = $output.Run
                start = $window.Start
                end = $window.End
            }
        }
    })

    # E. 只纳入在本次试验中满足所有集合条件的 PRN
    if ($spoofRows.Count -lt 2) {
        Write-Warning "PRN $prn 两个欺骗时间窗未都有样本，跳过。"
        continue
    }

    $authRows
    $spoofRows
})

# F. 选择 CSV → 模型输入清单
if ($rows.Count -eq 0) { throw '没有 PRN 满足本轮划分。请核对输入路径、日期和时间窗。' }

$selection = Join-Path $experiment 'selection.csv'
$manifest = Join-Path $experiment 'model_dataset.json'
$rows | Export-Csv -LiteralPath $selection -NoTypeInformation -Encoding UTF8

py -m gci_ganomaly prepare $selection --output $manifest
if ($LASTEXITCODE -ne 0) { throw '生成模型数据清单失败。' }
```

## 4. 长脚本逐句解释

### A. 设定输入、构图参数和实验规则

| 脚本行 | 做什么、怎么改 |
|---|---|
| `$authRoot = ...` | 指向包含解压后各 PRN 目录的合法数据根目录。用 `Test-Path -LiteralPath (Join-Path $authRoot 'prn1\prn1')` 可验证本例的两层目录。 |
| `$spoofRoot = ...` | 指向直接存放欺骗 DAT 的场景目录。若目录里还有一层子目录，填最终存放 DAT 的那一层。 |
| `$prns = @(1, 22)` | 待尝试的 PRN 数组。`@(1)` 为单通道，加上编号可扩大范围。列表里的 PRN 仍要通过 C、D、E 段的检查。 |
| `$spoofDate = '20230331'` | 拼接欺骗 DAT 的文件名日期。换一天时，也按文件内部的实际时间改 `$windows`，两者分别用于找文件和筛记录。 |
| `$k = 1` | 每张 GCI 用几个前导码。默认每个前导码 160 对 I/Q，改成 3 时每张为 480 对。当前构图在单个 DAT 内按时间取不重叠的组，不足一组的文件尾部不会拼到其他日期。 |
| `$a = 1` | 构图前对 I、Q 同乘的固定正增益。等于 1 沿用原始幅值。改它会改变占格，也可能改变超界裁剪的数量。 |
| `$t = 0.5` | PNG 的灰度系数。点数总和为 `N` 时，某格达到 `t×N` 显白。模型读取整数计数矩阵，改 `t` 只影响 PNG。 |
| `$spoofCap = 100000` | 欺骗构图的上限。程序只会生成实际可用的图。先生成较完整的一段，后面的时间窗才有图可选；若改成 30，取的只是文件开头最多 30 张，较晚窗口可能为空。 |
| `$plan = @( ... )` | 每行指定一个合法集合。`Split` 是集合，`Dates` 是 DAT 文件名日期，`Cap` 是**每个 PRN 每个 DAT**的张数上限。本例单个 PRN 可从 4 个训练日分别取最多 60 张，合计最多 240 张。 |
| `$windows = @( ... )` | 两行分别指定欺骗验证和测试。用 DAT 记录的无时区 ISO 时间。扩大或移动窗口会改变入选的图，窗口之间应留有间隔并保持不重叠。 |
| `$experiment = Join-Path ...` | 在当前仓库下创建带时间戳的输出路径。可以将 `d1-pilot-` 改成实际实验名，数据仍按时间戳分开。 |
| `New-Item ... -ErrorAction Stop \| Out-Null` | 创建实验目录；创建失败就停止。末尾管道只隐藏成功时输出的目录对象。 |

### B. 单份 DAT 的构图函数

| 脚本行 | 做什么、怎么改 |
|---|---|
| `function Build-GciRun($dat, $mode, $cap, $outputRoot)` | 把同一套构图和摘要读取封装为可重复调用的步骤，四个参数依次是 DAT 路径、真假类别、输出上限和保存目录。 |
| `py -m texbat_gci.build_self_collected ...` | 实际生成 GCI。`--mode` 为 `authentic` 或 `spoofed`，`--count`（可写 `--n`）指定目标上限，`--output-root` 指定结果位置。`--k/--a/--t` 取 A 段的值。 |
| 同一行的 `\| Out-Host` | 将 Python 日志显示在终端，同时让函数返回值只包含后面需要的对象。 |
| `if ($LASTEXITCODE -ne 0) { throw ... }` | Python 返回非零退出码就停止，错误中会指出对应的 DAT。 |
| `Get-ChildItem ... -Directory \| Select-Object -First 1` | 取得此次输出根下的构图运行目录。脚本为每次调用准备独立输出根，所以只预期有一个结果。手动复用输出根时，应以构图命令打印的 `Summary:` 路径为准。 |
| `$summaryPath = Join-Path ...` | 拼接这次运行的 `run_summary.json` 路径。 |
| `Get-Content -Raw -Encoding UTF8 \| ConvertFrom-Json` | 读取完整摘要并转换为 PowerShell 对象。 |
| `$images = @(... PSObject.Properties ...)` | 遍历摘要中的 PRN 属性，收集 `images` 并过滤空项，用数组统一表示零张或多张。 |
| `[pscustomobject]@{ Run = ...; Images = ... }` | 返回本次构图的运行目录和图像记录，后续写清单和检索时间窗用这两个字段。 |

### C. 为每个 PRN 建立合法数据选择行

| 脚本行 | 做什么、怎么改 |
|---|---|
| `$rows = @(foreach ($prn in $prns) { ... })` | 逐个处理候选 PRN，把通过检查的选择行集中到 `$rows`。失败或缺数据的 PRN 不会写进最终清单。 |
| `$authDir = Join-Path $authRoot "prn$prn\prn$prn"` | 对 PRN 1 拼出 `<合法根目录>\prn1\prn1`。如果你解压后只嵌套一层，改为 `Join-Path $authRoot "prn$prn"`。 |
| `$spoofDat = Join-Path ... ("prn_{0}_{1}.dat" -f ...)` | `-f` 按参数顺序填入 PRN 和日期。例如得到 `prn_1_20230331.dat`。 |
| `Test-Path ... $spoofDat ...`、`Write-Warning`、`continue` | `-PathType Leaf` 检查它是文件。没有对应欺骗 DAT 就报告并处理下一个 PRN。这是这份匹配 PRN 脚本的规则；模型训练本身可以使用只有合法数据的 PRN。 |
| `$authRows = @(foreach ($part in $plan) ...)` | 逐个读取训练、验证、测试的日期与上限。这里用数组收集该 PRN 的合法选择行。 |
| `foreach ($date in $part.Dates)` 和 `$dat = Join-Path ...` | 同一个集合允许有多个日期。根据编号和日期拼出该 PRN 当天的合法 DAT。 |
| `if (-not (Test-Path ... $dat ...)) { continue }` | 跳过这一天缺失的文件，并尝试该集合的下一个日期。 |
| `$root = Join-Path $experiment "authentic\PRN_$prn\$date"` | 让每个 PRN、每个日期有各自的输出根，生成器会在其下再建运行目录。 |
| `$output = Build-GciRun $dat 'authentic' $part.Cap $root` | 用这份合法文件构图，张数上限取该集合的 `Cap`。 |
| `if ($output.Images.Count -gt 0)` 与 `[pscustomobject]@{ ... }` | 有实际图像才生成一条选择行。`split` 取计划中的集合，`label` 为 `authentic`，`run` 是运行总目录。`start/end` 留空表示采用该构图运行的全部图。 |
| `@($authRows.split \| Sort-Object -Unique).Count -lt 3` | 看该 PRN 的合法结果是否覆盖三个不同集合。可用张数少于 `Cap` 仍可入选；整类集合为空就跳过该 PRN。 |

### D、E. 选欺骗时间窗，收集完整的 PRN

| 脚本行 | 做什么、怎么改 |
|---|---|
| `$output = Build-GciRun $spoofDat 'spoofed' $spoofCap ...` | 每颗 PRN 的欺骗 DAT 只构图一次，验证和测试随后可引用同一运行的不同时间窗口。 |
| `$spoofRows = @(foreach ($window in $windows) ...)` | 逐个处理验证和测试窗口，收集该 PRN 的欺骗选择行。 |
| `$start = [datetime]$window.Start`、`$end = [datetime]$window.End` | 把 ISO 时间转成可比较的日期时间。文本来自 DAT 的时间口径，脚本没有另做时区换算。 |
| `$matchesInWindow = @($output.Images \| Where-Object { ... })` | 对每张 GCI 检查是否在窗内。这里统计可选图像，最终清单还会由 Python 重新筛选和核对。 |
| `$starts = @($_.start_times)` | 得到本张图的全部前导码起点。对于 `k=1` 是一个时间，`k=3` 有三个。 |
| `$inside = @($starts \| Where-Object { ... })`、`$time = [datetime]$_` | 逐个前导码时间转换并筛选，收集满足完整时段要求的起点。 |
| `$time -ge $start -and $time.AddMilliseconds(160) -le $end` | 前导码开始不得早于窗口起点，其 160 ms 必须在窗口结束前读满。窗口边缘只覆盖一部分的前导码不纳入。 |
| `$starts.Count -gt 0 -and $inside.Count -eq $starts.Count` | 只接受全部前导码都符合条件的 GCI。一张多前导码图横跨两个集合时，不能拆成两个样本。 |
| `Write-Host ... $matchesInWindow.Count` | 显示每个 PRN 的窗口张数，便于判断时间选对了没有。 |
| `if ($matchesInWindow.Count -gt 0)` 与后面的对象 | 非空窗口才建立选择行。`label=spoofed`，`run` 指向刚才那次构图，`start/end` 给 Python 指定实际取哪段。 |
| `if ($spoofRows.Count -lt 2) ... continue` | 当前计划恰好两个欺骗窗口，任一为空就报告并跳过该 PRN。若想按多个独立攻击场景划分，见第 6 节的手工清单方式，不宜只把这个数字改大。 |
| `$authRows`、`$spoofRows` | 把已齐全的一颗 PRN 的合法、欺骗选择行一起写入外层结果。中间生成过的 GCI 仍在硬盘上，但被跳过的 PRN 不会进入 `$rows`。 |

### F. 导出选择规则并生成最终样本表

| 脚本行 | 做什么、怎么改 |
|---|---|
| `if ($rows.Count -eq 0) { throw ... }` | 没有 PRN 满足计划就停止，避免生成看似成功的空清单。回头检查目录层级、文件名日期和 DAT 内部时间。 |
| `$selection = Join-Path ... 'selection.csv'` | 设置选择规则 CSV 的完整路径。可以复制这份文件作为后续实验模板。 |
| `$manifest = Join-Path ... 'model_dataset.json'` | 设置最终样本清单路径。训练与评估读取的是这个变量。 |
| `$rows \| Export-Csv ... -NoTypeInformation -Encoding UTF8` | 把选择行以 UTF-8 写入 CSV；不加 PowerShell 类型信息行，确保 Python 可以直接读表头。 |
| `py -m gci_ganomaly prepare $selection --output $manifest` | 将选择规则展开为逐图样本表。检查来源、划分重叠、重复前导码、构图设置是否一致，并打印每个集合实际的真实、欺骗和无标签张数。 |
| 最后一条 `if ($LASTEXITCODE -ne 0) ...` | 准备失败即停止。只要 `prepare` 未成功，后面就不要用该路径启动训练。 |

## 5. 怎么按目标调整数据量

**先定来源分组，再定张数。** 合法数据建议按采集日分配，每个日期只给一个集合，同时尽可能把同次采集中各 PRN 放在一起。欺骗数据如果有多个独立录制批次，优先分批验证和测试。如果只有一批，可以在该批内部按时间段留出。不同时间段有助于避免相邻窗口跨集合，同批次时间留出仍共享录制条件。

| 目标 | 建议改哪项 | 预期效果 |
|---|---|---|
| 只确认流程 | `$prns = @(1)`，保持现有日期与窗口 | 最容易定位路径和时间错误；可使用 1 轮训练。 |
| 从 240 张扩到约 2,400 张真实训练图 | 增加有合法和欺骗文件的 PRN，核对 `$plan` 三个集合都有覆盖 | 10 个满足条件的 PRN、每颗 4 个训练日、每天最多 60 张时，理论上限为 2,400。若有日期缺文件或前导码损坏，实际会少。 |
| 验证和测试各计划 300 张真实图 | 选择覆盖较广的两个独立日期。10 个 PRN 时各保留 `Cap=30` | `Cap` 是每份文件上限。如果有 10 个可用 PRN，每类最多 300 张。 |
| 验证和测试各计划 300 张欺骗图 | 增加可用 PRN，或在两段仍不重叠的前提下扩大 `$windows` | 主脚本用时间窗控制欺骗入选数量，目前没有逐窗口随机抽取固定张数。默认测试评估会把类别平衡到较少的一侧。 |
| 比较 `k` 或 `a` 的影响 | 给不同设置分别建实验目录，固定来源和划分 | `k` 越大，每文件可用 GCI 通常越少。`a` 可影响非空格和裁剪。每种设置都要重新构建清单并单独训练。 |
| 仅想增加合法训练量 | 多纳入真实训练日期或 PRN | 如果你不需要该 PRN 同时参与验证／测试，可用下一节的手工清单，把它只加入 `train,authentic`。 |

我们已跑通的小样本实验实际只有 PRN 1 入选，训练 **240 张真实图**，验证与测试分别为 **30 真实、25 欺骗**。PRN 22 缺少计划所需的合法日期，脚本按设计跳过了它。扩容时可把截图中两类数据都可能有的编号先放进 `$prns`，例如 `@(1, 3, 10, 16, 22, 25, 28, 29, 31, 32)`，再按打印的跳过原因补齐日期。数量是实验计划，不必为了严格凑数拆开同一批次。

## 6. 更灵活的划分：已有 GCI 或有多个独立攻击批次

长脚本适合“每颗 PRN 同时参加三集合、欺骗来自一批录制”的试跑。以下情况可以**保留现有 GCI，手工写 `selection.csv`**，再用 `prepare`，无需重复构图：

- 合法训练可以使用更多 PRN，但验证与测试只选有对应欺骗样本的 PRN。
- 验证与测试有独立的欺骗场景目录，可以把两次独立构图的运行目录分别填给验证和测试。
- 已有一批构图结果，只希望改时间窗口或改集合分配。原有构图的 `k,a` 等设置仍须一致。

先取得各次构图输出的**总目录**，例如 `Summary:` 后面 `run_summary.json` 的父目录。目录里可以有 `PRN_01` 等子目录。不要把单张 CSV、PRN 子目录或原始 DAT 路径填在 `run`。

```csv
split,label,run,start,end
train,authentic,D:\GCI结果\真实训练批次,,
validation,authentic,D:\GCI结果\真实验证批次,,
validation,spoofed,D:\GCI结果\欺骗录制A,,
test,authentic,D:\GCI结果\真实测试批次,,
test,spoofed,D:\GCI结果\欺骗录制B,,
```

表头的 `start,end` 可同时省略。若要从同一个构图运行取两段时间，写成两行，分别填精确的起止时间。自采数据用 `2023-03-31T10:45:00` 这样的 DAT 内部时间，TEXBAT 用从原始录波开始计的秒数。相对 `run` 路径是**相对于选择 CSV 所在目录**。一个集合可以有多行。

```powershell
py -m gci_ganomaly prepare .\selection.csv --output .\model_dataset.json
```

`prepare` 能按标识检查同一文件的重叠时间和重复前导码。不同名字的文件也可能来自同一采集会话，仍需按你掌握的场景和日期信息一起划分。TEXBAT 清单还要能找到构图摘要所引用的提取运行摘要，以便追溯原始录波位置。[模型数据检查细节](./gci-ganomaly-development.md)

## 7. 三个集合分别在什么时候使用

| 集合 | 读它的命令 | 放哪些样本 |
|---|---|---|
| `train` | `train` | 只放真实 GCI。判别器训练中的 Fake 指生成器重建的图，外部欺骗 GCI 不参与网络训练。 |
| `validation` | `evaluate` | 真实和欺骗都要有。模型权重固定，程序用分数选择验证 F1 最高的阈值。 |
| `test` | `evaluate` | 真实和欺骗都要有。用前一步已经定好的阈值算测试结果。测试集不用来重新挑阈值。 |

相邻两个前导码通常共享录制环境，即使它们的原始采样没有重叠，点云也可能很接近。先按来源、日期或时间窗划分，可以更清楚地回答模型遇到另一段录波时会怎样。本例验证和测试的欺骗数据来自同一批但不同时段，结果应表述为**同一欺骗批次的时间留出测试**。

## 8. 训练、评分和评估命令

下面沿用长脚本生成的 `$manifest` 和 `$experiment`。若另开了 PowerShell，先进入仓库根目录，再显式赋值，例如：

```powershell
$experiment = 'D:\2030\GCI复现\生成GCI\GCI-repeat\替换成实际实验目录'
$manifest = Join-Path $experiment 'model_dataset.json'
Test-Path -LiteralPath $manifest -PathType Leaf
```

`Test-Path` 应返回 `True`。各命令都可用 `py -m gci_ganomaly <子命令> --help` 查当前分支的参数。

### 8.1 `train`：从真实训练集拟合模型

**首次确认流程**可以跑一轮：

```powershell
py -m gci_ganomaly train $manifest --epochs 1 --batch-size 2 --device cpu --output-root (Join-Path $experiment 'train')
```

如果数据已经核对完并计划做正式实验，使用论文训练默认值。以下命令会**新建一次训练**，不会在上一条的一轮权重上继续训练。

```powershell
py -m gci_ganomaly train $manifest --output-root (Join-Path $experiment 'train')
```

| 参数 | 作用、默认值和调整 |
|---|---|
| `$manifest` | `prepare` 生成的 `model_dataset.json`。训练只读其中 `split=train` 的真实图。 |
| `--epochs` | 把训练集合走多少遍，默认 **100**。1 轮主要验证读数、梯度和保存。 |
| `--batch-size` | 一次更新读取多少张，默认 **128**。显存不足可试 32 或 16。调小不会减少一轮的数据量，会增加每轮更新次数。 |
| `--device` | `auto`（默认）优先使用可用 CUDA，否则 CPU；也可显式指定 `cpu` 或 `cuda`。要确认实际设备，查看训练输出目录里的 `config.json`。 |
| `--lr` | Adam 学习率，默认 **0.0002**。做论文基线时沿用默认值，学习率改动应单独记录。 |
| `--seed` | 训练初始化及批次打乱的种子，默认 **42**。比较不同构图设置时可先固定。不同硬件或依赖版本下不保证结果逐位一致。 |
| `--output-root` | 训练输出的根目录。省略时使用仓库下的 `model_runs/train`。程序在该根目录内新建时间戳子目录。 |

日志打印的 `Epoch 1/100` 是已完成的轮数，`G/D` 分别为生成器与判别器训练损失。训练结束会打印 `Checkpoint:` 及最终 `model.pt` 路径。需要细看三项生成器损失时打开 `losses.csv`，不要把训练损失当作测试准确率。默认保存最终权重。

#### 逐轮验证、选权重和早停

已有环境先更新一次依赖，`uv pip install -r requirements-model.txt` 或 `python -m pip install -r requirements-model.txt`，其中 Matplotlib 用于导出曲线。以下示例适用于 Mac 或 Linux。将 `RUN` 设为一组已构图的数据目录，清单须同时包含带标签的正常和欺骗验证图。

```bash
RUN='datasets/20261225_090026_818383_texbat250_gci_dctf/gci_a32'
MANIFEST="$RUN/model_dataset.mac.json"
python -m gci_ganomaly train "$MANIFEST" --validate --device cpu --epochs 100 --batch-size 16 --lr 0.0002 --seed 42 --output-root "$RUN/train-validation"
```

把最后一级目录 `gci_a32` 改成 `dctf_1ms` 可以在对应清单上重复试验。Windows 的训练命令也支持相同选项。

| 选项 | 用法 |
|---|---|
| `--validate` | 每轮打印验证 AUC、F1 和 FPR。出现 `*best` 时更新 `best.pt`。默认完整跑到 `--epochs`。 |
| `--patience 20` | 自动开启逐轮验证，连续 20 轮没有足够的 AUC 提升时提前结束。默认 `0` 关闭早停。 |
| `--min-delta 0.005` | AUC 相对上次重置等待计数的基准累计提高至少 0.005 即清零等待计数。设为 0 时任意严格提升都有效。始终保存实际最高 AUC 的权重，并列取最早轮次。 |

可先查看 `training_curves.png` 中的 G、D、验证 AUC 和验证 F1。橙色虚线标出最高验证 AUC 所在轮次。`validation.csv` 记录每轮的阈值、AUC、F1、误报率等，按 `epoch` 与 `losses.csv` 对齐。`training_summary.json` 记录最佳轮和末轮。每轮 F1 使用该轮在验证集上重新选取的阈值。

训练完成后，把 `TRAIN_DIR` 改成终端 `Training output` 打印的目录。保留两份评估结果，比较由验证 AUC 选出的权重和末轮权重。权重选择在查看测试结果前完成。

```bash
TRAIN_DIR="$RUN/train-validation/替换为实际时间戳"
python -m gci_ganomaly evaluate "$MANIFEST" "$TRAIN_DIR/best.pt" --batch-size 16 --device cpu --output-root "$TRAIN_DIR/eval-best"
python -m gci_ganomaly evaluate "$MANIFEST" "$TRAIN_DIR/model.pt" --batch-size 16 --device cpu --output-root "$TRAIN_DIR/eval-last"
```

### 8.2 `score`：用已有权重逐图打分

先把训练打印的完整路径复制到变量里。**引号内不要多出空格**。如果是从终端复制的字符串，可以用 `.Trim()` 去掉首尾空白。

```powershell
$checkpoint = 'D:\替换为实际训练目录\model.pt'
$checkpoint = $checkpoint.Trim()
Test-Path -LiteralPath $checkpoint -PathType Leaf

py -m gci_ganomaly score $manifest $checkpoint --split test --output (Join-Path $experiment 'test_scores_all.csv')
```

- 两个位置参数依次是数据清单、模型权重。`--split` 可选 `train`、`validation`、`test`，默认测试。如果原清单只有少量真实训练数据，可用 `--split train` 确认能加载和打分。
- `--output` 是**新文件路径**。同名 CSV 已存在时，换一个输出名。也可用 `--batch-size`、`--device` 控制推理设备和批量；它们不改变检查点。
- 逐图 CSV 包含异常分数、全图和原图非空格的两种重建误差，以及来源、PRN 和前导码时间。当前异常分数为余弦距离，越大越异常。这个命令**只打分，不拟合阈值，也不做等量测试抽样**。
- 若给新数据打分，可以另建一份兼容的清单，用 `test,unlabeled,...` 标记暂无标签的输入。构图参数必须与检查点兼容。正式比较指标仍需要有标签的验证与测试数据。

### 8.3 `evaluate`：在验证集选阈值，再测独立测试集

```powershell
py -m gci_ganomaly evaluate $manifest $checkpoint --output-root (Join-Path $experiment 'evaluate')
```

| 参数 | 作用、默认值和调整 |
|---|---|
| `$manifest $checkpoint` | 使用训练时**同一份清单**与该次训练输出的权重。程序核对清单的字节级 SHA-256。若另建了不同清单来探索数据，先用 `score`；要做新的完整实验，再按新清单训练与评估。 |
| `--output-root` | 评估输出根，默认仓库下的 `model_runs/evaluate`。每次在其下生成时间戳目录。 |
| `--unbalanced-test` | 打开后用全部测试图。省略时随机抽取等量两类。上次 30 张真实和 25 张欺骗会评估 25＋25；加此开关时评估全部 55 张。验证集和选出的阈值照旧。 |
| `--seed` | 默认 **42**，用于测试等量抽样。不同种子可能选中不同的真实或欺骗样本。 |
| `--device`、`--batch-size` | 推理设备和每批张数，默认 `auto` 和 128。 |

评估依次对验证和测试样本打分，用验证集最高 F1 的阈值判定测试样本。**分数严格大于阈值为欺骗**。输出目录里有：

- `metrics.json`　阈值、验证 F1、测试平衡前后张数、AUC、准确率、TPR、FPR、F1，以及 TP、TN、FP、FN。
- `validation_scores.csv`　用于选阈值的逐图分数。
- `test_scores.csv`　实际参与测试指标计算的逐图分数。默认平衡时只包含抽中的测试图。

上次单 PRN 试跑的 50 张平衡测试图全部判对，说明这次划分下模型分数可以区分两类。这个结果应随样本范围一起报告。同一批次内的时间留出表现无法单独说明模型对其他 PRN 或独立攻击批次的表现。

## 9. 排查与复现检查表

| 现象 | 先查什么 |
|---|---|
| 找不到合法 DAT | 检查 `$authRoot` 是哪一级。看文件实际在 `prn1`、`prn1\prn1`，还是还没解压 ZIP。 |
| PRN 有数据，但被跳过 | 看警告是合法日期不齐还是欺骗窗口为空。先核对实际 `prn_编号_YYYYMMDD.dat` 列表及内部 `Time:`。 |
| 构图成功，但部分图未进入模型清单 | 检查 `selection.csv` 是否包含该运行，且前导码完整落入所选窗口。以 `prepare` 打印及 JSON 为准。 |
| `Incompatible dataset or GCI parameters` | 检查是否混用了自采/TEXBAT，或不同的 `k`、`a`、每前导码点数与固定边界。重新按一致设置构图后再准备。 |
| `One source is shared across splits...` | 同一来源被两个集合选中且范围重叠。把文件整体分到一个集合，或明确给出不重叠的窗口。 |
| 评估要求同一份清单 | 回到该权重训练时使用的原始 JSON。重新准备、改文件内容甚至重新格式化，都会改变字节哈希。 |
| `Invalid argument` 指向 `model.pt` 路径 | 核对引号内的首尾空格。用 `$checkpoint = $checkpoint.Trim()` 后确认 `Test-Path -LiteralPath $checkpoint -PathType Leaf` 为真。路径正确时，可直接重跑评估。 |
| 验证或测试提示需要两种类别 | 检查 `prepare` 的输出，确认这两个集合都包含 `authentic` 和 `spoofed`。只有合法图时可以训练和 `score`，待两类标注齐全再评估。 |
| CUDA 不可用或显存不足 | 确认 PyTorch 是否能看到 CUDA。若只想验证流程，使用 `--device cpu`；显存不够时减小 `--batch-size`。 |
| 提示输出文件已存在 | `prepare --output`、`score --output` 都要求新文件，改新名字即可。训练和评估默认创建带时间戳的子目录。 |

**建议随一次实验一起保留** `selection.csv`、原始 `model_dataset.json`、构图 `run_summary.json` 和计数 CSV、训练 `config.json/losses.csv/model.pt`、评估的两份分数 CSV 和 `metrics.json`。组会汇报至少记录 PRN、来源批次、各集合张数和 `k,a`，方便别人区分规模差异、构图差异和模型差异。
