# 指针式钟表时间识别

《人工智能导论》期末大作业 ｜ 提交者 2413046 陶炫好

输入一张指针式钟表图片，输出 12 小时制时间，例如 `03:05`、`12:00`。推理使用本地训练的模型，不调用大模型 API 或时间识别服务。

**当前进度**　截至 2026 年 12 月 30 日，四轮实验、演示视频和 5,000 张正式测试图片的批量推理均已完成。最终选用 **ResNet18 双头、表盘裁剪 224px、单视图**，先用 30,000 张合成图预训练，再用 10,850 张真实图微调，保留第 13 轮。权重在本机 `checkpoints/best.pth`。正式 CSV 已通过模板校验，留在本机单独提交。

## 四轮实验总表

下表统一报告两项指针同时正确的精确匹配率。val1 共 1,082 张，val2 共 525 张。第一轮只按 val1 选模，表中第一轮的 val2 来自[保留权重事后复评](results/round4/retrospective)，与原始 5,247 张官方 test 的独立评估口径不同。

| 轮次 | 实验 | val1 | val2 |
| --- | --- | ---: | ---: |
| 一 | ResNet18 等权基线 | 15.06% | 2.86% |
| 一 | 分钟加权 | 14.51% | 2.48% |
| 一 | 标签平滑 | 17.19% | 3.24% |
| 一 | MobileNetV3-Small | 10.72% | 1.90% |
| 二 | B1 合并真实数据 | 16.45% | 6.10% |
| 二 | B2 表盘裁剪 224px | 33.55% | 21.14% |
| 二 | B2 整图 224px | 18.39% | 8.57% |
| 二 | B3 强化正则 | 15.99% | 5.90% |
| 三 | 等步数纯真实对照，3 + 5 轮 | 31.05% | 20.95% |
| 三 | 合成 1 万张先导，3 + 5 轮 | 36.88% | 24.76% |
| 三 | **合成 3 万张扩库，3 + 15 轮，最终候选** | **38.82%** | **27.43%** |
| 四 | 先导权重多尺度推理 | 37.06% | 25.90% |
| 四 | 扩库权重多尺度推理 | 38.08% | 28.00% |

先导组和纯真实对照的更新步数相同。扩库同时改变了数据量与微调轮数，无法单独估计扩库本身的收益。第二轮起，替换候选要求两项均不下降且至少一项提高，并通过 300 张 CSV 验收。

## 单图推理、批量提交与独立校验

使用本机的 `checkpoints/best.pth`，可在 CPU 上离线推理。请在项目根目录执行。自测的 300 张图片按种子 42 从 val2 的 525 张中选取，均未用于训练。val2 参与选模，自测主要用于检查推理和提交格式。

本机新开的 PowerShell 先运行以下命令，最后一行应指向项目下的 `.venv\Scripts\python.exe`。录屏时接着执行[交付安排](#交付安排)中的 24 张演示命令，即可跳过 300 张自测。

```powershell
Set-Location 'D:\人工智能导论\期末大作业'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\Activate.ps1
(Get-Command python).Source
```

完整 300 张自测另用以下命令。后续使用 `& $py` 的示例均可在新终端重新执行变量赋值。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/prepare_self_test.py
& $py infer.py --image self_test/000000000338.jpg --ckpt checkpoints/best.pth
& $py infer.py --input self_test --output results/self_test.csv --ckpt checkpoints/best.pth --batch 64
& $py validate_csv.py --input self_test --csv results/self_test.csv
```

本次实测 300 张对应 300 行，独立校验退出码 0。批量模式递归处理 JPG、JPEG、PNG，忽略后缀大小写。按原始文件名排序，保留大小写和后缀。项目内官方 test 与 self_test 通过 `results/filename_map.csv` 还原 Windows 安全文件名。课程目录直接使用图片文件名。跨目录同名会报错。生成的临时 CSV 通过自检后才替换目标文件，坏图或权重错误会返回非零退出码。

### 正式测试集与模板核对

使用 2026 年 12 月 30 日发布的 `STUDENT_5000.zip`。将 `images/` 内的 5,000 张原图原名解压到 `data/test/`，将压缩包内的 `submission_template.csv` 保存为 `data/submission_template.csv`。正式图片只用于推理，未用于训练、微调、人工标注或模型选择。使用 `c_full` 微调第 13 轮权重和单视图预处理。

本次模板按文件名升序排列，与推理程序的导出顺序一致。使用项目根目录下的 PowerShell 执行以下命令。若推理失败，先解决报错，避免误用旧 CSV。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py infer.py --input data/test --output '2413046_陶炫好.csv' --ckpt checkpoints/best.pth --batch 64
if ($LASTEXITCODE -ne 0) { throw '推理失败' }
& $py validate_csv.py --input data/test --csv '2413046_陶炫好.csv' --template data/submission_template.csv
if ($LASTEXITCODE -ne 0) { throw '提交文件未通过验收' }
Get-Content -Encoding UTF8 '2413046_陶炫好.csv' -TotalCount 4
```

校验器允许课程模板带 UTF-8 BOM，预测文件采用 UTF-8 无 BOM。首行必须是 `image_id,pred_time`，其余 5,000 行的文件名、大小写、后缀和顺序均需与模板一致。第二列只能填写两位小时和两位分钟，例如 `03:05`。用纯文本查看，避免在电子表格里重新保存。校验通过说明格式和覆盖范围符合要求，正式集无标签，无法据此报告准确率。

**实测验收**　正式运行复用 `infer.py` 的 `load_predictor` 和 `export`，按批保存进度。5,000 张本地输入与压缩包原图逐字节相同。导出的 5,000 条记录与 79 批模型输出逐行一致，文件名无重复、无缺失，时间均符合 12 小时制。清空第二列后，除模板的 BOM 外，其余内容与包内模板逐字节一致。独立校验退出码为 0。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/clock_recognition/` | 数据加载、预处理、双头模型、时间转换和指标 |
| `scripts/prepare_data.py` | 读取官方数据、检查标注和划分验证集 |
| `scripts/download_shards.py` | 网络不稳定时，分段续传同一版本的官方 Parquet |
| `scripts/benchmark_loader.py` | 评估 CPU 上首批耗时和稳定吞吐量 |
| `scripts/benchmark_model.py` | 两种骨干测速、单一时间与混合时间过拟合检查 |
| `scripts/select_best.py` | 核验各次训练记录并按验证精确匹配率选择最佳权重 |
| `configs/` | 官方分片大小、SHA-256 校验值及模型实验参数 default.yaml |
| `train.py`、`evaluate.py` | 训练、断点恢复、评估 |
| `infer.py` | 从根目录运行，遍历测试文件夹并导出 CSV |
| `tests/` | 数据完整性、模型形状、权重加载、双头梯度和随机种子测试 |
| `data/`、`checkpoints/`、`results/` | 数据、权重、日志与自测 CSV 留在本机。仅提交精选的小型 JSON、报告与图表 |
| `requirements.txt` | Python 3.10 数据与模型阶段依赖 |
| `scripts/run_demo.ps1`、[逐镜头脚本](docs/demo_script.md) | 本地彩排、口播及计时，`demo/inputs/` 与视频留在本机 |
| `2413046_陶炫好.csv` | 根目录的正式预测文件，单独提交，不进入 Git |

## 数据来源与规模

提交者 2413046 陶炫好。真实图来自 [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 的 12,483 条原始记录（7,236 + 5,247）。去重和划分后，C 线沿用 10,850 张合并训练图、1,082 张 val1 和 525 张 val2。课程另行发放的测试图片不参与训练。合成数据仅供训练，不进入验证集。

合成库共 **30,000 张**。扩库使用相同种子，前 10,000 张与先导库比对过图像摘要及标签，完全相同，因此不重复计数。每分钟 500 张，15,000 张带秒针，4,500 张为偏心小钟表，1,701 张在跨点区间。扩库文件共 2,704,582,586 字节，见 [生成统计](results/round3/synthetic_30k.json)。

自写 [渲染器](src/clock_recognition/synth.py) 和 [生成脚本](scripts/render_clocks.py) 使用种子 20261223，不下载额外图片。先导库为 10,000 张 640×640 JPEG，共 899,178,013 字节，生成及解码核验耗时 621.59 秒，另计表盘定位时间。每分钟 166 或 167 张，保持分钟配额的同时增加 12 点附近样本，11:55 至 12:05 共 551 张，12:18 至 12:42 共 999 张。时针角度为 30 × (小时 mod 12) + 0.5 × 分钟，分针角度为 6 × 分钟，均从正上方顺时针计量。渲染时、分来自同一组标签，5,000 张额外带有独立角度的秒针。

表盘使用阿拉伯数字、罗马数字、点刻度或无刻度，随机变化本机字体、背景、表盘、指针形状和颜色。相机效果包含 ±8° 以内旋转、透视扰动、噪声、亮度和对比度变化、运动模糊与 JPEG 压缩。8,500 张大表盘使用 B2 定位算法，1,500 张偏心小表盘直径占画幅 15% 至 40%，强制使用同一中心正方形回退。原图为正方形，回退保留整幅场景。所有图片随后缩放到 224px。画面退化或误定位可能降低可读性。字体依赖运行环境，原机使用的字体和有序图片摘要见 [生成统计](results/round3/synthetic_10k.json)。

项目从零训练时仅使用 ImageNet 预训练的 ResNet18 或 MobileNetV3-Small 视觉骨干初始化，时分识别头由本项目训练。表盘定位使用 OpenCV 几何算法，未使用任何现成钟表检测或读时模型权重。推理在本地运行，不调用大模型或识别服务。

## 数据准备

### 1. 安装依赖

在项目根目录使用 PowerShell。下列命令将下载缓存和临时文件放入项目所在磁盘。后续打开新终端时，重新设置 `$py`。本机已有虚拟环境可跳过创建与安装。

```powershell
Set-Location 'D:\人工智能导论\期末大作业'
New-Item -Force -ItemType Directory data\temp | Out-Null
$env:TEMP = "$PWD\data\temp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$PWD\data\pip-cache"
py -3.10 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip check
```

期望看到 `No broken requirements found.`。本机 CPU 版本为 torch 2.8.0、torchvision 0.23.0。

### 2. 从官方仓库读取

真实图片统一来自 [Jaeha-Choi/TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA)。脚本调用 `load_dataset`，固定到 [280a5e27 对应的官方快照](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA/tree/280a5e27f49fd7dc4313867300c886b5baafc33c)。默认在 `data/hf/` 缓存，保留原图、Parquet 和 Arrow 缓存需要额外磁盘空间。

```powershell
& $py scripts/prepare_data.py --inspect-only
& $py scripts/prepare_data.py
```

第一条只下载并检查字段，第二条包含相同检查并运行完整流程。两者均先显示 train 7,236 行、test 5,247 行、字段定义和前十条未转换的值。示例输出如下。

```text
train[0] hour=10 (int) minute=40 (int)
train[1] hour=4 (int) minute=58 (int)
train[2] hour=2 (int) minute=18 (int)
```

### 3. 受限网络或本地已有数据

若上面的 Hub 下载中断，可运行第一条命令续传，或从同一官方快照手动下载全部 5 个 `train-*.parquet` 和 4 个 `test-*.parquet`，原名平铺到 `data/raw/`。已有完整分片可直接运行后两条命令。只走官方地址，无需镜像。

```powershell
& $py scripts/download_shards.py --workers 6
& $py scripts/prepare_data.py --source local --inspect-only
& $py scripts/prepare_data.py --source local
```

续传工具每块 8 MiB，重跑会复用完整块，整片通过官方 SHA-256 后显示 `verified`。本地模式会再次检查全部九个文件，离线调用 `load_dataset("parquet", ...)`。校验不符时请移开报错的文件并重新下载。若网络需要代理，在当前终端设置本机正在使用的 `HTTPS_PROXY`，不要把个人代理信息写入代码。

### 4. 数据规则和输出

- 原始 `hour`、`minute` 为 int64，读出为 Python int。优先使用这两列，兼容整段时间文本和分列中文时间。两列都为空时才读取 `time_string`。0–23 小时统一为 1–12，分钟须为 0–59。遇到无法解析的标注写入失败清单，官方测试集不完整则中止导出。
- 按 `image_hash` 或经 EXIF 方向校正的 RGB 像素 SHA-256 相同进行传递分组。像素哈希包含宽高。查重针对完全相同的内容，无法识别所有经重压缩或裁剪的近似图片。
- 保留全部官方 test，跨集合重复时排除 train 中对应项。train 内同标签重复保留首张，冲突组全部隔离。按种子 42 对清洗后的训练池打乱，取最接近 15% 的整数张作为验证集。官方 test 不参与调参。
- 清单列为 `image_id,hour,minute`，保留原始完整文件名。CSV 小时 1–12，Dataset 返回 `(image, hour_class, minute_class)`，类别分别为 0–11、0–59。训练时以清单为准，原图目录仍包含排除项。
- 官方 test 有 83 个文件名含 Windows 不支持的字符。仅这些图片的本地路径使用 `encoded_<SHA-256>.<后缀>`，清单保留原始名称，Dataset 自动映射。图片名可能含时间，模型输入仅限图像像素，不能从名字读取答案。

| 位置 | 内容 |
| --- | --- |
| `data/processed/labels_train.csv`、`labels_val.csv`、`labels_official_test.csv` | 三份标签清单 |
| `data/processed/images/train/`、`images/test/` | 原始图片字节，训练与验证共用 train 目录 |
| `results/image_hashes.csv`、`duplicates.csv` | 逐图双哈希及重复组的去留决定 |
| `results/filename_map.csv` | 不兼容 Windows 的原始名称与本地保存名称 |
| `results/parse_failures.csv`、`normalized_labels.csv` | 失败原因及原值转换记录 |
| `results/label_distribution.csv`、`label_histograms.png` | 三份清单各自的小时和分钟分布 |
| `results/data_summary.json` | 版本、种子、样本数、各项排除数及解析失败比例 |

本次实测 12,483 条标注均解析成功。train 中 9 条小时 0 转为 12，1 条 15:07 转为 03:07。22 组训练重复中，19 组各去掉 1 张，3 组标签冲突共隔离 6 张。另有 1 张图片与官方 test 重叠，从 train 排除，保留官方 test 原记录。

| 清单 | 图片数 | 用途 |
| --- | ---: | --- |
| train | 6,128 | 梯度更新 |
| val | 1,082 | 选择超参数和最佳权重 |
| official_test | 5,247 | 第一轮独立自测，第二轮划出 val2 后将其余并入训练 |

训练集有 676 张整点图，占约 11.0%。评估时建议比较整点和非整点图片的分钟准确率，检查模型是否过度预测 00 分。

### 5. 验证与测速

```powershell
& $py -m pytest -q tests/test_dataset.py
& $py scripts/benchmark_loader.py --batch 16 --samples 1024
```

测试包含真实图片抽样、类别范围、验证变换确定性、批次尺寸、清单与原始哈希记录核对、跨集合泄漏检查。预期输出 `24 passed`。测速输出含 `shape=(16, 3, 224, 224)`、`first_batch` 和 `steady`，仅测输入流水线。Windows 训练入口使用 `if __name__ == "__main__"` 保护多进程启动。

本机 Core Ultra 5 125H、约 16 GB 内存，建议从 `batch_size=16, num_workers=2, persistent_workers=True, prefetch_factor=2, pin_memory=False` 开始。训练集开启 shuffle，验证和测试关闭。调试时用 `num_workers=0, persistent_workers=False`，省略 prefetch_factor。验证和测试使用确定性 Resize、张量转换、ImageNet 归一化。训练额外使用轻度颜色抖动，按 50% 概率将整幅图旋转 ±3° 以内并缩到 88%–94% 后补边。禁止翻转和随机裁切。

## 双头模型与 CPU 实测

### 模型和复现

`ClockModel` 用 ImageNet-1K V1 初始化 torchvision 骨干，严格加载原始参数后移除分类层。ResNet18 取 512 维特征，MobileNetV3-Small 取 576 维特征。两个线性头分别使用 Kaiming 正态初始化和零偏置，返回形状为 `[B,12]` 和 `[B,60]` 的 logits。类别 0 表示 12 点。全量微调时 ResNet18 的总参数和可训练参数均为 11,213,448，MobileNetV3-Small 均为 968,552。

权重由 torchvision 枚举指定的 PyTorch 官方地址获取，缓存于 `data/torch/hub/checkpoints/`。离线机器可将 [ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth) 和 [MobileNetV3-Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) 权重按原文件名复制到该目录。预训练加载失败会报错。训练数据仍仅取自 TickTockVQA。

默认参数在 `configs/default.yaml`。损失为小时交叉熵乘 `hour_weight` 加分钟交叉熵乘 `minute_weight`，基线两个系数均为 1。分钟类别加权默认关闭。后续可单独开启 `loss.balance_minutes`，按整个训练清单计算每类权重 `max(1, count) ** (-frequency_power)`，再除以权重均值。默认指数 0.5，不读取验证或测试分布。

固定种子 42，统一设置 Python、NumPy、PyTorch 和 DataLoader 生成器。每个 worker 按 PyTorch 分配的种子初始化 Python 与 NumPy。相同软件版本、线程数与硬件下启用确定性算法。计时受系统负载、温度和电源模式影响。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py src/clock_recognition/model.py
& $py scripts/benchmark_model.py --mode all
& $py -m pytest -q tests/test_model.py
```

可单独选择 `--mode speed`、`--mode single` 或 `--mode mixed`。用 `--config` 指定另一份 YAML。测速和过拟合检查只使用训练清单，输出位于 `results/model/`，不生成用于正式推理的权重。

### 性能预估表

本机 Intel Core Ultra 5 125H，PyTorch 2.8.0 CPU，8 个计算线程，FP32，channels-last 内存格式。每组对真实训练批次先预热 2 步，再取 6 步中位数。前反向包括双交叉熵，完整计算步另含清梯度和 AdamW 更新。每轮按 `ceil(6128 / batch)` 步估算，末批按整批计。计时复用已载入的图像张量，不含数据加载、验证或保存断点。

| 骨干 | 输入边长 | 批量 | 前反向 ms | 完整计算步 ms | 单轮分钟 | 30 轮小时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 128 | 16 | 573.90 | 624.34 | 3.99 | 1.99 |
| ResNet18 | 128 | 32 | 1245.73 | 1310.84 | 4.19 | 2.10 |
| ResNet18 | 160 | 16 | 825.64 | 866.72 | 5.53 | 2.77 |
| ResNet18 | 160 | 32 | 1752.45 | 1920.24 | 6.14 | 3.07 |
| ResNet18 | 224 | 16 | 1534.93 | 1668.63 | 10.65 | 5.33 |
| ResNet18 | 224 | 32 | 4026.61 | 4255.61 | 13.62 | 6.81 |
| MobileNetV3-Small | 128 | 16 | 335.40 | 361.23 | 2.31 | 1.15 |
| MobileNetV3-Small | 128 | 32 | 664.54 | 698.96 | 2.24 | 1.12 |
| MobileNetV3-Small | 160 | 16 | 458.71 | 488.60 | 3.12 | 1.56 |
| MobileNetV3-Small | 160 | 32 | 543.46 | 586.40 | 1.88 | 0.94 |
| MobileNetV3-Small | 224 | 16 | 438.12 | 467.93 | 2.99 | 1.49 |
| MobileNetV3-Small | 224 | 32 | 737.37 | 767.50 | 2.46 | 1.23 |

建议 CPU 基线从 ResNet18、128 像素、批量 16 开始。若验证集显示细指针难辨，再对比 160 像素、批量 16。算力受限时可试 MobileNetV3-Small、160 像素、批量 32。短测中部分大尺寸反而更快，需结合完整训练轮次复核。以上结果无法判断各方案的识别准确率。

### 过拟合检查与训练预算

从训练清单中以种子 42 无放回抽样。两次实验均重新加载 ImageNet ResNet18，采用 128 像素、批量 16、两个常驻 worker、等权损失。AdamW 的骨干学习率为 0.0003，两个头为 0.003，权重衰减 0.0001。为检查固定样本能否被记住，两次检查都关闭随机增强，训练前后在 eval 模式下复测同一批训练图。

| 样本 | 轮数 | 初始损失 | 最终损失 | 精确匹配率 | 最终小时 / 分钟准确率 |
| --- | ---: | ---: | ---: | --- | --- |
| 256 张 10:10 图片 | 20 | 12.571267 | 0.000002 | 0% → 100% | 100% / 100% |
| 64 张不同时间的图片 | 10 | 8.775418 | 0.000649 | 0% → 100% | 100% / 100% |

固定时间任务可由常量预测通过，因此另测了 64 个互不相同的时间。两组结果只说明模型能够记忆训练样本，不能据此估计泛化准确率。运行 `python -m pytest -q tests` 共通过 36 项测试，包含预训练参数逐项比对、双头和骨干梯度、重复训练一步及双 worker 随机数复现。

256 张同类图训练 20 轮共耗时 257.008 秒。排除首轮启动后，每轮 16 步的中位耗时为 11.845 秒，按全量每轮 383 步折算约 4.73 分钟、30 轮约 2.36 小时。该估计包含读取图片，不含正式训练的随机增强、验证和断点写入。预计 CPU 可完成 30 轮，正式训练时应依据首轮耗时修正预算。

原始记录保存在 `results/model/cpu_steps.csv`、`single_smoke.csv` 和 `mixed_smoke.csv`。两个 `*_ids.csv` 文件可检查样本选择。上述文件仅保存在本地。

## 第一轮正式训练与复现

从项目根目录运行以下 PowerShell 命令。复现前请先完成数据准备，保持三个清单不变。初次训练需使用没有同名断点的目录。已完成的实验保留在本机，直接使用评估命令即可。为保护已有训练成果，新实验请在配置副本中指定新的 `training.run` 名称。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:TEMP = "$PWD\data\temp"
$env:TMP = $env:TEMP
& $py train.py --config configs/default.yaml --until 3
& $py evaluate.py --ckpt checkpoints/best.pth --split val --output results/quick_check.json
& $py train.py --resume checkpoints/last.pth
```

也可直接运行 `& $py train.py` 一次完成 30 轮。`--until 3` 只在第 3 轮后暂停，学习率仍按 30 轮调度。训练覆盖全部 6,128 张训练图片，每轮使用 1,082 张验证图片。模型选择只依据验证集精确匹配率，平分时保留较早的轮次。官方 test 仅在选定配置后用于独立评估。

默认使用 ResNet18、128×128、批量 16、2 个常驻加载进程、8 个 CPU 计算线程。AdamW 的骨干初始学习率为 0.0003，两个头均为 0.003，权重衰减 0.0001。按轮余弦退火到 0，梯度范数上限 5。自动优先使用 CUDA，CPU 上关闭 AMP。每轮按种子和样本索引重建训练增强，恢复时校验训练及验证清单 SHA-256。

| 文件 | 含义 |
| --- | --- |
| `checkpoints/best.pth` | 验证精确匹配最优模型，包含完整配置、分类映射、预处理及所用的分钟权重 |
| `checkpoints/last.pth` | 每轮原子替换，含模型、AdamW、余弦调度、AMP 状态、最佳验证预测与历史 |
| `results/train.log` | 每 50 步及轮末写入，可用 `Get-Content results/train.log -Tail 10 -Wait` 查看 |
| `results/metrics_summary.json` | 每轮训练和验证的损失、四项指标、耗时与最佳轮次 |
| `results/training_curves.png` | 训练及验证曲线，虚线标出最佳轮次 |
| `results/hour_confusion.png`、`minute_error.png`、`val_diagnostics.json` | 最佳验证模型的小时混淆矩阵与分钟环形误差分布 |

中断时从最近一次完整验证后的 `last.pth` 继续，未完成的轮次会重跑。需同时保留同次实验的 `best.pth` 和 `last.pth`。后者可能超过 100 MB，均留在本机。其他实验的断点及日志在两个根目录下以 `training.run` 命名的子目录中。

### 三轮快速验证

| 轮次 | 训练损失 | 验证损失 | 验证小时 | 验证分钟 | 精确匹配 | ±5 分钟 | 训练含增强和验证耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.9790 | 6.0360 | 19.41% | 13.40% | 4.81% | 13.86% | 144.5 秒 |
| 2 | 6.2986 | 5.9023 | 23.66% | 14.70% | 7.30% | 13.77% | 122.6 秒 |
| 3 | 6.0200 | 5.7264 | 24.12% | 15.16% | 7.21% | 14.88% | 114.1 秒 |

每轮平均 127.1 秒，据此预估 30 轮约 63.5 分钟。以上时间包含读取、增强、反向传播和完整验证，不含断点写盘。第 2 轮比第 3 轮多答对 1 张。单独加载当时的 best.pth 复算 1,082 张验证图，损失及四项指标与训练记录一致。随后从第 3 轮的 last.pth 恢复到第 4 轮。

### 正式实验对比

各行报告该实验在 1,082 张验证图上精确匹配率最高的轮次。耗时累计每轮训练及验证，不含保存断点、独立复评和进程间隔。训练期间机器负载和每轮耗时存在明显波动。

| 骨干与损失 | 尺寸 / 批量 | 最佳轮 / 总轮 | 小时 | 分钟 | 精确匹配 | ±5 分钟 | 累计分钟 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 等权基线 | 128 / 16 | 30 / 30 | 32.26% | 20.52% | 15.06% | 22.92% | 107.26 |
| ResNet18 分钟加权 | 128 / 16 | 16 / 30 | 31.52% | 19.50% | 14.51% | 23.84% | 66.62 |
| ResNet18 标签平滑 | 128 / 16 | 24 / 30 | 36.41% | 22.92% | 17.19% | 26.16% | 74.17 |
| MobileNetV3-Small 等权 | 160 / 32 | 12 / 15 | 26.16% | 17.56% | 10.72% | 17.56% | 19.19 |

等权基线正确读出 163/1,082 张，低于 85% 目标。最后一轮训练精确匹配率 99.46%，验证仅 15.06%。验证损失由第 6 轮的 5.565 升至第 30 轮的 13.840，说明有明显的过拟合。最常见的小时错误是 1 点误判为 10 点（20 张），其次为 10 点误判为 11 点（17 张）。6 点召回率仅 9.1%。

分针环形误差为 0、1–5、6–15、16–30 分钟的图片依次有 222、282、237、341 张。整点预测 160 张，实际 113 张。优先对比分钟类别加权，观察整点偏差与联合精确匹配是否同时改善。分针误差很大的样本较多，单靠类别频率调整未必能解决指针视觉辨识问题。

**实验 1 · 分钟加权**　使用 `& $py train.py --config configs/weighted.yaml`，续训使用 `& $py train.py --resume checkpoints/weighted/last.pth`。该配置继承默认参数，仅开启分钟类别加权并切换输出目录。每次实验从相同的 ImageNet 初始化重新训练，不复用基线的已训练参数。模型保存在 `checkpoints/weighted/best.pth`。

该模型的 ±5 分钟准确率提高 0.92 个百分点，精确匹配从 163 张降至 157 张。整点预测由 160 张增至 167 张，正确读出的整点由 45 张降至 35 张。分针误差超过 15 分钟的图片从 341 张降至 311 张。加权缓解了部分大误差，但未改善主要选模指标。各配置的损失函数可能不同，比较以验证准确率为准。

**实验 2 · 标签平滑**　运行 `& $py train.py --config configs/smoothing.yaml`，从基线配置出发，关闭分钟加权，将两个分类头的标签平滑系数都设为 0.1。续训使用 `& $py train.py --resume checkpoints/smoothing/last.pth`。最佳模型保存在 `checkpoints/smoothing/best.pth`。

第 24 轮精确答对 186 张，较基线增加 23 张，提高 2.13 个百分点。分针误差超过 15 分钟的样本减少至 304 张。6 点召回率升至 14.5%，仍然偏低，另有 20 张 1 点被预测为 10 点。预测整点 207 张，超过实际 113 张。尽管总体准确率提高，整点偏差加重，且同轮训练精确匹配率 99.87%，过拟合依然严重。

**轻量模型对比**　使用 `configs/mobile.yaml` 的 MobileNetV3-Small 每轮平均约 77 秒。15 轮中第 12 轮精确答对 116 张，较标签平滑组少 70 张。该对比同时改变了骨干、分辨率、批量和轮数，不能将差异全部归因于网络结构。

### 第一轮最佳模型与复现命令

按验证精确匹配率选中 **ResNet18 标签平滑组第 24 轮**。最终配置为 `configs/smoothing.yaml` 继承 `configs/default.yaml`，输入 128×128，批量 16，种子 42，ImageNet 初始化，全量微调 30 轮，两个交叉熵系数均为 1，关闭分钟类别加权，标签平滑 0.1。优化器与增强沿用正式基线。精确匹配率未达到 85%，该权重用于当前阶段复现和后续推理开发。

第一轮保留在 `checkpoints/smoothing/best.pth`。SHA-256 为 `0eb45b8ab8353cc41b6c2a9c69123314412270ece448c2e045c2e204009f4871`。该组第 30 轮断点为 `checkpoints/smoothing/last.pth`。两个文件均被 Git 忽略，新检出项目需使用训练命令重建权重。根目录权重随第二轮选模更新。

在干净的工作目录完成数据准备后，按下列顺序可重跑四组实验并选模。已运行前文基线命令的用户可跳过第一条训练命令。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py train.py --config configs/default.yaml
& $py train.py --config configs/weighted.yaml
& $py train.py --config configs/smoothing.yaml
& $py train.py --config configs/mobile.yaml
& $py scripts/select_best.py baseline weighted smoothing mobile
& $py -m pytest -q tests
```

选模脚本首次运行时将基线保存到 `checkpoints/baseline/` 和 `results/baseline/`。随后核对四组断点、按轮指标和清单哈希，从每组最佳轮次中选出验证精确匹配率最高者，平分时优先选择参数中靠前的一组。两个根目录保留获选实验的副本，原实验的 `baseline/`、`weighted/`、`smoothing/`、`mobile/` 子目录均保留。`results/selection.json` 记录选择依据和权重校验值。

### 第一轮独立评估

```powershell
& $py evaluate.py --ckpt checkpoints/smoothing/best.pth --split val --output results/val.json
& $py evaluate.py --ckpt checkpoints/smoothing/best.pth --split official_test --output results/official_test.json
```

评估支持完整的 best、last 和本项目的裸 state_dict。裸权重请配合 `--config` 指定匹配配置。分钟误差图只比较分针，使用 `min(|d|, 60-|d|)`，与四项指标中跨小时的 ±5 分钟准确率分开计算。

第一轮四组训练结束并按验证集选定权重后，独立加载 `checkpoints/smoothing/best.pth` 得到以下结果。官方自测结果未参与第一轮训练、调参或选模。

| 数据划分 | 精确答对 / 总数 | 损失 | 小时 | 分钟 | 精确匹配 | ±5 分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证集复评 | 186 / 1,082 | 5.7621 | 36.41% | 22.92% | 17.19% | 26.16% |
| TickTockVQA 官方自测 | 110 / 5,247 | 6.9366 | 16.22% | 6.73% | 2.10% | 6.96% |

官方自测精确匹配率比验证集低 15.09 个百分点，表明第一轮模型在独立样本上的泛化能力有限。以上指标不能代表课程群发布的无标签测试集成绩。

## 第二轮分布诊断与双验证

### 评估复核

第一轮的验证集精确匹配率 17.19%，官方 test 仅 2.10%。对照 300 张流程自测图片的官方 Parquet 字节及标签，均一致。抽查 5 张预测正确和 15 张预测错误的原图，Dataset 和推理脚本解码结果全部一致。未发现系统性的文件名或小时映射错误。例如带双引号原名的黑白影视帧显示 04:00，模型预测 11:00，分钟正确但小时错误。极小表盘和遮挡样本难以目测到分钟。

原训练清单的来源为 CC12M、SBU、VisualGenome 和 ImageNet，官方 test 的来源为 coco2017、OpenImages 和 ClockMovies，三者均未在训练清单中出现。长边中位数分别为 512 和 1,024 像素。各随机抽 30 张后，训练侧目测为实景照片的有 16 张，另有商品合成、立体渲染和插画。官方 test 有 29 张实景或影视画面，常见远景、透视、夜景和小表盘。整点比例由 11.03% 降到 6.23%。这些现象支持分布差异的判断，也有训练集过拟合，尚无法定量区分两者的贡献。

详细数据见 [分布报告](results/distribution_report.md)。在第一轮权重与对应流程自测 CSV 配套时运行 `& $py scripts/audit_distribution.py` 可复核抽样及原始记录。抽样图、原图和标签清单均留本机。

### 训练边界与实验设计

课程正式测试集为另行发布的 5,000 张无标签图片，完全不参与训练或选模。第二轮仅将指定 TickTockVQA 内带标注的官方 test 重新划分。原图文件名排序后以种子 42 无放回留出 525 张作为 val2，余下 4,722 张与原训练集 6,128 张合并，共 10,850 张。val1 仍是原验证集 1,082 张。四份清单已检查官方哈希及 RGB 像素哈希，无完全相同的图片跨集合。仅从图片像素学习，文件名不用作特征。

**合并训练改变了官方 test 的用途。** 对合并模型而言，全量 5,247 张中有 4,722 张在训练内。该分数只作流程复测，不能作为独立泛化成绩。val2 也参与选模，300 张 self_test 是其子集。第一轮的官方独立自测记录保留，不与第二轮全量分数直接比较。

四组均使用新的 ImageNet 初始化、双头 ResNet18、0.1 标签平滑和批量 16。各组每轮完整评估 val1 和 val2，两个精确匹配率分别记录，不混合计数。

| 实验 | 与 B1 的差异 | 轮数 | val1 精确匹配 | val2 精确匹配 |
| --- | --- | ---: | ---: | ---: |
| 第一轮参考 | 仅原训练集，128px | 30 | 17.19%（186/1082） | 3.24%（17/525） |
| B1 | 合并训练，128px | 30，选第 28 轮 | 16.45%（178/1082） | 6.10%（32/525） |
| B2 裁剪 | 表盘定位后缩放至 224px | 15，选第 15 轮 | 33.55%（363/1082） | 21.14%（111/525） |
| B2 整图 | 直接缩放至 224px | 15，选第 13 轮 | 18.39%（199/1082） | 8.57%（45/525） |
| B3 | 128px，强化正则 | 30，选第 29 轮 | 15.99%（173/1082） | 5.90%（31/525） |

**B1 实测**　12 月 21 日 03:59 至 12:11 完成 30 轮，训练与双验证累计 8 小时 11 分 54 秒，复评和验收另计约 60 秒。每轮样本数为 10,850 / 1,082 / 525。第 28 轮训练精确匹配率达 99.61%，过拟合仍明显。与第一轮参考相比，val2 多命中 15 张，val1 少命中 8 张，未通过双验证门槛，保留原候选。两次独立复评的四项准确率均与训练记录一致，300 张自测 CSV 校验通过。[B1 配置、指标与权重摘要](results/b1/night_summary.json)

**B2 裁剪实测**　12 月 21 日 12:13 至 21:52 完成 15 轮，首轮含定位约 3 小时 7 分钟，全部训练与双验证累计 9 小时 38 分 49 秒，超过 8 小时目标。复评、推理与发布前验收另用 27 分 24 秒。第 15 轮训练精确率 99.67%，仍明显过拟合。相比第一轮候选，val1 多命中 177 张，val2 多命中 94 张，双验证均提升。独立复评四项准确率与训练记录一致，300 张 CSV 独立校验及发布前复检均通过。[实验摘要](results/b2_crop/night_summary.json) · [验收摘要](results/b2_crop/crop_acceptance.json)

**B2 整图对照**　12 月 21 日 22:21 至 22 日 02:01 完成 15 轮，训练与双验证累计 3 小时 39 分 36 秒，复评、推理和选模另用 6 分 5 秒。第 13 轮训练精确率为 86.53%，独立复评四项准确率与训练记录一致，300 张 CSV 校验通过。相同的合并数据、输入分辨率和训练轮数下，裁剪组在 val1 多答对 164 张（+15.16 个百分点），在 val2 多答对 66 张（+12.57 个百分点）。两组均使用种子 42，这次对照支持保留裁剪组，尚未验证其他随机种子下的稳定性。[整图组实验摘要](results/b2/night_summary.json)

**B3 强化正则**　12 月 22 日 20:15 至 23 日 00:25 完成 30 轮，训练与双验证累计 4 小时 9 分 27 秒，复评、推理和选模另用 5 分 19 秒。第 29 轮训练精确率 92.15%，与 val1 的差距约 76.16 个百分点，低于 B1 的 83.16 个百分点。但 val1 和 val2 分别比 B1 少命中 5 张和 1 张，缩小差距未带来验证精度提升。独立复评四项准确率与训练记录一致，300 张 CSV 校验通过，保留 B2 裁剪组。[B3 实验摘要](results/b3/night_summary.json)

**第二轮候选**　`checkpoints/b2_crop/best.pth` 的 SHA-256 为 `3ce1071e5fc5d9a5739df4cec546eab84ee3f8ea42cfde14a1c0907ebfc1ac5e`。使用 `configs/b2_crop.yaml` 和下方第二轮命令复现。模型与输入预处理配置一起保存在本机。

两组 B2 分别将首轮训练及双验证耗时乘 30。若超过 8 小时，优先选择 20 轮，20 轮仍超预算时选择 15 轮。首轮使用相同初始学习率，在第一次余弦更新前确定总周期。裁剪组首轮含定位开销，后续 DataLoader 工作进程会复用已计算的框。8 小时是估算目标，若 15 轮仍超时则记录实际用时。B3 的 AdamW 权重衰减从 0.0001 提高到 0.001，增强颜色抖动，以 60% 概率补边、旋转至多 10° 并在补边图上用面积比例 0.96–1.00 的 RandomResizedCrop。B3 验证与推理仍用整图。

### B2 表盘定位抽查

12 月 20 日从官方 test 的原始文件名排序清单按种子 20261220 抽 30 张用于开发，再从其余图片抽 30 张决定实验顺序。运行 `python scripts/audit_dial.py --dev` 可检查开发样本，运行 `python scripts/audit_dial.py` 可复核第二批的框与本地拼图（`results/round2/dial_audit_1.png` 至 `dial_audit_3.png`）。每张图左边是定位示意，右边是保留的区域。目检要求定位到目标表盘且完整保留读数区域，误检和回退均计失败。

第二批有 29 张返回候选框，目检通过 **24/30（80%）**。第 4、13 张定位到建筑细节，第 23 张选到灯，第 25 张选到数字，第 26 张只保留局部表盘，第 5 张斜拍无法定位而回退。第 16 张同时保留同一座钟的两个表面，读数区域完整，计为成功。该样本达到优先运行裁剪组的门槛。定位成功率不能代替时间预测精确匹配率。

`src/clock_recognition/dial.py` 在最长边 640px 的灰度预览上做 OpenCV 霍夫圆和轮廓椭圆检测，按径向梯度、对比度和位置评分。将最佳候选映射回原图，四边各留直径的 12%，超出边界补黑。没有合格候选时取中心最大正方形。训练、双验证和推理在 EXIF 方向校正后共用此步骤，随后缩放到 224px。仅 `configs/b2_crop.yaml` 开启此功能，权重保存版本、边距及回退规则，旧权重维持整图输入。

### 选模与复现

各组优先保留两个精确匹配率均不低于参考且至少一个提高的轮次，合格轮次按两项等权均值选优。若无合格轮次，仅保存均值最佳的诊断断点。最终从第一轮参考开始按 B1、B2 裁剪、B2 整图、B3 顺序比较，只有两项均不低于当前候选且至少一项提高才替换，平分保留原模型。输出各自在 `checkpoints/b1/`、`results/b1/` 等子目录。每组的 `val2/` 子目录另存对应的图表与误差诊断。

12 月 20 日的两次回归测试均通过 300 张批量推理及独立校验。旧权重的输出与原 CSV 逐字节相同。另用第一轮参数配临时裁剪配置检查 224px 路径，仅验证兼容性，不作为 B2 训练成绩。训练时两个工作进程按数据集索引共享定位框，互不共享随机增强结果。

每组先按本文开头的批量命令指定该组最佳权重和独立 CSV，再用 `validate_csv.py` 核验。若裁剪组胜出，选模脚本会在覆盖根目录权重前重新执行 300 张推理与校验，记录 `results/b2_crop/crop_acceptance.json` 中的权重及 CSV 摘要，验收失败即中止发布。

本机可用 `python scripts/night_round2.py --through b2_crop` 串行完成截至指定组的训练、双验证复评、300 张 CSV 验收和选模。可选终点按顺序为 `b1`、`b2_crop`、`b2`、`b3`。每组的 `night_summary.json` 记录耗时、摘要及候选变化。已有验收记录的组核对文件摘要后跳过，未完成的组从最近完整断点续训。仅在没有其他训练或队列运行时使用。此脚本按本次实验安排在北京时间 2026 年 12 月 24 日零时后停止启动新训练。后续复现实验可使用下方独立命令。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/prepare_round2.py
& $py evaluate.py --ckpt checkpoints/smoothing/best.pth --split val2 --output results/round2/reference_val2.json
& $py train.py --config configs/b1.yaml
& $py train.py --config configs/b2_crop.yaml
& $py train.py --config configs/b2.yaml
& $py train.py --config configs/b3.yaml
```

以上命令按顺序在各自实验开始时运行，中断后仅运行对应的 `& $py train.py --resume checkpoints/b1/last.pth` 等续训命令。四组都完成后再执行下列步骤。

```powershell
& $py scripts/select_best.py --round2 b1 b2_crop b2 b3
& $py evaluate.py --ckpt checkpoints/best.pth --split val --output results/round2/val1.json
& $py evaluate.py --ckpt checkpoints/best.pth --split val2 --output results/round2/val2.json
& $py evaluate.py --ckpt checkpoints/best.pth --split official_test --output results/round2/full_official.json
& $py infer.py --input self_test --output results/self_test.csv --ckpt checkpoints/best.pth --batch 64
& $py validate_csv.py --input self_test --csv results/self_test.csv
```

### 第二轮最终复评与验收

2026 年 12 月 23 日，四组共 90 轮均通过样本数核查，每轮训练 10,850 张，val1 验证 1,082 张，val2 验证 525 张。四组各自的最佳断点复评均与训练记录一致，四份 300 张自测 CSV 均通过独立校验。[最终选模记录](results/selection.json)保留各组精确匹配率及候选权重摘要。

第二轮结束时使用 B2 裁剪组复评，对应归档为 `checkpoints/b2_crop/best.pth`。两份验证清单均未参与梯度更新，但都参与过选模。

| 验证清单 | 正确张数 | 小时 | 分钟 | 精确匹配 | ±5 分钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [val1](results/round2/val1.json) | 363 / 1,082 | 61.83% | 37.89% | 33.55% | 54.99% |
| [val2](results/round2/val2.json) | 111 / 525 | 54.48% | 25.90% | 21.14% | 47.43% |

**官方全量仅供流程复测。** [official_test 复评](results/round2/full_official.json)命中 4,831 / 5,247（92.07%）。其中有 4,722 张已用于训练，贡献了 4,720 次命中，剩余 525 张正是 val2。因此全量结果不能作为独立泛化成绩，也不能与第一轮官方独立自测直接比较。

**CSV 验收**　最终权重以批量 64 重新生成 `results/self_test.csv`。300 张图片恰好对应 300 行，首行严格为 `image_id,pred_time`，文件名与时间格式正确，无空值或重复，独立校验退出码为 0。对照 val2 标签命中 62 / 300（20.67%），该子集只用于流程自测。CSV 的 SHA-256 为 `ca51b1777ddd35da905c500fafe284131306037a83d9980d19b2ce7961757f2c`，与发布前记录一致。项目回归测试共 69 项通过。

## 第三轮合成预训练与真实微调

使用 [迁移配置](configs/transfer.yaml)，两组都从 ImageNet 初始化，每次迁移取预训练最后一轮的骨干和双头，重新建立优化器与余弦调度。先导组仅用合成图训练 3 轮，对照组固定以种子 42 从 10,850 张真实训练图无放回抽出 10,000 张，重复训练 3 轮。两组再以相同次序微调全部真实训练图 5 轮。每组 5,270 个更新步，沿用 B2 裁剪组分层学习率、批量 16、标签平滑 0.1 和种子 42。每轮都在同一对真实验证集上评估。

预先定义扩库标准为微调最后三轮的平均精确率在两个验证集均不下降，且两项平均增益至少 1 个百分点。这是本次实验的实用阈值。候选替换仍需相对现有最佳的双验证精确匹配均不下降、至少一项提高，并通过 300 张 CSV 回归。

在第二轮数据和 B2 记录就绪后运行以下命令。生成器拒绝覆盖已有清单，已生成时跳过第一条生成命令。每份定位框缓存绑定清单摘要、定位版本、文件大小和修改时间，重新运行缓存命令可补全中断的部分。训练脚本从各阶段最近完整轮次续训。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/render_clocks.py --seed 20261223 --count 10000 --workers 4
& $py scripts/cache_dials.py --workers 5
& $py scripts/cache_dials.py --synthetic data/synthetic --workers 4
& $py scripts/transfer.py c_pre c_pilot c_real_pre c_real compare
& $py scripts/publish_transfer.py
```

本机保存 `data/synthetic/images/`、`data/synthetic/labels_synthetic.csv`、`scenes.txt` 与 `stats.json`。各阶段输出独立保存在 `checkpoints/<阶段名>/` 和 `results/<阶段名>/`。

### 先导结果和扩库决定

同样更新 5,270 步，纯真实对照耗时约 79.1 分钟，合成预训练再微调耗时约 174.9 分钟。时间为各轮训练和验证累计值，不含图像生成、缓存和发布复核，受机器负载影响。微调第 5 轮的纯真实对照精确率为 31.05% / 20.95%，合成组为 36.88% / 24.76%。最后三轮的双验证平均增益分别为 4.62 和 2.35 个百分点，超过事先设定的扩库阈值，继续采用先预训练后微调。单种子实验尚不能证明收益在不同种子下都稳定。

![合成预训练与纯真实对照，虚线处重新建立优化器](results/round3/pilot.png)

[逐轮结果](results/round3/pilot.json) · [先导组 val1 复评](results/round3/c_pilot/val.json) · [先导组 val2 复评](results/round3/c_pilot/val2.json)

先导组在两套验证集分别命中 399 和 130 张，相比 B2 裁剪组多 36 和 19 张。通过 300 张 CSV 验收后选为候选，模型保存在 `checkpoints/c_pilot/best.pth`。

扩库后从相同的 ImageNet 初始化重新训练，不叠加先导组参数。第一晚仅用 30,000 张合成图预训练 3 轮，第二晚用真实合并集微调 15 轮。两阶段均使用各自完整的余弦周期。

```powershell
& $py scripts/render_clocks.py --count 30000 --seed 20261223 --output data/synthetic_30k
& $py scripts/cache_dials.py --synthetic data/synthetic_30k --workers 5
& $py scripts/transfer.py c_full_pre
& $py scripts/transfer.py c_full
& $py scripts/publish_transfer.py --full
```

### 扩库实测与选模

合成预训练 3 轮累计约 4 小时 11 分。随后在 10,850 张真实图上微调 15 轮，含双验证累计约 9 小时 52 分。第 9 轮计时约 7 小时 26 分，包含长时间停顿，因此总时长不能用作连续 CPU 计算耗时估计。每轮均完成全部样本。

复评第 13 轮的 `checkpoints/c_full/best.pth`，两项精确匹配率均超过先导候选，分别多答对 21 和 14 张。与第二轮 B2 裁剪组相比，分别提高 5.27 和 6.29 个百分点。通过 300 张回归后发布到 `checkpoints/best.pth`。该轮训练精确匹配率为 99.52%，仍有明显过拟合，尤其是 val2 的分钟识别。

| 验证集 | 小时 | 分钟 | 精确匹配 | ±5 分钟 |
| --- | ---: | ---: | ---: | ---: |
| [val1](results/round3/c_full/val.json) | 62.11% | 45.38% | 38.82%（420/1,082） | 56.75% |
| [val2](results/round3/c_full/val2.json) | 53.52% | 32.57% | 27.43%（144/525） | 45.90% |

[合成预训练逐轮记录](results/round3/full_pre.json) · [真实微调逐轮记录](results/round3/full_finetune.json) · [选模与验收摘要](results/round3/selection.json)

## 第四轮多尺度推理对照

先定位一次表盘，对同一裁剪区域生成 224px 和 256px 输入，并从 256px 视图正中取 224px 作为第三个视图。分别对小时头、分钟头的三个 logits 向量取算术平均，再各取最大类别。推理与评估共用实现。`--tta` 和 `--no-tta` 可显式选择模式，默认遵循权重保存的配置。

[先导权重对照](results/round4/c_pilot/comparison.json)中，val1 从 399/1,082 提高到 401/1,082，val2 从 130/525 提高到 136/525。两种模式分别通过 300 张 CSV 校验，单视图摘要与改动前一致。

扩库权重使用多尺度推理后，[val1](results/round4/c_full/val.json)从 420 降到 412 张，[val2](results/round4/c_full/val2.json)从 144 增至 147 张。val1 退步，按双验证规则保留单视图。两种模式的自测命中数分别为单视图 77/300 和多尺度 81/300。该子集仅用于回归，不参与选模。

复现时在第三轮选模之后运行以下命令。第一条会重新比较并按门槛决定是否更新候选。已有最终权重时，可直接执行后四条。

```powershell
& $py scripts/compare_tta.py --publish
& $py evaluate.py --ckpt checkpoints/best.pth --split val --output results/final_val.json
& $py evaluate.py --ckpt checkpoints/best.pth --split val2 --output results/final_val2.json
& $py infer.py --input self_test --output results/self_test.csv --ckpt checkpoints/best.pth --batch 64
& $py validate_csv.py --input self_test --csv results/self_test.csv
```

**最终验收**　重新生成的 CSV 对应 300 张图、300 行预测，表头、文件名和时间格式均通过独立校验，无空值或重复，退出码 0。精确匹配率 25.67%，比第二轮多答对 15 张。单图和批量模式对 `000000000338.jpg` 均输出 `11:10`。最终权重与第三轮选中断点的 SHA-256 一致，CSV 与同权重单视图回归结果逐字节相同。见[第四轮选模及文件摘要](results/round4/selection.json)。项目测试 75 项通过。

## 交付安排

提交者 **2413046 陶炫好**。本人按[逐镜头脚本](docs/demo_script.md)录制中文终端演示，依次展示项目结构和四轮实验、三种表盘单图推理、24 张批量导出、CSV 原文、独立校验和指标解读。成片 `demo/2413046_陶炫好_指针式钟表时间识别演示.mp4` 为 1080p，约 **2 分 55 秒**。视频文件保存在本机，提交时与正式的 `2413046_陶炫好.csv` 一并上传飞书。课程无标签测试图只用于正式推理。

在新 PowerShell 中可直接彩排，无需先激活环境。脚本使用项目虚拟环境，从已准备好的 `self_test/` 补齐演示原图，并依次打印命令、预测和耗时。图片、权重和视频不随仓库分发。新检出仓库需先按上文复现权重和自测集。

```powershell
Set-Location 'D:\人工智能导论\期末大作业'
.\scripts\run_demo.ps1
```

逐条录制时，在全新 PowerShell 中复制以下命令。图片已就绪时无需重复彩排。输出单独写入 `results/demo.csv`，不会覆盖 300 张自测或正式提交文件。

```powershell
Set-Location 'D:\人工智能导论\期末大作业'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\Activate.ps1
(Get-Command python).Source
python infer.py --image demo/inputs/1cc968372ac03d88.jpg --ckpt checkpoints/best.pth
python infer.py --image demo/inputs/07da256940d8d63d.jpg --ckpt checkpoints/best.pth
python infer.py --image demo/inputs/000000057965.jpg --ckpt checkpoints/best.pth
python infer.py --input demo/inputs --output results/demo.csv --ckpt checkpoints/best.pth --batch 24
Get-Content -Encoding UTF8 results/demo.csv -TotalCount 6
python validate_csv.py --input demo/inputs --csv results/demo.csv
```

本机三张单图依次输出 `08:00`、`10:10`、`07:27`，均与标签相符。以下为 CSV 前三行及独立校验结果。

```text
image_id,pred_time
000000014855.jpg,08:00
000000057965.jpg,07:27
```

```text
校验通过，图片数=24，CSV 数据行数=24，无空值，无重复 image_id，文件名和时间格式均正确
```

24 张图片包含特意挑选的三个成功案例，实测 8 张时分均正确。校验通过说明文件格式及覆盖范围合格，识别表现请看文首完整验证集的精确匹配率。

## 评估和提交验收

- 小时类为 `hour % 12`，类别 0 显示为 12。分钟类取 0 至 59。输出小时与分钟各两位。
- 计算小时准确率、分钟准确率、时分同时正确的精确匹配率和 ±5 分钟准确率。将时分转为 0 至 719 的总分钟数，绝对差为 d，取 `min(d, 720 - d) <= 5`。例如 `11:58` 和 `12:02` 相差 4 分钟。
- 首行必须严格为 `image_id,pred_time`。每张图片恰好一行，保留原始文件名、大小写及后缀。写出后重新读取，核对表头、行数、文件名与时间范围。发现同名冲突或图片无法读取时报告具体文件，禁止静默跳过。
- 自测结果保存在 `results/`。正式文件名固定为 `2413046_陶炫好.csv`。

## 里程碑

以下日期使用北京时间。每阶段验收后提交并推送至 GitHub，核对远端 main 和本地提交一致。

| 日期 | 阶段与验收 |
| --- | --- |
| 2026-12-16 | 初始化项目、明确方案和验收规则 |
| 12-17 至 12-18 | 配置 Python 3.10 环境，核查官方标签、重复样本及划分 |
| 12-19 至 12-20 | 实现双头模型，小批量过拟合测试，测算完整训练耗时 |
| 12-21 至 12-25 | 训练和验证，测试断点恢复，保存最佳权重与四项指标 |
| 12-26 至 12-28 | 独立自测，跑通文件夹推理、导出和 CSV 校验，录制演示初版 |
| 12-29 | 预留排错与复现时间 |
| 12-30 12:00 起 | 获取课程群无标签测试集，批量推理并逐项验收正式 CSV |
| 2027-01-01 至 01-03 | 验证环境复现、权重获取和视频，整理五项交付物 |
| 2027-01-04 23:59 | 课程提交截止，目标提前一天完成 |
