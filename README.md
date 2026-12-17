# 指针式钟表时间识别

《人工智能导论》期末大作业 ｜ 提交者 2413046 陶炫好

输入一张指针式钟表图片，输出 12 小时制时间，例如 `03:05`、`12:00`。推理使用本地训练的模型，不调用大模型 API 或时间识别服务。

**当前进度**　已实现数据准备、查重、划分、Dataset、图像变换和数据测试。模型、训练、推理和正式交付物在后续阶段实现。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/clock_recognition/` | 数据加载、预处理、双头模型、时间转换和指标 |
| `scripts/prepare_data.py` | 读取官方数据、检查标注和划分验证集 |
| `scripts/download_shards.py` | 网络不稳定时，分段续传同一版本的官方 Parquet |
| `scripts/benchmark_loader.py` | 评估 CPU 上首批耗时和稳定吞吐量 |
| `configs/` | 官方分片大小、SHA-256 校验值 |
| `train.py`、`evaluate.py` | 训练、断点恢复、评估 |
| `infer.py` | 从根目录运行，遍历测试文件夹并导出 CSV |
| `tests/` | 标签转换、去重、数据集和划分完整性测试 |
| `data/`、`checkpoints/`、`results/` | 本机数据、训练断点、评估记录与自测输出，排除在 Git 之外 |
| `requirements.txt` | Python 3.10 数据阶段依赖 |
| `demo/` | 推理演示视频，视频文件单独交付 |
| `2413046_陶炫好.csv` | 正式无标签测试集发布后在根目录生成 |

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

唯一数据源为 [Jaeha-Choi/TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA)。脚本调用 `load_dataset`，固定到 [280a5e27 对应的官方快照](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA/tree/280a5e27f49fd7dc4313867300c886b5baafc33c)。默认在 `data/hf/` 缓存，保留原图、Parquet 和 Arrow 缓存需要额外磁盘空间。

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
| official_test | 5,247 | 独立自测 |

训练集有 676 张整点图，占约 11.0%。评估时建议比较整点和非整点图片的分钟准确率，检查模型是否过度预测 00 分。

### 5. 验证与测速

```powershell
& $py -m pytest -q tests/test_dataset.py
& $py scripts/benchmark_loader.py --batch 16 --samples 1024
```

测试包含真实图片抽样、类别范围、验证变换确定性、批次尺寸、清单与原始哈希记录核对、跨集合泄漏检查。预期输出 `24 passed`。测速输出含 `shape=(16, 3, 224, 224)`、`first_batch` 和 `steady`，仅测输入流水线。Windows 训练入口使用 `if __name__ == "__main__"` 保护多进程启动。

本机 Core Ultra 5 125H、约 16 GB 内存，建议从 `batch_size=16, num_workers=2, persistent_workers=True, prefetch_factor=2, pin_memory=False` 开始。训练集开启 shuffle，验证和测试关闭。调试时用 `num_workers=0, persistent_workers=False`，省略 prefetch_factor。验证和测试使用确定性 Resize、张量转换、ImageNet 归一化。训练额外使用轻度颜色抖动，按 50% 概率将整幅图旋转 ±3° 以内并缩到 88%–94% 后补边。禁止翻转和随机裁切。

## 训练方案

课程群提供的无标签图片仅用于正式推理。演示视频计划使用 2–3 分钟中文讲解，可用字幕说明，无需露脸或配音。

首选 torchvision ResNet18，可用 ImageNet 权重初始化骨干。小时头 12 类，分钟头 60 类，均随机初始化并自行训练。先用等权交叉熵之和，按验证集精确匹配率选择模型。在 CPU 上先测单轮耗时，必要时对照 MobileNetV3-Small。预处理保留完整表盘，避免水平翻转改变读数。

按可用设备选择 GPU 或 CPU，保存最近断点与最佳模型。恢复训练需要模型、优化器、学习率计划、轮次及最佳指标。权重与断点不直接提交到 Git，交付时补充权重获取方式和校验值。超过 100 MB 的权重通过 Git LFS 或单独下载链接提供。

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
