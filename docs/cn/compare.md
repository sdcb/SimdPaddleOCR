# 与 OpenVINO.NET、PaddleSharp 的同机对比

**中文** | [English](../en/compare.md)

同一台机器、同一个数据集，比较 3 个 .NET OCR 库的耗时、内存和准确率。每个库都通过已发布的 NuGet 包使用，除下文注明的几项外都用默认设置。测试程序在 [`compare/`](../../compare/README.md)，每次运行的原始结果（耗时、内存、每张图识别出的每一行）在 [`compare/results/2026-12-09-5800x/`](../../compare/results/2026-12-09-5800x/report.md)。

## 测试环境

| 项目 | 配置 |
| --- | --- |
| CPU | AMD Ryzen 7 5800X（8 核 16 线程，AVX2） |
| GPU | NVIDIA GeForce RTX 3080 Ti 12 GB，驱动 581.80 |
| 内存 | 128 GB |
| 系统 | Windows 11，.NET 10.0.15，.NET Framework 4.8 |
| 数据集 | [simdpaddleocr-dataset-v1](https://huggingface.co/datasets/sdcb/simdpaddleocr-dataset-v1)：100 张图，1036 行，其中 308 行旋转了 180° |

| 库 | 版本 | 模型 | 推理引擎 |
| --- | --- | --- | --- |
| SimdPaddleOCR | `Sdcb.SimdPaddleOCR` 3.0.0 | PP-OCRv6 tiny / small / medium | 纯托管，CPU 或 Vulkan |
| OpenVINO.NET | `Sdcb.OpenVINO.PaddleOCR` 0.8.1，OpenVINO 2026.2 | PP-OCRv6 tiny / small / medium（ONNX） | OpenVINO（原生），CPU |
| PaddleSharp | `Sdcb.PaddleOCR` 3.3.2，Paddle Inference 3.3.1 | PP-OCRv5 mobile / server | Paddle Inference（原生），MKL-DNN 或 CUDA 11.8 |

PaddleSharp 没有 PP-OCRv6 模型，只能用 v5 比较。PaddleSharp 的数据是用 3.3.2 发布前的预览包（3.3.2-preview.1 / preview.2）跑的，代码和正式版相同；换成 nuget.org 上的 3.3.2 抽查了前 10 张图，mobile 和 server 的输出逐行一致。OpenVINO 的 GPU 插件只支持 Intel GPU，所以 OpenVINO.NET 在这台机器上只测了 CPU。

## 结论

- **同样的 PP-OCRv6 模型，SimdPaddleOCR 在 CPU 上比 OpenVINO.NET 快约 2 倍**：tiny 40 ms 对 96 ms，small 99 ms 对 220 ms，medium 437 ms 对 878 ms。准确率也更高，比如 medium 完全正确的行是 1014 行对 819 行，峰值私有内存是 1.1 GB 对 6.3 GB。
- **PaddleSharp（PP-OCRv5）的 CPU 推理慢一个数量级**：mobile 每张 990 ms，是 SimdPaddleOCR tiny 的 25 倍；准确率和 SimdPaddleOCR tiny 接近（CER 2.98% 对 2.62%）。用 CUDA 时 mobile 每张 174 ms。为了这次对比，PaddleSharp 修了几个问题并发布了 3.3.2，见[关于 PaddleSharp](#关于-paddlesharp)。
- **用 Vulkan 时，SimdPaddleOCR medium 每张图 40 ms**，比它自己的 CPU tiny 还快，准确率和 CPU 版相同。
- **必须留在 .NET Framework 4.8 时，SimdPaddleOCR 也够用**：tiny 82 ms 仍比 OpenVINO.NET 在 .NET Framework 上的 tiny（108 ms）快，准确率也高；但比 .NET 10 慢约 2 倍。能用 .NET 10 就用 .NET 10。

## .NET 10，CPU

| 库 | 模型 | 每张耗时（中位数） | 加载 | 峰值私有内存 | 完全正确的行 | CER（全部） | CER（正向行） | CER（正向行，忽略空格） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **40.3 ms** | 201 ms | **252 MB** | 753 | 2.62% | 2.41% | 1.43% |
| OpenVINO.NET | v6 tiny | 95.7 ms | 556 ms | 3076 MB | 652 | 3.46% | 3.00% | 1.36% |
| **SimdPaddleOCR** | v6 small | **99.2 ms** | 219 ms | **457 MB** | **954** | **0.58%** | 0.52% | 0.32% |
| OpenVINO.NET | v6 small | 219.9 ms | 670 ms | 3494 MB | 714 | 2.26% | 1.91% | 0.44% |
| **SimdPaddleOCR** | v6 medium | **436.5 ms** | 291 ms | **1061 MB** | **1014** | **0.31%** | 0.29% | 0.25% |
| OpenVINO.NET | v6 medium | 877.8 ms | 869 ms | 6331 MB | 819 | 1.76% | 1.50% | 0.57% |
| PaddleSharp | v5 mobile | 990.3 ms | 677 ms | 3014 MB | 675 | 2.98% | 2.97% | 0.86% |
| PaddleSharp | v5 server | 2117.9 ms | 2644 ms | 7067 MB | 418 | 6.60% | 6.94% | 1.75% |

- **耗时**：两轮各自中位数的平均值。CPU 上两轮之间的差别都在 2% 以内，只有 OpenVINO.NET medium 是 3.5%（862 / 893 ms），PaddleSharp server 是 6.9%（2047 / 2188 ms）。
- **完全正确的行**：满分 1036。
- **CER**：字符错误率，越低越好。"正向行"只统计裁剪后不需要 180° 校正的 728 行，"忽略空格"再把空白字符去掉后比较。

OpenVINO.NET 和 SimdPaddleOCR 用的是同一组 PP-OCRv6 模型，准确率的差距来自前后处理。忽略空格后两者的 CER 很接近，说明 OpenVINO.NET 0.8.1 的差距主要是中英文、数字之间的空格丢失。

PaddleSharp 的 PP-OCRv5 server 反而不如 mobile 准，主要也是丢空格：完全正确的行 418 对 675，忽略空格后的 CER 是 1.75% 对 0.86%。用 PaddleX 官方流水线（PaddleX 3.4.2、paddlepaddle-gpu 3.3.1，同样的检测、方向分类和识别模型，在 GPU 上跑）核对，结论相同：

| PP-OCRv5 | 完全正确的行 | CER（全部） | CER（正向行） | CER（正向行，忽略空格） |
| --- | ---: | ---: | ---: | ---: |
| PaddleX mobile | 681 | 4.47% | 2.60% | 0.95% |
| PaddleSharp 3.3.2 mobile | 671 | 2.99% | 2.99% | 0.86% |
| PaddleX server | 500 | 7.48% | 6.26% | 2.92% |
| PaddleSharp 3.3.2 server | 419 | 6.58% | 6.90% | 1.74% |

所以 server 不如 mobile 是 PP-OCRv5 模型本身在这个数据集上的表现，PaddleSharp 3.3.2 的结果和官方流水线接近。PaddleSharp 的倒置行识别得更好（CER（全部）更低），可能是因为它的方向分类预处理沿用了 SimdPaddleOCR 的做法，这一点没有单独验证。

## GPU

| 库 | 模型 | 设备 | 每张耗时（中位数） | 加载 | 峰值私有内存 | 完全正确的行 | CER（全部） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | Vulkan | **16.8 ms** | 381 ms | 511 MB | 753 | 2.62% |
| **SimdPaddleOCR** | v6 small | Vulkan | **29.8 ms** | 369 ms | 726 MB | 957 | 0.57% |
| **SimdPaddleOCR** | v6 medium | Vulkan | **39.7 ms** | 452 ms | 1160 MB | 1014 | 0.31% |
| PaddleSharp | v5 mobile | CUDA 11.8 | 174.1 ms | 906 ms | 2978 MB | 671 | 2.99% |
| PaddleSharp | v5 server | CUDA 11.8 | 206.7 ms | 2339 ms | 3791 MB | 419 | 6.58% |

- **内存**：只统计进程本身，不含显存。
- **波动**：Vulkan tiny 两轮的中位数分别是 15.4 和 18.2 ms，比其他配置大。
- **准确率**：GPU 上的识别结果和 CPU 基本一致，SimdPaddleOCR small 多对了 3 行，PaddleSharp mobile 少对了 4 行。

## 必须留在 .NET Framework 4.8 时

在 .NET Framework 上，SimdPaddleOCR 走 netstandard2.0 版本。这个版本用不了 .NET 10 的硬件内建函数，CPU 推理比 .NET 10 慢约 2 倍。OpenVINO.NET 和 PaddleSharp 的计算在原生库里，框架对它们影响不大，所以各只抽测了一个模型。

| 库 | 模型 | .NET Framework 4.8 | .NET 10（对照） | 峰值私有内存 | 完全正确的行 | CER（全部） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **81.7 ms** | 40.3 ms | 309 MB | 752 | 2.67% |
| **SimdPaddleOCR** | v6 small | 209.8 ms | 99.2 ms | 496 MB | 956 | 0.58% |
| **SimdPaddleOCR** | v6 medium | 840.5 ms | 436.5 ms | 1122 MB | 1014 | 0.25% |
| OpenVINO.NET | v6 tiny | 108.4 ms | 95.7 ms | 2984 MB | 652 | 3.46% |
| PaddleSharp | v5 mobile | 955.6 ms | 990.3 ms | 2886 MB | 675 | 2.98% |

- **耗时**：SimdPaddleOCR tiny 在 .NET Framework 上仍比 OpenVINO.NET tiny 快。medium 在 .NET Framework 上的耗时，和 OpenVINO.NET medium 在 .NET 10 上相当。
- **准确率**：两个版本的识别结果几乎相同，只有少数行因浮点误差有出入。

## 测试方法

- **计时范围**：每张图调用一次 `Run`，包括检测、180° 方向分类和识别。JPEG 解码不计时，各库按各自用户的常见方式解码：SimdPaddleOCR 用 SimdCodecs（.NET Framework 上用 System.Drawing），另外两个库用 OpenCvSharp。
- **预热和加载**：先用第 1 张图预热一次，再把 100 张图各跑一次。"加载"是模型文件已在本地时，构造 OCR 对象的耗时。
- **内存**：操作系统报告的进程峰值私有字节。
- **运行顺序**：每个配置单独一个进程。第 1 轮按列表正序运行，第 2 轮倒序，两轮的识别结果逐行一致。
- **准确率**：计算方式移植自数据集自带的 `scripts/evaluate.py`。每一行真值和同一张图里剩下的识别结果比较：有完全相同的就算一行完全正确，没有就取编辑距离最小的那一条，把距离计入错误数。CER 等于错误数除以真值字符数。
- **偏离默认值的设置**：
  - SimdPaddleOCR 显式指定 CPU 或 Vulkan 后端，它的默认设置在有 GPU 时会自动选 GPU。
  - OpenVINO.NET 打开 180° 方向分类（默认关闭）。它自带的方向模型 tiny / small 用 PP-LCNet_x0_25，medium 用 PP-LCNet_x1_0；SimdPaddleOCR 都用 PP-LCNet_x1_0。
  - PaddleSharp 打开 180° 方向分类（默认关闭），用 3.3.2 的 PP-LCNet_x1_0 方向模型；设成每个逻辑核一个计算线程（默认是 1 个线程，实测改不改对耗时没有影响）。

## 关于 PaddleSharp

最初按当时最新的 PaddleSharp 3.3.1 测，它在这个数据集上 mobile 完全正确的行只有 432 行，CER 26.94%，CPU 每张 1594 ms，CUDA 每张 747 ms。查下来是 PaddleSharp 自己的问题，于是修复后发布了 3.3.2，上面的表都是 3.3.2 的结果。3.3.1 的原始结果保留在 [`compare/results/2026-12-09-5800x/paddlesharp-3.3.1/`](../../compare/results/2026-12-09-5800x/paddlesharp-3.3.1/)。

- **180° 方向分类跑不起来**：Paddle Inference 3.3.1 运行 3.3.1 自带的 `ch_ppocr_mobile_v2.0_cls` 模型时报错（`OneDnnContext does not have the input Filter`），MKL-DNN、Blas、CUDA 都一样。3.3.2 改用 PP-OCRv5 官方流水线用的 PP-LCNet_x1_0 方向模型，并按它的 80×160 输入做预处理。
- **竖排行裁剪方向反了**：竖排的行要转 90° 变成横条。3.3.1 按 `RotatedRect.Angle` 选裁剪角点，角度正好是 90° 时会选错，master 上的改动又把转动方向弄反了，结果一部分不需要校正的行被裁成上下颠倒。3.3.2 按几何位置排角点，再顺时针转 90°，和 PaddleX、SimdPaddleOCR 一致。
- **每次调用都克隆 predictor**（[sdcb/PaddleSharp#194](https://github.com/sdcb/PaddleSharp/issues/194)）：GPU 上每个新 predictor 都要重新调优 cuDNN 内核。3.3.2 改成复用 predictor，并发调用时每个线程仍各用一个。CUDA mobile 从 747 ms 降到 174 ms，CPU 从 1594 ms 降到 990 ms。
- **`OnlineFullModels.ChineseServerV5` 配错了识别模型**：配的是 mobile 识别模型，3.3.2 改成 server 识别模型。

## 自己运行

步骤见 [`compare/README.md`](../../compare/README.md)：下载数据集、构建，然后用 `Ocr.Compare.Runner run` 和 `report` 两条命令跑完并生成报告。换一台机器跑，就能得到这张表的新版本。
