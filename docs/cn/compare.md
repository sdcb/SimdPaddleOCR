# 与 OpenVINO.NET、PaddleSharp 的同机对比

**中文** | [English](../en/compare.md)

同一台机器、同一个数据集，比较 3 个 .NET OCR 库的耗时、内存和准确率。每个库都通过已发布的 NuGet 包使用，除下文注明的几项外都用默认设置。测试程序在 [`compare/`](../../compare/README.md)，每次运行的原始结果（耗时、内存、每张图识别出的每一行）在 [`compare/results/2026-12-09-5800x/`](../../compare/results/2026-12-09-5800x/report.md)。另外在一台没有 AVX 的 x64 笔记本和一块 ARM64 开发板上补测了一遍，见[部署与平台支持](#部署与平台支持)。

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
- **部署更简单**：SimdPaddleOCR 发布出来是 4.6 MB 托管程序集加模型，没有原生库，各平台是同一批文件。OpenVINO.NET 和 PaddleSharp 在 win-x64 上分别带 289 MB 和 366 MB 原生库（PaddleSharp CUDA 版 590 MB，另需安装 CUDA 和 cuDNN），并且要按平台另选运行时包。
- **没有 AVX 的 x64 和 ARM64 上**：SimdPaddleOCR 仍然最快，.NET 10 的识别结果和 5800X 逐行相同。它对 OpenVINO.NET 的领先在 Pentium G5500 上缩小到 1.3 倍，在 RK3399 上是 2.4 到 2.7 倍。PaddleSharp 在这两台机器上都很慢：G5500 上 server 每张 456 s，RK3399（4 GB 内存）上 server 因内存不足被终止。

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

## 部署与平台支持

### 部署体积

每个库各发布一个最小的命令行程序（就是 `compare/` 里的测试程序）：`dotnet publish -c Release -f net10.0 -r <RID> --self-contained false`，不做手工裁剪，统计发布目录里库本身的文件，不含 .NET 运行时和测试程序自己。

| 库 | 平台 | 托管程序集 | 原生库 | 模型 | 另需安装 |
| --- | --- | ---: | ---: | --- | --- |
| **SimdPaddleOCR** | 任意（win-x64、linux-arm64 是同一批文件） | **4.6 MB**（17 个，含图片解码 SimdCodecs） | **0** | tiny 7.0 MB / small 30.7 MB / medium 133.2 MB，在 NuGet 包里 | 无 |
| OpenVINO.NET | win-x64 | 2.8 MB（7 个） | 289.0 MB（23 个） | tiny 7.0 MB / small 36.2 MB / medium 138.9 MB，首次运行时下载 | 无 |
| OpenVINO.NET | linux-arm64（ubuntu.22.04） | 2.8 MB | 82.8 MB（14 个） | 同上 | 无 |
| PaddleSharp | win-x64，MKL | 3.7 MB（7 个） | 366.2 MB（11 个） | mobile 27.2 MB / server 171.6 MB，首次运行时下载 | 无 |
| PaddleSharp | win-x64，openblas-noavx | 3.7 MB | 221.5 MB（9 个） | 同上 | 无 |
| PaddleSharp | win-x64，CUDA 11.8（sm86） | 3.7 MB | 589.5 MB（11 个） | 同上 | CUDA 11.8 和 cuDNN 8.9，这台机器上 CUDA 的 `bin` 目录有 3.0 GB |
| PaddleSharp | linux-arm64 | 3.7 MB | 271.4 MB（5 个） | 同上 | 无 |

- **原生库里有什么**：
  - OpenVINO.NET win-x64：OpenCV 90 MB（`OpenCvSharpExtern.dll` 62 MB，`opencv_videoio_ffmpeg` 28 MB），以及 Intel GPU / NPU 插件约 127 MB。用不到的插件可以手工删掉，上表没有删。
  - PaddleSharp MKL：`mklml` 93 MB、`mkldnn` 48 MB、`paddle_inference_c` 93 MB、`phi` 46 MB，再加同样的 OpenCV。
- **模型**：OpenVINO.NET 的 tiny / small 带 PP-LCNet_x0_25 方向模型，medium 带 PP-LCNet_x1_0。它的 `OnlineFullModels` 还会多下载一个 6.5 MB 的整页方向模型，上表没有算进去，这个模型默认不启用。

### 已发布的运行时包

SimdPaddleOCR 是纯托管代码，所有平台用同一个包。另外两个库要按平台另选原生运行时包，下表是 2026-12-10 时 nuget.org 上各平台最新的稳定版。OpenVINO.NET 和 PaddleSharp 还都要再配一个 OpenCvSharp 运行时包，表里没有列出。

| 平台 | SimdPaddleOCR | OpenVINO.NET（`Sdcb.OpenVINO.runtime.*`） | PaddleSharp（`Sdcb.PaddleInference.runtime.*`） |
| --- | --- | --- | --- |
| Windows x64 | 同一个包 | `win-x64`、`win-mt-x64` 2026.2.0 | `win64.mkl`、`win64.openblas` 3.3.1.70 |
| Windows x64，没有 AVX | 同一个包 | 同上（这次实测能跑） | `win64.openblas-noavx` 3.3.1.70 |
| Windows x86 / ARM64 | 同一个包（CI 覆盖） | 无 | 无 |
| Linux x64 | 同一个包 | 按发行版分包：`ubuntu.22.04-x64`、`ubuntu.24.04-x64`、`rhel.8-x64`、`centos.8-x64` 2026.2.0；`ubuntu.20.04-x64`、`centos.7-x64` 停在 2025.2.0.1 | `linux-x64`、`linux-x64.mkl`、`linux-x64.openblas` 3.3.1.70 |
| Linux ARM64 | 同一个包 | `ubuntu.22.04-arm64` 2026.2.0；`ubuntu.20.04-arm64` 停在 2025.2.0.1，通用的 `linux-arm64` 停在 2023.2.0 | `linux-arm64` 3.3.1.70 |
| macOS ARM64 | 同一个包，另有 Metal | `osx.12.6-arm64` 2026.2.0 | `osx-arm64` 3.3.1.70，不能做 180° 方向分类（[Paddle#72413](https://github.com/PaddlePaddle/Paddle/issues/72413)） |
| macOS x64 | 同一个包 | 无 | `osx-x64` 3.3.1.70 |
| Android | 同一个包（骁龙 8 Gen 3 实测） | `android-x64` 2026.2.0；`android-arm64` 停在 2023.1.0 | 无 |
| WebAssembly | 同一个包（`browser-wasm`） | 无 | 无 |
| GPU | 同一个包：Vulkan（Windows、Linux、Android）、Metal（macOS） | 只支持 Intel GPU，插件在上面的包里 | 只有 Windows + NVIDIA：`cu118_cudnn89` 和 `cu129_cudnn910` 各按显卡架构分包（sm75 / 86 / 89，cu129 另有 sm120）3.3.1.70；sm61 和 `cu126` 停在 3.1.0.54。CUDA 和 cuDNN 要另行安装 |

### 没有 AVX 的 x64：Pentium Gold G5500

| 项目 | 配置 |
| --- | --- |
| 机器 | 笔记本，Intel Pentium Gold G5500（2 核 4 线程，3.8 GHz，只有 SSE4.2，没有 AVX / AVX2），12 GB 内存，GeForce MX150 2 GB（驱动 411.63） |
| 系统 | Windows 11（10.0.22000），.NET 10.0.15，.NET Framework 4.8 |
| 运行时包 | OpenVINO.NET 用 `win-x64` 2026.2.0；PaddleSharp 用 `win64.openblas-noavx` 3.3.1.70，Blas 设备（MKL 版要求 AVX） |

| 库 | 模型 | 每张耗时（中位数） | 峰值私有内存 | 完全正确的行 | CER（全部） | 5800X 上的耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **350 ms** | **218 MB** | **753** | **2.62%** | 40.3 ms |
| OpenVINO.NET | v6 tiny | 478 ms | 1839 MB | 686 | 3.16% | 95.7 ms |
| **SimdPaddleOCR** | v6 small | **1.36 s** | **434 MB** | **954** | **0.58%** | 99.2 ms |
| OpenVINO.NET | v6 small | 1.85 s | 2164 MB | 807 | 1.69% | 219.9 ms |
| **SimdPaddleOCR** | v6 medium | **7.98 s** | **918 MB** | **1014** | **0.31%** | 436.5 ms |
| OpenVINO.NET | v6 medium | 10.09 s | 3861 MB | 898 | 1.30% | 877.8 ms |
| PaddleSharp | v5 mobile | 16.49 s | 917 MB | 690 | 2.92% | 990.3 ms（MKL） |
| PaddleSharp | v5 server | 456 s（只测了 10 张） | 4922 MB | | | 2117.9 ms（MKL） |

- **只用了第 1 轮**：第 2 轮跑到一半时，这台机器上有人开始玩游戏，之后的 .NET 10 CPU 配置比第 1 轮慢 14% 到 33%，所以上表只用第 1 轮。第 2 轮的结果另存在 [`contended-r2/`](../../compare/results/2026-12-10-g5500/contended-r2/)。
- **差距比有 AVX2 时小**：SimdPaddleOCR 比 OpenVINO.NET 快 1.3 到 1.4 倍，5800X 上是 2.0 到 2.4 倍。没有 AVX 时，SimdPaddleOCR 走 `Vector<float>` 路径，在这台机器上是 128 位 SSE。峰值私有内存仍只有 OpenVINO.NET 的 1/8 到 1/4。
- **PaddleSharp 的 noavx 运行时很慢**：
  - mobile 每张 16.5 s，是 SimdPaddleOCR tiny 的 47 倍。
  - server 100 张在 5 小时内没跑完，被超时终止；单独测 10 张，每张中位数是 456 s。测 server 时进程的 CPU 时间约等于墙钟时间，也就是只用满了 1 个核。
  - 这个运行时在 5800X 上也一样慢：抽测 3 张，mobile 每张 12 到 16 s，而 MKL 版是 990 ms。
- **准确率**：SimdPaddleOCR .NET 10 CPU 的识别结果和 5800X 上逐行相同。OpenVINO.NET 换了指令集后结果有变化，完全正确的行比 5800X 上多 34 到 93 行；PaddleSharp mobile 多 15 行。

在 .NET Framework 4.8 上，SimdPaddleOCR 走 netstandard2.0 版本，tiny 比 .NET 10 慢 2.1 倍。这时 OpenVINO.NET tiny 比它快 1.55 倍；OpenVINO.NET 和 PaddleSharp 的计算在原生库里，换框架几乎不受影响：

| 库 | 模型 | .NET Framework 4.8 | .NET 10（对照） | 峰值私有内存 | 完全正确的行 | CER（全部） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SimdPaddleOCR | v6 tiny | 746 ms | 350 ms | 265 MB | 749 | 2.68% |
| SimdPaddleOCR | v6 small | 2.31 s | 1.36 s | 477 MB | 957 | 0.57% |
| SimdPaddleOCR | v6 medium | 9.45 s | 7.98 s | 987 MB | 1015 | 0.24% |
| **OpenVINO.NET** | v6 tiny | **481 ms** | 478 ms | 1800 MB | 686 | 3.16% |
| PaddleSharp | v5 mobile | 16.53 s | 16.49 s | 822 MB | 690 | 2.92% |

MX150 上的 Vulkan（只有 tiny / small 跑完了两轮）：

| 模型 | 每张耗时（中位数） | CPU（对照） | 峰值私有内存 | 完全正确的行 |
| --- | ---: | ---: | ---: | ---: |
| v6 tiny | 294 ms | 350 ms | 427 MB | 752 |
| v6 small | 812 ms | 1.36 s | 697 MB | 957 |
| v6 medium | 3.22 s | 7.98 s | 1081 MB | 1014 |

medium 第 2 轮在跑的过程中报 `VkDeviceLost` 并回退到 CPU，之后的调用又去创建 Vulkan 设备，`vkCreateDevice` 失败，抛出未处理的异常，进程退出；上表的 medium 只有第 1 轮。这块显卡的驱动是 2018 年的 411.63。

### Linux ARM64：RK3399

| 项目 | 配置 |
| --- | --- |
| 机器 | Orange Pi 4 LTS，Rockchip RK3399（2 × Cortex-A72 1.8 GHz + 4 × Cortex-A53 1.4 GHz），4 GB 内存 |
| 系统 | Ubuntu 22.04，.NET 10.0.12 |
| 运行时包 | OpenVINO.NET 用 `ubuntu.22.04-arm64` 2026.2.0；PaddleSharp 用 `linux-arm64` 3.3.1.70，Blas 设备 |

| 库 | 模型 | 每张耗时（中位数） | 峰值工作集 | 完全正确的行 | CER（全部） | 5800X 上的耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **0.93 s** | **247 MB** | **753** | **2.62%** | 40.3 ms |
| OpenVINO.NET | v6 tiny | 2.22 s | 835 MB | 677 | 3.25% | 95.7 ms |
| **SimdPaddleOCR** | v6 small | **3.41 s** | **507 MB** | **954** | **0.58%** | 99.2 ms |
| OpenVINO.NET | v6 small | 8.16 s | 1343 MB | 748 | 2.06% | 219.9 ms |
| **SimdPaddleOCR** | v6 medium | **16.86 s** | **962 MB** | **1014** | **0.31%** | 436.5 ms |
| OpenVINO.NET | v6 medium | 45.89 s | 2332 MB | 846 | 1.60% | 877.8 ms |
| PaddleSharp | v5 mobile | 19.84 s | 1250 MB | 680 | 2.97% | 990.3 ms（MKL） |
| PaddleSharp | v5 server | 内存不足，被系统终止 | | | | 2117.9 ms（MKL） |

- **耗时**：两轮各自中位数的平均值，两轮之间的差别都在 4% 以内。
- **差距和 x64 上相近**：SimdPaddleOCR 比 OpenVINO.NET 快 2.4 倍（tiny、small）到 2.7 倍（medium），5800X 上是 2.0 到 2.4 倍。PaddleSharp mobile 每张比 SimdPaddleOCR tiny 慢 21 倍，5800X 上是 25 倍。从 5800X 换到 RK3399，三个库的 tiny / mobile 都慢了 20 到 23 倍；medium 上 SimdPaddleOCR 慢了 39 倍，OpenVINO.NET 慢了 52 倍。
- **内存**：Linux 没有峰值私有字节，这里是峰值工作集（`VmHWM`）。PaddleSharp server 两轮都在启动约 1 分钟后被内核的 OOM killer 终止，换成 1 个计算线程也一样；它在 5800X 上的峰值私有内存是 7 GB。
- **准确率**：SimdPaddleOCR 的识别结果和 x64 上逐行相同。OpenVINO.NET 和 PaddleSharp 换了平台后结果有变化，完全正确的行分别多了 25 到 34 行和 5 行。
- **温度**：测试期间 SoC 最高 70.6°C，大核约 18% 的采样时间降到 1.4 到 1.6 GHz，三个库都受影响。

## 测试方法

- **计时范围**：每张图调用一次 `Run`，包括检测、180° 方向分类和识别。JPEG 解码不计时，各库按各自用户的常见方式解码：SimdPaddleOCR 用 SimdCodecs（.NET Framework 上用 System.Drawing），另外两个库用 OpenCvSharp。
- **预热和加载**：先用第 1 张图预热一次，再把 100 张图各跑一次。"加载"是模型文件已在本地时，构造 OCR 对象的耗时。
- **内存**：操作系统报告的进程峰值私有字节。
- **运行顺序**：每个配置单独一个进程。第 1 轮按列表正序运行，第 2 轮倒序，两轮的识别结果逐行一致。
- **准确率**：计算方式移植自数据集自带的 `scripts/evaluate.py`。每一行真值和同一张图里剩下的识别结果比较：有完全相同的就算一行完全正确，没有就取编辑距离最小的那一条，把距离计入错误数。CER 等于错误数除以真值字符数。
- **偏离默认值的设置**：
  - SimdPaddleOCR 显式指定 CPU 或 Vulkan 后端，它的默认设置在有 GPU 时会自动选 GPU。
  - OpenVINO.NET 打开 180° 方向分类（默认关闭）。它自带的方向模型 tiny / small 用 PP-LCNet_x0_25，medium 用 PP-LCNet_x1_0；SimdPaddleOCR 三个模型都用 PP-LCNet_x0_25。
  - PaddleSharp 打开 180° 方向分类（默认关闭），用 3.3.2 的 PP-LCNet_x1_0 方向模型；设成每个逻辑核一个计算线程（默认是 1 个线程，实测改不改对耗时没有影响）。

## 关于 PaddleSharp

最初按当时最新的 PaddleSharp 3.3.1 测，它在这个数据集上 mobile 完全正确的行只有 432 行，CER 26.94%，CPU 每张 1594 ms，CUDA 每张 747 ms。查下来是 PaddleSharp 自己的问题，于是修复后发布了 3.3.2，上面的表都是 3.3.2 的结果。3.3.1 的原始结果保留在 [`compare/results/2026-12-09-5800x/paddlesharp-3.3.1/`](../../compare/results/2026-12-09-5800x/paddlesharp-3.3.1/)。

- **180° 方向分类跑不起来**：Paddle Inference 3.3.1 运行 3.3.1 自带的 `ch_ppocr_mobile_v2.0_cls` 模型时报错（`OneDnnContext does not have the input Filter`），MKL-DNN、Blas、CUDA 都一样。3.3.2 改用 PP-OCRv5 官方流水线用的 PP-LCNet_x1_0 方向模型，并按它的 80×160 输入做预处理。
- **竖排行裁剪方向反了**：竖排的行要转 90° 变成横条。3.3.1 按 `RotatedRect.Angle` 选裁剪角点，角度正好是 90° 时会选错，master 上的改动又把转动方向弄反了，结果一部分不需要校正的行被裁成上下颠倒。3.3.2 按几何位置排角点，再顺时针转 90°，和 PaddleX、SimdPaddleOCR 一致。
- **每次调用都克隆 predictor**（[sdcb/PaddleSharp#194](https://github.com/sdcb/PaddleSharp/issues/194)）：GPU 上每个新 predictor 都要重新调优 cuDNN 内核。3.3.2 改成复用 predictor，并发调用时每个线程仍各用一个。CUDA mobile 从 747 ms 降到 174 ms，CPU 从 1594 ms 降到 990 ms。
- **`OnlineFullModels.ChineseServerV5` 配错了识别模型**：配的是 mobile 识别模型，3.3.2 改成 server 识别模型。

## 自己运行

步骤见 [`compare/README.md`](../../compare/README.md)：下载数据集、构建，然后用 `Ocr.Compare.Runner run` 和 `report` 两条命令跑完并生成报告。换一台机器跑，就能得到这张表的新版本。
