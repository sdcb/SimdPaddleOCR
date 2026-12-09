# Sdcb.SimdPaddleOCR 性能基准目录

统一口径：100 张多尺寸合成图（共 1036 行，含方向分类，1 张预热后取中位延时 ms/图），测试壳使用 `Sdcb.SimdCodecs 2.1.0` 流式解码。自 2026-11-28 起，各平台均为 `main` 与基线版本（2026-11-28 为 `v2.0.0`，2026-12-08 为 `v2.2.0`）在同机 ABBA 交替实测，并记录进程工作集（加载后 / 峰值）。

> **精度口径（2026-11-28 起）**：行精确匹配与 CER 均与数据集官方 `scripts/evaluate.py` 一致——一条预测行被精确匹配消耗后，不能再计入另一条 GT 行，CER 只在剩余预测行中取最小编辑距离，按 Unicode 码点计数。
> 在此之前，各平台报告里的 **CER 用的是旧口径**（在全部预测行中取最小编辑距离），数值偏低。以 `v2.1.0` 的 x64 CPU 输出为例：`tiny` 2.23% → **2.62%**，`small` 0.48% → **0.68%**，`medium` 0.23% → **0.38%**。行精确匹配数不受影响。
> `5800x-rtx3080ti.md` 与 `wasm-5800x.md` 中原先的 781 / 954 / 1010 不是精度回退前的数据：它们是用"预测行可被重复匹配"的错误计分得出的，相同输出按官方口径为 753 / 934 / 998。2026-11-28 起所有平台报告均已按官方口径重测。

## 各平台报告

`main` (`99df7e2`，SimdOnnx `9eb6fca`) 中位延时，4 Workers，2026-12-08 实测；括号内为同机 ABBA 交替实测的 `v2.2.0 → main` 速度比（`v2.2.0` = `709710b`，3.0 开工前最后一个发布，用于检查 3.0 全部改动对 V6 的影响），峰值 WS 为 `tiny` 整轮进程工作集峰值。与 `v2.0.0` 的对比（2026-11-28，`76f210c`）保留在各平台报告的第一节。

| 平台 | CPU / GPU | 后端 | `tiny` 中位 | `small` 中位 | `medium` 中位 | `tiny` 峰值 WS（CPU / GPU） | 详细报告 |
|---|---|---|---:|---:|---:|---:|---|
| Windows x64（独显） | Ryzen 7 5800X + RTX 3080 Ti | CPU (AVX2) / Vulkan | 43.5 / **16.2 ms**（1.14× / 0.99×） | 108.3 / **30.1 ms**（1.05× / 0.96×） | 455.7 / **41.7 ms**（1.08× / 0.99×） | 527 / 634 MB | [`docs/perf/5800x-rtx3080ti.md`](perf/5800x-rtx3080ti.md) |
| Windows x64（独显） | Ryzen 9 5950X + Intel Arc B580 | CPU (AVX2) / Vulkan | 55.0 / **22.9 ms**（1.08× / 0.96×） | 121.0 / **32.3 ms**（1.07× / 0.98×） | 449.0 / **51.8 ms**（1.07× / 1.00×） | 539 / 575 MB | [`docs/perf/5950x-b580.md`](perf/5950x-b580.md) |
| Windows x64（笔记本核显） | Ryzen AI 9 H 365 (Zen 5) + Radeon 880M | CPU (AVX-512) / Vulkan | 51.2 / **30.9 ms**（1.28× / 1.02×） | 149.4 / **51.3 ms**（1.14× / 1.01×） | 680.6 / **113.8 ms**（1.05× / 1.01×） | 514 / 839 MB | [`docs/perf/ai9-h365-880m.md`](perf/ai9-h365-880m.md) |
| Linux x64（云服务器） | AMD EPYC 9V45 (Zen 5，Azure F8as v7) | CPU (AVX-512, 4w) | **29.4 ms**（1.15×） | **76.7 ms**（1.08×） | **327.1 ms**（1.02×） | 532 MB | [`docs/perf/azure/epyc-9v45-avx512.md`](perf/azure/epyc-9v45-avx512.md) |
| Linux x64（云服务器） | Intel Xeon 6973P-C (Granite Rapids，Azure D8s v7) | CPU (AVX-512, 4w) | **59.0 ms**（1.06×） | **160.7 ms**（1.03×） | **665.1 ms**（0.99×） | 590 MB | [`docs/perf/azure/xeon-6973pc-avx512.md`](perf/azure/xeon-6973pc-avx512.md) |
| Linux ARM64（云服务器） | Microsoft Cobalt 200 (Neoverse-V3，Azure D8ps v7) | CPU (NEON, 4w) | **74.9 ms**（1.07×） | **241.1 ms**（1.03×） | **1023.7 ms**（1.06×） | 556 MB | [`docs/perf/azure/cobalt-200-arm64.md`](perf/azure/cobalt-200-arm64.md) |
| Windows x64（无 AVX / 入门独显） | Pentium Gold G5500 (SSE4.2) + GeForce MX150 | CPU (SSE4.2) / Vulkan | 378.4 / **269.0 ms**（1.02× / 1.00×） | 1435.0 / **756.1 ms**（0.97× / 0.99×）¹ | 6883.9 / **2683.3 ms**（0.97× / 1.03×）¹ | 490 / 626 MB | [`docs/perf/g5500-mx150.md`](perf/g5500-mx150.md) |
| Android 16 ARM64（手机） | Snapdragon 8 Gen 3 + Adreno 750 | CPU (NEON) / Vulkan | 134.6 / **107.9 ms**（1.10× / 1.08×） | 423.8 / **226.3 ms**（1.15× / 0.99×） | 2203.9 / **624.5 ms**（1.09× / 0.98×）² | 950 / 950 MB | [`docs/perf/8gen3-adreno750.md`](perf/8gen3-adreno750.md) |
| Linux ARM64（开发板） | Rockchip RK3399（Orange Pi 4 LTS） | CPU (NEON, 4w) | **906.2 ms**（1.14×） | **3309.3 ms**（1.09×）¹ | **13697.9 ms**（1.06×）¹ | 523 MB | [`docs/perf/rk3399-arm64.md`](perf/rk3399-arm64.md) |
| macOS ARM64（CI VM） | Apple M1（Paravirt Metal） | CPU (NEON) / Metal | 167.3 / **99.8 ms**（1.10× / 0.98×）³ | 500.3 / **153.4 ms**（1.10× / 1.07×）³ | 1753.2 / **468.9 ms**（1.07× / 1.01×）³ | 685 / 613 MB | [`docs/perf/apple-m1-metal.md`](perf/apple-m1-metal.md) |
| WebAssembly（浏览器） | Ryzen 7 5800X（Edge） | WASM SIMD128 (`PackedSimd`) + AOT | **97.7 ms**（1.04×） | **277.6 ms**（1.03×） | **1296.1 ms**（1.02×） | — | [`docs/perf/wasm-5800x.md`](perf/wasm-5800x.md) |

¹ `small` 25 张、`medium` 6 张。 ² 手机全程锁屏，`medium` 处于 thermal=3 降频；Vulkan `tiny` 的 1.08× 来自 `v2.2.0` 一轮降频，去掉后持平。 ³ CI VM 噪声大，同一版本两轮可差 20–40%。

* **精度**（官方 `evaluate.py` 口径，本地 `dataset/` 100 张 / 1036 行，`main` CPU 输出在 AVX2 / AVX-512 / SSE4.2 / NEON / WASM 上逐字一致）：`tiny` 753（CER 2.62%）、`small` **954**（0.58%）、`medium` **1014**（0.31%）。两个版本在所有平台上输出逐行一致。
* **CPU**：AVX2 / AVX-512 / NEON 上 V6 快 5–28%，来自为 PP-DocLayoutV4 做的通用 CPU 优化（1x1 卷积 / Gemm 调度、注意力融合、Concat 消除等，见 [`doclayout-v4-perf.md`](perf/decision/doclayout-v4-perf.md)）。SSE4.2 与 WASM 持平（0.97–1.04×），这两条路径没有启用新的卷积调度。
* **GPU**：Vulkan / Metal 全部持平（0.96–1.03×，在轮间波动范围内）。Arc B580 `tiny` 加测 14 轮后约慢 4%（21.7 → 22.5 ms），尚未定位，详见 [B580 报告](perf/5950x-b580.md#v220--main-v6-对比2026-12-08)。2026-12-01 怀疑的 M1 Metal 约 5% 回退这次没有重现。
* **内存**：多数平台峰值 WS 与 `v2.2.0` 相差 ±15 MB 以内（手机和 M1 CPU 低 10–60 MB）；880M Vulkan 峰值高 50–65 MB（运行期间的 GPU 暂存内存）。

## 3.0 新模型

2026-12-08 实测，主库 `99df7e2`（SimdOnnx `9eb6fca`）。每个模型一张测试图（`test/assets/v3/`），`--benchmark-v3 <模型> --warmup 1` 串行反复推理，取中位延时（ms/张，含预处理和后处理），线程数用各入口类的默认值（文档模型默认用全部逻辑处理器，最多 16 个）。格内为 CPU / GPU，GPU 为 Vulkan（M1 为 Metal），较快的一侧加粗。各平台报告里有与 2026-12-01 数据的逐项对比。

| 平台 | `tablecls` | `table` | `rec-v5` | `seal` | `unwarp` | `layout` | `layout-v4` | `layout-v4` 峰值 WS（CPU / GPU） | 详细报告 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ryzen 7 5800X + RTX 3080 Ti | 1.9 / **1.5** | **16.5** / 20.3 | 6.0 / **2.6** | 23.2 / **7.9** | 54.9 / **22.3** | 246.4 / **35.4** | 163.1 / **28.7** | 0.7 / 0.7 GB | [`5800x-rtx3080ti.md`](perf/5800x-rtx3080ti.md#30-新模型2026-12-08) |
| Ryzen 9 5950X + Arc B580 | 2.4 / **1.4** | 24.5 / **19.1** | 11.2 / **2.7** | 42.6 / **11.5** | 64.9 / **31.3** | 252.8 / **71.7** | 184.1 / **59.3** | 0.7 / 0.7 GB | [`5950x-b580.md`](perf/5950x-b580.md#30-新模型2026-12-08) |
| Ryzen AI 9 H 365 + Radeon 880M | **2.0** / 3.4 | **15.5** / 31.2 | **7.1** / 7.5 | **26.2** / 27.7 | 51.7 / **35.0** | 210.0 / **181.7** | 149.4 / **144.0** | 0.7 / 0.9 GB | [`ai9-h365-880m.md`](perf/ai9-h365-880m.md#30-新模型2026-12-08) |
| Pentium G5500 (SSE4.2) + MX150 | 10.1 / **4.8** | 116.1 / **77.4** | 44.4 / **30.9** | 176.8 / **85.2** | 892.8 / **502.3** | 2881.2 / **831.7** | 2676.4 / **722.7** | 0.6 / 0.8 GB | [`g5500-mx150.md`](perf/g5500-mx150.md#30-新模型2026-12-08) |
| Snapdragon 8 Gen 3 + Adreno 750 | 4.9 / **4.1** | **49.7** / 73.5 | 20.0 / **13.8** | 64.0 / **50.1** | 215.4 / **96.5** | 667.9 / **425.6** | 680.0 / **364.5** | 1.6 / 1.7 GB² | [`8gen3-adreno750.md`](perf/8gen3-adreno750.md#30-新模型2026-12-08) |
| RK3399（Orange Pi 4 LTS） | **27.0** | **334.8** | **125.0** | **533.9** | **1631.3** | **5197.5** | **4570.4** | 0.7 GB | [`rk3399-arm64.md`](perf/rk3399-arm64.md#30-新模型2026-12-08) |
| Apple M1（CI VM，Metal） | 22.8 / **5.8** | 118.7 / **60.3** | 32.3 / **14.4** | 127.7 / **58.8** | 442.8 / **318.6** | 944.5 / **361.2** | 885.5 / **268.8** | 0.7 / 0.9 GB | [`apple-m1-metal.md`](perf/apple-m1-metal.md#30-新模型2026-12-08) |
| WebAssembly（5800X，Edge） | **5.5** | **43.9** | **17.9** | **56.3** | **202.2** | **635.3** | **565.1** | 0.8 GB¹ | [`wasm-5800x.md`](perf/wasm-5800x.md#30-新模型2026-12-08) |

¹ 托管堆峰值。 ² 含测试 App 加载模型前约 1.06 GB 的基线。

| 模型 | 测试图（原图 → 模型输入） | 次数 |
|---|---|---|
| `tablecls`：`PP-LCNet_x1_0_table_cls` | `table-wired.jpg` 551×132 → 224×224 | 20（G5500 / RK3399 10） |
| `table`：`SLANet_plus`（结构 token + 单元格框，不含 OCR 合并） | `table-wireless.png` 600×284 → 488×488，42 步解码 | 20（G5500 / RK3399 10，WASM 10） |
| `rec-v5`：`korean_PP-OCRv5_mobile_rec`（11947 类） | `rec/korean.png` 300×42 → 48×342 | 20（G5500 / RK3399 10） |
| `seal`：`PP-OCRv4_mobile_seal_det`（只含检测） | `seal.png` 640×640 → 736×736 | 20（G5500 / RK3399 10，WASM 10） |
| `unwarp`：`UVDoc` | `unwarp.jpg` 1100×708，原尺寸推理 | 10（G5500 / RK3399 3，M1 20，WASM 5） |
| `layout`：`PP-DocLayoutV3` | `layout.jpg` 760×865 → 800×800 | 10（G5500 / RK3399 3，M1 / WASM 5） |
| `layout-v4`：`PP-DocLayoutV4` | `layout.jpg` 760×865 → 800×800（任意尺寸都缩放到 800×800） | 10（G5500 / RK3399 3，M1 20，WASM 5） |

* **PP-DocLayoutV4**：5800X CPU 163 ms，同机 OpenVINO 2026.5 222 ms、ONNX Runtime 1.32 267 ms（只算图、16 线程）；RTX 3080 Ti 28.7 ms，Adreno 750 365 ms。优化过程、首次调用与内存见 [`doclayout-v4-perf.md`](perf/decision/doclayout-v4-perf.md)。
* **相对 2026-12-01**：多核机器上 CPU 的 3.0 模型快 2–3.7×，一部分来自默认线程 4 → 16（[`perf-hint-smt.md`](perf/decision/perf-hint-smt.md)），其余来自 CPU 内核优化；`layout` 5800X 606.8 → 246.4 ms，RK3399 9323.8 → 5197.5 ms，WASM 1538.3 → 635.3 ms。Vulkan 上 fp32 存储的计划（`seal` / `unwarp` / `layout` / `table`）改走直接点积 kernel，核显和入门独显受益最大（880M `layout` 383 → 182 ms，MX150 1413 → 832 ms）。
* **CPU 还是 GPU**：CPU 默认线程变多后，`table`（42 步自回归解码，每步计算量很小）在 3080 Ti 和 Adreno 750 上 GPU 比 CPU 慢；880M 核显上 `tablecls` / `table` / `rec-v5` / `seal` 都是 CPU 更快或持平。`layout` / `layout-v4` / `unwarp` 在所有 GPU 上都更快。
* **`tablecls`** 在 GPU 上改用 fp32 存储（对 fp16 敏感，Adreno 上误差逐层放大），独显上 1.1–1.3 → 1.4–1.6 ms。
* **内存**：`layout-v4` 峰值工作集约 0.65–0.9 GB；`layout` 约 0.7–1.1 GB（2026-12-01 为 0.8–1.3 GB）。

```bash
dotnet run --project test/Sdcb.SimdPaddleOCR.Tests -c Release -- --benchmark-v3 layout-v4 --engine sharp --count 10 --warmup 1
node test/Sdcb.SimdPaddleOCR.WasmBench/server.mjs --model v3-table --count 10   # 模型从 ../SimdPaddleOCR.Models/models 读取
gh workflow run bench-macos-v3.yml -f models=tablecls,table,rec-v5,seal,unwarp,layout,layout-v4   # M1 CPU + Metal
.\test\Sdcb.SimdPaddleOCR.AndroidBench\run.ps1 -PushAssets -Bench "--benchmark-v3 layout-v4 --engine vulkan --assets assets"   # 手机
```

## 历史归档（`perf/legacy/`）

* [`docs/perf/legacy/vulkan-uhd770.md`](perf/legacy/vulkan-uhd770.md) — Intel UHD Graphics 770（无协作矩阵核显，v2.0 时期实测归档）

## 复现方式

```bash
# 桌面 CPU / Vulkan（Windows / Linux / macOS）
dotnet run --project test/Sdcb.SimdPaddleOCR.Tests -c Release -- \
  --benchmark --engine sharp --workers 4 --model tiny --input dataset --count 100 --warmup 1

dotnet run --project test/Sdcb.SimdPaddleOCR.Tests -c Release -- \
  --benchmark --engine vulkan --workers 4 --model tiny --input dataset --count 100 --warmup 1
```

