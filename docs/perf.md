# Sdcb.SimdPaddleOCR 性能基准目录

统一口径：100 张多尺寸合成图（共 1036 行，含方向分类，1 张预热后取中位延时 ms/图），测试壳使用 `Sdcb.SimdCodecs 2.1.0` 流式解码。自 2026-11-28 起，各平台均为 `main` 与 `v2.0.0` 在同机 ABBA 交替实测，并记录进程工作集（加载后 / 峰值）。

> **精度口径（2026-11-28 起）**：行精确匹配与 CER 均与数据集官方 `scripts/evaluate.py` 一致——一条预测行被精确匹配消耗后，不能再计入另一条 GT 行，CER 只在剩余预测行中取最小编辑距离，按 Unicode 码点计数。
> 在此之前，各平台报告里的 **CER 用的是旧口径**（在全部预测行中取最小编辑距离），数值偏低。以 `v2.1.0` 的 x64 CPU 输出为例：`tiny` 2.23% → **2.62%**，`small` 0.48% → **0.68%**，`medium` 0.23% → **0.38%**。行精确匹配数不受影响。
> `5800x-rtx3080ti.md` 与 `wasm-5800x.md` 中原先的 781 / 954 / 1010 不是精度回退前的数据：它们是用"预测行可被重复匹配"的错误计分得出的，相同输出按官方口径为 753 / 934 / 998。2026-11-28 起所有平台报告均已按官方口径重测。

## 各平台报告

`main` (`27d62df`) 中位延时，4 Workers，2026-12-01 实测；括号内为同机 ABBA 交替实测的 `709710b → main` 速度比（`709710b` 为 3.0 开工前最后一个提交，用于检查 3.0 引擎改动对 V6 的影响），峰值 WS 为 `tiny` 整轮进程工作集峰值（WASM 为托管堆）。与 `v2.0.0` 的对比（2026-11-28，`76f210c`）保留在各平台报告的第一节。

| 平台 | CPU / GPU | 后端 | `tiny` 中位 | `small` 中位 | `medium` 中位 | `tiny` 峰值 WS（CPU / GPU） | 详细报告 |
|---|---|---|---:|---:|---:|---:|---|
| Windows x64（独显） | Ryzen 7 5800X + RTX 3080 Ti | CPU (AVX2) / Vulkan | 43.4 / **16.4 ms**（1.06× / 1.07×） | 110.8 / **33.7 ms**（1.02× / 0.98×） | 496.3 / **41.6 ms**（1.02× / 0.98×） | 529 / 624 MB | [`docs/perf/5800x-rtx3080ti.md`](perf/5800x-rtx3080ti.md) |
| Windows x64（独显） | Ryzen 9 5950X + Intel Arc B580 | CPU (AVX2) / Vulkan | 60.0 / **21.4 ms**（1.01× / 1.00×） | 131.6 / **32.1 ms**（1.02× / 1.00×） | 478.7 / **52.8 ms**（1.04× / 0.98×） | 534 / 574 MB | [`docs/perf/5950x-b580.md`](perf/5950x-b580.md) |
| Windows x64（笔记本核显） | Ryzen AI 9 H 365 (Zen 5) + Radeon 880M | CPU (AVX-512) / Vulkan | 59.0 / **30.0 ms**（0.98× / 0.99×） | 167.8 / **52.6 ms**（1.01× / 1.00×） | 722.3 / **121.7 ms**（1.01× / 1.03×） | 522 / 862 MB | [`docs/perf/ai9-h365-880m.md`](perf/ai9-h365-880m.md) |
| Windows x64（无 AVX / 入门独显） | Pentium Gold G5500 (SSE4.2) + GeForce MX150 | CPU (SSE4.2) / Vulkan | 383.8 / **268.6 ms**（0.98× / 1.00×） | 1440.1 / **747.1 ms**（0.99× / 1.04×）¹ | 7339.6 / **2758.0 ms**（0.98× / 1.00×）¹ | 494 / 618 MB | [`docs/perf/g5500-mx150.md`](perf/g5500-mx150.md) |
| Android 16 ARM64（手机） | Snapdragon 8 Gen 3 + Adreno 750 | CPU (NEON) / Vulkan | 160.6 / **105.3 ms**³ | 525.4 / **189.8 ms**³ | 2839.6 / **812.0 ms**²³ | 919 / 814 MB³ | [`docs/perf/8gen3-adreno750.md`](perf/8gen3-adreno750.md) |
| Linux ARM64（开发板） | Rockchip RK3399（Orange Pi 4 LTS） | CPU (NEON, 4w) | **1062.7 ms**（0.99×） | **3854.3 ms**（1.00×）¹ | **15858.3 ms**（1.01×）¹ | 534 MB | [`docs/perf/rk3399-arm64.md`](perf/rk3399-arm64.md) |
| macOS ARM64（CI VM） | Apple M1（Paravirt Metal） | CPU (NEON) / Metal | 169.2 / **129.8 ms**（1.19× / 0.88×）⁴ | 620.3 / **205.6 ms**（0.98× / 0.93×）⁴ | 2193.2 / **471.5 ms**（1.05× / 1.01×） | 719 / 614 MB | [`docs/perf/apple-m1-metal.md`](perf/apple-m1-metal.md) |
| WebAssembly（浏览器） | Ryzen 7 5800X（Edge） | WASM SIMD128 (`PackedSimd`) + AOT | **97.6 ms**（1.00×） | **277.6 ms**（1.00×） | **1374.2 ms**（1.00×） | 85 MB（托管堆，`76f210c`） | [`docs/perf/wasm-5800x.md`](perf/wasm-5800x.md) |

¹ `small` 25 张、`medium` 6 张。 ² 手机 `medium` 处于 thermal=3 降频，轮间波动大。 ³ 手机未重测，为 2026-11-28 `76f210c` 的数据（当时相对 `v2.0.0` 为 1.20× / 1.15×、1.22× / 1.19×、1.04× / 1.35×）。 ⁴ CI VM 噪声大，同一版本两轮可差 20–50%；CPU `tiny` 1.19× 是噪声，Metal `tiny` / `small` 跑了 4 轮，见下文。

* **精度**（官方 `evaluate.py` 口径，本地 `dataset/` 100 张 / 1036 行，`main` CPU 输出在 AVX2 / AVX-512 / SSE4.2 / NEON / WASM 上逐字一致）：`tiny` 753（CER 2.62%）、`small` **954**（0.58%）、`medium` **1014**（0.31%）。`small` / `medium` 自本版起默认 `UnclipRatio` 1.6（`tiny` 保持 1.4），相对 1.4 多对 20 / 16 行，且延时下降 2–5%。
* **Metal**：共享引擎的 Metal 路径曾明显慢于 `v2.0.0`（0.50–0.72×，峰值内存约翻倍）。`f99df67` 修复后为 0.80–0.95×，内存与 `v2.0.0` 相当，详见 M1 报告。
* **3.0 前后**：x64（AVX2 / AVX-512 / SSE4.2）、ARM64 NEON、WASM 的 CPU 路径和 Vulkan 全部持平（0.98–1.07×，在轮间波动范围内），输出逐行一致。Metal 的 `tiny` / `small` 可能有约 5% 的小回退：总延时噪声太大，但 4 轮的 `det_graph` 方向一致地变慢，尚未定位，详见 [M1 报告](perf/apple-m1-metal.md#30-前后-v6-对比2026-12-01)。

## 3.0 新模型

2026-12-01 实测，主库 `5b2aebc`（SimdOnnx `e953dc2`）；`layout` 列为 `3d7a654`（SimdOnnx `42b9649`）重测。每个模型一张测试图（`test/assets/v3/`），`--benchmark-v3 <模型> --warmup 1` 串行反复推理，取中位延时（ms/张，含预处理和后处理），线程数用各入口类的默认值。格内为 CPU / GPU，GPU 列为 Vulkan（M1 为 Metal）。

| 平台 | `tablecls` | `table` | `rec-v5` | `seal` | `unwarp` | `layout` | `layout` 峰值 WS（CPU / GPU） | 详细报告 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Ryzen 7 5800X + RTX 3080 Ti | 4.5 / **1.3** | 34.3 / **21.7** | 13.9 / **2.9** | 54.7 / **9.4** | 124.4 / **21.3** | 606.8 / **53.1** | 1.0 / 0.9 GB | [`5800x-rtx3080ti.md`](perf/5800x-rtx3080ti.md#30-新模型2026-12-01) |
| Ryzen 9 5950X + Arc B580 | 8.9 / **1.1** | 48.1 / **19.0** | 24.0 / **3.2** | 76.9 / **13.7** | 225.1 / **31.7** | 687.9 / **85.7** | 1.0 / 0.8 GB | [`5950x-b580.md`](perf/5950x-b580.md#30-新模型2026-12-01) |
| Ryzen AI 9 H 365 + Radeon 880M | 6.4 / **1.8** | 51.2 / **34.6** | 18.1 / **6.7** | 45.9 / **39.7** | 139.4 / **96.1** | 707.7 / **383.1** | 1.0 / 1.3 GB | [`ai9-h365-880m.md`](perf/ai9-h365-880m.md#30-新模型2026-12-01) |
| Pentium G5500 (SSE4.2) + MX150 | 10.5 / **7.6** | 114.9 / **98.0** | 49.9 / **33.6** | 193.6 / **144.3** | 892.4 / **511.3** | 4007.2³ / **1412.9** | 0.9 / 0.9 GB | [`g5500-mx150.md`](perf/g5500-mx150.md#30-新模型2026-12-01) |
| RK3399（Orange Pi 4 LTS） | **80.8** | **500.9** | **234.9** | **671.9** | **2111.5** | **9323.8** | 1.0 GB | [`rk3399-arm64.md`](perf/rk3399-arm64.md#30-新模型2026-12-01) |
| Apple M1（CI VM，Metal） | 22.5 / **6.0** | 187.7 / **135.2** | 56.1 / **13.9** | 207.5 / **56.1** | 635.6 / **304.0** | 1443.0 / **333.4** | 0.9 / 1.1 GB | [`apple-m1-metal.md`](perf/apple-m1-metal.md#30-新模型2026-12-01) |
| WebAssembly（5800X，Edge） | **4.9** | **50.8** | **18.3** | **63.4** | **274.4** | **1538.3** | 0.8 GB¹ | [`wasm-5800x.md`](perf/wasm-5800x.md#30-新模型2026-12-01) |
| Snapdragon 8 Gen 3 + Adreno 750 | 尽力支持，未实测² | | | | | | | [`8gen3-adreno750.md`](perf/8gen3-adreno750.md#30-新模型) |

¹ 托管堆峰值。SimdOnnx `ebcd37a` 之前 `PP-DocLayoutV3` 在 wasm32 内存上限内编译执行计划时 `OutOfMemoryException`。 ² 与 RK3399 / M1 CPU 同一套 ARM64 NEON 内核和同一 Vulkan 后端，`AndroidBench` 未加入新模型模式。 ³ 重测当天该笔记本整体偏慢，同会话 ABBA 新版本不慢（见 G5500 报告），修复前为 3116.7 ms。

| 模型 | 测试图（原图 → 模型输入） | 次数 |
|---|---|---|
| `tablecls`：`PP-LCNet_x1_0_table_cls` | `table-wired.jpg` 551×132 → 224×224 | 20（G5500 / RK3399 10） |
| `table`：`SLANet_plus`（结构 token + 单元格框，不含 OCR 合并） | `table-wireless.png` 600×284 → 488×488，42 步解码 | 20（G5500 / RK3399 10） |
| `rec-v5`：`korean_PP-OCRv5_mobile_rec`（11947 类） | `rec/korean.png` 300×42 → 48×342 | 20（G5500 / RK3399 10） |
| `seal`：`PP-OCRv4_mobile_seal_det`（只含检测） | `seal.png` 640×640 → 736×736 | 20（G5500 / RK3399 10） |
| `unwarp`：`UVDoc` | `unwarp.jpg` 1100×708，原尺寸推理 | 20（G5500 / RK3399 10，WASM 5） |
| `layout`：`PP-DocLayoutV3` | `layout.jpg` 760×865 → 800×800 | 10（G5500 / RK3399 3，M1 5） |

* **与 ONNX Runtime 对比**（5800X，ORT 1.21 只算图、默认线程）：`seal` 51.7 ms、`layout` 618.6 ms，与本库持平；`table` 26.4 ms（本库 1.3×）、`unwarp` 79.6 ms（1.56×）。`tablecls` / `rec-v5` 本库默认线程较少，与 ORT 单线程（4.5 / 20.3 ms）持平或更快。
* **GPU**：Metal 上全部模型原生执行、无回落，`layout` 是 CPU 的 4.3×。Vulkan 上 `layout` 在独显上是 CPU 的 8–11×（3080 Ti 53 ms，GPU 时间约 45 ms）；修复前只快 1.6–2×，因为 GPU 会话每次把 800×800 输入图从写合并的暂存内存读回（约 250 ms，`bed5068`）。核显 880M / MX150 上 `layout` 受 GPU 本身限制，为 CPU 的 1.8–2.2×。`seal` / `unwarp` / `layout` / `table` 的 GPU 计划用整图 fp32 存储（印章检测激活值大、GridSample 坐标和运行时索引需要精确），核显（880M）上相对 CPU 的收益因此较小。
* **内存**：`layout` 峰值工作集约 1 GB，与 ORT 同量级。修复前 2.8–5.8 GB：paddle2onnx 的 broadcast_tensors 把掩码大小的网格（[1, 300, 200, 200]）折叠成常量，编译时分配 4.4 GB、每个计划常驻约 1.3 GB。SimdOnnx `ebcd37a` 起，超过 1M 元素、且比所有输入都大的常量广播保留为运行时算子，逐元素算子直接读广播源、只在与运行时全尺寸张量混合时才展开；比较 / 选择类算子同时改成多线程向量化，x64 CPU 反而比折叠常量时快约 3%。

```bash
dotnet run --project test/Sdcb.SimdPaddleOCR.Tests -c Release -- --benchmark-v3 layout --engine sharp --count 10 --warmup 1
node test/Sdcb.SimdPaddleOCR.WasmBench/server.mjs --model v3-table --count 10   # 模型从 ../SimdPaddleOCR.Models/models 读取
gh workflow run bench-macos-v3.yml   # M1 CPU + Metal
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

