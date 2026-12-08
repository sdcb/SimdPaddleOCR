# Apple M1（macOS ARM64 CI VM，CPU + Metal）

* **平台**：GitHub Actions `macos-26`（Apple M1 (Virtual)，3 vCPU，7 GB RAM，macOS 26.7.2，Metal 设备 `Apple Paravirtual device`），.NET 10.0.15
* **测试口径**：[`bench-macos-ab.yml`](../../.github/workflows/bench-macos-ab.yml)（CPU：run `46111171748`；Metal：修复后 run `46127900662`）。同一台 VM 内分别构建 `v2.0.0` 与 `main` 的 `test/Sdcb.SimdPaddleOCR.Tests`，`--benchmark --workers 4 --count 100 --warmup 1`，CPU 与 Metal 各 2 轮 ABBA 交替，中位延时取两轮中位的均值
* **数据集**：CI 在 `windows-2025` 上用 `test/Sdcb.SimdPaddleOCR.TestData` 现场生成。该机字体与本地不同，生成结果与本地 `dataset/` 不是同一份（1032 行），所以本页精度不能与其他平台直接比较，只用于两个版本之间的对比。
* **对比版本**：`v2.0.0` (`6972083`) vs `main`（CPU 行 `76f210c`；Metal 行为含 Metal 修复的 `f99df67`，CPU 路径与 `76f210c` 相同）
* **测试日期**：2026-11-28

## 端到端性能、内存与精度（100 张）

| 后端 | 模型 | 样本数 | `v2.0.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.0 → main` (MB) | 加载后 WS `v2.0 → main` (MB) | 行精确匹配 `v2.0 → main` | CER `v2.0 → main` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (NEON, 4w) | `tiny` | 100 | 216.3 | **171.0** | **1.26×** | 5.02 | 702 → 711 | 416 → 404 | 767 → 756 / 1032 | 3.04% → 3.10% |
| CPU (NEON, 4w) | `small` | 100 | 608.2 | **496.5** | **1.22×** | 1.99 | 913 → 970 | 466 → 453 | 939 → 956 / 1032 | 0.49% → 0.40% |
| CPU (NEON, 4w) | `medium` | 100 | 2082.2 | **1960.9** | **1.06×** | 0.48 | 1557 → 1444 | 707 → 669 | 988 → 1008 / 1032 | 0.25% → 0.15% |
| Metal (Paravirtual) | `tiny` | 100 | 95.1 | **100.3** | 0.95× | 9.75 | 597 → 612 | 418 → 407 | 767 → 754 / 1032 | 3.05% → 3.11% |
| Metal (Paravirtual) | `small` | 100 | 144.1 | **179.8** | 0.80× | 5.45 | 648 → 692 | 469 → 456 | 939 → 959 / 1032 | 0.49% → 0.40% |
| Metal (Paravirtual) | `medium` | 100 | 436.9 | **470.2** | 0.93× | 2.13 | 952 → 1061 | 710 → 673 | 988 → 1008 / 1032 | 0.25% → 0.15% |

* **WS** 为进程工作集：「加载后」为模型加载完成、处理第一张图之前；「峰值」为整轮最大值。精度按 `scripts/evaluate.py` 口径，对照该次 CI 生成的 `metadata.json`。
* CI VM 为共享虚拟机，轮间波动较大（CPU `small` `v2.0.0` 两轮 651.6 / 564.8 ms）。

## Metal 阶段拆解（`tiny`，ms/图均值，各 worker 合计）

| 阶段 | `v2.0.0` | main 修复前 (`76f210c`) | **main 修复后** |
|---|---:|---:|---:|
| `det_graph` | 24.5 | 57.1 | **29.2** |
| `cls_graph` | 6.4 | 14.0 | **9.5** |
| `rec_graph` | 43.6 | 71.9 | **39.3** |
| `lines_wall` | 61.5 | 99.4 | **55.6** |

## 小结

* **CPU (NEON)**：全档快于 `v2.0.0`，`tiny` **1.26×**、`small` **1.22×**、`medium` 1.06×。
* **Metal 回退已基本修复**（`f99df67`，引擎 SimdOnnx `23fab7d`）：修复前 `main` 为 `v2.0.0` 的 0.50× / 0.60× / 0.72×，峰值工作集 1329 / 1562 / 2027 MB；修复后为 **0.95× / 0.80× / 0.93×**，峰值 **612 / 692 / 1061 MB**，与 `v2.0.0` 相当。原因与修复：
  1. SE（squeeze-excitation）只用一个 threadgroup 池化整张图，GPU 大部分空闲 → 改为 `gap_part` + `se_gate_part` 两遍并行归约（与 Vulkan 一致），通道广播乘法与通道 concat 改为 vec4。
  2. REC 每个单元单独提交并等待 → `MtlBatch`：一张图的所有单元按层交错录进 concurrent encoder，每层一个 barrier，分 wave 提交。
  3. batch 形式的 CLS / REC 本来就逐张图派发空间 kernel → 改为交错的单图单元。
  4. 每个新尺寸都新建设备 arena 和主机输入输出数组（托管堆每张图约增长 10 MB）→ 每个消费者共用一个 grow-only `MtlArena`。
* 剩余差距主要在 `small` 的 DET：`v2.0.0` 把 SE 乘法融合进了其他 kernel，这里要融合需要改共享的计划编译器，暂未做。
* CI VM 轮间波动约 ±15%（例如 `v2.0.0` Metal `tiny` 两轮 107.3 / 82.8 ms）。
* **精度**：`small` / `medium` 因默认 `UnclipRatio` 1.6 提升（959 / 1008 行，CER 0.40% / 0.15%）。`tiny` 少 11–13 行，来自测试壳解码器（ImageSharp → `Sdcb.SimdCodecs`）在这份数据上的波动。Metal 修复前后输出一致。

## 复现

```powershell
gh workflow run bench-macos-ab.yml -f baseline=v2.0.0 -f count=100 -f models=tiny,small,medium -f engines=sharp,metal

# 逐 kernel 剖面（v2.0.0 vs 当前，同一 VM）：推送到 perf/** 分支即触发 .github/workflows/metal-prof.yml
```

## v2.2.0 → main V6 对比（2026-12-08）

检查 3.0 全部改动（新模型所需的引擎改动、PP-DocLayoutV4 性能优化、Vulkan 修复）对 V6 的影响。对比 `v2.2.0`（`709710b`，3.0 开工前最后一个发布，SimdOnnx `23fab7d`）和 `main` `99df7e2`（SimdOnnx `9eb6fca`），[`bench-macos-ab.yml`](../../.github/workflows/bench-macos-ab.yml) run `48090416791`（`-f baseline=v2.2.0`），同一 VM 内构建两个版本，同机 ABBA 交替（`v2.2.0 → main → main → v2.2.0`），中位延时取各轮中位的均值。速度比为 `v2.2.0` / `main`，大于 1 表示 `main` 更快。

| 后端 | 模型 | 样本数 | 轮数 | `v2.2.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.2 → main` (MB) | 加载后 WS `v2.2 → main` (MB) | 行精确匹配 | CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (NEON, 4w) | `tiny` | 100 | 2 | 184.1 | **167.3** | 1.10× | 5.82 | 711 → 685 | 403 → 409 | 756 / 1032 | 3.10% |
| CPU (NEON, 4w) | `small` | 100 | 2 | 551.9 | **500.3** | 1.10× | 1.93 | 984 → 926 | 453 → 459 | 956 / 1032 | 0.40% |
| CPU (NEON, 4w) | `medium` | 100 | 2 | 1877.9 | **1753.2** | 1.07× | 0.57 | 1560 → 1542 | 670 → 672 | 1008 / 1032 | 0.15% |
| Metal (Paravirtual) | `tiny` | 100 | 2 | 97.7 | **99.8** | 0.98× | 8.59 | 611 → 613 | 407 → 414 | 754 / 1032 | 3.11% |
| Metal (Paravirtual) | `small` | 100 | 2 | 163.5 | **153.4** | 1.07× | 5.98 | 696 → 681 | 457 → 462 | 959 / 1032 | 0.40% |
| Metal (Paravirtual) | `medium` | 100 | 2 | 471.6 | **468.9** | 1.01× | 2.14 | 1060 → 1053 | 673 → 677 | 1008 / 1032 | 0.15% |

* **CPU (NEON)**：1.07–1.10×，方向与 RK3399 / 手机一致，但 CI VM 噪声大（`v2.2.0` `medium` 两轮 2183 / 1573 ms），只能说 `main` 不慢。
* **Metal**：`tiny` 0.98×、`small` 1.07×、`medium` 1.01×，持平。2026-12-01 怀疑的 `tiny` / `small` 约 5% 回退这次没有重现。
* 数据集为 CI 现场生成（1032 行），两个版本输出逐行一致。

## 3.0 新模型（2026-12-08）

`--benchmark-v3 <模型> --engine sharp|metal --warmup 1`，单张测试图反复推理取中位延时，调用串行执行，线程数用各入口类的默认值（文档模型默认用全部逻辑处理器，最多 16 个，见 [`perf-hint-smt.md`](decision/perf-hint-smt.md)）。峰值 WS 为进程工作集峰值。测试图与口径见 [`docs/perf.md`](../perf.md#30-新模型)。主库 `99df7e2`（SimdOnnx `9eb6fca`）。最后一列为 2026-12-01（主库 `5b2aebc` / `3d7a654`）的数据，本轮的变化来自 PP-DocLayoutV4 性能优化（见 [`doclayout-v4-perf.md`](decision/doclayout-v4-perf.md)）。

| 模型 | 测试图（模型输入） | CPU 中位 (ms) | CPU 峰值 WS (MB) | Metal 中位 (ms) | Metal 峰值 WS (MB) | 2026-12-01 CPU / Metal (ms) |
|---|---|---:|---:|---:|---:|---:|
| 表格分类 `PP-LCNet_x1_0_table_cls` | `table-wired.jpg` 551×132（224×224） | 22.8 | 90 | **5.8** | 109 | 22.5 / 6.0 |
| 表格结构 `SLANet_plus` | `table-wireless.png` 600×284（488×488，42 步解码） | 118.7 | 121 | **60.3** | 132 | 187.7 / 135.2 |
| 多语种识别 `korean_PP-OCRv5_mobile_rec` | `rec/korean.png` 300×42（48×342，11947 类） | 32.3 | 114 | **14.4** | 124 | 56.1 / 13.9 |
| 印章检测 `PP-OCRv4_mobile_seal_det` | `seal.png` 640×640（736×736） | 127.7 | 151 | **58.8** | 144 | 207.5 / 56.1 |
| 去畸变 `UVDoc` | `unwarp.jpg` 1100×708（原尺寸） | 442.8 | 193 | **318.6** | 251 | 635.6 / 304.0 |
| 版面分析 `PP-DocLayoutV3` | `layout.jpg` 760×865（800×800） | 944.5 | 830 | **361.2** | 934 | 1443.0 / 333.4 |
| 版面分析 `PP-DocLayoutV4` | `layout.jpg` 760×865（800×800） | 885.5 | 698 | **268.8** | 904 | —（新增） |

`layout` 测 5 次，其余 20 次（含 `layout-v4`）。

* 由 [`bench-macos-v3.yml`](../../.github/workflows/bench-macos-v3.yml) run `48090402126` 运行，3 vCPU 共享 VM，CPU 数字波动大；默认线程数仍为 3（`ProcessorCount`）。Metal 全部原生执行、无回落。
* CPU `layout` 1443.0 → 944.5 ms、`table` 187.7 → 118.7 ms、`unwarp` 635.6 → 442.8 ms，来自 NEON 内核与调度优化。Metal `table` 135.2 → 60.3 ms；`layout` 333.4 → 361.2 ms 在 VM 的波动范围内。
* `layout-v4` Metal 268.8 ms，是本 VM CPU 的 3.3×。
