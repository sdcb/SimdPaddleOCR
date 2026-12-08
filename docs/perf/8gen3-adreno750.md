# Qualcomm Snapdragon 8 Gen 3 + Adreno 750（Android 16 ARM64）

* **平台**：realme RMX3888，高通骁龙 8 Gen 3（`SM8650`，`arm64-v8a`），Adreno 750（Vulkan），16 GB RAM，Android 16（API 36），.NET 10.0.15
* **测试口径**：`test/Sdcb.SimdPaddleOCR.AndroidBench`（`net10.0-android`，CoreCLR RyuJIT，`--e2e --model tiny|small|medium --backend cpu|vulkan`），`dataset/` 100 张（共 1036 行），2 轮 ABBA 交替（`v2.0.0 → main → main → v2.0.0`）。两个版本包名相同，每次运行前重装对应 APK；两次运行之间冷却 30 秒；中位延时取两轮中位的均值。USB 连接供电。
* **对比版本**：`v2.0.0` (`6972083`) vs `main` (`76f210c`)
* **测试日期**：2026-11-28

## 端到端性能、内存与精度（4 Workers, 100 张）

| 后端 | 模型 | 样本数 | `v2.0.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.0 → main` (MB) | 加载后 WS `v2.0 → main` (MB) | 行精确匹配 `v2.0 → main` | CER `v2.0 → main` | 温控状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CPU (NEON, 4w) | `tiny` | 100 | 193.0 | **160.6** | **1.20×** | 5.97 | 922 → 919 | 771 → 780 | 742 → 753 / 1036 | 2.78% → 2.62% | 0 |
| CPU (NEON, 4w) | `small` | 100 | 640.6 | **525.4** | **1.22×** | 1.94 | 1009 → 1047 | 819 → 809 | 950 → 954 / 1036 | 0.60% → 0.58% | 1–2 |
| CPU (NEON, 4w) | `medium` | 100 | 2962.7 | **2839.6** | **1.04×** | 0.35 | 1515 → 1546 | 957 → 923 | 1004 → 1014 / 1036 | 0.26% → 0.31% | 3 |
| Vulkan (Adreno 750) | `tiny` | 100 | 120.8 | **105.3** | **1.15×** | 9.36 | 880 → 814 | 791 → 753 | 743 → 751 / 1036 | 2.78% → 2.62% | 0 |
| Vulkan (Adreno 750) | `small` | 100 | 226.6 | **189.8** | **1.19×** | 5.30 | 892 → 947 | 821 → 814 | 949 → 957 / 1036 | 0.62% → 0.56% | 1–2 |
| Vulkan (Adreno 750) | `medium` | 100 | 1099.5 | **812.0** | 1.35×† | 1.30 | 989 → 1048 | 955 → 932 | 1003 → 1012 / 1036 | 0.27% → 0.32% | 3 |

* **WS** 为进程工作集：「加载后」为模型加载完成、处理第一张图之前；「峰值」为整轮最大值。精度按 `scripts/evaluate.py` 口径。
* **温控状态** 为 Android `PowerManager` thermal status（0 = 无，3 = 严重降频）。

† `medium` 跑在 thermal=3（降频）下，轮间波动很大：Vulkan 两轮中位 `v2.0.0` 908.6 / 1290.3 ms，`main` 973.9 / 650.1 ms；后 50 张中位为 979.8 / 998.6 vs 969.6 / 681.8 ms。所以 1.35× 只表示 `main` 不慢于 `v2.0.0`，不宜当作精确倍率。CPU `medium` 两轮比较稳定（`main` 2832.5 / 2846.6 ms，`v2.0.0` 2825.5 / 3099.9 ms）。

## 小结

* **CPU (NEON)**：`tiny` **1.20×**、`small` **1.22×**、`medium` 1.04×。
* **Adreno 750 Vulkan**：`tiny` **105.3 ms（1.15×）**、`small` **189.8 ms（1.19×）**；`medium` 降频严重，但仍不慢于 `v2.0.0`。相对本机 CPU 加速 **1.5× / 2.8× / 3.5×**。
* **内存**：`tiny` Vulkan 峰值 880 → **814 MB**、加载后 791 → 753 MB；`small` / `medium` 的峰值比 `v2.0.0` 高 30–60 MB，加载后工作集全档下降。
* **精度**：CPU 输出与桌面 x64 / ARM64 一致（753 / 954 / 1014）。差异来源（解码器 + `small` / `medium` 默认 `UnclipRatio` 1.6）见 [`5800x-rtx3080ti.md`](5800x-rtx3080ti.md#小结)。

## 复现方式

```powershell
# 构建、安装并推送模型与数据集
.\test\Sdcb.SimdPaddleOCR.AndroidBench\run.ps1 -Build -Install -Push -Bench "--e2e --model tiny --backend vulkan"
```

## v2.2.0 → main V6 对比（2026-12-08）

检查 3.0 全部改动（新模型所需的引擎改动、PP-DocLayoutV4 性能优化、Vulkan 修复）对 V6 的影响。对比 `v2.2.0`（`709710b`，SimdOnnx `23fab7d`）和 `main` `99df7e2`（SimdOnnx `9eb6fca`），口径与上表相同（`--e2e`，`dataset/` 100 张，每次运行前重装对应 APK，运行之间冷却 30 秒），ABBA 交替（`v2.2.0 → main → main → v2.2.0`），中位延时取两轮中位的均值。速度比为 `v2.2.0` / `main`，大于 1 表示 `main` 更快。手机全程锁屏（adb 在 Doze 状态下照常运行），USB 供电。

| 后端 | 模型 | 样本数 | 轮数 | `v2.2.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.2 → main` (MB) | 加载后 WS `v2.2 → main` (MB) | 行精确匹配 | CER | 温控状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CPU (NEON, 4w) | `tiny` | 100 | 2 | 148.0 | **134.6** | 1.10× | 7.32 | 962 → 950 | 782 → 806 | 753 / 1036 | 2.62% | 0 |
| CPU (NEON, 4w) | `small` | 100 | 2 | 485.6 | **423.8** | 1.15× | 2.41 | 1116 → 1067 | 809 → 832 | 954 / 1036 | 0.58% | 0–1 |
| CPU (NEON, 4w) | `medium` | 100 | 2 | 2399.6 | **2203.9** | 1.09× | 0.46 | 1622 → 1584 | 922 → 943 | 1014 / 1036 | 0.31% | 3 |
| Vulkan (Adreno 750) | `tiny` | 100 | 2 | 116.2 | **107.9** | 1.08× | 8.50 | 950 → 950 | 790 → 814 | 751 / 1036 | 2.62% | 2–3 |
| Vulkan (Adreno 750) | `small` | 100 | 2 | 224.1 | **226.3** | 0.99× | 4.36 | 1000 → 1001 | 815 → 839 | 957 / 1036 | 0.56% | 1 |
| Vulkan (Adreno 750) | `medium` | 100 | 2 | 610.0 | **624.5** | 0.98× | 1.62 | 1160 → 1157 | 926 → 946 | 1012 / 1036 | 0.32% | 2 |

* **CPU (NEON)**：`tiny` 快 10%、`small` 15%、`medium` 9%，与 RK3399 方向一致。`medium` 全程 thermal=3（严重降频），两个版本条件相同。
* **Adreno 750 Vulkan**：`small` / `medium` 持平（0.99× / 0.98×）。`tiny` 1.08× 主要来自 `v2.2.0` 第一轮（124.8 ms，thermal=3），去掉这一轮为 107.5 vs 107.9 ms，也是持平。
* `main` `medium` CPU 第一轮跑到第 27 张时进程退出（锁屏 + thermal=3，没有留下崩溃日志），冷却后单独重跑这一轮，表中为重跑的数据。
* 两个版本输出逐行一致，CPU 输出与桌面 x64 / ARM64 一致（753 / 954 / 1014）。
* 加载后 WS 比 `v2.2.0` 高约 20 MB，峰值低 0–50 MB。

## 3.0 新模型（2026-12-08）

`AndroidBench` 的 `--benchmark-v3 <模型> --engine cpu|vulkan --warmup 1`（与桌面 `--benchmark-v3` 同一套代码），单张测试图反复推理取中位延时，线程数用各入口类的默认值（文档模型用全部 8 个核）。主库 `99df7e2`（SimdOnnx `9eb6fca`）。手机锁屏，USB 供电，每个模型单独启动一次进程。测试图与口径见 [`docs/perf.md`](../perf.md#30-新模型)。`--v3 all` 冒烟测试 CPU 和 Vulkan 都与 PaddleX 一致，没有回落到 CPU。

| 模型 | 测试图（模型输入） | CPU 中位 (ms) | CPU 峰值 WS (MB) | Vulkan 中位 (ms) | Vulkan 峰值 WS (MB) |
|---|---|---:|---:|---:|---:|
| 表格分类 `PP-LCNet_x1_0_table_cls` | `table-wired.jpg` 551×132（224×224） | 4.9 | 1109 | **4.1** | 1146 |
| 表格结构 `SLANet_plus` | `table-wireless.png` 600×284（488×488，42 步解码） | **49.7** | 1135 | 73.5 | 1169 |
| 多语种识别 `korean_PP-OCRv5_mobile_rec` | `rec/korean.png` 300×42（48×342，11947 类） | 20.0 | 1130 | **13.8** | 1155 |
| 印章检测 `PP-OCRv4_mobile_seal_det` | `seal.png` 640×640（736×736） | 64.0 | 1172 | **50.1** | 1161 |
| 去畸变 `UVDoc` | `unwarp.jpg` 1100×708（原尺寸） | 215.4 | 1191 | **96.5** | 1237 |
| 版面分析 `PP-DocLayoutV3` | `layout.jpg` 760×865（800×800） | 667.9 | 1728 | **425.6** | 1631 |
| 版面分析 `PP-DocLayoutV4` | `layout.jpg` 760×865（800×800） | 680.0 | 1559 | **364.5** | 1653 |

`unwarp` / `layout` / `layout-v4` 测 10 次，其余 20 次。

* 峰值 WS 含测试 App 本身：加载模型之前测试 App 进程已有约 1060 MB，所以模型本身的增量是表中数字减 1060 MB，例如 `layout-v4` CPU 约 500 MB。
* Adreno 750 上 `layout-v4` 364.5 ms，是本机 CPU 的 1.9×；`unwarp` 2.2×，`seal` / `rec-v5` 1.3–1.4×。`table` 在 GPU 上比 CPU 慢（73.5 vs 49.7 ms），与 5800X + 3080 Ti 上的情况相同。
* 锁屏后系统可能降频，CPU 数字波动较大（`layout-v4` CPU 574–761 ms）。
* 新模型的 Adreno 修复（fp32 存储走直接点积 kernel、`tablecls` 改 fp32 存储）见 [`doclayout-v4-perf.md`](decision/doclayout-v4-perf.md)。
