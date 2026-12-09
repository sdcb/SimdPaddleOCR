# Intel Xeon 6973P-C（Azure `Standard_D8s_v7`，Linux x64）

* **平台**：Azure `Standard_D8s_v7`（香港 `eastasia`），Intel Xeon 6973P-C（Granite Rapids，AVX-512，8 vCPU / 4 物理核开启 SMT），32 GB RAM，Ubuntu 24.04.5 LTS `linux-x64`，.NET 10.0.16
* **测试口径**：`test/Sdcb.SimdPaddleOCR.Tests`（`--benchmark --benchmark-kind simd --engine sharp --workers 4 --count 100 --warmup 1`），`dataset/` 100 张（共 1036 行），同机 2 轮 ABBA 交替（`v2.2.0 → main → main → v2.2.0`），中位延时取两轮中位的均值
* **对比版本**：`v2.2.0`（`709710b`，SimdOnnx `23fab7d`） vs `main`（`1c34468`，SimdOnnx `9eb6fca`）
* **测试日期**：2026-12-09

## v2.2.0 → main V6 对比（4 Workers，100 张）

速度比为 `v2.2.0` / `main`，大于 1 表示 `main` 更快。

| 后端 | 模型 | 样本数 | 轮数 | `v2.2.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.2 → main` (MB) | 加载后 WS `v2.2 → main` (MB) | 行精确匹配 | CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (AVX-512, 4w) | `tiny` | 100 | 2 | 62.6 | **59.0** | **1.06×** | 16.73 | 567 → 590 | 397 → 403 | 753 / 1036 | 2.62% |
| CPU (AVX-512, 4w) | `small` | 100 | 2 | 166.3 | **160.7** | **1.03×** | 6.41 | 795 → 760 | 446 → 452 | 954 / 1036 | 0.58% |
| CPU (AVX-512, 4w) | `medium` | 100 | 2 | 660.8 | **665.1** | 0.99× | 1.51 | 1321 → 1283 | 662 → 665 | 1014 / 1036 | 0.31% |

* **WS** 为进程工作集：「加载后」为模型加载完成、处理第一张图之前（两轮均值）；「峰值」为整轮最大值。精度按 `scripts/evaluate.py` 口径。

## 小结

* **3.0 表现**：`tiny` / `small` 中位提速 3%–6%，均值与尾延迟改善更大——`tiny` 均值 74.4 → **59.8 ms**（**1.24×**）、P95 177.1 → **82.1 ms**；`small` 均值 172.8 → **155.9 ms**（**1.11×**）、P95 258.0 → **198.1 ms**；`medium` 与 `v2.2.0` 基本持平（0.99×）。
* **对比 Azure Zen 5 (`Standard_F8as_v7`)**：同样标称 8 vCPU，`D8s_v7` 开启了 SMT（`Thread(s) per core: 2`，实为 4 物理核），而 [`epyc-9v45-avx512.md`](epyc-9v45-avx512.md) 的 `F8as_v7` 关闭了 SMT（8 独占物理核），后者在 4w 下三档均快约 **2.0×**。
* **精度**：三档输出与其他平台（AVX2 / Zen 5 AVX-512 / NEON / WASM）逐行完全一致。
