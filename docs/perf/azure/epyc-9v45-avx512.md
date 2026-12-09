# AMD EPYC 9V45（Azure `Standard_F8as_v7`，Linux x64）

* **平台**：Azure `Standard_F8as_v7`（新加坡 `southeastasia`），AMD EPYC 9V45（Zen 5 Turin，满血 512-bit AVX-512，8 独占物理核无 SMT），32 GB RAM，Ubuntu 24.04.5 LTS `linux-x64`，.NET 10.0.16（.NET 11.0.101 SDK 构建）
* **测试口径**：`test/Sdcb.SimdPaddleOCR.Tests`（`--benchmark --benchmark-kind simd --engine sharp --workers 4 --count 100 --warmup 1`），`dataset/` 100 张（共 1036 行），同机 2 轮 ABBA 交替（`v2.2.0 → main → main → v2.2.0`），中位延时取两轮中位的均值
* **对比版本**：`v2.2.0`（`709710b`，SimdOnnx `23fab7d`） vs `main`（`1c34468`，SimdOnnx `9eb6fca`）
* **测试日期**：2026-12-09

## v2.2.0 → main V6 对比（4 Workers，100 张）

速度比为 `v2.2.0` / `main`，大于 1 表示 `main` 更快。

| 后端 | 模型 | 样本数 | 轮数 | `v2.2.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.2 → main` (MB) | 加载后 WS `v2.2 → main` (MB) | 行精确匹配 | CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (AVX-512, 4w) | `tiny` | 100 | 2 | 33.9 | **29.4** | **1.15×** | 32.71 | 533 → 532 | 396 → 404 | 753 / 1036 | 2.62% |
| CPU (AVX-512, 4w) | `small` | 100 | 2 | 83.2 | **76.7** | **1.08×** | 13.23 | 691 → 701 | 445 → 453 | 954 / 1036 | 0.58% |
| CPU (AVX-512, 4w) | `medium` | 100 | 2 | 332.6 | **327.1** | **1.02×** | 3.10 | 1285 → 1264 | 662 → 665 | 1014 / 1036 | 0.31% |

* **WS** 为进程工作集：「加载后」为模型加载完成、处理第一张图之前（两轮均值）；「峰值」为整轮最大值。精度按 `scripts/evaluate.py` 口径。

## 小结

* **3.0 均值与尾延迟改善明显**：除中位延时提升 2%–15% 外，`tiny` 均值由 48.3 → **30.6 ms**（**1.58×**）、P95 由 111.8 → **42.3 ms**；`small` 均值由 94.8 → **75.6 ms**（**1.25×**）、P95 由 200.5 → **98.3 ms**；`medium` 均值由 332.1 → **322.5 ms**（1.03×）、P95 由 417.4 → **406.5 ms**。
* **满血 vs 半血 AVX-512**：对比同为 Zen 5 架构但采用半血（256-bit 双泵）AVX-512 的 Ryzen AI 9 H 365（[`ai9-h365-880m.md`](../ai9-h365-880m.md)），同为 4 Workers 下 `main` 中位延时分别快 **1.74× (`tiny`) / 1.95× (`small`) / 2.08× (`medium`)**，`tiny` CPU 延时甚至略快于 H 365 的 Radeon 880M Vulkan（30.9 ms）。
* **稳定性与精度**：无 SMT 独占物理核环境下两轮 ABBA 波动极小（`tiny` 29.1 / 29.7 ms，`small` 77.8 / 75.6 ms，`medium` 327.3 / 326.8 ms）；两个版本三档输出与其他平台（AVX2 / 半血 AVX-512 / NEON / WASM）逐行完全一致。
