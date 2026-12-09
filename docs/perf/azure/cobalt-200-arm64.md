# Microsoft Cobalt 200（Azure `Standard_D8ps_v7`，Linux ARM64）

* **平台**：Azure `Standard_D8ps_v7`（韩国 `koreacentral`），Microsoft Cobalt 200（ARM Neoverse-V3，ARMv9 NEON / SVE2，8 独占物理核无 SMT），32 GB RAM，Ubuntu 24.04.5 LTS `linux-arm64`，.NET 10.0.16（当前执行路径为 128-bit `AdvSimd` / NEON）
* **测试口径**：`test/Sdcb.SimdPaddleOCR.Tests`（`--benchmark --benchmark-kind simd --engine sharp --workers 4 --count 100 --warmup 1`），`dataset/` 100 张（共 1036 行），同机 2 轮 ABBA 交替（`v2.2.0 → main → main → v2.2.0`），中位延时取两轮中位的均值
* **对比版本**：`v2.2.0`（`709710b`，SimdOnnx `23fab7d`） vs `main`（`1c34468`，SimdOnnx `9eb6fca`）
* **测试日期**：2026-12-09

## v2.2.0 → main V6 对比（4 Workers，100 张）

速度比为 `v2.2.0` / `main`，大于 1 表示 `main` 更快。

| 后端 | 模型 | 样本数 | 轮数 | `v2.2.0` 中位 (ms) | **main 中位 (ms)** | 速度比 | main 吞吐 (img/s) | 峰值 WS `v2.2 → main` (MB) | 加载后 WS `v2.2 → main` (MB) | 行精确匹配 | CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (NEON, 4w) | `tiny` | 100 | 2 | 80.1 | **74.9** | **1.07×** | 13.35 | 562 → 556 | 396 → 410 | 753 / 1036 | 2.62% |
| CPU (NEON, 4w) | `small` | 100 | 2 | 249.5 | **241.1** | **1.03×** | 4.30 | 745 → 733 | 446 → 459 | 954 / 1036 | 0.58% |
| CPU (NEON, 4w) | `medium` | 100 | 2 | 1085.8 | **1023.7** | **1.06×** | 0.99 | 1283 → 1291 | 662 → 672 | 1014 / 1036 | 0.31% |

* **WS** 为进程工作集：「加载后」为模型加载完成、处理第一张图之前（两轮均值）；「峰值」为整轮最大值。精度按 `scripts/evaluate.py` 口径。

## 小结

* **3.0 表现**：三档全线提速 3%–7%；均值方面 `tiny` 82.3 → **74.9 ms**（1.10×）、`small` 244.9 → **232.5 ms**（1.05×）、`medium` 1085.3 → **1008.5 ms**（1.08×）。
* **ARM64 横向对比**：尽管当前仍只用到 128-bit NEON（未启用硬件支持的 SVE2 / BF16 / I8MM），Cobalt 200（Neoverse-V3）已比 Snapdragon 8 Gen 3 CPU（[`8gen3-adreno750.md`](../8gen3-adreno750.md)）快 **1.8×–2.1×**，比 Apple M1 CI VM CPU（[`apple-m1-metal.md`](../apple-m1-metal.md)）快 **1.7×–2.2×**。
* **稳定性与精度**：无 SMT 独占物理核下两轮 ABBA 高度一致（`tiny` 两轮均为 74.9 ms）；三档精度输出与其他平台逐行完全一致。
