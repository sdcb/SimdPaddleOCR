# 决策：不做 PerformanceHint，不做 SMT 绑核

* **结论**：
  * 文档模型（layout / 展平 / 印章 / 表格 / 表格分类 / 文档方向）的默认 CPU 线程数从 `min(ProcessorCount, 4)` 改为 `min(ProcessorCount, 16)`，已合入 `60bd130`。
  * 不增加 `OcrPerformanceHint`（Latency / Throughput）API。
  * 不按物理核绑定线程。
  * `IntraOpThreads`、`LineWorkerCount` 等显式参数保留，不标 `[Obsolete]`。
* **日期**：2026-12-08
* **前情**：SimdOnnx 在 2026-10-19 写过一份 PerformanceHint 设想（[`external/SimdOnnx/docs/performance-hint.md`](../../../external/SimdOnnx/docs/performance-hint.md)，状态为暂不实施），本文是实测后的结论。
* **起因**：layout-v4 在多核机器上的 CPU 延时偏高。我们想知道原因是不是没有按物理核绑线程（OpenVINO 默认绑物理核），也想评估要不要像 OpenVINO 一样提供 PerformanceHint（低延时 / 高吞吐）。

## 问题拆分

1. **单次调用慢**：是线程太少，还是线程被系统放到了同一物理核的两个超线程（SMT sibling）上？
2. **多并发调用**：每次调用只用 1 个线程（Throughput 模式），总吞吐会不会比每次调用多线程（Latency 模式）高？

实验分支在 `ab-v6/smt`（未合入）：

* SimdOnnx 的 `Par.cs` 加了几个开关：
  * `SIMDONNX_FORCETHREADS`：强制线程数；
  * `SIMDONNX_PARDIAG=1`：统计每个工作项跑在哪个逻辑 CPU 上；
  * `SIMDONNX_PIN=even|core`：用 `SetThreadAffinityMask` 把工作线程绑到偶数 CPU，即每个物理核一个。
* 测试壳加了并发开关：
  * `--benchmark-v3` 加了 `--hint` 和 `--concurrency N`；
  * V6 流水线基准加了 `PPOCR_BENCH_CONCURRENCY` 和 `PPOCR_BENCH_HINT` 两个环境变量。

## 一、单次调用：线程数是主因，SMT 是次因

layout-v4 CPU 中位延时（ms），`layout.jpg` 760×865：

| 机器 | 逻辑处理器 | 旧默认 t=4 | t=4 绑物理核 | t=8 | t=16 | 其它 |
|---|---:|---:|---:|---:|---:|---|
| 5800X（8C16T） | 16 | 520–537 | ~335 | ~315 | 218–279 | t=12 266 |
| 5950X（16C32T） | 32 | 628 | 367–371 | 405–415 | 285 | t=32 239 |
| AI9 H365（10C20T） | 20 | 658–683 | 426 | 395 | 未单独测 | t=10 338，t=20 312–316 |
| G5500（2C4T） | 4 | 2370–2567 | 持平 | – | – | t=2 2937–3264（更慢） |
| RK3399（6 核，无 SMT） | 6 | 7004–7036 | – | – | – | t=6 6320（+10%） |

* **线程数是主因**：从 4 线程加到全部逻辑处理器，layout-v4 快 1.4–2.6 倍。展平模型同样受益：5950X 227 → 100 ms（t=32），H365 121–133 → 61–65 ms（t=20）。
* **SMT 是次因**：只有 4 个线程时，`PARDIAG` 的直方图显示，跑了 2–4 次之后，Windows 常把这 4 个线程放到两对 SMT sibling 上，实际只用了 2 个物理核。绑到偶数 CPU 后，5800X 的 t=4 从 ~530 降到 ~335 ms。
* **线程数到了核数，绑核就没意义了**：
  * 5800X 不绑核、t=8 是 ~315 ms，和 t=4 绑核（~335 ms）相当；t=16 更快。
  * `threads=8 pin=core` 反而更慢：线程池线程的复用和绑定会互相冲突，多个工作项挤到同一个核上。
* **超线程本身有收益**：全部逻辑处理器（含 SMT）比只用物理核数更快，5800X 上 t=16 比 t=8 快，5950X 上 t=32 比 t=16 快。所以"只用物理核"的策略在这类卷积负载上不划算。
* **小模型**（tablecls、rec-v5、seal、table）在 t=16 时持平或更快，没有因为线程多而变慢。
* **内存**与线程数无关：layout 一直在 ~890 MB 左右。

### 新默认值在其它平台的验证（layout-v4 CPU）

| 平台 | 旧默认（4 线程） | 新默认 | 说明 |
|---|---:|---:|---|
| WASM（5800X，16 个 Web Worker） | 1382 ms | 557 ms | `ProcessorCount` = 16 |
| 手机 8 Gen 3（8 核 big.LITTLE），两轮 | 1135 / 1197 ms | 1028 / 1071 ms | 展平 382 / 395 → 351 / 344 ms；印章有噪声，未变慢 |
| G5500 | 不变 | 不变 | `ProcessorCount` 只有 4 |

## 二、多并发调用：Throughput 模式没有可靠收益

### 单模型并发（5800X，layout-v4，每个调用方连续跑 4–6 次）

总吞吐（次/秒），行是并发数，列是每次调用的线程数：

| 并发 \ 线程 | 1 | 2 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.40 | 2.05 | 3.60 | 4.75 | 5.00 |
| 4 | 2.22 | 3.68 | 5.50 | 5.64 | 5.63 |
| 8 | 3.84 | 5.65 | 5.26 | 5.40 | 5.57 |
| 16 | 5.00 | 4.60 | 4.98 | 4.95 | 5.10 |

* 整机上限约 5–5.6 次/秒，瓶颈是内存带宽和算力，与线程怎么分配关系不大。
* 并发不低于 4 时，每次 16 线程和每次 1 线程的总吞吐一样，不存在"多线程互相抢占、拖累吞吐"的问题。
* 并发低时，每次 1 线程会让机器闲着：并发 2 时只有 1.40 次/秒，16 线程是 5.00。

tablecls（很小的模型）在并发 16 时，Throughput 是 1268 次/秒，Latency 是 1048 次/秒，多 21%；并发 4 时 Throughput 只有 537 次/秒，Latency 是 759 次/秒。

### V6 整条流水线并发（5800X，`dataset/` 100 张）

Latency 是 `LineWorkerCount=4` 加当前默认值；Throughput 是 1 个 worker，每个阶段 1 线程。

| 模型 | 并发 | Latency img/s | Throughput img/s | 单张中位 Latency / Throughput (ms) |
|---|---:|---:|---:|---|
| tiny | 1 | 19.10 | 5.62 | 47.9 / 179.9 |
| tiny | 4 | 28.94 | 15.32 | 138.8 / 260.3 |
| tiny | 8 | 27.12 | 25.59 | 286.8 / 301.1 |
| tiny | 16 | 28.25 | 33.16 | 526.7 / 463.0 |
| small | 1 | 8.39 | 1.67 | 116.1 / 607.5 |
| small | 4 | 10.15 | 4.24 | 397.3 / 945.8 |
| small | 8 | 10.33 | 7.40 | 741.5 / 1056.6 |
| small | 16 | 10.63 | 10.76 | 1341.3 / 1442.6 |

* Throughput 模式只在"并发数等于逻辑处理器数"时略好（tiny +17%，small 持平）。
* 并发低于核数时，Throughput 模式慢一倍左右。用户很难事先知道服务的实际并发，猜错的代价远大于猜对的收益。
* 两种模式的内存几乎相同，tiny 并发 16 时都约 1.37 GB。

## 决策理由

1. **SMT 绑核**：它只能补救"线程数少于核数、又被系统排到 sibling 上"这一种情况。把默认线程数提到全部逻辑处理器以后，这种情况就不存在了，绑核也就没有收益。在 .NET 线程池上逐线程绑核不稳（`pin=core` 实测变慢），还要分别处理 Windows / Linux / Android / WASM，维护成本高。
2. **PerformanceHint**：在我们的负载上，Latency 默认值从并发 1 到 16 都接近整机上限。Throughput 模式只在少数并发下好 0–20%，其它情况下差很多。增加一个公开 API，就要长期维护它的语义，而实际收益不足以支撑。
3. **显式参数保留，不标 Obsolete**：`IntraOpThreads`、`LineWorkerCount`、`DetIntraOpThreads` 等仍是有需要的用户（例如固定配额的容器、需要严格限制 CPU 的服务）唯一的调节手段。

## 什么时候重新评估

* 出现每次调用很小、并发很高的场景：例如服务端大量并发的单行识别或 tablecls，Throughput 在并发 16 时有 +20% 左右的收益。这类用户可以先用 `IntraOpThreads = 1` 自行调节，需求多了再考虑提供 Hint。
* 16 线程上限：5950X 的 t=32 是 239 ms，比 t=16 的 285 ms 再快 16%，但 `CompiledModel` 把线程数限制在 16 以内。要放开这个上限，需要单独评估 32 线程以上机器的收益和内存。
* 大小核混合的 x64（Intel P/E 核）还没测。如果 E 核拖慢整体，可能需要按核类型限制线程，这和 SMT 绑核是两个问题。

## 复现

* 单次调用：`--benchmark-v3 layout-v4 --engine sharp --count 8 --threads N`（main 已支持 `--threads`）。
* 手机：`test/Sdcb.SimdPaddleOCR.AndroidBench/run.ps1 -Bench "--benchmark-v3 layout-v4 --engine cpu --threads N --assets assets"`。
* 绑核和并发：需要 `ab-v6/smt` 实验分支里的 `SIMDONNX_PIN` / `SIMDONNX_PARDIAG` / `--concurrency` / `PPOCR_BENCH_CONCURRENCY`，这些没有合入 main。
