# 记录：PP-DocLayoutV4 性能优化（2026-12-08）

* **目标**：PP-DocLayoutV4 是许多 OCR / VL-OCR 流水线的前置模型，要做到和 PP-OCRv6 一样的顶级性能，同时让所有模型受益、不在调用端加任何开关或判断。
* **结论**：5800X CPU 稳态 230–257 → **约 165 ms**，同机比 OpenVINO 2026.5（222 ms）快约 25%，比 ONNX Runtime 1.32（267 ms）快约 38%；首次调用约 500 → 226 ms；峰值内存 ~920 → ~705 MB。所有 GPU 上 layout V3/V4 也明显变快。所有优化都在 SimdOnnx 内部按形状 / 指令集 / 后端自动选择，输出逐位一致（V6 输出哈希不变，layout-v4 与 PaddleX 一致）。

## 输入尺寸

PP-DocLayoutV3/V4 的网络输入固定为 800×800：任意尺寸的原图先缩放到 800×800，再用 `scale_factor` 把框映射回原图。所以尺寸各不相同的图片推理计算量相同，每个 session 只编译一次图。

## 最终数据（layout-v4，`layout.jpg`）

| 平台 | 优化前 | 优化后 |
|---|---:|---:|
| 5800X CPU（16 线程）稳态 | 230–257 ms | **158–165 ms** |
| 5800X CPU 第 0 / 1 / 2 / 3 次调用 | 546 / 555 / 440 / 305 ms | 226 / 166 / 161 / 156 ms |
| 5800X CPU 峰值工作集 | ~920 MB | ~705 MB |
| 5800X CPU 8 线程 | ~315 ms | 164 ms |
| WASM（5800X，16 Web Worker） | 1382 ms（4 线程默认）/ 557 ms（16 线程） | 524–565 ms（三次测量；单次最好 422 ms） |
| RK3399 CPU | 7005 ms | 4629–4761 ms |
| RTX 3080 Ti Vulkan | 42 ms | 30 ms |
| Arc B580 Vulkan | 65–68 ms | 59 ms |
| Radeon 880M Vulkan | 316–396 ms | 174 ms |
| Adreno 750 Vulkan（8 Gen 3） | 945 ms | 362–365 ms |

同机对照（5800X，同一 onnx，16 线程，随机输入，15 次中位）：ONNX Runtime 1.32 267 ms（峰值 475 MB），OpenVINO 2026.5 222 ms（峰值 668 MB）。

其它模型（5800X，优化前 → 后）：PP-DocLayoutV3 ~286 → 234 ms；UVDoc ~70 → 56 ms；seal ~30 → 23 ms；SLANet 表格 ~24 → 15.5 ms；tablecls 2.2 → 1.9 ms；V6 tiny / small / medium 4 workers 中位约 47 / 120 / 515 → 39 / 105 / 465 ms；V6 首张图 tiny / small / medium 约 245 / 350 / 840 → 180 / 263 / 710 ms。

## 各项改动与收益

| 步骤 | 内容 | 主要收益 | A/B 开关 |
|---|---|---|---|
| 默认线程 | 文档模型 `IntraOpThreads = 0` 用全部逻辑处理器（≤16），原为 4 | layout-v4 1.4–2.6×（见 [perf-hint-smt.md](perf-hint-smt.md)） | `IntraOpThreads` |
| 首次调用 | 热点 kernel 加 `AggressiveOptimization`；后台低优先级线程预 JIT 本机指令集的 kernel；Loop 体 session 提前创建并走共享打包缓存；构造时的 probe session 留在池里复用 | 第 0 次调用 ~500 → ~226–270 ms；小模型首次调用也更快 | `SIMDONNX_PREJIT=0` |
| 1x1 / Gemm 调度 | `GemmSchedule`：按 (M, N) 二维任务网格，K 分块（面板 ≤ 半个 L1），累加型 tile 直接写 dst | Conv1x1 78 → 70 ms；rec-v5 11 → 7.7 ms | `SIMDONNX_NOGEMMSCHED=1` |
| Concat 消除 | 只被 1x1 卷积读的通道 Concat 不再生成（分段 K 读取）；外层轴 Concat 做子缓冲；生产者直接写通道切片 | Concat 17.7 → <1 ms；arena 108 → 80 MB | `SIMDONNX_NOFUSE_CONCAT=1` |
| 注意力 | CPU 也融合 QKᵀ→softmax→×V，按步长读写 q/k/v；批量 MatMul 打包 B 走调度器；Softmax / LayerNorm 加宽 | 注意力相关 9.3 → 3.2 ms；V6 small 识别注意力 9.3 → 1.9 ms/张 | `SIMDONNX_NOFUSE_ATTN=1`、`SIMDONNX_NOMATMUL2=1` |
| 小算子 | GridSample 直接读 NHWC / 步长视图；连续 Slice 变子缓冲；1x1 卷积后的残差加在 GEMM 块写完时做；MaxPool、Where 快路径；Loop 每趟 host 结果缓存 | Transpose 6.0 → 0.3、Slice 4.3 → 0.4、逐元素 6.8 → 3.9 ms；SLANet 21 → 17 ms | `SIMDONNX_NOSTRIDED`、`SIMDONNX_NOFUSE_SLICE`、`SIMDONNX_NOFUSE_POSTADD` |
| 内存 | 总走 Winograd 的卷积不再保留稠密打包权重；BN 折叠原地缩放单消费者权重 | 峰值 ~900 → ~690 MB；LOH 碎片 168 → 1–3 MB | — |
| 卷积 kernel | 自有 fork-join 线程池（单调用方时；并发调用方回退到 Parallel.For）；GEMM M 分片；AVX2 大 Winograd 分批；AVX2 stride-2 / 2x2 / 空洞卷积走隐式 GEMM | 稳态 ~200 → ~160 ms（Conv1x1 94 → 69、Winograd 53 → 41、Gemm 36 → 26 ms） | `SIMDONNX_FORKJOIN=0`、`SIMDONNX_NOCONVGEMM=1` |
| Vulkan | fp32 存储的计划在所有 GPU 上走直接点积 kernel（原先只有 Adreno 这类 ConvDot 设备）；整数除法返回精确商 | 880M 316 → 174 ms，3080 Ti 44 → 30 ms | `SIMDONNX_VK_F32DOT=0` |
| Adreno | fp32 点积 kernel（此前一次修复）；tablecls 改 fp32 存储（对 fp16 敏感，误差逐层放大） | Adreno 750 945 → 362 ms；tablecls 与 PaddleX 一致 | — |

## 并发调用

`--benchmark-v3 <model> --concurrency N` 测 N 个调用方同时调用时的总吞吐。2–16 个并发下 layout-v4、seal、tablecls 的吞吐与优化前持平（例如 layout-v4 约 6.1–6.9 次/秒），16 并发时进程线程数约 43–62。fork-join 线程池只在单一调用方时启用，否则会让小模型的并发吞吐下降 15–25%。

## 尝试过但没有采用

* 1x1 / Gemm 把 A 打包成连续面板：AVX2 上慢 5–40%（6 行广播读取已命中 L1/L2）。
* 每线程 2–4 个任务代替 M 分片：不稳定；16 个 M 分片不比 8 个好。
* AVX-512 上分批 Winograd：-30% 到 +30% 波动，保留原融合路径。
* SSE 上新的卷积路径：慢 5–8% 或持平，未启用。
* 并发时继续用 fork-join 团队（自旋或不自旋）：tablecls 并发吞吐下降。
* arena 预触页：开启预 JIT 后没有净收益，已去掉。

## 剩余空间

* 1x1 卷积约 870 GF/s（5800X fp32 峰值约 77%）；更大的寄存器 tile（如 AVX2 4×24）可能再省 10–15 ms。
* Winograd 输入 / 输出变换约占 3x3 卷积时间的 25%，融合进 GEMM 阶段可能省 3–5 ms。
* 内存：原始 fp32 权重（133 MB）在打包后仍保留，Winograd U 是 3x3 权重的 4 倍（124 MB）；要接近 ORT 的 475 MB 需要重新设计权重缓存或放弃 Winograd。
* V6：small 每张图约 24 ms 花在识别器自己的 CTC 投影 + ArgMax（不在引擎内），是 V6 下一个值得看的点。
* Adreno 642（骁龙 780G）上 Vulkan 的 layout V3 输出 0 个区域、layout-v4 触发 DeviceLost（自动回退 CPU，结果正确）；该机型较老，不再跟进。

## 复现

* CPU：`dotnet test/Sdcb.SimdPaddleOCR.Tests/bin/Release/net10.0/Sdcb.SimdPaddleOCR.Tests.dll --benchmark-v3 layout-v4 --engine sharp --count 20 --warmup 3 [--threads N] [--concurrency N]`；`SIMDONNX_PROF=1` 输出每次运行的算子耗时，`--warmup 0` 看首次调用。
* GPU：`--engine vulkan`；`--vkprof layout-v4|unwarp` 看每个 dispatch 的 GPU 时间。
* kernel：`external/SimdOnnx/bench/Sdcb.SimdOnnx.Bench --micro conv1x1|gemm|wino|kconv [threads]`（`MICRO_AB=1` 进程内新旧对比并校验逐位一致）。
* ORT / OpenVINO 对照：一个装了 `onnxruntime`、`openvino`、`numpy` 的 Python 环境，以 16 线程、800×800 随机输入运行同一 `inference.onnx`。
