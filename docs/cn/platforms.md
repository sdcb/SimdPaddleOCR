# 平台与后端

**中文** | [English](../en/platforms.md)

## 支持范围

|            | 说明 |
| ---------- | ---- |
| 目标框架   | 核心 `net10.0;netstandard2.0`；`ModelProvider` 与全部模型包为 `netstandard2.0` |
| 推荐运行时 | .NET 10：完整 x86 SIMD 与 NativeAOT（`IsAotCompatible`） |
| 兼容运行时 | `netstandard2.0` 可在 .NET Framework 4.8 等环境使用；编译时去掉 AVX / AVX-512 / VNNI 源，走 `System.Numerics.Vector` / 标量 |
| CI 架构    | Windows x64 / x86 / ARM64，Linux x64 / ARM64，macOS x64 / ARM64 |
| SIMD       | .NET 10 运行时按 AVX-512 / VNNI → AVX2 → AdvSimd (ARM64 NEON) → PackedSimd (WASM SIMD128) → `Vector<float>` → 标量派发 |
| 输入       | 交错像素内存（默认 BGR24，也可 RGB24 / BGRA32 / RGBA32）；无图片路径、文件或图片库 API |
| 设备       | 默认 CPU；`net10.0` 另有可选 GPU 后端（`OcrBackend`）：Vulkan 直连系统加载器（Windows `vulkan-1.dll`、Linux `libvulkan.so.1`、Android `libvulkan.so`），Metal 走 macOS 系统框架；`netstandard2.0` 只有 CPU |
| 安卓       | 目前通过开发用宿主 `test/Sdcb.SimdPaddleOCR.AndroidBench`（`net10.0-android`，引用 `net10.0` 库，adb 驱动）在骁龙 8 Gen 3 上跑 CPU 与 Vulkan，见 [`8gen3-adreno750.md`](../perf/8gen3-adreno750.md)；桌面的 Vulkan 路由和 shader 没有变 |
| WebAssembly | 通过开发用宿主 `test/Sdcb.SimdPaddleOCR.WasmBench`（`net10.0` `browser-wasm` 多线程 Web Workers + SharedArrayBuffer）跑 CPU 推理，支持 tiny / small / medium，详见 [`wasm-5800x.md`](../perf/wasm-5800x.md) |
| 原始导出   | 直接加载 paddle2onnx / PaddlePaddle 官方 ONNX 原始导出（[#51](https://github.com/sdcb/SimdPaddleOCR/issues/51)），常量折叠、形状推断和 opset 归一化在引擎加载时完成，不需要 onnxsim、也不固定输入尺寸。已验证：PP-OCRv6 tiny / small / medium 的 det / rec、`PP-LCNet_x0_25_textline_ori`、`PP-LCNet_x1_0_doc_ori`、`PP-LCNet_x1_0_table_cls`、11 个 `*_PP-OCRv5_mobile_rec`、`PP-OCRv4_mobile_seal_det`、`UVDoc`、`SLANet_plus`、`PP-DocLayoutV3`、`PP-DocLayoutV4` |
| NativeAOT  | 裁剪发布时请保留核心程序集和所用模型程序集；x64 需设置 `IlcInstructionSet`，见 [README 常见问题](../../README.md#常见问题) |

## 文档理解与多语种模型

| 模型 | CPU（x64 AVX-512 / AVX2 / SSE4.2，ARM64 NEON） | Vulkan | Metal | WebAssembly |
|---|---|---|---|---|
| 版面分析 | ✅ | ✅ | ✅ | ✅（约 1.5 s / 页，0.8 GB 托管堆） |
| 多语种识别 | ✅ | ✅ | ✅ | ✅ |
| 表格分类 / 结构 | ✅ | ✅ | ✅ | ✅ |
| 文档展平 | ✅ | ✅ | ✅ | ✅ |
| 印章检测 | ✅ | ✅ | ✅ | ✅ |

全部在 GPU 上原生执行，不回落 CPU；`netstandard2.0` 构建只有 CPU。印章检测、文档展平、版面分析和表格结构的 GPU 计划使用整图 fp32 存储（印章检测激活值大、GridSample 坐标和运行时索引需要精确），在核显上相对 CPU 的收益因此较小。

CI 在 7 个平台上对表格、多语种、印章、展平做 CPU 冒烟，版面分析在 win-x64 / linux-x64 上冒烟，M1 上全部模型对比 Metal 与 CPU。骁龙 8 Gen 3（Android）与 RK3399 / M1 CPU 使用同一套 ARM64 NEON 内核和同一个 Vulkan 后端，属于**尽力支持，未实测**。

## GPU 常见问题

### 为什么 GPU 没被用上？

`Auto` 按设备能力选：没有协作矩阵、subgroup 不满足要求，或实测跑不过 CPU 的设备类型会留在 CPU。要强制走 GPU，显式指定 `OcrBackend.Vulkan` / `OcrBackend.Metal`。GPU 后端只在 `net10.0` 下编译，`netstandard2.0` 只有 CPU。

### GPU 下 medium 模型报错 `BuildPlan failed at node 256 op=Transpose` 并回退 CPU？

请检查是否使用了第三方未优化的 ONNX 模型（例如直接通过 paddle2onnx 导出但未经过图优化清理的版本）。

- **原因**：GPU 调度器为 SVTR 识别模型的注意力机制编写了专属的融合算子（`attn` 着色器），它需要识别模型具备规整的计算图拓扑。含有大量未消除节点（如未折叠的 `Identity`、动态 `Shape/Reshape` 链）的模型可能匹配不上这个融合模式，内部的 5 维 Transpose 于是降级为独立算子调度；而 GPU 独立转置只支持常规通道对齐维度，因此抛出 `NotSupportedException` 并回退到 CPU。
- **解决方式**：使用官方配套的模型 NuGet 包（例如 `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium`），或官方发布包中已做好图优化的 ONNX 模型。

## 性能复现

[GitHub Actions `test` 工作流](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml)会跑单元测试，并在 Windows / Linux / macOS 多架构上对 tiny / small / medium 做 bench（含关闭 AVX-512 / AVX2 / AVX / 全部硬件加速，以及 `netstandard2.0` 库）。汇总报告写入 job summary 与 `perf-report` artifact。各机型的完整跑分见 [`perf.md`](../perf.md)。
