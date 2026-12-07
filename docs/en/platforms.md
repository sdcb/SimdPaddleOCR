# Platforms and backends

[中文](../cn/platforms.md) | **English**

## Support

|                     | Notes |
| ------------------- | ----- |
| Target frameworks   | Core `net10.0;netstandard2.0`; `ModelProvider` and all model packages are `netstandard2.0` |
| Recommended runtime | .NET 10: full x86 SIMD and NativeAOT (`IsAotCompatible`) |
| Compatible runtime  | `netstandard2.0` runs on .NET Framework 4.8 and similar; AVX / AVX-512 / VNNI sources are excluded at compile time, falling back to `System.Numerics.Vector` / scalar |
| CI architectures    | Windows x64 / x86 / ARM64, Linux x64 / ARM64, macOS x64 / ARM64 |
| SIMD                | .NET 10 dispatches AVX-512 / VNNI → AVX2 → AdvSimd (ARM64 NEON) → PackedSimd (WASM SIMD128) → `Vector<float>` → scalar at runtime |
| Input               | Interleaved pixels (BGR24 by default; RGB24 / BGRA32 / RGBA32 also accepted); no image path, file, or image-library API |
| Device              | CPU by default; `net10.0` also has optional GPU backends (`OcrBackend`): Vulkan loading the system loader directly (`vulkan-1.dll` on Windows, `libvulkan.so.1` on Linux, `libvulkan.so` on Android), Metal via the macOS system framework; `netstandard2.0` is CPU only |
| Android             | Currently run through the dev host `test/Sdcb.SimdPaddleOCR.AndroidBench` (`net10.0-android`, references the `net10.0` library, driven over adb) on a Snapdragon 8 Gen 3, CPU and Vulkan; see [`8gen3-adreno750.md`](../perf/8gen3-adreno750.md). Desktop Vulkan routing and shaders are unchanged |
| WebAssembly         | Benchmarked via the dev host `test/Sdcb.SimdPaddleOCR.WasmBench` (`net10.0` `browser-wasm`, multi-threaded Web Workers + SharedArrayBuffer) running CPU inference with tiny / small / medium; see [`wasm-5800x.md`](../perf/wasm-5800x.md) |
| Raw exports         | Loads raw paddle2onnx / official PaddlePaddle ONNX exports directly ([#51](https://github.com/sdcb/SimdPaddleOCR/issues/51)): constant folding, shape inference and opset normalisation happen when the engine loads the graph, with no onnxsim and no pinned input shapes. Verified: PP-OCRv6 tiny / small / medium det / rec, `PP-LCNet_x0_25_textline_ori`, `PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x1_0_table_cls`, the 11 `*_PP-OCRv5_mobile_rec`, `PP-OCRv4_mobile_seal_det`, `UVDoc`, `SLANet_plus`, `PP-DocLayoutV3`, `PP-DocLayoutV4` |
| NativeAOT           | Keep the core assembly and the model assemblies you use when publishing trimmed; x64 needs `IlcInstructionSet`, see the [README FAQ](../../README_EN.md#faq) |

## Document and multilingual models

| Model | CPU (x64 AVX-512 / AVX2 / SSE4.2, ARM64 NEON) | Vulkan | Metal | WebAssembly |
|---|---|---|---|---|
| Layout analysis | ✅ | ✅ | ✅ | ✅ (about 1.5 s per page, 0.8 GB managed heap) |
| Multilingual recognition | ✅ | ✅ | ✅ | ✅ |
| Table classification / structure | ✅ | ✅ | ✅ | ✅ |
| Document unwarping | ✅ | ✅ | ✅ | ✅ |
| Seal detection | ✅ | ✅ | ✅ | ✅ |

Everything runs natively on the GPU with no CPU fallback; the `netstandard2.0` build is CPU only. The GPU plans for seal detection, unwarping, layout and table structure use fp32 storage for the whole graph (large seal activations, exact GridSample coordinates and runtime indices), so on integrated GPUs they gain less over the CPU.

CI smoke-tests tables, multilingual recognition, seals and unwarping on the CPU on 7 platforms, layout on win-x64 / linux-x64, and compares Metal with CPU for every model on M1. Snapdragon 8 Gen 3 (Android) uses the same ARM64 NEON kernels as RK3399 / M1 CPU and the same Vulkan backend; it is **best-effort supported and not measured**.

## GPU FAQ

### Why isn't the GPU being used?

`Auto` picks by device capability: devices without cooperative matrix or the required subgroup support, or device types that measure slower than the CPU, stay on the CPU. To force the GPU, pass `OcrBackend.Vulkan` / `OcrBackend.Metal` explicitly. GPU backends are only compiled for `net10.0`; `netstandard2.0` is CPU only.

### The medium model falls back to CPU on the GPU with `BuildPlan failed at node 256 op=Transpose`?

Check whether you are loading an unoptimized third-party ONNX model (such as a raw paddle2onnx export without graph cleanup).

- **Cause**: the GPU scheduler uses a fused kernel (`attn`) for the SVTR recognition model's attention, which needs a regular graph topology. A model with many leftover nodes (uncollapsed `Identity`, dynamic `Shape`/`Reshape` chains) may not match the fusion pattern, so the inner 5-D Transpose is emitted as a standalone operator. Standalone GPU transposes only support channel-aligned layouts, so it throws `NotSupportedException` and falls back to the CPU.
- **Solution**: use the official model NuGet packages (such as `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium`) or the optimized ONNX models from the official release.

## Reproducing performance

The [GitHub Actions `test` workflow](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml) runs unit tests and benches tiny / small / medium on Windows / Linux / macOS across architectures (including disabling AVX-512 / AVX2 / AVX / all hardware acceleration, and the `netstandard2.0` build). Summary output goes to the job summary and the `perf-report` artifact. Full per-device results are in [`perf.md`](../perf.md) (Chinese).
