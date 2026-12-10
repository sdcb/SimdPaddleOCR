# Same-machine comparison with OpenVINO.NET and PaddleSharp

[中文](../cn/compare.md) | **English**

Three .NET OCR libraries on one machine and one dataset: latency, memory and accuracy. Each library is used through its released NuGet packages with its default settings, except where noted below. The harness is in [`compare/`](../../compare/README.md); the raw result of every run (timings, memory, every line recognized in every image) is in [`compare/results/2026-12-09-5800x/`](../../compare/results/2026-12-09-5800x/report.md). A laptop without AVX and an ARM64 board were measured as well; see [Deployment and platform support](#deployment-and-platform-support).

## Test setup

| Item | Configuration |
| --- | --- |
| CPU | AMD Ryzen 7 5800X (8 cores / 16 threads, AVX2) |
| GPU | NVIDIA GeForce RTX 3080 Ti 12 GB, driver 581.80 |
| Memory | 128 GB |
| OS | Windows 11, .NET 10.0.15, .NET Framework 4.8 |
| Dataset | [simdpaddleocr-dataset-v1](https://huggingface.co/datasets/sdcb/simdpaddleocr-dataset-v1): 100 images, 1036 lines, 308 of them rotated by 180° |

| Library | Version | Models | Inference engine |
| --- | --- | --- | --- |
| SimdPaddleOCR | `Sdcb.SimdPaddleOCR` 3.0.0 | PP-OCRv6 tiny / small / medium | pure managed, CPU or Vulkan |
| OpenVINO.NET | `Sdcb.OpenVINO.PaddleOCR` 0.8.1, OpenVINO 2026.2 | PP-OCRv6 tiny / small / medium (ONNX) | OpenVINO (native), CPU |
| PaddleSharp | `Sdcb.PaddleOCR` 3.3.2, Paddle Inference 3.3.1 | PP-OCRv5 mobile / server | Paddle Inference (native), MKL-DNN or CUDA 11.8 |

PaddleSharp has no PP-OCRv6 models, so it runs v5. Its numbers come from the pre-release packages 3.3.2-preview.1 / preview.2, which have the same code as 3.3.2; a spot check with 3.3.2 from nuget.org gave identical output line by line for mobile and server on the first 10 images. OpenVINO's GPU plugin supports Intel GPUs only, so OpenVINO.NET runs on the CPU here.

## Summary

- **With the same PP-OCRv6 models, SimdPaddleOCR is about 2× faster than OpenVINO.NET on the CPU**: tiny 40 ms vs 96 ms, small 99 ms vs 220 ms, medium 437 ms vs 878 ms. It is also more accurate, for example 1014 vs 819 exact lines with medium, and medium's peak private memory is 1.1 GB vs 6.3 GB.
- **PaddleSharp (PP-OCRv5) is an order of magnitude slower on the CPU**: 990 ms per image with mobile, 25× SimdPaddleOCR tiny, with similar accuracy (CER 2.98% vs 2.62%). On CUDA, mobile takes 174 ms per image. PaddleSharp fixed several issues for this comparison and released 3.3.2; see [About PaddleSharp](#about-paddlesharp).
- **On Vulkan, SimdPaddleOCR medium takes 40 ms per image**, faster than its own CPU tiny, with the same accuracy as on the CPU.
- **If you have to stay on .NET Framework 4.8, SimdPaddleOCR still holds up**: tiny at 82 ms is faster and more accurate than OpenVINO.NET tiny on .NET Framework (108 ms), but about 2× slower than on .NET 10. Use .NET 10 when you can.
- **Simpler to deploy**: a SimdPaddleOCR publish is 4.6 MB of managed assemblies plus the models, with no native libraries and the same files on every platform. On win-x64, OpenVINO.NET and PaddleSharp bring 289 MB and 366 MB of native libraries (590 MB for PaddleSharp's CUDA build, which also needs CUDA and cuDNN installed), and both need a runtime package picked per platform.
- **On x64 without AVX and on ARM64**: SimdPaddleOCR is still the fastest, and its .NET 10 output is identical line by line to the 5800X. Its lead over OpenVINO.NET shrinks to 1.3× on a Pentium G5500 and is 2.4 to 2.7× on an RK3399. PaddleSharp is very slow on both: server takes 456 s per image on the G5500, and on the RK3399 (4 GB RAM) server is killed for running out of memory.

## .NET 10, CPU

| Library | Model | Per image (median) | Load | Peak private memory | Exact lines | CER (all) | CER (upright) | CER (upright, spaces ignored) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **40.3 ms** | 201 ms | **252 MB** | 753 | 2.62% | 2.41% | 1.43% |
| OpenVINO.NET | v6 tiny | 95.7 ms | 556 ms | 3076 MB | 652 | 3.46% | 3.00% | 1.36% |
| **SimdPaddleOCR** | v6 small | **99.2 ms** | 219 ms | **457 MB** | **954** | **0.58%** | 0.52% | 0.32% |
| OpenVINO.NET | v6 small | 219.9 ms | 670 ms | 3494 MB | 714 | 2.26% | 1.91% | 0.44% |
| **SimdPaddleOCR** | v6 medium | **436.5 ms** | 291 ms | **1061 MB** | **1014** | **0.31%** | 0.29% | 0.25% |
| OpenVINO.NET | v6 medium | 877.8 ms | 869 ms | 6331 MB | 819 | 1.76% | 1.50% | 0.57% |
| PaddleSharp | v5 mobile | 990.3 ms | 677 ms | 3014 MB | 675 | 2.98% | 2.97% | 0.86% |
| PaddleSharp | v5 server | 2117.9 ms | 2644 ms | 7067 MB | 418 | 6.60% | 6.94% | 1.75% |

- **Per image**: the mean of the two rounds' medians. On the CPU the two rounds are within 2% of each other, except OpenVINO.NET medium at 3.5% (862 / 893 ms) and PaddleSharp server at 6.9% (2047 / 2188 ms).
- **Exact lines**: out of 1036.
- **CER**: character error rate, lower is better. "Upright" counts only the 728 lines that need no 180° correction after cropping; "spaces ignored" also removes whitespace before comparing.

OpenVINO.NET and SimdPaddleOCR run the same PP-OCRv6 models, so the accuracy gap comes from pre- and post-processing. With spaces ignored the two CERs are close, so most of OpenVINO.NET 0.8.1's gap is lost spaces between Chinese, Latin text and digits.

PaddleSharp's PP-OCRv5 server is less accurate than mobile, again mostly from lost spaces: 418 vs 675 exact lines, and 1.75% vs 0.86% CER with spaces ignored. The official PaddleX pipeline (PaddleX 3.4.2, paddlepaddle-gpu 3.3.1, the same detection, orientation and recognition models, run on the GPU) shows the same:

| PP-OCRv5 | Exact lines | CER (all) | CER (upright) | CER (upright, spaces ignored) |
| --- | ---: | ---: | ---: | ---: |
| PaddleX mobile | 681 | 4.47% | 2.60% | 0.95% |
| PaddleSharp 3.3.2 mobile | 671 | 2.99% | 2.99% | 0.86% |
| PaddleX server | 500 | 7.48% | 6.26% | 2.92% |
| PaddleSharp 3.3.2 server | 419 | 6.58% | 6.90% | 1.74% |

So server trailing mobile is how the PP-OCRv5 models do on this dataset, and PaddleSharp 3.3.2 is close to the official pipeline. PaddleSharp reads the upside-down lines better (lower CER over all lines), probably because its orientation preprocessing follows SimdPaddleOCR's; that was not checked separately.

## GPU

| Library | Model | Device | Per image (median) | Load | Peak private memory | Exact lines | CER (all) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | Vulkan | **16.8 ms** | 381 ms | 511 MB | 753 | 2.62% |
| **SimdPaddleOCR** | v6 small | Vulkan | **29.8 ms** | 369 ms | 726 MB | 957 | 0.57% |
| **SimdPaddleOCR** | v6 medium | Vulkan | **39.7 ms** | 452 ms | 1160 MB | 1014 | 0.31% |
| PaddleSharp | v5 mobile | CUDA 11.8 | 174.1 ms | 906 ms | 2978 MB | 671 | 2.99% |
| PaddleSharp | v5 server | CUDA 11.8 | 206.7 ms | 2339 ms | 3791 MB | 419 | 6.58% |

- **Memory**: the process only, not GPU memory.
- **Spread**: Vulkan tiny's two round medians are 15.4 and 18.2 ms, wider than the other configurations.
- **Accuracy**: GPU output is essentially the same as on the CPU; SimdPaddleOCR small gets 3 more lines exactly right, PaddleSharp mobile 4 fewer.

## If you have to stay on .NET Framework 4.8

On .NET Framework, SimdPaddleOCR uses its netstandard2.0 build, which cannot use the hardware intrinsics of .NET 10, so CPU inference is about 2× slower than on .NET 10. OpenVINO.NET and PaddleSharp compute in native libraries and are barely affected by the framework, so each was spot-checked with one model.

| Library | Model | .NET Framework 4.8 | .NET 10 (for reference) | Peak private memory | Exact lines | CER (all) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **81.7 ms** | 40.3 ms | 309 MB | 752 | 2.67% |
| **SimdPaddleOCR** | v6 small | 209.8 ms | 99.2 ms | 496 MB | 956 | 0.58% |
| **SimdPaddleOCR** | v6 medium | 840.5 ms | 436.5 ms | 1122 MB | 1014 | 0.25% |
| OpenVINO.NET | v6 tiny | 108.4 ms | 95.7 ms | 2984 MB | 652 | 3.46% |
| PaddleSharp | v5 mobile | 955.6 ms | 990.3 ms | 2886 MB | 675 | 2.98% |

- **Latency**: SimdPaddleOCR tiny on .NET Framework is still faster than OpenVINO.NET tiny. SimdPaddleOCR medium on .NET Framework takes about as long as OpenVINO.NET medium on .NET 10.
- **Accuracy**: the two builds give almost the same output; a few lines differ because of floating-point rounding.

## Deployment and platform support

### Deployment size

Each library publishes a minimal console program (the harness programs in `compare/`) with `dotnet publish -c Release -f net10.0 -r <RID> --self-contained false` and no manual trimming. The table counts the library's own files in the publish folder, not the .NET runtime or the harness itself.

| Library | Platform | Managed assemblies | Native libraries | Models | Also install |
| --- | --- | ---: | ---: | --- | --- |
| **SimdPaddleOCR** | any (win-x64 and linux-arm64 get the same files) | **4.6 MB** (17 files, including the SimdCodecs image decoders) | **0** | tiny 7.0 MB / small 30.7 MB / medium 133.2 MB, inside the NuGet packages | nothing |
| OpenVINO.NET | win-x64 | 2.8 MB (7 files) | 289.0 MB (23 files) | tiny 7.0 MB / small 36.2 MB / medium 138.9 MB, downloaded on first run | nothing |
| OpenVINO.NET | linux-arm64 (ubuntu.22.04) | 2.8 MB | 82.8 MB (14 files) | same | nothing |
| PaddleSharp | win-x64, MKL | 3.7 MB (7 files) | 366.2 MB (11 files) | mobile 27.2 MB / server 171.6 MB, downloaded on first run | nothing |
| PaddleSharp | win-x64, openblas-noavx | 3.7 MB | 221.5 MB (9 files) | same | nothing |
| PaddleSharp | win-x64, CUDA 11.8 (sm86) | 3.7 MB | 589.5 MB (11 files) | same | CUDA 11.8 and cuDNN 8.9; the CUDA `bin` folder on this machine is 3.0 GB |
| PaddleSharp | linux-arm64 | 3.7 MB | 271.4 MB (5 files) | same | nothing |

- **What the native libraries are**:
  - OpenVINO.NET win-x64: OpenCV 90 MB (`OpenCvSharpExtern.dll` 62 MB, `opencv_videoio_ffmpeg` 28 MB) and about 127 MB of Intel GPU / NPU plugins. Unused plugins can be deleted by hand; the table keeps them.
  - PaddleSharp MKL: `mklml` 93 MB, `mkldnn` 48 MB, `paddle_inference_c` 93 MB, `phi` 46 MB, plus the same OpenCV.
- **Models**: OpenVINO.NET comes with the PP-LCNet_x0_25 orientation model for tiny / small and PP-LCNet_x1_0 for medium. Its `OnlineFullModels` also downloads a 6.5 MB page orientation model, which is off by default and not counted above.

### Published runtime packages

SimdPaddleOCR is managed code only, so every platform uses the same package. The other two libraries need a native runtime package per platform; the table lists the latest stable version of each on nuget.org as of 2026-12-10. OpenVINO.NET and PaddleSharp also need an OpenCvSharp runtime package, not listed here.

| Platform | SimdPaddleOCR | OpenVINO.NET (`Sdcb.OpenVINO.runtime.*`) | PaddleSharp (`Sdcb.PaddleInference.runtime.*`) |
| --- | --- | --- | --- |
| Windows x64 | same package | `win-x64`, `win-mt-x64` 2026.2.0 | `win64.mkl`, `win64.openblas` 3.3.1.70 |
| Windows x64 without AVX | same package | same (runs, measured below) | `win64.openblas-noavx` 3.3.1.70 |
| Windows x86 / ARM64 | same package (covered by CI) | none | none |
| Linux x64 | same package | one package per distribution: `ubuntu.22.04-x64`, `ubuntu.24.04-x64`, `rhel.8-x64`, `centos.8-x64` 2026.2.0; `ubuntu.20.04-x64` and `centos.7-x64` stop at 2025.2.0.1 | `linux-x64`, `linux-x64.mkl`, `linux-x64.openblas` 3.3.1.70 |
| Linux ARM64 | same package | `ubuntu.22.04-arm64` 2026.2.0; `ubuntu.20.04-arm64` stops at 2025.2.0.1 and the generic `linux-arm64` at 2023.2.0 | `linux-arm64` 3.3.1.70 |
| macOS ARM64 | same package, plus Metal | `osx.12.6-arm64` 2026.2.0 | `osx-arm64` 3.3.1.70, without 180° orientation classification ([Paddle#72413](https://github.com/PaddlePaddle/Paddle/issues/72413)) |
| macOS x64 | same package | none | `osx-x64` 3.3.1.70 |
| Android | same package (measured on a Snapdragon 8 Gen 3) | `android-x64` 2026.2.0; `android-arm64` stops at 2023.1.0 | none |
| WebAssembly | same package (`browser-wasm`) | none | none |
| GPU | same package: Vulkan (Windows, Linux, Android), Metal (macOS) | Intel GPUs only, plugins inside the packages above | Windows + NVIDIA only: `cu118_cudnn89` and `cu129_cudnn910`, one package per GPU architecture (sm75 / 86 / 89, plus sm120 for cu129) at 3.3.1.70; sm61 and `cu126` stop at 3.1.0.54. CUDA and cuDNN are installed separately |

### x64 without AVX: Pentium Gold G5500

| Item | Configuration |
| --- | --- |
| Machine | Laptop, Intel Pentium Gold G5500 (2 cores / 4 threads, 3.8 GHz, SSE4.2 only, no AVX / AVX2), 12 GB RAM, GeForce MX150 2 GB (driver 411.63) |
| OS | Windows 11 (10.0.22000), .NET 10.0.15, .NET Framework 4.8 |
| Runtime packages | OpenVINO.NET on `win-x64` 2026.2.0; PaddleSharp on `win64.openblas-noavx` 3.3.1.70 with the Blas device (the MKL build requires AVX) |

| Library | Model | Median per image | Peak private memory | Exact lines | CER (all) | On the 5800X |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **350 ms** | **218 MB** | **753** | **2.62%** | 40.3 ms |
| OpenVINO.NET | v6 tiny | 478 ms | 1839 MB | 686 | 3.16% | 95.7 ms |
| **SimdPaddleOCR** | v6 small | **1.36 s** | **434 MB** | **954** | **0.58%** | 99.2 ms |
| OpenVINO.NET | v6 small | 1.85 s | 2164 MB | 807 | 1.69% | 219.9 ms |
| **SimdPaddleOCR** | v6 medium | **7.98 s** | **918 MB** | **1014** | **0.31%** | 436.5 ms |
| OpenVINO.NET | v6 medium | 10.09 s | 3861 MB | 898 | 1.30% | 877.8 ms |
| PaddleSharp | v5 mobile | 16.49 s | 917 MB | 690 | 2.92% | 990.3 ms (MKL) |
| PaddleSharp | v5 server | 456 s (10 images only) | 4922 MB | | | 2117.9 ms (MKL) |

- **Round 1 only**: halfway through round 2 someone started playing a game on this machine, and the .NET 10 CPU configurations after that were 14% to 33% slower than in round 1, so the table uses round 1. The round 2 results are kept in [`contended-r2/`](../../compare/results/2026-12-10-g5500/contended-r2/).
- **A smaller gap than with AVX2**: SimdPaddleOCR is 1.3 to 1.4× faster than OpenVINO.NET, against 2.0 to 2.4× on the 5800X. Without AVX, SimdPaddleOCR runs its `Vector<float>` path, which is 128-bit SSE on this machine. Its peak private memory is still 1/8 to 1/4 of OpenVINO.NET's.
- **PaddleSharp's noavx runtime is slow**:
  - mobile takes 16.5 s per image, 47× SimdPaddleOCR tiny.
  - server did not finish the 100 images within 5 hours and hit the timeout; a separate 10-image run gives a median of 456 s per image. During the server run the process's CPU time was about equal to wall time, so it kept one core busy.
  - The runtime is just as slow on the 5800X: in a 3-image spot check, mobile took 12 to 16 s per image, against 990 ms with the MKL runtime.
- **Accuracy**: SimdPaddleOCR's .NET 10 CPU output is identical line by line to the 5800X. OpenVINO.NET's output changes with the instruction set, with 34 to 93 more exact lines than on the 5800X; PaddleSharp mobile gets 15 more.

On .NET Framework 4.8, SimdPaddleOCR runs its netstandard2.0 build, and tiny is 2.1× slower than on .NET 10. Here OpenVINO.NET tiny is 1.55× faster than it; OpenVINO.NET and PaddleSharp compute in native code, so the framework makes almost no difference to them:

| Library | Model | .NET Framework 4.8 | .NET 10 (for reference) | Peak private memory | Exact lines | CER (all) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SimdPaddleOCR | v6 tiny | 746 ms | 350 ms | 265 MB | 749 | 2.68% |
| SimdPaddleOCR | v6 small | 2.31 s | 1.36 s | 477 MB | 957 | 0.57% |
| SimdPaddleOCR | v6 medium | 9.45 s | 7.98 s | 987 MB | 1015 | 0.24% |
| **OpenVINO.NET** | v6 tiny | **481 ms** | 478 ms | 1800 MB | 686 | 3.16% |
| PaddleSharp | v5 mobile | 16.53 s | 16.49 s | 822 MB | 690 | 2.92% |

Vulkan on the MX150 (only tiny and small completed both rounds):

| Model | Median per image | CPU (for reference) | Peak private memory | Exact lines |
| --- | ---: | ---: | ---: | ---: |
| v6 tiny | 294 ms | 350 ms | 427 MB | 752 |
| v6 small | 812 ms | 1.36 s | 697 MB | 957 |
| v6 medium | 3.22 s | 7.98 s | 1081 MB | 1014 |

In round 2, medium reported `VkDeviceLost` and fell back to the CPU; a later call tried to create the Vulkan device again, `vkCreateDevice` failed, and the unhandled exception ended the process. The medium row is round 1 only. The GPU driver is 411.63, from 2018.

### Linux ARM64: RK3399

| Item | Configuration |
| --- | --- |
| Machine | Orange Pi 4 LTS, Rockchip RK3399 (2 × Cortex-A72 1.8 GHz + 4 × Cortex-A53 1.4 GHz), 4 GB RAM |
| OS | Ubuntu 22.04, .NET 10.0.12 |
| Runtime packages | OpenVINO.NET on `ubuntu.22.04-arm64` 2026.2.0; PaddleSharp on `linux-arm64` 3.3.1.70 with the Blas device |

| Library | Model | Median per image | Peak working set | Exact lines | CER (all) | On the 5800X |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SimdPaddleOCR** | v6 tiny | **0.93 s** | **247 MB** | **753** | **2.62%** | 40.3 ms |
| OpenVINO.NET | v6 tiny | 2.22 s | 835 MB | 677 | 3.25% | 95.7 ms |
| **SimdPaddleOCR** | v6 small | **3.41 s** | **507 MB** | **954** | **0.58%** | 99.2 ms |
| OpenVINO.NET | v6 small | 8.16 s | 1343 MB | 748 | 2.06% | 219.9 ms |
| **SimdPaddleOCR** | v6 medium | **16.86 s** | **962 MB** | **1014** | **0.31%** | 436.5 ms |
| OpenVINO.NET | v6 medium | 45.89 s | 2332 MB | 846 | 1.60% | 877.8 ms |
| PaddleSharp | v5 mobile | 19.84 s | 1250 MB | 680 | 2.97% | 990.3 ms (MKL) |
| PaddleSharp | v5 server | killed, out of memory | | | | 2117.9 ms (MKL) |

- **Latency**: the mean of the two rounds' medians; the rounds differ by less than 4%.
- **About the same gaps as on x64**: SimdPaddleOCR is 2.4× (tiny, small) to 2.7× (medium) faster than OpenVINO.NET, against 2.0 to 2.4× on the 5800X. PaddleSharp mobile is 21× slower per image than SimdPaddleOCR tiny, against 25× on the 5800X. Going from the 5800X to the RK3399, all three libraries' tiny / mobile get 20 to 23× slower; with medium, SimdPaddleOCR gets 39× slower and OpenVINO.NET 52×.
- **Memory**: Linux has no peak private bytes counter, so this is the peak working set (`VmHWM`). PaddleSharp server was killed by the kernel's OOM killer about a minute after starting, in both rounds and also with a single math thread; on the 5800X its peak private memory is 7 GB.
- **Accuracy**: SimdPaddleOCR's output is identical line by line to x64. OpenVINO.NET's and PaddleSharp's output changes with the platform, with 25 to 34 and 5 more exact lines respectively.
- **Temperature**: the SoC peaked at 70.6°C, and the big cores ran at 1.4 to 1.6 GHz in about 18% of the samples. This affected all three libraries.

## Method

- **Timed**: one `Run` call per image, covering detection, 180° orientation classification and recognition. JPEG decoding is not timed; each library decodes the way its users usually do: SimdPaddleOCR with SimdCodecs (System.Drawing on .NET Framework), the other two with OpenCvSharp.
- **Warm-up and load**: one warm-up run on the first image, then each of the 100 images once. "Load" is the time to construct the OCR object with the model files already on disk.
- **Memory**: the process's peak private bytes as reported by the OS.
- **Order**: each configuration runs in its own process. Round 1 runs the list forward and round 2 backward; the recognized text is identical line by line across rounds.
- **Accuracy**: ported from `scripts/evaluate.py` in the dataset. Each ground-truth line is compared with the remaining predictions for the same image: an identical one counts as an exact line, otherwise the smallest edit distance is added to the error count. CER is errors divided by ground-truth characters.
- **Non-default settings**:
  - SimdPaddleOCR is pinned to the CPU or Vulkan backend; its default picks a GPU when one is present.
  - OpenVINO.NET has 180° orientation classification turned on (it is off by default). Its bundled orientation model is PP-LCNet_x0_25 for tiny / small and PP-LCNet_x1_0 for medium; SimdPaddleOCR uses PP-LCNet_x0_25 for all three.
  - PaddleSharp has 180° orientation classification turned on (it is off by default), with the PP-LCNet_x1_0 orientation model of 3.3.2, and one math thread per logical core (its default is 1; in practice this made no difference to latency).

## About PaddleSharp

The first run used PaddleSharp 3.3.1, the latest release at the time. On this dataset its mobile model got only 432 lines exactly right (CER 26.94%), at 1594 ms per image on the CPU and 747 ms on CUDA. The causes were in PaddleSharp itself, so they were fixed and released as 3.3.2; every table above shows 3.3.2. The raw 3.3.1 results are kept in [`compare/results/2026-12-09-5800x/paddlesharp-3.3.1/`](../../compare/results/2026-12-09-5800x/paddlesharp-3.3.1/).

- **The 180° classifier did not run**: Paddle Inference 3.3.1 fails on the `ch_ppocr_mobile_v2.0_cls` model that 3.3.1 ships (`OneDnnContext does not have the input Filter`), on MKL-DNN, Blas and CUDA alike. 3.3.2 switches to the PP-LCNet_x1_0 orientation model that the official PP-OCRv5 pipeline uses, with preprocessing for its 80×160 input.
- **Vertical lines were turned the wrong way**: a vertical line is turned 90° into a horizontal strip. 3.3.1 picks the crop corners from `RotatedRect.Angle` and gets them wrong at exactly 90°, and the change on master turned the strip the other way, so some lines that need no correction came out upside down. 3.3.2 orders the corners geometrically and turns 90° clockwise, like PaddleX and SimdPaddleOCR.
- **The predictor was cloned on every call** ([sdcb/PaddleSharp#194](https://github.com/sdcb/PaddleSharp/issues/194)): on the GPU every new predictor re-tunes its cuDNN kernels. 3.3.2 reuses predictors; concurrent callers still get one each. CUDA mobile went from 747 ms to 174 ms, the CPU from 1594 ms to 990 ms.
- **`OnlineFullModels.ChineseServerV5` used the wrong recognizer**: it paired the server detector with the mobile recognizer; 3.3.2 uses the server recognizer.

## Running it yourself

See [`compare/README.md`](../../compare/README.md): download the dataset, build, then `Ocr.Compare.Runner run` and `report` produce the results and the report. Run it on another machine to get a new version of these tables.
