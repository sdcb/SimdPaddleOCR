# Same-machine comparison with OpenVINO.NET and PaddleSharp

[中文](../cn/compare.md) | **English**

Three .NET OCR libraries on one machine and one dataset: latency, memory and accuracy. Each library is used through its released NuGet packages with its default settings, except where noted below. The harness is in [`compare/`](../../compare/README.md); the raw result of every run (timings, memory, every line recognized in every image) is in [`compare/results/2026-12-09-5800x/`](../../compare/results/2026-12-09-5800x/report.md).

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

## Method

- **Timed**: one `Run` call per image, covering detection, 180° orientation classification and recognition. JPEG decoding is not timed; each library decodes the way its users usually do: SimdPaddleOCR with SimdCodecs (System.Drawing on .NET Framework), the other two with OpenCvSharp.
- **Warm-up and load**: one warm-up run on the first image, then each of the 100 images once. "Load" is the time to construct the OCR object with the model files already on disk.
- **Memory**: the process's peak private bytes as reported by the OS.
- **Order**: each configuration runs in its own process. Round 1 runs the list forward and round 2 backward; the recognized text is identical line by line across rounds.
- **Accuracy**: ported from `scripts/evaluate.py` in the dataset. Each ground-truth line is compared with the remaining predictions for the same image: an identical one counts as an exact line, otherwise the smallest edit distance is added to the error count. CER is errors divided by ground-truth characters.
- **Non-default settings**:
  - SimdPaddleOCR is pinned to the CPU or Vulkan backend; its default picks a GPU when one is present.
  - OpenVINO.NET has 180° orientation classification turned on (it is off by default). Its bundled orientation model is PP-LCNet_x0_25 for tiny / small and PP-LCNet_x1_0 for medium; SimdPaddleOCR uses PP-LCNet_x1_0 for all three.
  - PaddleSharp has 180° orientation classification turned on (it is off by default), with the PP-LCNet_x1_0 orientation model of 3.3.2, and one math thread per logical core (its default is 1; in practice this made no difference to latency).

## About PaddleSharp

The first run used PaddleSharp 3.3.1, the latest release at the time. On this dataset its mobile model got only 432 lines exactly right (CER 26.94%), at 1594 ms per image on the CPU and 747 ms on CUDA. The causes were in PaddleSharp itself, so they were fixed and released as 3.3.2; every table above shows 3.3.2. The raw 3.3.1 results are kept in [`compare/results/2026-12-09-5800x/paddlesharp-3.3.1/`](../../compare/results/2026-12-09-5800x/paddlesharp-3.3.1/).

- **The 180° classifier did not run**: Paddle Inference 3.3.1 fails on the `ch_ppocr_mobile_v2.0_cls` model that 3.3.1 ships (`OneDnnContext does not have the input Filter`), on MKL-DNN, Blas and CUDA alike. 3.3.2 switches to the PP-LCNet_x1_0 orientation model that the official PP-OCRv5 pipeline uses, with preprocessing for its 80×160 input.
- **Vertical lines were turned the wrong way**: a vertical line is turned 90° into a horizontal strip. 3.3.1 picks the crop corners from `RotatedRect.Angle` and gets them wrong at exactly 90°, and the change on master turned the strip the other way, so some lines that need no correction came out upside down. 3.3.2 orders the corners geometrically and turns 90° clockwise, like PaddleX and SimdPaddleOCR.
- **The predictor was cloned on every call** ([sdcb/PaddleSharp#194](https://github.com/sdcb/PaddleSharp/issues/194)): on the GPU every new predictor re-tunes its cuDNN kernels. 3.3.2 reuses predictors; concurrent callers still get one each. CUDA mobile went from 747 ms to 174 ms, the CPU from 1594 ms to 990 ms.
- **`OnlineFullModels.ChineseServerV5` used the wrong recognizer**: it paired the server detector with the mobile recognizer; 3.3.2 uses the server recognizer.

## Running it yourself

See [`compare/README.md`](../../compare/README.md): download the dataset, build, then `Ocr.Compare.Runner run` and `report` produce the results and the report. Run it on another machine to get a new version of these tables.
