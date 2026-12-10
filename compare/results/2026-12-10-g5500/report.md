Machine: Intel(R) Pentium(R) Gold G5500 CPU @ 3.80GHz, Microsoft Windows 10.0.22000, 4 logical processors.

Dataset: 100 images, 1036 lines (728 upright, 308 upside down).

| Group | Library | Framework | Model | Device | Median ms | Rounds | Load ms | Peak WS MB | Peak private MB | Exact lines (all) | CER (all) | Exact lines (upright) | CER (upright) | CER (upright, spaces ignored) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | SimdPaddleOCR | net10.0 | tiny | cpu | 349.6 | 349.6 | 368 | 217 | 218 | 753/1036 | 2.62% | 536/728 | 2.41% | 1.43% |
| CPU | SimdPaddleOCR | net10.0 | small | cpu | 1363.5 | 1363.5 | 395 | 433 | 434 | 954/1036 | 0.58% | 674/728 | 0.52% | 0.32% |
| CPU | SimdPaddleOCR | net10.0 | medium | cpu | 7975.4 | 7975.4 | 558 | 882 | 918 | 1014/1036 | 0.31% | 715/728 | 0.29% | 0.25% |
| CPU | OpenVINO.NET | net10.0 | tiny | cpu | 478.0 | 478.0 | 1589 | 949 | 1839 | 686/1036 | 3.16% | 494/728 | 2.72% | 1.36% |
| CPU | OpenVINO.NET | net10.0 | small | cpu | 1849.0 | 1849.0 | 1086 | 1244 | 2164 | 807/1036 | 1.69% | 581/728 | 1.38% | 0.44% |
| CPU | OpenVINO.NET | net10.0 | medium | cpu | 10091.0 | 10091.0 | 1571 | 2178 | 3861 | 898/1036 | 1.30% | 645/728 | 1.05% | 0.53% |
| CPU | PaddleSharp | net10.0 | mobile | blas | 16485.4 | 16485.4 | 445 | 813 | 917 | 690/1036 | 2.92% | 485/728 | 2.90% | 0.86% |
| .NET Framework | SimdPaddleOCR | net48 | tiny | cpu | 746.1 | 725.1 / 767.1 | 377 | 274 | 265 | 749/1036 | 2.68% | 530/728 | 2.43% | 1.45% |
| .NET Framework | SimdPaddleOCR | net48 | small | cpu | 2313.2 | 2255.7 / 2370.7 | 460 | 509 | 477 | 957/1036 | 0.57% | 675/728 | 0.51% | 0.32% |
| .NET Framework | SimdPaddleOCR | net48 | medium | cpu | 9449.1 | 9502.0 / 9396.2 | 778 | 1085 | 987 | 1015/1036 | 0.24% | 716/728 | 0.24% | 0.21% |
| .NET Framework | OpenVINO.NET | net48 | tiny | cpu | 481.0 | 486.4 / 475.6 | 1056 | 888 | 1800 | 686/1036 | 3.16% | 494/728 | 2.72% | 1.36% |
| .NET Framework | PaddleSharp | net48 | mobile | blas | 16534.2 | 16516.3 / 16552.1 | 423 | 700 | 822 | 690/1036 | 2.92% | 485/728 | 2.90% | 0.86% |
| GPU | SimdPaddleOCR | net10.0 | tiny | vulkan | 293.6 | 292.9 / 294.3 | 981 | 337 | 427 | 752/1036 | 2.63% | 535/728 | 2.40% | 1.44% |
| GPU | SimdPaddleOCR | net10.0 | small | vulkan | 811.6 | 807.4 / 815.8 | 824 | 518 | 697 | 957/1036 | 0.57% | 677/728 | 0.50% | 0.31% |
| GPU | SimdPaddleOCR | net10.0 | medium | vulkan | 3215.0 | 3215.0 | 855 | 801 | 1081 | 1014/1036 | 0.31% | 715/728 | 0.29% | 0.25% |

Failed runs (no result; see the .failed.txt next to them): simdpaddleocr-net100-medium-vulkan-r2.

Packages:
- Sdcb.SimdPaddleOCR 3.0.0.0 (.NET 10.0.15, .NET Framework 4.8.9181.0)
- Sdcb.OpenVINO.PaddleOCR 0.8.1.0, OpenVINO runtime OVVersion { BuildNumber = 2026.2.0-21903-52ddc073857-releases/2026/2, Description = OpenVINO Runtime } (.NET 10.0.15, .NET Framework 4.8.9181.0)
- Sdcb.PaddleOCR 3.3.2, Sdcb.PaddleInference.runtime.win64.openblas-noavx 3.3.1.70 (.NET 10.0.15, .NET Framework 4.8.9181.0)
