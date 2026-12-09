Dataset: 100 images, 1036 lines (728 upright, 308 upside down).

| Group | Library | Framework | Model | Device | Median ms | Rounds | Load ms | Peak WS MB | Peak private MB | Exact lines (all) | CER (all) | Exact lines (upright) | CER (upright) | CER (upright, spaces ignored) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | SimdPaddleOCR | net10.0 | tiny | cpu | 40.3 | 39.9 / 40.7 | 201 | 251 | 252 | 753/1036 | 2.62% | 536/728 | 2.41% | 1.43% |
| CPU | SimdPaddleOCR | net10.0 | small | cpu | 99.2 | 99.0 / 99.5 | 219 | 478 | 457 | 954/1036 | 0.58% | 674/728 | 0.52% | 0.32% |
| CPU | SimdPaddleOCR | net10.0 | medium | cpu | 436.5 | 435.8 / 437.1 | 291 | 1076 | 1061 | 1014/1036 | 0.31% | 715/728 | 0.29% | 0.25% |
| CPU | OpenVINO.NET | net10.0 | tiny | cpu | 95.7 | 96.2 / 95.2 | 556 | 1243 | 3076 | 652/1036 | 3.46% | 469/728 | 3.00% | 1.36% |
| CPU | OpenVINO.NET | net10.0 | small | cpu | 219.9 | 219.4 / 220.5 | 670 | 1626 | 3494 | 714/1036 | 2.26% | 517/728 | 1.91% | 0.44% |
| CPU | OpenVINO.NET | net10.0 | medium | cpu | 877.8 | 862.4 / 893.2 | 869 | 2844 | 6331 | 819/1036 | 1.76% | 590/728 | 1.50% | 0.57% |
| CPU | PaddleSharp | net10.0 | mobile | mkldnn | 990.3 | 991.7 / 989.0 | 677 | 1648 | 3014 | 675/1036 | 2.98% | 474/728 | 2.97% | 0.86% |
| CPU | PaddleSharp | net10.0 | server | mkldnn | 2117.9 | 2047.4 / 2188.4 | 2644 | 3005 | 7067 | 418/1036 | 6.60% | 293/728 | 6.94% | 1.75% |
| .NET Framework | SimdPaddleOCR | net48 | tiny | cpu | 81.7 | 81.9 / 81.5 | 240 | 318 | 309 | 752/1036 | 2.67% | 534/728 | 2.41% | 1.45% |
| .NET Framework | SimdPaddleOCR | net48 | small | cpu | 209.8 | 209.2 / 210.5 | 254 | 530 | 496 | 956/1036 | 0.58% | 674/728 | 0.52% | 0.32% |
| .NET Framework | SimdPaddleOCR | net48 | medium | cpu | 840.5 | 838.3 / 842.6 | 312 | 1253 | 1122 | 1014/1036 | 0.25% | 716/728 | 0.24% | 0.21% |
| .NET Framework | OpenVINO.NET | net48 | tiny | cpu | 108.4 | 108.8 / 107.9 | 507 | 1128 | 2984 | 652/1036 | 3.46% | 469/728 | 3.00% | 1.36% |
| .NET Framework | PaddleSharp | net48 | mobile | mkldnn | 955.6 | 953.0 / 958.2 | 615 | 1554 | 2886 | 675/1036 | 2.98% | 474/728 | 2.97% | 0.86% |
| GPU | SimdPaddleOCR | net10.0 | tiny | vulkan | 16.8 | 15.4 / 18.2 | 381 | 339 | 511 | 753/1036 | 2.62% | 535/728 | 2.40% | 1.44% |
| GPU | SimdPaddleOCR | net10.0 | small | vulkan | 29.8 | 29.9 / 29.8 | 369 | 500 | 726 | 957/1036 | 0.57% | 677/728 | 0.50% | 0.31% |
| GPU | SimdPaddleOCR | net10.0 | medium | vulkan | 39.7 | 39.6 / 39.8 | 452 | 815 | 1160 | 1014/1036 | 0.31% | 715/728 | 0.29% | 0.25% |
| GPU | PaddleSharp | net10.0 | mobile | cuda | 174.1 | 176.7 / 171.6 | 906 | 1620 | 2978 | 671/1036 | 2.99% | 469/728 | 2.99% | 0.86% |
| GPU | PaddleSharp | net10.0 | server | cuda | 206.7 | 210.4 / 203.1 | 2339 | 1496 | 3791 | 419/1036 | 6.58% | 294/728 | 6.90% | 1.74% |

Packages:
- Sdcb.SimdPaddleOCR 3.0.0.0 (.NET 10.0.15, .NET Framework 4.8.9325.0)
- Sdcb.OpenVINO.PaddleOCR 0.8.1.0, OpenVINO runtime OVVersion { BuildNumber = 2026.2.0-21903-52ddc073857-releases/2026/2, Description = OpenVINO Runtime } (.NET 10.0.15, .NET Framework 4.8.9325.0)
- Sdcb.PaddleOCR 3.3.2-preview.1, Sdcb.PaddleInference.runtime.win64.mkl 3.3.1.70 (.NET 10.0.15, .NET Framework 4.8.9325.0)
- Sdcb.PaddleOCR 3.3.2-preview.1, Sdcb.PaddleInference.runtime.win64.cu118_cudnn89_sm86 3.3.1.70 (.NET 10.0.15)
