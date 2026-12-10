Machine: arm64: 2x Cortex-A72 + 4x Cortex-A53, Ubuntu 22.04.1 LTS, 6 logical processors.

Dataset: 100 images, 1036 lines (728 upright, 308 upside down).

| Group | Library | Framework | Model | Device | Median ms | Rounds | Load ms | Peak WS MB | Peak private MB | Exact lines (all) | CER (all) | Exact lines (upright) | CER (upright) | CER (upright, spaces ignored) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | SimdPaddleOCR | net10.0 | tiny | cpu | 928.3 | 910.7 / 945.8 | 1411 | 247 | n/a | 753/1036 | 2.62% | 536/728 | 2.41% | 1.43% |
| CPU | SimdPaddleOCR | net10.0 | small | cpu | 3411.4 | 3389.4 / 3433.4 | 2226 | 507 | n/a | 954/1036 | 0.58% | 674/728 | 0.52% | 0.32% |
| CPU | SimdPaddleOCR | net10.0 | medium | cpu | 16855.3 | 16777.0 / 16933.6 | 4910 | 962 | n/a | 1014/1036 | 0.31% | 715/728 | 0.29% | 0.25% |
| CPU | OpenVINO.NET | net10.0 | tiny | cpu | 2223.6 | 2231.9 / 2215.3 | 2591 | 835 | n/a | 677/1036 | 3.25% | 486/728 | 2.83% | 1.33% |
| CPU | OpenVINO.NET | net10.0 | small | cpu | 8159.8 | 8159.6 / 8160.1 | 3756 | 1343 | n/a | 748/1036 | 2.06% | 545/728 | 1.67% | 0.46% |
| CPU | OpenVINO.NET | net10.0 | medium | cpu | 45892.2 | 45847.1 / 45937.4 | 8120 | 2332 | n/a | 846/1036 | 1.60% | 607/728 | 1.34% | 0.56% |
| CPU | PaddleSharp | net10.0 | mobile | blas | 19839.4 | 19953.7 / 19725.2 | 8406 | 1250 | n/a | 680/1036 | 2.97% | 480/728 | 2.93% | 0.85% |

Failed runs (no result; see the .failed.txt next to them): paddlesharp-net100-server-blas-r1, paddlesharp-net100-server-blas-r2.

Packages:
- Sdcb.SimdPaddleOCR 3.0.0.0 (.NET 10.0.12)
- Sdcb.OpenVINO.PaddleOCR 0.8.1.0, OpenVINO runtime OVVersion { BuildNumber = 2026.2.0-21903-52ddc073857-releases/2026/2, Description = OpenVINO Runtime } (.NET 10.0.12)
- Sdcb.PaddleOCR 3.3.2, Sdcb.PaddleInference.runtime.linux-arm64 3.3.1.70 (.NET 10.0.12)
