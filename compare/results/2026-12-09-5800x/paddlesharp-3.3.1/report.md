Dataset: 100 images, 1036 lines (728 upright, 308 upside down).

| Group | Library | Framework | Model | Device | Median ms | Rounds | Load ms | Peak WS MB | Peak private MB | Exact lines (all) | CER (all) | Exact lines (upright) | CER (upright) | CER (upright, spaces ignored) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | PaddleSharp | net10.0 | mobile | mkldnn | 1594.1 | 1584.3 / 1604.0 | 653 | 1639 | 1891 | 432/1036 | 26.94% | 410/728 | 8.47% | 6.60% |
| CPU | PaddleSharp | net10.0 | server | mkldnn | 3149.5 | 3147.1 / 3151.9 | 1652 | 2079 | 3301 | 422/1036 | 27.69% | 400/728 | 9.22% | 7.04% |
| .NET Framework | PaddleSharp | net48 | mobile | mkldnn | 1494.5 | 1489.9 / 1499.0 | 598 | 1337 | 1564 | 432/1036 | 26.94% | 410/728 | 8.47% | 6.60% |
| GPU | PaddleSharp | net10.0 | mobile | cuda | 746.8 | 751.0 / 742.5 | 863 | 1814 | 2784 | 432/1036 | 26.95% | 410/728 | 8.47% | 6.58% |
| GPU | PaddleSharp | net10.0 | server | cuda | 1743.3 | 1738.0 / 1748.5 | 1624 | 1882 | 3829 | 421/1036 | 27.63% | 399/728 | 9.25% | 7.06% |

Packages:
- Sdcb.PaddleOCR 3.3.1.0, Sdcb.PaddleInference.runtime.win64.mkl 3.3.1.70 (.NET 10.0.15, .NET Framework 4.8.9325.0)
- Sdcb.PaddleOCR 3.3.1.0, Sdcb.PaddleInference.runtime.win64.cu118_cudnn89_sm86 3.3.1.70 (.NET 10.0.15)
