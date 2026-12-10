# OCR library comparison harness

Same-machine comparison of three .NET OCR libraries, each used through its released NuGet packages:

| Library | Models | Engine |
| --- | --- | --- |
| SimdPaddleOCR 3.0.0 | PP-OCRv6 tiny / small / medium | pure managed (this repo), CPU or Vulkan |
| OpenVINO.NET (`Sdcb.OpenVINO.PaddleOCR` 0.8.1) | PP-OCRv6 tiny / small / medium | OpenVINO 2026.2 (native), CPU |
| PaddleSharp (`Sdcb.PaddleOCR` 3.3.2) | PP-OCRv5 mobile / server | Paddle Inference 3.3.1 (native), MKL-DNN or CUDA |

The report lives in [docs/cn/compare.md](../docs/cn/compare.md) / [docs/en/compare.md](../docs/en/compare.md).
This folder is not part of the main solution or CI.

## Layout

| Path | What |
| --- | --- |
| `Shared/Harness.cs` | The measurement loop every library runs: timed load, one warm-up image, then each image once; writes one JSON per run |
| `Ocr.Compare.SimdPaddleOCR` | `net10.0` (net10 build of the library) and `net48` (netstandard2.0 build) |
| `Ocr.Compare.OpenVINO` | `net10.0` and `net48` |
| `Ocr.Compare.PaddleSharp` | `net10.0` and `net48`; `-p:PaddleRuntime=mkl`, `cu118`, `noavx` or `linux-arm64` picks the Paddle runtime package |
| `Ocr.Compare.Runner` | Runs every configuration in its own process (alternating order per round) and writes the report |
| `results/<date>-<machine>/` | Raw JSON per run (timings, memory, every recognized line) and `report.md`; `paddlesharp-3.3.1/` keeps the runs before the PaddleSharp 3.3.2 fixes |

## Running it

The default build is Windows x64. Other machines are described under [Other machines](#other-machines).

1. Get the dataset: [sdcb/simdpaddleocr-dataset-v1](https://huggingface.co/datasets/sdcb/simdpaddleocr-dataset-v1)
   (100 images, 1036 lines). Put `img-*.jpg` and `metadata.json` in one folder, for example `dataset/` at the repo root.
2. Build:

   ```powershell
   dotnet build compare/Compare.slnx -c Release                                          # PaddleSharp gets the cu118 runtime
   dotnet build compare/Ocr.Compare.PaddleSharp -c Release -p:PaddleRuntime=mkl          # PaddleSharp CPU runtime
   ```

   The PaddleSharp CUDA runs need CUDA 11.8 installed (`CUDA_PATH_V11_8`); drop them with `--only` if you don't have it.
   Models download on first use (OpenVINO.NET and PaddleSharp) and are not timed.
3. Run and report:

   ```powershell
   $r = "compare/Ocr.Compare.Runner/bin/Release/net10.0/Ocr.Compare.Runner.exe"
   & $r run    --dataset dataset --results compare/results/my-machine --rounds 2
   & $r report --dataset dataset --results compare/results/my-machine
   ```

   `--only <substring>` filters configurations by id (for example `--only net100-tiny`). Existing result files are
   skipped, so an interrupted run picks up where it stopped. `--timeout <minutes>` (default 40) limits one run.

A single library can be run directly, for example
`Ocr.Compare.SimdPaddleOCR.exe --model small --device cpu --dataset dataset --out small.json [--count 10] [--warmup 1]`.

## Other machines

`--profile` picks the configuration list for `run` and `report`:

| Profile | Machine | Configurations |
| --- | --- | --- |
| `default` | x64 with AVX2, NVIDIA GPU | the full list in the report |
| `noavx` | x64 without AVX (SSE4.2 only) | CPU and .NET Framework as in `default`, PaddleSharp on the `openblas-noavx` runtime with the `blas` device; SimdPaddleOCR Vulkan |
| `linux-arm64` | Linux arm64 | .NET 10 CPU only; OpenVINO on `ubuntu.22.04-arm64`, PaddleSharp on `linux-arm64` with the `blas` device |

Build the `noavx` set on any Windows machine and copy the output folders:

```powershell
dotnet build compare/Compare.slnx -c Release
dotnet build compare/Ocr.Compare.PaddleSharp -c Release -p:PaddleRuntime=noavx
```

For linux-arm64, publish each program into the folder the Runner expects (`<project>/bin/[<runtime>/]Release/net10.0`)
and copy `Compare.slnx` next to them; the Runner finds its root by that file:

```powershell
$o = "artifacts/compare-arm64"
foreach ($p in "SimdPaddleOCR", "OpenVINO") {
  dotnet publish compare/Ocr.Compare.$p -c Release -f net10.0 -r linux-arm64 --self-contained false `
    -p:CompareRid=linux-arm64 -o $o/Ocr.Compare.$p/bin/Release/net10.0
}
dotnet publish compare/Ocr.Compare.PaddleSharp -c Release -f net10.0 -r linux-arm64 --self-contained false `
  -p:CompareRid=linux-arm64 -p:PaddleRuntime=linux-arm64 -o $o/Ocr.Compare.PaddleSharp/bin/linux-arm64/Release/net10.0
dotnet publish compare/Ocr.Compare.Runner -c Release -p:CompareRid=linux-arm64 -o $o/Ocr.Compare.Runner/bin/Release/net10.0
Copy-Item compare/Compare.slnx $o
```

On the device: `dotnet Ocr.Compare.Runner/bin/Release/net10.0/Ocr.Compare.Runner.dll run --profile linux-arm64 ...`.
Linux has no peak private bytes counter, so the report gives peak working set (`VmHWM`) only.

## Method

- **Timed**: one `Run` call per image (detection, 180° classification where available, recognition). Decoding the
  JPEG is not timed; each library decodes the way its users do (SimdCodecs / System.Drawing, OpenCvSharp).
- **Load** is the time to construct the OCR object from models already on disk.
- **Memory**: peak working set and peak private bytes of the process, from the OS. GPU memory is not included.
- **Accuracy**: a port of `score_text` in the dataset's `scripts/evaluate.py`. Every ground-truth line is matched
  against the remaining predicted lines of its image: an exact match counts as an exact line, otherwise the smallest
  edit distance over code points is added to the error count. CER = errors / ground-truth characters. The report
  gives it over all lines, over upright lines only (the dataset rotates 308 of 1036 lines by 180°), and over upright
  lines with whitespace ignored.
- **Order**: each configuration runs in its own process; round 1 runs the list forward, round 2 backward. The report
  shows the mean of the per-round medians and flags any configuration whose output differs between rounds.
- **Defaults**: each library runs with its defaults, except that SimdPaddleOCR is pinned to the CPU or Vulkan backend
  (its default picks a GPU when one exists), OpenVINO.NET and PaddleSharp have 180° classification turned on (off by
  default in both), and PaddleSharp gets one math thread per logical core (its default is 1).
- **PaddleSharp versions**: `-p:PaddleSharpVersion=3.3.1` builds against 3.3.1, which cannot run its 180° classifier
  on Paddle Inference 3.3.1; turn `Enable180Classification` off in `Ocr.Compare.PaddleSharp/Program.cs` for that.
