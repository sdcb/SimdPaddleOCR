# Sdcb.SimdPaddleOCR [![test](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml/badge.svg)](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml) [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE) [![QQ](https://img.shields.io/badge/QQ_Group-579060605-52B6EF?style=social&logo=tencent-qq&logoColor=000&logoWidth=20)](https://qm.qq.com/q/bPw5jAK4qk)

[中文](README.md) | **English**

A pure C# PaddleOCR inference library, with no dependency on Paddle Inference, ONNX Runtime, or OpenCV native libraries.

- **OCR**: PP-OCRv6 tiny / small / medium for Chinese, English, Japanese and dozens of Latin-script languages, plus 11 PP-OCRv5 languages such as Korean, Russian and Arabic.
- **Document understanding**: page orientation, layout analysis (PP-DocLayoutV4 / V3), tables, document unwarping and seal text. Pre- and post-processing are ported from PaddleX and checked against its output.
- **CPU and GPU**: hand-written SIMD kernels for each platform (AVX-512 / AVX2 / NEON / WASM SIMD128); GPU support through Vulkan and Metal (.NET 10 only), also pure C# with no bundled native binaries.
- **Frameworks**: `net10.0` and `netstandard2.0` (usable from .NET Framework 4.8), Native AOT compatible.

The inference engine, [SimdOnnx](https://github.com/sdcb/SimdOnnx), compiles into this library from source, so there is no separate engine package. The core API takes interleaved pixels (BGR24 by default) and does not decode images.

## Quick start

```powershell
dotnet add package Sdcb.SimdPaddleOCR
dotnet add package Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny
dotnet add package Sdcb.SimdCodecs
```

```csharp
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;

using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);
byte[] data = await File.ReadAllBytesAsync("sample.jpg");
// Bgr24 is the OCR default layout; ApplyOrientation makes phone photos (EXIF Orientation) upright.
using PixelBuffer image = ImageCodecs.Decode(data, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });
PaddleOcrResult result = ocr.Run(image.Pixels, image.Width, image.Height, image.Stride);
Console.WriteLine(result.Text);
```

SimdCodecs is a pure managed image decoder that decodes to BGR24 in one call. For SkiaSharp, OpenCvSharp and System.Drawing, see [Image input](docs/en/image-input.md). Below, `bgr`, `width` and `height` are the decoded BGR24 pixels and size.

## Common tasks

### Use the GPU

The default is `OcrBackend.Auto`: use a capable GPU when one is present and stay on the CPU otherwise, with no code changes. To pin a backend:

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new() { Backend = OcrBackend.Vulkan },
    Classifier = new() { Backend = OcrBackend.Vulkan },
    Recognizer = new() { Backend = OcrBackend.Vulkan },
});
```

Threads, local models and per-character boxes are in [Model loading, options and GPU](docs/en/options.md).

### Only some characters

```csharp
// digits only; or new PaddleOcrCharacterFilter(allowed: "...", blocked: "...")
PaddleOcrResult r = ocr.Run(bgr, width, height, options: new() { CharacterFilter = PaddleOcrCharacterFilter.Digits });
```

White lists, black lists and how scores are computed: [Character white list](docs/en/options.md#character-white-list--black-list).

### Layout analysis, then the text of each region

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead());
PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
// OCR the whole page once; each line goes to the smallest region its center lies in
ILookup<PaddleOcrLayoutRegion?, PaddleOcrLine> lines = ocr.Run(bgr, width, height).Lines.ToLookup(l =>
    page.Regions.Where(r => Inside(r, l.Box)).OrderBy(r => r.Width * r.Height).FirstOrDefault());
foreach (PaddleOcrLayoutRegion r in page.Regions)
    Console.WriteLine($"{r.Order?.ToString() ?? "-"} {r.Label}: {string.Join(" ", lines[r].Select(l => l.Text))}");

static bool Inside(PaddleOcrLayoutRegion r, PaddleOcrDetectionBox b)
{
    float cx = (b.X1 + b.X2 + b.X3 + b.X4) / 4, cy = (b.Y1 + b.Y2 + b.Y3 + b.Y4) / 4;
    return cx >= r.X1 && cx < r.X2 && cy >= r.Y1 && cy < r.Y2;
}
```

### Tables

```csharp
using Sdcb.SimdPaddleOCR.Models.TableStructure;

using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());
PaddleOcrTableStructure s = structure.Recognize(table, tw, th);                    // table: a table crop
string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(table, tw, th).Lines);    // complete HTML table
```

### Page orientation

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentOrientation;

using var orientation = new PaddleOcrDocumentOrientationClassifier(DocumentOrientationModel.OpenRead());
int degrees = orientation.Classify(bgr, width, height).OrientationDegrees;   // how far the page is turned clockwise
(int w, int h) = PaddleOcrDocumentRotation.RotatedSize(width, height, degrees);
byte[] upright = new byte[w * h * 3];
PaddleOcrDocumentRotation.Rotate(bgr, width, height, 0, ImagePixelFormat.Bgr24, degrees, upright);
```

### Other languages

```csharp
using Sdcb.SimdPaddleOCR.Models.KoreanV5;
using Sdcb.SimdPaddleOCR.Models.TextLineOrientation;

// v6 tiny detection + text-line orientation + PP-OCRv5 Korean recognition
using PaddleOcrAll ko = PaddleOcrAll.Load(
    ChineseV6TinyModel.Detection.OpenRead(), TextLineOrientationModel.Provider.OpenRead(),
    KoreanV5Model.OpenRead(), KoreanV5Model.OpenDictionary());
```

## Documentation

| Document | Contents |
|---|---|
| [Image input](docs/en/image-input.md) | Pixel formats and stride; SimdCodecs / SkiaSharp / OpenCvSharp / System.Drawing |
| [Model loading, options and GPU](docs/en/options.md) | Model packages and local models, `PaddleOcrOptions`, GPU backends and thread budgets, character white lists, per-character boxes |
| [Document understanding](docs/en/document.md) | Orientation, layout analysis and region correction, tables, unwarping, seals |
| [Multilingual recognition](docs/en/multilingual.md) | The 11 PP-OCRv5 language packages, right-to-left scripts |
| [Platforms and backends](docs/en/platforms.md) | Support matrix, backend support per model, GPU FAQ, reproducing performance |
| [Docker and HTTP API](docs/en/docker.md) | Image, environment variables, every HTTP endpoint |
| [Performance](docs/perf.md) (Chinese) | Per-device benchmarks, accuracy and reproduction commands |
| [Comparison with OpenVINO.NET and PaddleSharp](docs/en/compare.md) | Same-machine latency, memory and accuracy: .NET 10 and .NET Framework, CPU and GPU |

## NuGet packages

### Core

| Package | Version | Description |
|---|---|---|
| `Sdcb.SimdPaddleOCR` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR) | Pure managed inference core (`net10.0;netstandard2.0`) |
| `Sdcb.SimdPaddleOCR.ModelProvider` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.ModelProvider.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.ModelProvider) | Model contracts (`IPaddleOcrModelProvider` / `PaddleOcrModelBundle`), usually referenced transitively |

### OCR models (PP-OCRv6)

| Package | Version | Description |
|---|---|---|
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny) | tiny DET+REC+dictionary; `ChineseV6TinyModels.Default` includes CLS |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Small` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Small.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Small) | small; `ChineseV6SmallModels.Default` |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium) | medium; `ChineseV6MediumModels.Default` |
| `Sdcb.SimdPaddleOCR.Models.TextLineOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TextLineOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TextLineOrientation) | Text-line orientation CLS, referenced transitively by the three packages above |

### Document understanding

| Package | Version | Description |
|---|---|---|
| `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentOrientation) | Page orientation, PP-LCNet_x1_0_doc_ori |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV4` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV4.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV4) | Layout analysis, PP-DocLayoutV4 (recommended: quadrilateral regions, page deformation) |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV3` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV3.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV3) | Layout analysis, PP-DocLayoutV3 |
| `Sdcb.SimdPaddleOCR.Models.TableClassification` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableClassification.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableClassification) | Table classification, PP-LCNet_x1_0_table_cls |
| `Sdcb.SimdPaddleOCR.Models.TableStructure` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableStructure.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableStructure) | Table structure, SLANet_plus |
| `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping) | Document unwarping, UVDoc |
| `Sdcb.SimdPaddleOCR.Models.SealDetection` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.SealDetection.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.SealDetection) | Seal text detection, PP-OCRv4_mobile_seal_det |

### Multilingual recognition (PP-OCRv5)

Korean, East Slavic, Cyrillic, Arabic, Thai, Greek, Devanagari, Tamil, Telugu, Latin and English, one package per language, such as `Sdcb.SimdPaddleOCR.Models.KoreanV5` [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.KoreanV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.KoreanV5). The full list is in [Multilingual recognition](docs/en/multilingual.md).

The document and multilingual model packages live in the [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) repository and only hand out the model `Stream`.

## Performance

`dataset/` 100 images, `medium` end to end:

| Device                            | Backend                     | `medium` median | vs same-machine CPU |
| --------------------------------- | --------------------------- | --------------: | ------------------: |
| RTX 3080 Ti (5800X)               | Vulkan (cooperative matrix) |      **41.7 ms** |           **10.9×** |
| Intel Arc B580 (5950X)            | Vulkan (cooperative matrix) |      **51.8 ms** |            **8.7×** |
| AMD Radeon 880M (AI9 H365)        | Vulkan (cooperative matrix) |     **113.8 ms** |            **6.0×** |
| Snapdragon 8 Gen 3 / Adreno 750   | Vulkan (no coop matrix)     |     **624.5 ms** |            **3.5×** |
| Intel UHD 770 iGPU                | Vulkan (no coop matrix)     | Slower than CPU; `Auto` stays on CPU | — |

- WebAssembly (multi-threaded + LLVM AOT + WASM SIMD128): `tiny` median **97.7 ms/image** on a Ryzen 7 5800X.
- Accuracy (the dataset's official `evaluate.py`, 1036 lines): `tiny` 753, `small` **954**, `medium` **1014** exact lines. CPU output is identical across AVX2 / AVX-512 / SSE4.2 / NEON / WASM.
- Document models: for example PP-DocLayoutV4 layout analysis takes about 29 ms per page on an RTX 3080 Ti (5800X CPU: about 163 ms; OpenVINO on the same machine: about 222 ms).

Full per-device results, and latency and memory of the document models, are in [`docs/perf.md`](docs/perf.md) (Chinese).

## Examples

All four samples share `examples/sample.jpg`:

- `examples/SimdPaddleOCR.Server`: an ASP.NET Core server with a Vue 3 web app. The app has workbenches for text recognition, document parsing, tables, seals and unwarping, plus batch processing, local history, a system status page and API code samples, in English and Chinese with light and dark themes. The HTTP API is `/api/v1` (docs at `/scalar`). The build runs `npm ci` and `npm run build` for you and needs Node.js 22 or later.
- `examples/SkiaSharp.Avalonia`: Avalonia desktop sample, SkiaSharp decode.
- `examples/OpenCvSharp5.Wpf`: WPF sample, OpenCvSharp5 decode.
- `examples/SystemDrawing.WinForms`: dual-target WinForms sample for .NET 10 Windows / .NET Framework 4.8, using `Bitmap`/`LockBits`; install the .NET Framework 4.8 Developer Pack before running `net48`, and set the project platform to x64.

```powershell
dotnet run --project examples/SimdPaddleOCR.Server
dotnet run --project examples/OpenCvSharp5.Wpf -- path/to/image.jpg
dotnet run --project examples/SkiaSharp.Avalonia -- path/to/image.jpg
dotnet run --project examples/SystemDrawing.WinForms --framework net10.0-windows
```

The web sample is also published as a multi-arch (`linux/amd64` and `linux/arm64`) Docker image; environment variables and endpoints are in [Docker and HTTP API](docs/en/docker.md):

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

![SimdPaddleOCR web app: document parsing](https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/docs/images/web-en-light.png)

`Sdcb.SimdPaddleOCR` also ships 11 LINQPad scripts: `simdcodecs` / `document-orientation` / `skiasharp` / `opencvsharp5` / `bitmap` show basic OCR and page orientation, and `layout-v3` / `layout-v4` / `table` / `unwarp` / `seal` / `multilingual` show the document and multilingual models. `bitmap` runs on both LINQPad 5 / .NET Framework 4.8 and .NET 10. The package is tagged `linqpad-samples`, so the free edition can use them.

## FAQ

### Why is OCR much slower while debugging?

The debugger can disable JIT optimization when modules load, so OCR's compute-heavy code runs unoptimized and recognition is much slower. Clear this option, then restart the debugging session:

- Visual Studio: `Tools > Options > Debugging > General` > clear `Suppress JIT optimization on module load (Managed only)`.
- Rider: `Build, Execution, Deployment > Debugger > JIT` > clear `Disable JIT optimization on module load`.
- VS Code: open `Settings (JSON)` and add `"csharp.debug.suppressJITOptimizations": false`.

### Why is Native AOT much slower than JIT?

When publishing Native AOT on x64, the executable project **must** set:

```xml
<IlcInstructionSet>avx2</IlcInstructionSet>
```

Without it, ILC targets the SSE2 / 128-bit `Vector<T>` baseline, `Avx2.IsSupported` is folded to `false`, the AVX2 kernels are stripped, and inference is much slower. Do not set this on CPUs without AVX2. ARM64 AOT already includes NEON / `AdvSimd` in the baseline, so you usually do not need `IlcInstructionSet`.

For GPU questions, see [Platforms and backends](docs/en/platforms.md#gpu-faq).

## License and third-party components

Source code and documentation written in this repository are released under [Apache License 2.0](LICENSE). Apache-2.0 includes an explicit patent grant, which is a better fit for a public library and NuGet packages.

Model assets and third-party code are not relicensed by this project:

- PP-OCRv6 DET/REC, TextLineOrientation CLS, and dictionaries come from the PaddleOCR ecosystem and are marked Apache-2.0 in their source materials; keep origin and license notices when publishing model packages.
- The document and multilingual model packages (PP-LCNet_x1_0_doc_ori, PP-DocLayoutV3, PP-DocLayoutV4, PP-LCNet_x1_0_table_cls, SLANet_plus, UVDoc, PP-OCRv4_mobile_seal_det, the PP-OCRv5 language recognition models and dictionaries) also come from PaddlePaddle and are marked Apache-2.0; their pre- and post-processing is ported from PaddleX (Apache-2.0).
- Sample dependencies follow their upstream licenses.

Full third-party attribution is in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md). PaddleOCR, PP-OCR, and related names belong to their respective owners. This project is not official and does not imply endorsement.

## WeChat group

![](https://io.starworks.cc:88/cv-public/2026/ocr-wxg-qr.png?1210)

If the WeChat QR code has expired, join the QQ group [C#/.NET Computer Vision 579060605](https://qm.qq.com/q/bPw5jAK4qk).
