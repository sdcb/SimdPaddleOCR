# Sdcb.SimdPaddleOCR [![test](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml/badge.svg)](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml) [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE) [![QQ](https://img.shields.io/badge/QQ_Group-579060605-52B6EF?style=social&logo=tencent-qq&logoColor=000&logoWidth=20)](https://qm.qq.com/q/bPw5jAK4qk)

[中文](README.md) | **English**

Pure C# PP-OCRv6 inference library: cross-platform hand-written kernels and GEMM, very high performance, low memory requirements, and very high accuracy.
Inference runs on [SimdOnnx](https://github.com/sdcb/SimdOnnx), a pure C# engine shared with SimdGcdrNet. Its source (a git submodule) compiles into this library with every engine type internal, so there is no separate engine package; there is no dependency on Paddle Inference, ONNX Runtime, or OpenCV native libraries.
GPU support: Vulkan and Metal (macOS), .NET 10 only — still pure C#, with no bundled native binaries.

The core API accepts interleaved pixels (BGR24 by default; RGB24 / BGRA32 / RGBA32 are also first-class). It does not decode images, so SimdCodecs, SkiaSharp, or OpenCvSharp are not required.

## Quick start

Install the core package and the tiny models (tiny transitively references CLS and `ModelProvider`):

```powershell
dotnet add package Sdcb.SimdPaddleOCR
dotnet add package Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny
dotnet add package Sdcb.SimdCodecs
```

Models load from embedded assembly resources. They are not extracted or written to temp files. `stride = 0` means tightly packed (`width *` bytes-per-pixel). The default is `ImagePixelFormat.Bgr24`; other layouts are swizzled in-place during resize / crop and are not converted into an intermediate BGR image.

### SimdCodecs (recommended)

Pure managed image decoding (JPEG / PNG / WebP / BMP / GIF / TIFF and more), no native dependencies. Needs `Sdcb.SimdCodecs` 2.0 or later.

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

`ImageCodecs.Decode` decodes straight to tightly packed BGR24 in one call (`PixelBuffer.Stride` is the row size in bytes), with no extra conversion or copy. `ApplyOrientation = true` rotates the pixels by the EXIF orientation, so phone photos need no manual handling. It throws `NotSupportedException` when the format cannot be decoded and `InvalidDataException`, with the codec's specific reason, when the file is corrupt. Do not dispose the `PixelBuffer` until `Run` returns.

The next three samples wrap a lock / native pointer as `ReadOnlySpan<byte>` before `Run`. Do not Unlock / Dispose the source until `Run` returns.

### SkiaSharp

```csharp
using SkiaSharp;

SKBitmap bitmap = SKBitmap.Decode("sample.jpg")
    ?? throw new InvalidDataException("Failed to read image");
if (bitmap.ColorType != SKColorType.Bgra8888)
    bitmap = bitmap.Copy(SKColorType.Bgra8888)
        ?? throw new InvalidDataException("Failed to convert to BGRA");
int stride = bitmap.RowBytes;
unsafe
{
    PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)bitmap.GetPixels(), stride * bitmap.Height),
        bitmap.Width, bitmap.Height, stride, ImagePixelFormat.Bgra32);
}
```

### OpenCvSharp5

```csharp
using OpenCvSharp;

using Mat image = Cv2.ImRead("sample.jpg", ImreadModes.Color);
if (image.Empty()) throw new InvalidDataException("Failed to read image");
int stride = (int)image.Step();
unsafe
{
    PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)image.Data, stride * image.Height),
        image.Width, image.Height, stride, ImagePixelFormat.Bgr24);
}
```

### Bitmap

```csharp
using System.Drawing;
using System.Drawing.Imaging;

using Bitmap bitmap = new("sample.jpg");
Rectangle rectangle = new(0, 0, bitmap.Width, bitmap.Height);
BitmapData data = bitmap.LockBits(rectangle, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
try
{
    unsafe
    {
        PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)data.Scan0, data.Stride * bitmap.Height),
            bitmap.Width, bitmap.Height, data.Stride, ImagePixelFormat.Bgra32);
    }
}
finally
{
    bitmap.UnlockBits(data);
}
```

## NuGet packages

| NuGet package                                   | Version                                                                                                                                                                    | Description                                                                                           |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `Sdcb.SimdPaddleOCR`                            | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR)                                                       | Pure-managed inference core (`net10.0;netstandard2.0`)                                                |
| `Sdcb.SimdPaddleOCR.ModelProvider`              | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.ModelProvider.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.ModelProvider)                           | Model contracts (`IPaddleOcrModelProvider` / `PaddleOcrModelBundle`), usually referenced transitively |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny`       | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny)             | PP-OCRv6 tiny DET+REC+dictionary; `ChineseV6TinyModels.Default` includes CLS                          |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Small`      | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Small.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Small)           | PP-OCRv6 small; `ChineseV6SmallModels.Default`                                                        |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium`     | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium)         | PP-OCRv6 medium; `ChineseV6MediumModels.Default`                                                      |
| `Sdcb.SimdPaddleOCR.Models.TextLineOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TextLineOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TextLineOrientation) | PP-LCNet text-line orientation CLS, transitively referenced by the three Chinese model packages       |
| `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentOrientation) | Page orientation, PP-LCNet_x1_0_doc_ori ([SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models)) |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV3` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV3.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV3) | Layout analysis, PP-DocLayoutV3 |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV4` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV4.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV4) | Layout analysis, PP-DocLayoutV4 (quadrilateral regions, page deformation) |
| `Sdcb.SimdPaddleOCR.Models.TableClassification` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableClassification.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableClassification) | Table classification, PP-LCNet_x1_0_table_cls |
| `Sdcb.SimdPaddleOCR.Models.TableStructure` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableStructure.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableStructure) | Table structure, SLANet_plus |
| `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping) | Document unwarping, UVDoc |
| `Sdcb.SimdPaddleOCR.Models.SealDetection` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.SealDetection.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.SealDetection) | Seal text detection, PP-OCRv4_mobile_seal_det |
| `Sdcb.SimdPaddleOCR.Models.KoreanV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.KoreanV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.KoreanV5) | PP-OCRv5 Korean recognition |
| `Sdcb.SimdPaddleOCR.Models.EastSlavicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EastSlavicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EastSlavicV5) | PP-OCRv5 East Slavic recognition |
| `Sdcb.SimdPaddleOCR.Models.CyrillicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.CyrillicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.CyrillicV5) | PP-OCRv5 Cyrillic recognition |
| `Sdcb.SimdPaddleOCR.Models.ArabicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ArabicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ArabicV5) | PP-OCRv5 Arabic-script recognition |
| `Sdcb.SimdPaddleOCR.Models.ThaiV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ThaiV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ThaiV5) | PP-OCRv5 Thai recognition |
| `Sdcb.SimdPaddleOCR.Models.GreekV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.GreekV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.GreekV5) | PP-OCRv5 Greek recognition |
| `Sdcb.SimdPaddleOCR.Models.DevanagariV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DevanagariV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DevanagariV5) | PP-OCRv5 Devanagari recognition |
| `Sdcb.SimdPaddleOCR.Models.TamilV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TamilV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TamilV5) | PP-OCRv5 Tamil recognition |
| `Sdcb.SimdPaddleOCR.Models.TeluguV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TeluguV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TeluguV5) | PP-OCRv5 Telugu recognition |
| `Sdcb.SimdPaddleOCR.Models.LatinV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.LatinV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.LatinV5) | PP-OCRv5 Latin-script recognition |
| `Sdcb.SimdPaddleOCR.Models.EnglishV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EnglishV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EnglishV5) | PP-OCRv5 English recognition |

Each `IPaddleOcrModelProvider` exposes `Name`, `Kind`, `Format`, language and version metadata, plus `OpenRead()` / `OpenReadAsync()`. A full OCR set is a `PaddleOcrModelBundle` (DET, REC, dictionary, and optional CLS). The current language code is `zh`. The 3.0 preview packages (layout, tables, unwarping, seals, PP-OCRv5 languages) do not implement `IPaddleOcrModelProvider`; they expose `Stream` entry points such as `OpenRead()`, see [3.0 document understanding and multilingual recognition](#30-document-understanding-and-multilingual-recognition-preview). Individual models can also be consumed by other inference implementations, for example `ChineseV6TinyModel.Detection.OpenReadAsync()`. `PaddleOcrDetector`, `PaddleOcrClassifier`, `PaddleOcrRecognizer`, `PaddleOcrDocumentOrientationClassifier`, and `PaddleOcrAll` all accept Stream load entry points; after parsing they do not keep the full raw ONNX bytes.

## Local models

The core does not download models. To use local DET, CLS, REC, and dictionary files:

```csharp
using Sdcb.SimdPaddleOCR;

using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(
    detectionPath: "models/det.onnx",
    classificationPath: "models/cls.onnx",
    recognitionPath: "models/rec.onnx",
    dictionaryPath: "models/ppocr_keys.txt");
```

Do not mix the two parallelism knobs in `PaddleOcrOptions`: `DetIntraOpThreads` is in-graph convolution threads for detection
(one session, default cap 8); `LineWorkerCount` is the number of CLS/REC worker lanes
(one session per lane, an upper bound, actually `min(requested, ProcessorCount)`; `0` means
`min(ProcessorCount, 4)`). Detection thresholds, min box side, orientation classification,
dynamic recognition width, and session cache limits live in the same options object.

## GPU backends

The default is `OcrBackend.Auto`: use a capable GPU when one is present, stay on CPU otherwise — no code changes needed. To pin a backend, the detection / orientation / recognition models can each be set independently:

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new PaddleOcrDetectorOptions   { Backend = OcrBackend.Vulkan },
    Recognizer = new PaddleOcrRecognizerOptions { Backend = OcrBackend.Vulkan },
    Classifier = new PaddleOcrClassifierOptions { Backend = OcrBackend.Vulkan },
});
```

Vulkan loads the system loader directly; Metal covers macOS arm64. Pass `OcrBackend.Cpu` to stay off the GPU entirely. GPU backends are only compiled in the `net10.0` target.

### CPU thread budgets in GPU mode

GPU OCR still runs the perspective crop, resize/normalize, and the vocabulary projection and ArgMax of the recognition results on the CPU.
`PreprocessWorkerCount` and `GpuCtcIntraOpThreads` control the thread counts of these stages respectively:

```csharp
var options = new PaddleOcrOptions
{
    Detector = new() { Backend = OcrBackend.Vulkan },
    Classifier = new() { Backend = OcrBackend.Vulkan },
    Recognizer = new() { Backend = OcrBackend.Vulkan },
    GpuCtcIntraOpThreads = 4,
    PreprocessWorkerCount = 6
};
using var ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default, options);
```

Both default to `0`, preserving the original automatic budgets; explicit values allow `1..16` and are capped by the logical processor count.
`GpuCtcIntraOpThreads` does not limit pure-CPU inference or the CPU graph operator budgets after a GPU failure.
`PreprocessWorkerCount` also limits the perspective crop in CPU mode, but does not change detector preprocessing or graph operator budgets.

Multiple images can share one instance, with image concurrency limited on the caller's side, e.g. `ParallelOptions.MaxDegreeOfParallelism = 2`.
Image concurrency and the per-line `LineWorkerCount` are separate dimensions. Lowering the per-call thread count may reduce process CPU usage, but may also reduce throughput or increase per-image latency;
compare after warmup with the same models, image sizes, and orientation-classification options, measuring batch throughput and per-image latency separately. The `4/6` above is a testable starting point, not an optimal parameter set for every device.

## Per-character boxes

Pass `returnCtcAlignment: true` to `Run` and each line carries `CtcSpans`; `EstimateCharacterBoxes()` then returns a per-character quad:

```csharp
PaddleOcrResult result = ocr.Run(bgr, width, height, returnCtcAlignment: true);
foreach (PaddleOcrLine line in result.Lines)
    foreach (PaddleOcrCharacterBox ch in line.EstimateCharacterBoxes())
        Console.WriteLine($"{ch.Text} @ ({ch.X1:F0},{ch.Y1:F0})");
```

Character boxes are estimated from CTC alignment (gaps are split at the midpoint), good enough for per-character overlays and redaction. The default is `false`, so you pay nothing unless you ask for it.

## Page orientation (0°/90°/180°/270°)

When a scan or photo is turned by 90°/180°/270°, detect the orientation and turn the page upright before OCR. The orientation model (PP-LCNet_x1_0_doc_ori) lives in the separate [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) repository and ships as the `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` package, which only hands out the model `Stream`:

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentOrientation;

using var orientation = new PaddleOcrDocumentOrientationClassifier(DocumentOrientationModel.OpenRead());
PaddleOcrDocumentOrientationResult o = orientation.Classify(bgr, width, height);   // o.OrientationDegrees: how far the page is turned clockwise

(int w, int h) = PaddleOcrDocumentRotation.RotatedSize(width, height, o.OrientationDegrees);
byte[] upright = new byte[w * h * 3];
PaddleOcrDocumentRotation.Rotate(bgr, width, height, 0, ImagePixelFormat.Bgr24, o.OrientationDegrees, upright);
PaddleOcrResult result = ocr.Run(upright, w, h);

// map back to source-image coordinates if needed (text, scores and CTC alignment are kept)
PaddleOcrLine[] lines = [.. result.Lines.Select(l => PaddleOcrDocumentRotation.ToSource(l, width, height, o.OrientationDegrees))];
```

It is a separate step, not part of `PaddleOcrAll`; a 500×500 image takes about 3 ms on the CPU. Thanks to [@hnlyf168](https://github.com/hnlyf168) for the implementation in [#32](https://github.com/sdcb/SimdPaddleOCR/pull/32).
## 3.0 document understanding and multilingual recognition (preview)

3.0 adds six model families. All of them load PaddlePaddle's official ONNX exports **as they are** (no onnxsim, no pinned input shapes); the model packages live in [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models). Like page orientation, they are standalone entry points and not part of `PaddleOcrAll`. Every entry point takes interleaved pixels (default `Bgr24`, `stride = 0` for tightly packed rows), is thread-safe, and takes a `Backend` in its options.

| Capability | Entry point | Model package | Upstream model | Issue |
|---|---|---|---|---|
| Layout analysis (25 region classes + reading order) | `PaddleOcrLayoutDetector` | `Sdcb.SimdPaddleOCR.Models.DocLayoutV3` (124.5 MB) or `Sdcb.SimdPaddleOCR.Models.DocLayoutV4` (130.5 MB) | `PP-DocLayoutV3` / `PP-DocLayoutV4` | [#43](https://github.com/sdcb/SimdPaddleOCR/issues/43) |
| Multilingual text-line recognition | `PaddleOcrRecognizer` | `Sdcb.SimdPaddleOCR.Models.*V5` (table below) | `*_PP-OCRv5_mobile_rec` | [#44](https://github.com/sdcb/SimdPaddleOCR/issues/44) |
| Table classification (wired / wireless) | `PaddleOcrTableClassifier` | `Sdcb.SimdPaddleOCR.Models.TableClassification` (6.5 MB) | `PP-LCNet_x1_0_table_cls` | [#45](https://github.com/sdcb/SimdPaddleOCR/issues/45) |
| Table structure (HTML + cell boxes) | `PaddleOcrTableStructureRecognizer` + `PaddleOcrTableRecognition.Merge` | `Sdcb.SimdPaddleOCR.Models.TableStructure` (7.4 MB) | `SLANet_plus` | [#46](https://github.com/sdcb/SimdPaddleOCR/issues/46) |
| Document unwarping | `PaddleOcrDocumentUnwarper` | `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping` (30.2 MB) | `UVDoc` | [#47](https://github.com/sdcb/SimdPaddleOCR/issues/47) |
| Seal (stamp) text detection and recognition | `PaddleOcrSealDetector` + `PaddleOcrSealRecognizer` | `Sdcb.SimdPaddleOCR.Models.SealDetection` (4.5 MB) | `PP-OCRv4_mobile_seal_det` (exported with paddle2onnx) | [#48](https://github.com/sdcb/SimdPaddleOCR/issues/48) |

Pre- and post-processing are ported from PaddleX 3.7 (3.8 for PP-DocLayoutV4) and checked against PaddleX's own output (`test/assets/v3/goldens/`).

### Layout analysis

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV3;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead());
foreach (PaddleOcrLayoutRegion r in layout.Detect(bgr, width, height))
    Console.WriteLine($"{r.Order?.ToString() ?? "-"} {r.Label} {r.Score:F2} [{r.X1},{r.Y1},{r.X2},{r.Y2}]");
// r.Polygon: outline from the region mask; r.Order: 1-based reading order (null for titles, tables, images, headers, footers, ...)
```

The page is resized to 800×800 without keeping the aspect ratio. Layout keeps about 1 GB resident; about 600 ms per page on a 5800X CPU and 53 ms on an RTX 3080 Ti (Vulkan).

PP-DocLayoutV4 uses the same entry point and the same 25 classes; the model kind is recognized from its outputs. It predicts a quadrilateral per region (`r.Polygon` holds the 4 corners, not clamped to the image) and decodes the reading order from pairwise relations. `Analyze` also returns its page deformation estimate (roll, shear, keystone). `PaddleOcrLayoutRectifier` uses it to cut out and straighten each region, as PaddleOCR-VL does before recognition (PaddleX 3.8 `page_rectify` + `CropByBoxes`):

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead());
PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
// page.Regions: as Detect returns them; page.Deformation: RollDegrees, QuadrantConfidence, ShearDegrees, KeystoneX / KeystoneY

var rectifier = new PaddleOcrLayoutRectifier(page.Deformation, width, height);
foreach (PaddleOcrLayoutRegion r in page.Regions)
{
    PaddleOcrImage crop = rectifier.Crop(bgr, 0, r); // BGR24, white outside the region's quad
    // run recognition, table structure, ... on crop.Pixels (crop.Width x crop.Height)
}
```

The correction is planned once per page (`rectifier.Kind`). When the deformation is unsure (quadrant confidence below 0.9) or negligible (residual roll, shear and keystone all below 2°), regions are cropped as they are. When the page is only a quarter turn off, each crop is rotated losslessly. Otherwise every region is resampled through one page homography, framed by its own outline, keeping its pixel count. Resampling and masking are ported from OpenCV 4.10's fixed-point code: given the same pixels, the crops match PaddleX byte for byte. V3 has no deformation output, so `page.Deformation` is null and `PaddleOcrLayoutRectifier` falls back to plain crops along the outline.

On the same machine V4 is faster than V3: about 540 ms per page on the 5800X CPU (V3: about 600 ms) and 42 ms on the RTX 3080 Ti (Vulkan; V3: about 49 ms).

### Tables (classify → structure → merge with OCR)

```csharp
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.Models.TableStructure;

using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default);
using var tableCls = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead());
using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());

// table: a table crop (find the table regions with layout analysis first)
PaddleOcrTableClassification kind = tableCls.Classify(table, tw, th);          // Wired / Wireless
PaddleOcrTableStructure s = structure.Recognize(table, tw, th);                // HTML structure tokens + cell boxes
string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(table, tw, th).Lines);    // complete HTML table
```

`Merge` follows PaddleX: each OCR line goes to the cell with the highest IoU. SLANet's autoregressive decoder (an ONNX `Loop`) runs natively inside the engine on CPU, Vulkan and Metal.

### Document unwarping

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentUnwarping;

using var unwarper = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead());
byte[] flat = unwarper.Unwarp(photo, width, height);   // same size and pixel format (Bgr24 by default)
PaddleOcrResult result = ocr.Run(flat, width, height);
```

Runs at full resolution, up to 16M pixels by default (`PaddleOcrDocumentUnwarperOptions.MaxImagePixels`). For phone photos of documents: orientation → unwarping → OCR.

### Seal text

```csharp
using Sdcb.SimdPaddleOCR.Models.SealDetection;

using PaddleOcrModelSet models = PaddleOcrModelSet.Load(ChineseV6MediumModels.Default);
using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span);
using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
var seal = new PaddleOcrSealRecognizer(detector, recognizer);       // borrows both, does not dispose them
foreach (PaddleOcrSealLine line in seal.Run(bgr, width, height))
    Console.WriteLine($"{line.Text} ({line.Score:F2})");
```

Detection returns polygons; curved text is unrolled segment by segment into a horizontal strip (as PaddleX's `AutoRectifier` does) and then recognized. `detector.Detect` and `PaddleOcrSealDetector.Rectify` are available separately.

### Multilingual recognition (PP-OCRv5)

PP-OCRv6 reads Chinese, English, Japanese (not in tiny) and dozens of Latin-script languages, but not Korean, Russian, Arabic and others. The v5 language packages ship the recognition model and dictionary only; use them for single lines, or pair them with a v6 detector for whole pages:

```csharp
using Sdcb.SimdPaddleOCR.Models.ArabicV5;
using Sdcb.SimdPaddleOCR.Models.KoreanV5;

using var korean = new PaddleOcrRecognizer(KoreanV5Model.OpenRead(), KoreanV5Model.OpenDictionary());
Console.WriteLine(korean.Recognize(lineImage, lw, lh).Text);

// Arabic: the dictionary has right-to-left letters, so the default Bidi = Auto returns logical order (as PaddleX does)
using var arabic = new PaddleOcrRecognizer(ArabicV5Model.OpenRead(), ArabicV5Model.OpenDictionary());
Console.WriteLine(arabic.Recognize(lineImage, lw, lh).Text);   // arabic.ReordersRightToLeft == true

// Whole page: v6 tiny detection + text-line orientation + Korean recognition
using PaddleOcrAll ko = PaddleOcrAll.Load(
    ChineseV6TinyModel.Detection.OpenRead(), TextLineOrientationModel.Provider.OpenRead(),
    KoreanV5Model.OpenRead(), KoreanV5Model.OpenDictionary());
```

`PaddleOcrRecognizerOptions.Bidi` can be `None` (keep the model's visual order) or `VisualToLogical` (always reorder); `CtcSpans` stay in visual order.

| Languages | Package | Class | Output classes (incl. blank and space) |
|---|---|---|---:|
| Korean, English | `Sdcb.SimdPaddleOCR.Models.KoreanV5` | `KoreanV5Model` | 11947 |
| Russian, Belarusian, Ukrainian, English | `Sdcb.SimdPaddleOCR.Models.EastSlavicV5` | `EastSlavicV5Model` | 519 |
| Cyrillic scripts (Kazakh, Serbian, Bulgarian, Mongolian, ...) | `Sdcb.SimdPaddleOCR.Models.CyrillicV5` | `CyrillicV5Model` | 852 |
| Arabic, Persian, Uyghur, Urdu, Pashto, ... (right to left) | `Sdcb.SimdPaddleOCR.Models.ArabicV5` | `ArabicV5Model` | 749 |
| Thai, English | `Sdcb.SimdPaddleOCR.Models.ThaiV5` | `ThaiV5Model` | 526 |
| Greek, English | `Sdcb.SimdPaddleOCR.Models.GreekV5` | `GreekV5Model` | 356 |
| Hindi, Marathi, Nepali, ... (Devanagari) | `Sdcb.SimdPaddleOCR.Models.DevanagariV5` | `DevanagariV5Model` | 570 |
| Tamil | `Sdcb.SimdPaddleOCR.Models.TamilV5` | `TamilV5Model` | 515 |
| Telugu | `Sdcb.SimdPaddleOCR.Models.TeluguV5` | `TeluguV5Model` | 542 |
| About 46 Latin-script languages | `Sdcb.SimdPaddleOCR.Models.LatinV5` | `LatinV5Model` | 838 |
| English | `Sdcb.SimdPaddleOCR.Models.EnglishV5` | `EnglishV5Model` | 438 |

Each package also has `OpenInferenceConfig()` (the official `inference.yml`, verbatim) and `ReadDictionary()`.

### Backends

| Model | CPU (x64 AVX-512 / AVX2 / SSE4.2, ARM64 NEON) | Vulkan | Metal | WebAssembly |
|---|---|---|---|---|
| Layout analysis | ✅ | ✅ | ✅ | ✅ (about 1.5 s per page, 0.8 GB managed heap) |
| Multilingual recognition | ✅ | ✅ | ✅ | ✅ |
| Table classification / structure | ✅ | ✅ | ✅ | ✅ |
| Document unwarping | ✅ | ✅ | ✅ | ✅ |
| Seal detection | ✅ | ✅ | ✅ | ✅ |

Everything runs natively on the GPU with no CPU fallback; the `netstandard2.0` build is CPU only. The GPU plans for seal detection, unwarping, layout and table structure use fp32 storage for the whole graph (large seal activations, exact GridSample coordinates and runtime indices), so on integrated GPUs they gain less over the CPU. CI smoke-tests tables, multilingual recognition, seals and unwarping on the CPU on 7 platforms, layout on win-x64 / linux-x64, and compares Metal with CPU for every model on M1. Snapdragon 8 Gen 3 (Android) uses the same ARM64 NEON kernels as RK3399 / M1 CPU and the same Vulkan backend; it is **best-effort supported and not measured**.

## Examples

All four samples share `examples/sample.jpg`. Each sample decodes the image into interleaved pixels (BGR / RGB / BGRA / RGBA are all accepted):

- `examples/SimdCodecs.AspNetCore`: ASP.NET Core + SimdCodecs (pure managed decode to BGR24 in one call, EXIF orientation applied), upload UI (with rotation testing and automatic upright preview) and `POST /api/ocr` (plus standalone `orientation` / `detect` / `classify` / `recognize`) JSON APIs.
- `examples/SkiaSharp.Avalonia`: Avalonia desktop sample, SkiaSharp decode.
- `examples/OpenCvSharp5.Wpf`: WPF sample, OpenCvSharp5 decode.
- `examples/SystemDrawing.WinForms`: dual-target WinForms sample for .NET 10 Windows / .NET Framework 4.8, using `Bitmap`/`LockBits`; install the .NET Framework 4.8 Developer Pack before running `net48`, and set the project platform to x64.

```powershell
dotnet run --project examples/SimdCodecs.AspNetCore
dotnet run --project examples/OpenCvSharp5.Wpf -- path/to/image.jpg
dotnet run --project examples/SkiaSharp.Avalonia -- path/to/image.jpg
dotnet run --project examples/SystemDrawing.WinForms --framework net10.0-windows
```

Open the web sample in a browser to upload; the full OCR API is `POST /api/ocr` (`multipart/form-data` fields `file`, `model`, `characters`, `documentOrientation`), alongside standalone stage endpoints `POST /api/ocr/orientation`, `/api/ocr/detect`, `/api/ocr/classify`, and `/api/ocr/recognize`, docs at `/scalar`.

### Docker

Multi-arch (`linux/amd64` and `linux/arm64`) images are published via .NET 10 SDK `PublishContainer` with zero native dependencies:

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

Open `http://localhost:8080` for the web UI, `/scalar` for interactive OpenAPI docs, and `/health` for health checks. See [`docs/docker.md`](docs/docker.md) for environment variables (model preloading, API key auth, upload/pixel limits) and API examples.

`Sdcb.SimdPaddleOCR` also ships 11 LINQPad scripts. `simdcodecs` / `document-orientation` / `skiasharp` / `opencvsharp5` / `bitmap` download a sample image, run the tiny model (including a whole-page 0°/90°/180°/270° document orientation sample) and print text; `layout-v3` / `layout-v4` / `table` / `unwarp` / `seal` / `multilingual` show the 3.0 models (`layout-v4` includes the region correction from the page deformation). `bitmap` runs on both LINQPad 5 / .NET Framework 4.8 and .NET 10. The package is tagged `linqpad-samples`, so the free edition can use them.

## FAQ

### Why is OCR recognition much slower while debugging?

The debugger can disable JIT optimization when modules load. This prevents the runtime from optimizing OCR's compute-intensive code, making recognition significantly slower.

Clear this option, then restart the debugging session:

- Visual Studio: `Tools > Options > Debugging > General` > clear `Suppress JIT optimization on module load (Managed only)`.
- Rider: `Build, Execution, Deployment > Debugger > JIT` > clear `Disable JIT optimization on module load`.
- VS Code: open `Settings (JSON)` and add `"csharp.debug.suppressJITOptimizations": false`.

### Why is Native AOT much slower than JIT?

When publishing Native AOT on x64, the executable project **must** set:

```xml
<IlcInstructionSet>avx2</IlcInstructionSet>
```

Without it, ILC targets the SSE2 / 128-bit `Vector<T>` baseline, `Avx2.IsSupported` is folded to `false`, the AVX2 kernels are stripped, and inference is much slower. Do not set this on CPUs without AVX2. ARM64 AOT already includes NEON / `AdvSimd` in the baseline, so you usually do not need `IlcInstructionSet`.

### Why isn't the GPU being used?

`Auto` picks by device capability: devices without cooperative matrix / subgroup support, or device types that measure slower than CPU, stay on CPU. To force GPU, pass `OcrBackend.Vulkan` / `OcrBackend.Metal` explicitly. GPU backends are only compiled for `net10.0`; `netstandard2.0` is CPU only.

### GPU (Vulkan/Metal) falls back to CPU with `BuildPlan failed at node 256 op=Transpose` on the medium model?

Check if you are loading an unoptimized third-party ONNX model (such as a raw paddle2onnx export without graph cleanup).

- **Cause**: SimdPaddleOCR's GPU scheduler uses a fused compute kernel (`attn`) for the SVTR recognition model's multi-head self-attention. This fusion relies on a normalized graph topology. If you load an unoptimized ONNX model containing redundant nodes (e.g. uncollapsed `Identity` nodes or dynamic `Shape`/`Reshape` chains), the graph planner may fail to match the attention fusion pattern. The un-fused 5-D Transpose is then emitted as a standalone operator, which throws `NotSupportedException` because standalone GPU transposition only supports channel-aligned layouts, causing the engine to fall back to CPU.
- **Solution**: Use the official model NuGet packages (such as `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium`) or the optimized ONNX models distributed with this repository.

## Support

|                     | Notes                                                                                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Target frameworks   | Core `net10.0;netstandard2.0`; `ModelProvider` and all model packages are `netstandard2.0`                                                                               |
| Recommended runtime | .NET 10: full x86 SIMD and NativeAOT (`IsAotCompatible`)                                                                                                                 |
| Compatible runtime  | `netstandard2.0` can run on .NET Framework 4.8 and similar; AVX / AVX-512 / VNNI sources are excluded at compile time, falling back to `System.Numerics.Vector` / scalar |
| CI architectures    | Windows x64 / x86 / ARM64, Linux x64 / ARM64, macOS x64 / ARM64                                                                                                          |
| SIMD                | .NET 10 dispatches AVX-512 / VNNI → AVX2 → AdvSimd (ARM64 NEON) → PackedSimd (WASM SIMD128) → `Vector<float>` → scalar at runtime                                       |
| Input               | Interleaved pixels (BGR24 by default; RGB24 / BGRA32 / RGBA32 also accepted); no image path, file, or image-library API                                                  |
| Device              | CPU by default; `net10.0` also has optional GPU backends (`OcrBackend`): Vulkan loading the system loader directly (`vulkan-1.dll` on Windows, `libvulkan.so.1` on Linux, `libvulkan.so` on Android), Metal via the macOS system framework; `netstandard2.0` is CPU only |
| Android             | Currently run through the dev host `test/Sdcb.SimdPaddleOCR.AndroidBench` (`net10.0-android`, references the `net10.0` library, driven over adb) on a Snapdragon 8 Gen 3, CPU and Vulkan; see [`docs/perf/8gen3-adreno750.md`](docs/perf/8gen3-adreno750.md). Desktop Vulkan routing and shaders are unchanged |
| WebAssembly         | Benchmarked via dev host `test/Sdcb.SimdPaddleOCR.WasmBench` (`net10.0` `browser-wasm` multi-threaded Web Workers + SharedArrayBuffer) running pure CPU inference across tiny / small / medium models; see [`docs/perf/wasm-5800x.md`](docs/perf/wasm-5800x.md) |
| Raw exports         | Loads raw paddle2onnx / official PaddlePaddle ONNX exports directly ([#51](https://github.com/sdcb/SimdPaddleOCR/issues/51)): constant folding, shape inference and opset normalisation happen when the engine loads the graph, with no onnxsim and no pinned input shapes. Verified: PP-OCRv6 tiny / small / medium det / rec, `PP-LCNet_x0_25_textline_ori`, `PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x1_0_table_cls`, the 11 `*_PP-OCRv5_mobile_rec`, `PP-OCRv4_mobile_seal_det`, `UVDoc`, `SLANet_plus`, `PP-DocLayoutV3`, `PP-DocLayoutV4` |
| 3.0 models          | Layout / tables / unwarping / seals / multilingual run natively on CPU (x64, ARM64, WASM), Vulkan and Metal; see [Backends](#backends). Snapdragon 8 Gen 3: best-effort supported, not measured |
| NativeAOT           | Keep the core assembly and the model assemblies you use when publishing trimmed                                                                                          |

## License and third-party components

Source code and documentation written in this repository are released under [Apache License 2.0](LICENSE).
Apache-2.0 includes an explicit patent grant, which is a better fit for a public library and NuGet packages.

Model assets and third-party code are not relicensed by this project:

- PP-OCRv6 DET/REC, TextLineOrientation CLS, and dictionaries come from the PaddleOCR ecosystem and are marked
  Apache-2.0 in their source materials; keep origin and license notices when publishing model packages.
- The 3.0 model packages (PP-DocLayoutV3, PP-DocLayoutV4, PP-LCNet_x1_0_table_cls, SLANet_plus, UVDoc, PP-OCRv4_mobile_seal_det, the PP-OCRv5 language recognition models and dictionaries) also come from PaddlePaddle and are marked Apache-2.0; their pre- and post-processing is ported from PaddleX (Apache-2.0).
- Sample dependencies follow their upstream licenses.

Full third-party attribution is in
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md). PaddleOCR, PP-OCR, and related names belong to their
respective owners. This project is not official and does not imply endorsement.

## Performance

Pure C# GPU backends (Vulkan / Metal) and cross-platform CPU benchmarks (`dataset/` 100 images, `medium` end-to-end vs same-machine CPU):

| Device                            | Backend                     | `medium` median | vs same-machine CPU |
| --------------------------------- | --------------------------- | --------------: | ------------------: |
| RTX 3080 Ti (5800X)               | Vulkan (cooperative matrix) |      **41.6 ms** |           **11.9×** |
| Intel Arc B580 (5950X)            | Vulkan (cooperative matrix) |      **52.8 ms** |            **9.1×** |
| AMD Radeon 880M (AI9 H365)        | Vulkan (cooperative matrix) |     **121.7 ms** |            **5.9×** |
| Snapdragon 8 Gen 3 / Adreno 750   | Vulkan (no coop matrix)     |     **812.0 ms** |            **3.5×** |
| Intel UHD 770 iGPU                | Vulkan (no coop matrix)     | Slower than CPU; `Auto` stays on CPU | — |

Under WebAssembly (`browser-wasm`, multi-threaded + LLVM AOT + WASM SIMD128 `PackedSimd` kernels), `tiny` runs at a **97.6 ms/image** median on a Ryzen 7 5800X, about 2.2× the same machine's desktop native.

> Compared to `v2.0.0` (same-machine ABBA runs): CPU `small` is **22–42% faster** on every platform, `tiny` / `medium` 0.98–1.26×; WebAssembly is **26–61% faster** (`tiny` 116.7 → 92.9 ms); MX150 Vulkan is **2.6–4.2× faster**; desktop Vulkan `medium` is 7–10% faster with a lower peak working set (RTX 3080 Ti `medium` 1000 → 915 MB). Radeon 880M Vulkan `tiny` / `small` are still 3–6% slower, and macOS Metal is at 0.80–0.95× of `v2.0.0` (0.50–0.72× before the fix) with similar memory; see [`apple-m1-metal.md`](docs/perf/apple-m1-metal.md).
>
> Before vs after 3.0 (`709710b → main`, 2026-12-01, same-machine ABBA on every platform): CPU (AVX2 / AVX-512 / SSE4.2 / NEON / WASM) and Vulkan are unchanged, with identical output; macOS Metal `tiny` / `small` may be about 5% slower, still being investigated. See [`docs/perf.md`](docs/perf.md).
>
> Accuracy (the dataset's official `evaluate.py`, 1036 lines): `tiny` 753, `small` **954**, `medium` **1014** exact lines. `small` / `medium` now default to `UnclipRatio` 1.6 (`tiny` keeps the upstream 1.4): 20 / 16 more exact lines than 1.4, and faster. CPU output is identical across AVX2 / AVX-512 / SSE4.2 / NEON / WASM.

Latency and memory of the 3.0 models (layout, tables, unwarping, seals, multilingual) on every platform are in [the 3.0 summary of `docs/perf.md`](docs/perf.md#30-新模型): for example layout analysis takes 53 ms per page on an RTX 3080 Ti (CPU 607 ms), 333 ms on M1 Metal and 1.5 s in WebAssembly; x64 CPU is 1.0–1.56× of ONNX Runtime on the same machine.

Full per-device benchmarks, accuracy tables, and reproduction commands are indexed in [`docs/perf.md`](docs/perf.md) (all per-machine reports live under `docs/perf/`).

## Reproducing performance

The [GitHub Actions `test` workflow](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml)
runs unit tests and benches tiny / small / medium on Windows / Linux / macOS across architectures
(including disabling AVX-512 / AVX2 / AVX / all hardware acceleration, and the `netstandard2.0` build). Summary output goes to the job summary and the `perf-report` artifact.

## WeChat group

![](https://io.starworks.cc:88/cv-public/2026/ocr-wxg-qr.png?1110)

If the WeChat QR code has expired, join the QQ group [C#/.NET Computer Vision 579060605](https://qm.qq.com/q/bPw5jAK4qk).
