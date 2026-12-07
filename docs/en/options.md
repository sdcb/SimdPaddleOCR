# Model loading, options and GPU

[中文](../cn/options.md) | **English**

## Model packages and local models

Model packages load from embedded assembly resources. They are not extracted or written to temp files.

The PP-OCRv6 model packages implement `IPaddleOcrModelProvider`, which exposes `Name`, `Kind`, `Format`, language and version metadata, plus `OpenRead()` / `OpenReadAsync()`. A full OCR set is a `PaddleOcrModelBundle` (DET, REC, dictionary, and optional CLS), such as `ChineseV6TinyModels.Default`. Individual models can also be consumed by other inference implementations, for example `ChineseV6TinyModel.Detection.OpenReadAsync()`.

The document-understanding and multilingual packages (in the [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) repository) do not implement `IPaddleOcrModelProvider`; they expose `Stream` entry points such as `OpenRead()`.

`PaddleOcrDetector`, `PaddleOcrClassifier`, `PaddleOcrRecognizer`, `PaddleOcrDocumentOrientationClassifier`, and `PaddleOcrAll` all accept Streams; after parsing they do not keep the full raw ONNX bytes.

The core does not download models. To use local DET, CLS, REC, and dictionary files:

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(
    detectionPath: "models/det.onnx",
    classificationPath: "models/cls.onnx",
    recognitionPath: "models/rec.onnx",
    dictionaryPath: "models/ppocr_keys.txt");
```

## PaddleOcrOptions

Do not mix up the two parallelism settings:

- `DetIntraOpThreads` is the in-graph convolution thread count for detection (one session, default cap 8).
- `LineWorkerCount` is the number of CLS/REC worker lanes (one session per lane). It is an upper bound, actually `min(requested, ProcessorCount)`; `0` means `min(ProcessorCount, 4)`.

Detection thresholds, min box side, orientation classification, dynamic recognition width, and session cache limits live in the same options object.

## GPU backends

The default is `OcrBackend.Auto`: use a capable GPU when one is present and stay on the CPU otherwise, with no code changes. To pin a backend, the detection, orientation and recognition models can each be set:

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new PaddleOcrDetectorOptions   { Backend = OcrBackend.Vulkan },
    Recognizer = new PaddleOcrRecognizerOptions { Backend = OcrBackend.Vulkan },
    Classifier = new PaddleOcrClassifierOptions { Backend = OcrBackend.Vulkan },
});
```

Vulkan loads the system loader directly; Metal covers macOS arm64. Pass `OcrBackend.Cpu` to stay off the GPU entirely. GPU backends are only compiled in the `net10.0` target. The document-understanding and multilingual entry points take a `Backend` in their own options too.

### CPU thread budgets in GPU mode

GPU OCR still runs the perspective crop, resize/normalize, and the vocabulary projection and ArgMax of the recognition results on the CPU. `PreprocessWorkerCount` and `GpuCtcIntraOpThreads` set the thread counts of these stages:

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

- Both default to `0`, the automatic budget; explicit values allow `1..16` and are capped by the logical processor count.
- `GpuCtcIntraOpThreads` does not limit pure-CPU inference or the CPU graph operator budget after a GPU failure.
- `PreprocessWorkerCount` also limits the perspective crop in CPU mode, but does not change detector preprocessing or graph operator budgets.

Multiple images can share one instance, with image concurrency limited by the caller, e.g. `ParallelOptions.MaxDegreeOfParallelism = 2`. Image concurrency and the per-line `LineWorkerCount` are separate dimensions. Fewer threads per call may lower process CPU usage, but may also lower throughput or raise per-image latency; compare after warmup with the same models, image sizes and orientation options, measuring batch throughput and per-image latency separately. The `4/6` above is a starting point for testing, not the best setting for every device.

## Per-character boxes

Pass `returnCtcAlignment: true` to `Run` and each line carries `CtcSpans`; `EstimateCharacterBoxes()` then returns a quad per character:

```csharp
PaddleOcrResult result = ocr.Run(bgr, width, height, returnCtcAlignment: true);
foreach (PaddleOcrLine line in result.Lines)
    foreach (PaddleOcrCharacterBox ch in line.EstimateCharacterBoxes())
        Console.WriteLine($"{ch.Text} @ ({ch.X1:F0},{ch.Y1:F0})");
```

Character boxes are estimated from the CTC alignment (gaps are split at the midpoint), good enough for per-character overlays and redaction. The default is `false`, so you pay nothing unless you ask for it.
