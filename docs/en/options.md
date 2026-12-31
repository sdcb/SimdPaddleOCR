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

`Backend` is the requested setting. `ocr.Detector.EffectiveBackend`, `ocr.Classifier?.EffectiveBackend` and `ocr.Recognizer.EffectiveBackend` report the selected backend before first use, then the backend of the last session returned by that stage. Device loss can temporarily report `Cpu` before recovery to `Vulkan`. With concurrent calls this is not a per-request trace.

CPU fallback is enabled by default. To require Vulkan, set `Backend = OcrBackend.Vulkan with { AllowCpuFallback = false }` on each enabled stage. The same immutable configuration can be shared across stages. Construction or loading throws `PlatformNotSupportedException` if the probe fails. Graphs compile lazily, so warm-up or inference propagates runtime GPU errors. `Metal` and `Auto` support the same option; strict `Auto` must select a GPU. Vulkan staging in system memory still counts as GPU execution.

**Planned 3.1 breaking change:** `OcrBackend` is now a record rather than an enum. Assignments like `Backend = OcrBackend.Vulkan` still work, but rebuild existing applications. `EffectiveBackend` returns `OcrBackend` directly. Use `ocr.Recognizer.EffectiveBackend is VulkanBackend` because record equality also compares settings. Switch on `AutoBackend`, `CpuBackend`, `VulkanBackend` or `MetalBackend`. For attribute arguments or configuration binding, map strings to presets instead of using enum constants. The sample server still accepts the same `OCR:Backend` names.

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

### Threads of a standalone recognizer

`PaddleOcrRecognizerOptions.IntraOpThreads` sets the CPU operator threads per call of a `PaddleOcrRecognizer` used on its own. `0` (default) uses every logical processor up to 8; explicit values allow `1..16`. With `1` the graph runs on the calling thread, so the caller decides how many lines run at once and at which thread priority:

```csharp
using var recognizer = new PaddleOcrRecognizer(model, dictionary, new PaddleOcrRecognizerOptions
{
    Backend = OcrBackend.Cpu,
    IntraOpThreads = 1
});
```

`PaddleOcrAll` ignores this option and splits the cores over its line workers (`LineWorkerCount`).

## Character white list / black list

When you know which characters can appear (order numbers, amounts, phone numbers, plates, serial numbers), restrict the output to them. The v6 dictionary is large and look-alike characters get confused (口 / O / 0, 丨 / l / 1 / I, full-width and half-width punctuation); a white list rules these errors out:

```csharp
// per call
PaddleOcrResult result = ocr.Run(bgr, width, height,
    options: new() { CharacterFilter = PaddleOcrCharacterFilter.Digits });

// or as the recognizer's default for every call
using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Recognizer = new() { CharacterFilter = new PaddleOcrCharacterFilter(allowed: "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") },
});
```

- `new PaddleOcrCharacterFilter(allowed, blocked)`: a null `allowed` allows everything; `blocked` characters are never emitted; both can be combined. Built-ins: `Digits` (0-9), `PrintableAscii` (U+0020–U+007E) and `None`.
- A call's `PaddleOcrRunOptions.CharacterFilter` takes precedence over `PaddleOcrRecognizerOptions.CharacterFilter`; pass `PaddleOcrCharacterFilter.None` to turn the default off for one call. `PaddleOcrRecognizer.Recognize` works the same way.
- Rules: the CTC blank is always kept. A dictionary label is allowed only when every character of it is allowed and none is blocked (multi-character labels such as surrogate pairs or Devanagari clusters included). The space counts as `' '`; when it is not allowed, `SpaceGapRatio` inserts no spaces either.
- Scores: each character's probability is a softmax over the allowed classes and the blank only, i.e. renormalized as if the other classes were −∞. A filtered score can therefore be high even when the model preferred a character outside the list.
- Performance: the recognizer caches each filter instance, so reuse one instance and it is prepared once. Lists under 1024 classes compute only the allowed classes and run faster than no filter; larger lists still use the fused kernel on the extracted columns. CPU, Vulkan and Metal agree.

On the 448 ASCII-only lines of the 100 `dataset/` images (CPU; `evaluate.py` scoring restricted to those lines), white list `PrintableAscii`:

| Detection model | v6 recognition | v6 recognition + white list | en_PP-OCRv5 recognition |
|---|---:|---:|---:|
| tiny | 406 lines / 301 char errors / 45.9 ms | 410 lines / 246 char errors / 34.0 ms | 398 lines / 255 char errors / 125.2 ms |
| small | 440 lines / 72 char errors / 106.7 ms | 440 lines / 63 char errors / 98.9 ms | 415 lines / 88 char errors / 140.0 ms |
| medium | 444 lines / 47 char errors / 489.7 ms | 444 lines / 38 char errors / 478.4 ms | 418 lines / 65 char errors / 297.2 ms |

Each cell: exact lines (of 448), summed character edit distance (of 16445 characters), and end-to-end time per image (5800X CPU, detection included). The white list gets tiny 4 more exact lines and cuts character errors by 12–19% for all three sizes, while running faster; en_PP-OCRv5 does worse than v6 here. The images also hold Chinese lines, which the white list forces to ASCII too (they are not scored), so only set it per page when nothing outside the list can appear; otherwise crop each field and set it on `PaddleOcrRecognizer.Recognize`. Reproduce with `Sdcb.SimdPaddleOCR.Tests --filter-eval --input dataset`.

## Per-character boxes

Pass `PaddleOcrRunOptions { ReturnCtcAlignment = true }` to `Run` and each line carries `CtcSpans`; `EstimateCharacterBoxes()` then returns a quad per character:

```csharp
PaddleOcrResult result = ocr.Run(bgr, width, height, options: new() { ReturnCtcAlignment = true });
foreach (PaddleOcrLine line in result.Lines)
    foreach (PaddleOcrCharacterBox ch in line.EstimateCharacterBoxes())
        Console.WriteLine($"{ch.Text} @ ({ch.X1:F0},{ch.Y1:F0})");
```

Character boxes are estimated from the CTC alignment (gaps are split at the midpoint), good enough for per-character overlays and redaction. The default is `false`, so you pay nothing unless you ask for it.

## Raw frame scores

`PaddleOcrRecognizer.RecognizeFrameScores` returns the recognizer's per-time-step class scores for one line instead of decoded text, for your own CTC decoding (beam search, lexicon or language-model rescoring):

```csharp
using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(crop, width, height);
for (int t = 0; t < scores.TimeSteps; t++)
{
    ReadOnlySpan<float> row = scores.GetRow(t);   // ClassCount values: 0 blank, 1..N labels, N + 1 space
}
```

The crop is preprocessed as `Recognize` does, and the greedy argmax of each row is the class `Recognize` decodes; no character filter or right-to-left reordering applies.

- `Kind` is `Logits` when the graph ends in a softmax (the usual case): the values are that softmax's input, so apply a softmax for probabilities. Otherwise it is `ModelOutput`: the graph's own output, which the library does not classify. It may be raw logits, so check the model's contract before taking a logarithm or skipping normalization.
- The result owns a copy of the scores, `TimeSteps × ClassCount × sizeof(float)` bytes. For an 18,710-class model at 80 time steps that is 5,987,200 bytes (about 5.71 MiB) per line. The copy may be pooled, but one this large is allocated on every call, typically on the large object heap, so expect more GC work than with `Recognize`.
- Dispose the result when done, and do not use `Values` or `GetRow` spans afterwards.
- For many lines, pass a buffer to reuse. It is replaced by a larger array when too small, and each call overwrites the previous scores, so use one buffer per thread:

```csharp
float[]? buffer = null;
foreach (var (crop, width, height) in crops)
{
    using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(crop, width, height, ref buffer);
    // decode scores before the next call
}
```
