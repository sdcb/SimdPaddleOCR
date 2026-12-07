# 模型加载、配置与 GPU

**中文** | [English](../en/options.md)

## 模型包与本地模型

模型包从程序集嵌入资源直接加载，不会解压或写入临时文件。

PP-OCRv6 模型包实现 `IPaddleOcrModelProvider`，提供 `Name`、`Kind`、`Format`、语言和版本元数据以及 `OpenRead()` / `OpenReadAsync()`。完整 OCR 组合由 `PaddleOcrModelBundle` 表达（DET、REC、字典和可选 CLS），例如 `ChineseV6TinyModels.Default`。单个模型也可被其他推理实现消费，例如 `ChineseV6TinyModel.Detection.OpenReadAsync()`。

文档理解和多语种模型包（在 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) 仓库）不实现 `IPaddleOcrModelProvider`，只暴露 `OpenRead()` 等 `Stream` 入口。

`PaddleOcrDetector`、`PaddleOcrClassifier`、`PaddleOcrRecognizer`、`PaddleOcrDocumentOrientationClassifier` 和 `PaddleOcrAll` 都提供 Stream 加载入口；解析完成后不会继续保留完整的 ONNX 原始字节。

核心不下载模型。使用本地 DET、CLS、REC 和字典文件时：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(
    detectionPath: "models/det.onnx",
    classificationPath: "models/cls.onnx",
    recognitionPath: "models/rec.onnx",
    dictionaryPath: "models/ppocr_keys.txt");
```

## PaddleOcrOptions

两套并行不要混用：

- `DetIntraOpThreads` 是检测图内的卷积线程（一份 session，默认最多 8）。
- `LineWorkerCount` 是一行一组的 CLS/REC worker 路数（每路一个 session）。这是上限，实际取 `min(请求, ProcessorCount)`；`0` 为 `min(ProcessorCount, 4)`。

检测阈值、边界长度、方向分类、动态识别宽度和 Session 缓存上限等也在同一组 options 里。

## GPU 后端

默认 `OcrBackend.Auto`：有满足条件的 GPU 就用，没有就留在 CPU，不用改代码。想固定后端，检测、方向、识别三个模型可以分别指定：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new PaddleOcrDetectorOptions   { Backend = OcrBackend.Vulkan },
    Recognizer = new PaddleOcrRecognizerOptions { Backend = OcrBackend.Vulkan },
    Classifier = new PaddleOcrClassifierOptions { Backend = OcrBackend.Vulkan },
});
```

Vulkan 直连系统加载器，macOS arm64 走 Metal。完全不用 GPU 就显式 `OcrBackend.Cpu`。GPU 后端只在 `net10.0` 下可用。文档理解和多语种的入口类也在各自的 Options 里提供 `Backend`。

### GPU 模式的 CPU 线程预算

GPU OCR 仍在 CPU 上执行裁剪、缩放归一化，以及识别结果的词表投影和 ArgMax。可分别通过 `PreprocessWorkerCount` 与 `GpuCtcIntraOpThreads` 控制这些阶段的线程数：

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

- 两项默认 `0`，即自动预算；显式值允许 `1..16`，并限制到逻辑处理器数。
- `GpuCtcIntraOpThreads` 不限制纯 CPU 推理，也不限制 GPU 失败后 CPU 图算子的预算。
- `PreprocessWorkerCount` 在 CPU 模式也限制透视裁剪，但不改变检测预处理或图算子预算。

多张图片可共享同一实例，由调用端限制图片并发，例如 `ParallelOptions.MaxDegreeOfParallelism = 2`。图片并发与文本行 `LineWorkerCount` 是不同维度。降低每次调用的线程数可能降低进程 CPU，也可能降低吞吐或增加单张延迟；应在相同模型、图片尺寸和方向分类选项下预热后比较，分别观察批量吞吐与单张延迟。上例的 `4/6` 只是测试起点，不是所有设备的最优参数。

## 逐字坐标框

`Run` 传 `returnCtcAlignment: true` 后，每行会带上 `CtcSpans`，调 `EstimateCharacterBoxes()` 得到逐字符四边形坐标：

```csharp
PaddleOcrResult result = ocr.Run(bgr, width, height, returnCtcAlignment: true);
foreach (PaddleOcrLine line in result.Lines)
    foreach (PaddleOcrCharacterBox ch in line.EstimateCharacterBoxes())
        Console.WriteLine($"{ch.Text} @ ({ch.X1:F0},{ch.Y1:F0})");
```

字符框由 CTC 对齐估算（字符间空白按中点切），适合做按字覆盖、打码。默认 `false`，不需要就不付这部分开销。
