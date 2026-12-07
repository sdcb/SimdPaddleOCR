# Sdcb.SimdPaddleOCR [![test](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml/badge.svg)](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml) [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE) [![QQ](https://img.shields.io/badge/QQ_Group-579060605-52B6EF?style=social&logo=tencent-qq&logoColor=000&logoWidth=20)](https://qm.qq.com/q/bPw5jAK4qk)

**中文** | [English](README_EN.md)

纯 C# PP-OCRv6 推理库：多平台手写 Kernel / GEMM 等算子、超高性能、低内存需求、超高准确率。
推理引擎为纯 C# 的 [SimdOnnx](https://github.com/sdcb/SimdOnnx)（与 SimdGcdrNet 共用），以源码形式（git submodule）编译进本库，类型全部 internal，不额外引入引擎包；不依赖 Paddle Inference、ONNX Runtime 或 OpenCV 原生库。
GPU 支持 Vulkan 与 Metal（macOS），仅 .NET 10；同样纯 C#、不内嵌任何原生二进制。

核心 API 接收交错像素内存（默认 BGR24，也可直接传 RGB24 / BGRA32 / RGBA32），不负责图片解码，因此不会强制引入 SimdCodecs、SkiaSharp 或 OpenCvSharp。

## 快速开始

安装核心包和 tiny 模型（tiny 会传递引用 CLS 与 `ModelProvider`）：

```powershell
dotnet add package Sdcb.SimdPaddleOCR
dotnet add package Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny
dotnet add package Sdcb.SimdCodecs
```

模型从程序集嵌入资源直接加载，不会解压或写入临时文件。`stride = 0` 表示紧密排列（`width *` 每像素字节数）。默认 `ImagePixelFormat.Bgr24`；其它布局在 resize / crop 里就地 swizzle，不会先转成一张中间 BGR 图。

### SimdCodecs（推荐）

纯托管图片解码（JPEG / PNG / WebP / BMP / GIF / TIFF 等），无原生依赖。需要 `Sdcb.SimdCodecs` 2.0 及以上。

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

`ImageCodecs.Decode` 一次调用直接解码成紧密排列的 BGR24（`PixelBuffer.Stride` 即行字节数），无需额外转换或拷贝。`ApplyOrientation = true` 会按 EXIF 方向旋转像素，手机照片无需再手动处理。文件不是可解码格式时抛 `NotSupportedException`，文件损坏时抛带具体原因的 `InvalidDataException`。整段 `Run` 期间不要释放 `PixelBuffer`。

后续三个示例由调用方把 lock / 原生指针包成 `ReadOnlySpan<byte>` 再交给 `Run`，加载方式与上面相同。整段 `Run` 期间不要 Unlock / Dispose 源图。

### SkiaSharp

```csharp
using SkiaSharp;

SKBitmap bitmap = SKBitmap.Decode("sample.jpg")
    ?? throw new InvalidDataException("无法读取图片");
if (bitmap.ColorType != SKColorType.Bgra8888)
    bitmap = bitmap.Copy(SKColorType.Bgra8888)
        ?? throw new InvalidDataException("无法转换到 BGRA");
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
if (image.Empty()) throw new InvalidDataException("无法读取图片");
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

## NuGet 包

| NuGet 包                                        | 版本                                                                                                                                                                       | 说明                                                                           |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `Sdcb.SimdPaddleOCR`                            | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR)                                                       | 纯托管推理核心（`net10.0;netstandard2.0`）                                     |
| `Sdcb.SimdPaddleOCR.ModelProvider`              | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.ModelProvider.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.ModelProvider)                           | 模型契约（`IPaddleOcrModelProvider` / `PaddleOcrModelBundle`），通常被传递引用 |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny`       | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny)             | PP-OCRv6 tiny DET+REC+字典；`ChineseV6TinyModels.Default` 含 CLS               |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Small`      | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Small.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Small)           | PP-OCRv6 small；`ChineseV6SmallModels.Default`                                 |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium`     | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium)         | PP-OCRv6 medium；`ChineseV6MediumModels.Default`                               |
| `Sdcb.SimdPaddleOCR.Models.TextLineOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TextLineOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TextLineOrientation) | PP-LCNet 文本行方向 CLS，被三个中文模型包传递引用                              |
| `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentOrientation) | 整页方向 PP-LCNet_x1_0_doc_ori（[SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models)） |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV3` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV3.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV3) | 版面分析 PP-DocLayoutV3 |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV4` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV4.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV4) | 版面分析 PP-DocLayoutV4（四边形区域、页面形变） |
| `Sdcb.SimdPaddleOCR.Models.TableClassification` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableClassification.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableClassification) | 表格分类 PP-LCNet_x1_0_table_cls |
| `Sdcb.SimdPaddleOCR.Models.TableStructure` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableStructure.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableStructure) | 表格结构 SLANet_plus |
| `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping) | 文档展平 UVDoc |
| `Sdcb.SimdPaddleOCR.Models.SealDetection` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.SealDetection.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.SealDetection) | 印章文字检测 PP-OCRv4_mobile_seal_det |
| `Sdcb.SimdPaddleOCR.Models.KoreanV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.KoreanV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.KoreanV5) | PP-OCRv5 韩文识别 |
| `Sdcb.SimdPaddleOCR.Models.EastSlavicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EastSlavicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EastSlavicV5) | PP-OCRv5 东斯拉夫语识别 |
| `Sdcb.SimdPaddleOCR.Models.CyrillicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.CyrillicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.CyrillicV5) | PP-OCRv5 西里尔文字识别 |
| `Sdcb.SimdPaddleOCR.Models.ArabicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ArabicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ArabicV5) | PP-OCRv5 阿拉伯文字识别 |
| `Sdcb.SimdPaddleOCR.Models.ThaiV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ThaiV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ThaiV5) | PP-OCRv5 泰文识别 |
| `Sdcb.SimdPaddleOCR.Models.GreekV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.GreekV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.GreekV5) | PP-OCRv5 希腊文识别 |
| `Sdcb.SimdPaddleOCR.Models.DevanagariV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DevanagariV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DevanagariV5) | PP-OCRv5 天城文识别 |
| `Sdcb.SimdPaddleOCR.Models.TamilV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TamilV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TamilV5) | PP-OCRv5 泰米尔文识别 |
| `Sdcb.SimdPaddleOCR.Models.TeluguV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TeluguV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TeluguV5) | PP-OCRv5 泰卢固文识别 |
| `Sdcb.SimdPaddleOCR.Models.LatinV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.LatinV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.LatinV5) | PP-OCRv5 拉丁文字识别 |
| `Sdcb.SimdPaddleOCR.Models.EnglishV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EnglishV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EnglishV5) | PP-OCRv5 英文识别 |

每个 `IPaddleOcrModelProvider` 提供 `Name`、`Kind`、`Format`、语言和版本元数据以及 `OpenRead()` / `OpenReadAsync()`。完整 OCR 组合由 `PaddleOcrModelBundle` 表达（DET、REC、字典和可选 CLS）。当前语言代码为 `zh`。3.0 预览包（版面、表格、展平、印章、PP-OCRv5 语种）不实现 `IPaddleOcrModelProvider`，只暴露 `OpenRead()` 等 `Stream` 入口，用法见 [3.0 文档理解与多语种识别](#30-文档理解与多语种识别预览)。单个模型也可被其他推理实现消费，例如 `ChineseV6TinyModel.Detection.OpenReadAsync()`。`PaddleOcrDetector`、`PaddleOcrClassifier`、`PaddleOcrRecognizer`、`PaddleOcrDocumentOrientationClassifier` 和 `PaddleOcrAll` 均提供 Stream 加载入口；解析完成后不会继续保留完整的 ONNX 原始字节。

## 使用本地模型

核心不下载模型。使用本地 DET、CLS、REC 和字典文件时：

```csharp
using Sdcb.SimdPaddleOCR;

using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(
    detectionPath: "models/det.onnx",
    classificationPath: "models/cls.onnx",
    recognitionPath: "models/rec.onnx",
    dictionaryPath: "models/ppocr_keys.txt");
```

`PaddleOcrOptions` 里两套并行不要混用：`DetIntraOpThreads` 是检测图内的卷积线程
（一份 session，默认最多 8）；`LineWorkerCount` 是一行一组的 CLS/REC worker 路数
（每路一个 session，上限，实际 `min(请求, ProcessorCount)`；`0` 为
`min(ProcessorCount, 4)`）。检测阈值、边界长度、方向分类、
动态识别宽度和 Session 缓存上限等也在同一组 options 里。

## GPU 后端

默认 `OcrBackend.Auto`：有满足条件的 GPU 就用，没有就留在 CPU，不用改代码。想固定后端，检测 / 方向 / 识别三个模型可以分别指定：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new PaddleOcrDetectorOptions   { Backend = OcrBackend.Vulkan },
    Recognizer = new PaddleOcrRecognizerOptions { Backend = OcrBackend.Vulkan },
    Classifier = new PaddleOcrClassifierOptions { Backend = OcrBackend.Vulkan },
});
```

Vulkan 直连系统加载器，macOS arm64 走 Metal。完全不用 GPU 就显式 `OcrBackend.Cpu`。GPU 后端只在 `net10.0` 下可用。

### GPU 模式的 CPU 线程预算

GPU OCR 仍在 CPU 上执行裁剪、缩放归一化，以及识别结果的词表投影和 ArgMax。
可分别通过 `PreprocessWorkerCount` 与 `GpuCtcIntraOpThreads` 控制这些阶段的线程数：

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

两项默认 `0` 保留原自动预算；显式值允许 `1..16`，并限制到逻辑处理器数。
`GpuCtcIntraOpThreads` 不限制纯 CPU 推理或 GPU 失败后的 CPU 图算子预算。
`PreprocessWorkerCount` 在 CPU 模式也限制透视裁剪，但不改变检测预处理或图算子预算。

多张图片可共享同一实例，并由调用端限制图片并发，例如 `ParallelOptions.MaxDegreeOfParallelism = 2`。
图片并发与文本行 `LineWorkerCount` 是不同维度。降低每次调用的线程数可能降低进程 CPU，也可能降低吞吐或增加单张延迟；
应在相同模型、图片尺寸和方向分类选项下预热后比较，分别观察批量吞吐与单张延迟。上例的 `4/6` 是可测试的起点，不能视为所有设备的最优参数。

## 逐字坐标框

`Run` 传 `returnCtcAlignment: true` 后，每行会带上 `CtcSpans`，调 `EstimateCharacterBoxes()` 得到逐字符四边形坐标：

```csharp
PaddleOcrResult result = ocr.Run(bgr, width, height, returnCtcAlignment: true);
foreach (PaddleOcrLine line in result.Lines)
    foreach (PaddleOcrCharacterBox ch in line.EstimateCharacterBoxes())
        Console.WriteLine($"{ch.Text} @ ({ch.X1:F0},{ch.Y1:F0})");
```

字符框由 CTC 对齐估算（字符间空白按中点切），适合做按字覆盖、打码。默认 `false`，不需要就不付这部分开销。

## 整页方向校正（0°/90°/180°/270°）

扫描件或照片整页转了 90°/180°/270° 时，可以在 OCR 之前先识别方向、把页面转正。方向模型（PP-LCNet_x1_0_doc_ori）在独立的 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) 仓库，以 `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` 包发布，只提供模型的 `Stream`：

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentOrientation;

using var orientation = new PaddleOcrDocumentOrientationClassifier(DocumentOrientationModel.OpenRead());
PaddleOcrDocumentOrientationResult o = orientation.Classify(bgr, width, height);   // o.OrientationDegrees：页面顺时针转了多少度

(int w, int h) = PaddleOcrDocumentRotation.RotatedSize(width, height, o.OrientationDegrees);
byte[] upright = new byte[w * h * 3];
PaddleOcrDocumentRotation.Rotate(bgr, width, height, 0, ImagePixelFormat.Bgr24, o.OrientationDegrees, upright);
PaddleOcrResult result = ocr.Run(upright, w, h);

// 需要原图坐标时再映射回去（文本、分数、CTC 对齐不变）
PaddleOcrLine[] lines = [.. result.Lines.Select(l => PaddleOcrDocumentRotation.ToSource(l, width, height, o.OrientationDegrees))];
```

它是独立的一步，不在 `PaddleOcrAll` 里；500×500 的图在 CPU 上约 3 ms。感谢 [@hnlyf168](https://github.com/hnlyf168) 在 [#32](https://github.com/sdcb/SimdPaddleOCR/pull/32) 中的实现。

## 3.0 文档理解与多语种识别（预览）

3.0 新增 6 类模型，都是 PaddlePaddle 官方 ONNX 导出**原样**加载（不经 onnxsim 化简、不固定输入尺寸），模型包在 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models)。它们和整页方向校正一样是独立入口，不在 `PaddleOcrAll` 里；每个入口都接受交错像素（默认 `Bgr24`，`stride = 0` 表示紧密排列）、线程安全，构造时可通过 Options 选择 `Backend`。

| 能力 | 入口 | 模型包 | 上游模型 | Issue |
|---|---|---|---|---|
| 版面分析（25 类区域 + 阅读顺序） | `PaddleOcrLayoutDetector` | `Sdcb.SimdPaddleOCR.Models.DocLayoutV3`（124.5 MB）或 `Sdcb.SimdPaddleOCR.Models.DocLayoutV4`（130.5 MB） | `PP-DocLayoutV3` / `PP-DocLayoutV4` | [#43](https://github.com/sdcb/SimdPaddleOCR/issues/43) |
| 多语种单行识别 | `PaddleOcrRecognizer` | `Sdcb.SimdPaddleOCR.Models.*V5`（见下表） | `*_PP-OCRv5_mobile_rec` | [#44](https://github.com/sdcb/SimdPaddleOCR/issues/44) |
| 表格分类（有线 / 无线） | `PaddleOcrTableClassifier` | `Sdcb.SimdPaddleOCR.Models.TableClassification`（6.5 MB） | `PP-LCNet_x1_0_table_cls` | [#45](https://github.com/sdcb/SimdPaddleOCR/issues/45) |
| 表格结构（HTML + 单元格框） | `PaddleOcrTableStructureRecognizer` + `PaddleOcrTableRecognition.Merge` | `Sdcb.SimdPaddleOCR.Models.TableStructure`（7.4 MB） | `SLANet_plus` | [#46](https://github.com/sdcb/SimdPaddleOCR/issues/46) |
| 文档展平 | `PaddleOcrDocumentUnwarper` | `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping`（30.2 MB） | `UVDoc` | [#47](https://github.com/sdcb/SimdPaddleOCR/issues/47) |
| 印章文字检测与识别 | `PaddleOcrSealDetector` + `PaddleOcrSealRecognizer` | `Sdcb.SimdPaddleOCR.Models.SealDetection`（4.5 MB） | `PP-OCRv4_mobile_seal_det`（paddle2onnx 自行导出） | [#48](https://github.com/sdcb/SimdPaddleOCR/issues/48) |

前后处理按 PaddleX 3.7 移植（PP-DocLayoutV4 按 3.8），并用 PaddleX 的输出逐项比对（`test/assets/v3/goldens/`）。

### 版面分析

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV3;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead());
foreach (PaddleOcrLayoutRegion r in layout.Detect(bgr, width, height))
    Console.WriteLine($"{r.Order?.ToString() ?? "-"} {r.Label} {r.Score:F2} [{r.X1},{r.Y1},{r.X2},{r.Y2}]");
// r.Polygon：由掩码求得的区域轮廓；r.Order：从 1 开始的阅读顺序（标题、表格、图片、页眉页脚等为 null）
```

输入在内部不保持比例缩放到 800×800。`layout` 常驻约 1 GB 内存，5800X CPU 约 600 ms / 页，RTX 3080 Ti Vulkan 约 53 ms。

PP-DocLayoutV4 用同一个入口，类别也是同样的 25 类，模型种类按输出自动识别。它给每个区域直接预测四边形（`r.Polygon` 是 4 个角点，不裁剪到图像内），阅读顺序由成对关系解码；`Analyze` 还返回页面形变估计（旋转、剪切、透视）。`PaddleOcrLayoutRectifier` 按这个估计裁剪并拉正每个区域，做法与 PaddleOCR-VL 识别前相同（PaddleX 3.8 的 `page_rectify` + `CropByBoxes`）：

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead());
PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
// page.Regions：与 Detect 相同；page.Deformation：RollDegrees、QuadrantConfidence、ShearDegrees、KeystoneX / KeystoneY

var rectifier = new PaddleOcrLayoutRectifier(page.Deformation, width, height);
foreach (PaddleOcrLayoutRegion r in page.Regions)
{
    PaddleOcrImage crop = rectifier.Crop(bgr, 0, r); // BGR24，区域四边形以外为白色
    // 对 crop.Pixels（crop.Width × crop.Height）做识别、表格结构等
}
```

每页只规划一次（`rectifier.Kind`）：形变不确定（象限置信度 < 0.9）或可以忽略（残余旋转、剪切、透视都 < 2°）时直接裁剪；页面只是转了 90° 的倍数时，裁剪后无损旋转；否则每个区域都经同一个页面单应矩阵重采样，按区域自身轮廓取景，像素数保持不变。重采样和掩码按 OpenCV 4.10 的定点算法移植，喂同样的像素时与 PaddleX 的裁剪结果逐字节一致。V3 没有形变输出，`page.Deformation` 为 null，`PaddleOcrLayoutRectifier` 退化为按轮廓直接裁剪。

同一台机器上 V4 比 V3 快：5800X CPU 约 540 ms / 页（V3 约 600 ms），RTX 3080 Ti Vulkan 约 42 ms（V3 约 49 ms）。

### 表格识别（分类 → 结构 → 与 OCR 合并）

```csharp
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.Models.TableStructure;

using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default);
using var tableCls = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead());
using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());

// table：一张表格裁剪图（可以先用版面分析找到 table 区域再裁剪）
PaddleOcrTableClassification kind = tableCls.Classify(table, tw, th);          // Wired / Wireless
PaddleOcrTableStructure s = structure.Recognize(table, tw, th);                // HTML 结构 token + 单元格框
string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(table, tw, th).Lines);    // 完整 HTML 表格
```

`Merge` 按 PaddleX 的规则把每行文字放进 IoU 最大的单元格。SLANet 的自回归解码（ONNX `Loop`）在 CPU / Vulkan / Metal 上都在引擎内原生执行。

### 文档展平

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentUnwarping;

using var unwarper = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead());
byte[] flat = unwarper.Unwarp(photo, width, height);   // 同尺寸、同像素格式（默认 Bgr24）
PaddleOcrResult result = ocr.Run(flat, width, height);
```

原尺寸推理，默认上限 1600 万像素（`PaddleOcrDocumentUnwarperOptions.MaxImagePixels`）。手机拍文档建议的顺序是：方向校正 → 展平 → OCR。

### 印章文字识别

```csharp
using Sdcb.SimdPaddleOCR.Models.SealDetection;

using PaddleOcrModelSet models = PaddleOcrModelSet.Load(ChineseV6MediumModels.Default);
using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span);
using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
var seal = new PaddleOcrSealRecognizer(detector, recognizer);       // 借用两者，不负责释放
foreach (PaddleOcrSealLine line in seal.Run(bgr, width, height))
    Console.WriteLine($"{line.Text} ({line.Score:F2})");
```

检测输出多边形；弧形文字沿多边形分段展开成水平长条（PaddleX `AutoRectifier` 的做法），再交给识别模型。也可以单独调用 `detector.Detect` 和 `PaddleOcrSealDetector.Rectify`。

### 多语种识别（PP-OCRv5）

PP-OCRv6 支持中文、英文、日文（tiny 不含日文）和几十种拉丁文字语言，但不支持韩文、俄文、阿拉伯文等。v5 语种包只带识别模型和字典，可以直接用于单行识别，也可以搭配 v6 的检测模型组成完整流水线：

```csharp
using Sdcb.SimdPaddleOCR.Models.ArabicV5;
using Sdcb.SimdPaddleOCR.Models.KoreanV5;

using var korean = new PaddleOcrRecognizer(KoreanV5Model.OpenRead(), KoreanV5Model.OpenDictionary());
Console.WriteLine(korean.Recognize(lineImage, lw, lh).Text);

// 阿拉伯文：字典含从右往左的字母，默认 Bidi = Auto 把结果转成逻辑顺序（与 PaddleX 一致）
using var arabic = new PaddleOcrRecognizer(ArabicV5Model.OpenRead(), ArabicV5Model.OpenDictionary());
Console.WriteLine(arabic.Recognize(lineImage, lw, lh).Text);   // arabic.ReordersRightToLeft == true

// 整页：v6 tiny 检测 + 文本行方向分类 + 韩文识别
using PaddleOcrAll ko = PaddleOcrAll.Load(
    ChineseV6TinyModel.Detection.OpenRead(), TextLineOrientationModel.Provider.OpenRead(),
    KoreanV5Model.OpenRead(), KoreanV5Model.OpenDictionary());
```

`PaddleOcrRecognizerOptions.Bidi` 可设为 `None`（保持模型输出的视觉顺序）或 `VisualToLogical`（强制转换）；`CtcSpans` 始终是视觉顺序。

| 语种 | 包 | 入口类 | 输出类数（含 blank 与空格） |
|---|---|---|---:|
| 韩文、英文 | `Sdcb.SimdPaddleOCR.Models.KoreanV5` | `KoreanV5Model` | 11947 |
| 俄、白俄、乌克兰、英 | `Sdcb.SimdPaddleOCR.Models.EastSlavicV5` | `EastSlavicV5Model` | 519 |
| 西里尔文字大集合（含哈萨克、塞尔维亚、保加利亚、蒙古等） | `Sdcb.SimdPaddleOCR.Models.CyrillicV5` | `CyrillicV5Model` | 852 |
| 阿拉伯、波斯、维吾尔、乌尔都、普什图等（从右往左） | `Sdcb.SimdPaddleOCR.Models.ArabicV5` | `ArabicV5Model` | 749 |
| 泰文、英文 | `Sdcb.SimdPaddleOCR.Models.ThaiV5` | `ThaiV5Model` | 526 |
| 希腊文、英文 | `Sdcb.SimdPaddleOCR.Models.GreekV5` | `GreekV5Model` | 356 |
| 印地、马拉地、尼泊尔等（天城文） | `Sdcb.SimdPaddleOCR.Models.DevanagariV5` | `DevanagariV5Model` | 570 |
| 泰米尔文 | `Sdcb.SimdPaddleOCR.Models.TamilV5` | `TamilV5Model` | 515 |
| 泰卢固文 | `Sdcb.SimdPaddleOCR.Models.TeluguV5` | `TeluguV5Model` | 542 |
| 约 46 种拉丁文字语言 | `Sdcb.SimdPaddleOCR.Models.LatinV5` | `LatinV5Model` | 838 |
| 英文 | `Sdcb.SimdPaddleOCR.Models.EnglishV5` | `EnglishV5Model` | 438 |

每个包还提供 `OpenInferenceConfig()`（官方 `inference.yml` 原文）和 `ReadDictionary()`。

### 后端支持

| 模型 | CPU（x64 AVX-512 / AVX2 / SSE4.2，ARM64 NEON） | Vulkan | Metal | WebAssembly |
|---|---|---|---|---|
| 版面分析 | ✅ | ✅ | ✅ | ✅（约 1.5 s / 页，0.8 GB 托管堆） |
| 多语种识别 | ✅ | ✅ | ✅ | ✅ |
| 表格分类 / 结构 | ✅ | ✅ | ✅ | ✅ |
| 文档展平 | ✅ | ✅ | ✅ | ✅ |
| 印章检测 | ✅ | ✅ | ✅ | ✅ |

全部在 GPU 上原生执行，不回落 CPU；`netstandard2.0` 构建只有 CPU。印章检测、文档展平、版面分析和表格结构的 GPU 计划使用整图 fp32 存储（印章检测激活值大、GridSample 坐标和运行时索引需要精确），在核显上相对 CPU 的收益因此较小。CI 在 7 个平台上对表格、多语种、印章、展平做 CPU 冒烟，版面分析在 win-x64 / linux-x64 上冒烟，M1 上全部模型对比 Metal 与 CPU；骁龙 8 Gen 3（Android）与 RK3399 / M1 CPU 使用同一套 ARM64 NEON 内核和同一个 Vulkan 后端，属于**尽力支持，未实测**。

## 示例

四个示例共用 `examples/sample.jpg`，图片由示例负责解码为交错像素（BGR / RGB / BGRA / RGBA 均可）：

- `examples/SimdCodecs.AspNetCore`：ASP.NET Core + SimdCodecs（纯托管解码，一次调用解码成 BGR24 并应用 EXIF 方向），可上传体验（含旋转测试与整页方向自动扶正）与 `POST /api/ocr`（及独立 `orientation` / `detect` / `classify` / `recognize`）JSON API。
- `examples/SkiaSharp.Avalonia`：Avalonia 桌面示例，SkiaSharp 解码。
- `examples/OpenCvSharp5.Wpf`：WPF 示例，OpenCvSharp5 解码。
- `examples/SystemDrawing.WinForms`：.NET 10 Windows / .NET Framework 4.8 双目标 WinForms 示例，使用 `Bitmap`/`LockBits`；运行 `net48` 前请安装 .NET Framework 4.8 Developer Pack，项目平台选择 x64。

```powershell
dotnet run --project examples/SimdCodecs.AspNetCore
dotnet run --project examples/OpenCvSharp5.Wpf -- path/to/image.jpg
dotnet run --project examples/SkiaSharp.Avalonia -- path/to/image.jpg
dotnet run --project examples/SystemDrawing.WinForms --framework net10.0-windows
```

Web 示例打开站点即可上传；完整 OCR API 为 `POST /api/ocr`（`multipart/form-data` 字段 `file`、`model`、`characters`、`documentOrientation`），另提供独立单阶段接口 `POST /api/ocr/orientation`、`/api/ocr/detect`、`/api/ocr/classify`、`/api/ocr/recognize`，文档在 `/scalar`。

### Docker 部署

提供 `linux/amd64` 与 `linux/arm64` 多架构镜像（直接由 .NET 10 SDK `PublishContainer` 构建，无需原生依赖）：

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

访问 `http://localhost:8080` 使用 Web 界面，`/scalar` 查看交互式 API 文档，`/health` 检查健康状态。完整环境变量（模型预热、API Key 鉴权、大小限制等）与调用示例见 [`docs/docker.md`](docs/docker.md)。

`Sdcb.SimdPaddleOCR` 还带 11 个 LINQPad 脚本：`simdcodecs` / `document-orientation` / `skiasharp` / `opencvsharp5` / `bitmap` 下载示例图，tiny 模型识别（含整页 0°/90°/180°/270° 文档方向校正示例），控制台输出文字；`layout-v3` / `layout-v4` / `table` / `unwarp` / `seal` / `multilingual` 演示 3.0 模型（`layout-v4` 含按页面形变矫正区域）。`bitmap` 同时能在 LINQPad 5 / .NET Framework 4.8 和 .NET 10 上跑。包打了 `linqpad-samples` 标签，免费版也能用。

## 常见问题

### 为什么调试时 OCR 识别特别慢？

调试器可能会在模块加载时取消 JIT 优化，使 OCR 的计算密集型代码无法获得应有的运行时优化，从而导致识别明显变慢。

请关闭该选项，然后重新启动调试会话：

- Visual Studio：`工具 > 选项 > 调试 > 常规`，取消勾选`在模块加载时取消 JIT 优化`。
- Rider：`构建、执行、部署 > 调试器 > JIT`，取消勾选`在加载模块时禁用 JIT 优化`。
- VS Code：打开`设置 (JSON)`，添加 `"csharp.debug.suppressJITOptimizations": false`。

### Native AOT 发布后为什么比 JIT 慢很多？

x64 发布 Native AOT 时，可执行项目里**必须**设置：

```xml
<IlcInstructionSet>avx2</IlcInstructionSet>
```

不设的话，ILC 按 SSE2 / 128-bit `Vector<T>` 基线编译，`Avx2.IsSupported` 会被折成 `false`，AVX2 内核整段裁掉，推理会慢一截。没有 AVX2 的 CPU 不要设这项。ARM64 的 AOT 基线已带 NEON / `AdvSimd`，一般不用写 `IlcInstructionSet`。

### 为什么 GPU 没被用上？

`Auto` 按设备能力选：没有协作矩阵 / subgroup 不满足要求、或实测跑不过 CPU 的设备类型会留在 CPU。要强制走 GPU，显式指定 `OcrBackend.Vulkan` / `OcrBackend.Metal`。注意 GPU 后端只在 `net10.0` 下编译，`netstandard2.0` 只有 CPU。

### GPU（Vulkan/Metal）下 medium 模型报错 `BuildPlan failed at node 256 op=Transpose` 并回退 CPU？

请检查是否使用了第三方未优化的 ONNX 模型（例如直接通过 paddle2onnx 导出但未经过图优化清理的版本）。

- **原因**：SimdPaddleOCR 的 GPU 调度器为 SVTR 识别模型的注意力机制编写了专属的高性能融合算子（`attn` 着色器），该算子需要识别模型具备规整的计算图拓扑。如果使用含有大量未消除节点（如未折叠的 `Identity`、动态 `Shape/Reshape` 链）的外部直出 ONNX 模型，图构建器可能无法匹配该注意力融合模式，从而将内部的 5 维 Transpose 降级为独立算子调度；而 GPU 独立转置仅支持常规通道对齐维度，进而触发 `NotSupportedException` 并迫使引擎回退到 CPU 推理。
- **解决方式**：推荐直接使用 SimdPaddleOCR 官方配套的模型 NuGet 包（例如 `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium`），或使用官方发布包中已做好图优化的 ONNX 模型。

## 支持范围

|            | 说明                                                                                                                        |
| ---------- | --------------------------------------------------------------------------------------------------------------------------- |
| 目标框架   | 核心 `net10.0;netstandard2.0`；`ModelProvider` 与全部模型包为 `netstandard2.0`                                              |
| 推荐运行时 | .NET 10：完整 x86 SIMD 与 NativeAOT（`IsAotCompatible`）                                                                    |
| 兼容运行时 | `netstandard2.0` 可在 .NET Framework 4.8 等环境使用；编译时去掉 AVX / AVX-512 / VNNI 源，走 `System.Numerics.Vector` / 标量 |
| CI 架构    | Windows x64 / x86 / ARM64，Linux x64 / ARM64，macOS x64 / ARM64                                                             |
| SIMD       | .NET 10 运行时按 AVX-512 / VNNI → AVX2 → AdvSimd (ARM64 NEON) → PackedSimd (WASM SIMD128) → `Vector<float>` → 标量派发       |
| 输入       | 交错像素内存（默认 BGR24，也可 RGB24 / BGRA32 / RGBA32）；无图片路径、文件或图片库 API                                      |
| 设备       | 默认 CPU；`net10.0` 另有可选 GPU 后端（`OcrBackend`）：Vulkan 直连系统加载器（Windows `vulkan-1.dll`、Linux `libvulkan.so.1`、Android `libvulkan.so`），Metal 走 macOS 系统框架；`netstandard2.0` 只有 CPU |
| 安卓       | 目前通过开发用宿主 `test/Sdcb.SimdPaddleOCR.AndroidBench`（`net10.0-android`，引用 `net10.0` 库，adb 驱动）在骁龙 8 Gen 3 上跑 CPU 与 Vulkan，见 [`docs/perf/8gen3-adreno750.md`](docs/perf/8gen3-adreno750.md)；桌面的 Vulkan 路由和 shader 没有变 |
| WebAssembly | 通过开发用宿主 `test/Sdcb.SimdPaddleOCR.WasmBench`（`net10.0` `browser-wasm` 多线程 Web Workers + SharedArrayBuffer）跑 CPU 推理，支持 tiny / small / medium，详见 [`docs/perf/wasm-5800x.md`](docs/perf/wasm-5800x.md) |
| 原始导出   | 直接加载 paddle2onnx / PaddlePaddle 官方 ONNX 原始导出（[#51](https://github.com/sdcb/SimdPaddleOCR/issues/51)），常量折叠、形状推断和 opset 归一化在引擎加载时完成，不需要 onnxsim、也不固定输入尺寸。已验证：PP-OCRv6 tiny / small / medium 的 det / rec、`PP-LCNet_x0_25_textline_ori`、`PP-LCNet_x1_0_doc_ori`、`PP-LCNet_x1_0_table_cls`、11 个 `*_PP-OCRv5_mobile_rec`、`PP-OCRv4_mobile_seal_det`、`UVDoc`、`SLANet_plus`、`PP-DocLayoutV3`、`PP-DocLayoutV4` |
| 3.0 模型   | 版面 / 表格 / 展平 / 印章 / 多语种在 CPU（x64、ARM64、WASM）、Vulkan、Metal 上都原生执行，见 [后端支持](#后端支持)；骁龙 8 Gen 3 尽力支持，未实测 |
| NativeAOT  | 裁剪发布时请保留核心程序集和所用模型程序集                                                                                  |

## 许可证与第三方组件

本仓库中由本项目编写的源代码和文档采用 [Apache License 2.0](LICENSE) 发布。
Apache-2.0 提供明确的专利授权条款，更适合公开发布的库和 NuGet 包。

模型资源和第三方代码不因本项目许可证而被重新授权：

- PP-OCRv6 DET/REC、TextLineOrientation CLS 及字典来自 PaddleOCR 生态，来源资料标记为
  Apache-2.0；发布模型包时请保留来源和许可证说明。
- 3.0 模型包（PP-DocLayoutV3、PP-DocLayoutV4、PP-LCNet_x1_0_table_cls、SLANet_plus、UVDoc、PP-OCRv4_mobile_seal_det、PP-OCRv5 各语种识别模型及字典）同样来自 PaddlePaddle，标记为 Apache-2.0；前后处理按 PaddleX（Apache-2.0）移植。
- 示例依赖遵循各自上游许可证。

完整的第三方归属和分发说明见
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)。PaddleOCR、PP-OCR 及相关名称归其
各自权利人所有，本项目不代表官方，也不构成官方背书。

## 性能

纯 C# GPU 后端（Vulkan / Metal）与多平台 CPU 实测（`dataset/` 100 张，`medium` 端到端相对同机 CPU）：

| 设备                      | 后端                 | `medium` 中位 | 相对同机 CPU |
| ------------------------- | -------------------- | ------------: | -----------: |
| RTX 3080 Ti (5800X)       | Vulkan（协作矩阵）   |    **41.6 ms** |    **11.9×** |
| Intel Arc B580 (5950X)    | Vulkan（协作矩阵）   |    **52.8 ms** |     **9.1×** |
| AMD Radeon 880M (AI9 H365)| Vulkan（协作矩阵）   |   **121.7 ms** |     **5.9×** |
| 骁龙 8 Gen 3 / Adreno 750 | Vulkan（无协作矩阵） |   **812.0 ms** |     **3.5×** |
| Intel UHD 770 核显        | Vulkan（无协作矩阵） | 慢于 CPU，`Auto` 默认走 CPU | — |

WebAssembly（`browser-wasm` 多线程 + LLVM AOT + WASM SIMD128 `PackedSimd` 内核）下 `tiny` 中位 **97.6 ms/张**（Ryzen 7 5800X），约为同机桌面原生的 2.2 倍。

> 相比 `v2.0.0`（同机 ABBA 交替实测）：CPU `small` 全平台快 **22–42%**，`tiny` / `medium` 为 0.98–1.26×；WebAssembly 快 **26–61%**（`tiny` 116.7 → 92.9 ms）；MX150 Vulkan 快 **2.6–4.2×**；桌面 Vulkan `medium` 快 7–10%，峰值内存下降（RTX 3080 Ti `medium` 1000 → 915 MB）。Radeon 880M Vulkan 的 `tiny` / `small` 仍慢 3–6%；macOS Metal 为 `v2.0.0` 的 0.80–0.95×（修复前 0.50–0.72×），内存相当，详见 [`apple-m1-metal.md`](docs/perf/apple-m1-metal.md)。
>
> 3.0 前后（`709710b → main`，2026-12-01，各平台同机 ABBA）：CPU（AVX2 / AVX-512 / SSE4.2 / NEON / WASM）与 Vulkan 全部持平，输出逐行一致；macOS Metal 的 `tiny` / `small` 可能慢约 5%，尚在定位，见 [`docs/perf.md`](docs/perf.md)。
>
> 精度（官方 `evaluate.py` 口径，1036 行）：`tiny` 753、`small` **954**、`medium` **1014** 行精确匹配；`small` / `medium` 默认 `UnclipRatio` 1.6（`tiny` 保持上游 1.4），比 1.4 多对 20 / 16 行且更快。CPU 输出在 AVX2 / AVX-512 / SSE4.2 / NEON / WASM 上逐字一致。

3.0 新模型（版面、表格、展平、印章、多语种）在全部平台上的延时与内存见 [`docs/perf.md` 的 3.0 汇总](docs/perf.md#30-新模型)：例如 RTX 3080 Ti 上版面分析 53 ms / 页（CPU 607 ms），M1 Metal 333 ms，WebAssembly 1.5 s；x64 CPU 与 ONNX Runtime 同机对比在 1.0–1.56× 之间。

各机型的完整跑分、精度表与复现命令见总目录 [`docs/perf.md`](docs/perf.md)（分机型报告均位于 `docs/perf/`）。

## 性能复现

[GitHub Actions `test` 工作流](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml)
会跑单元测试，并在 Windows / Linux / macOS 多架构上对 tiny / small / medium 做 bench
（含关闭 AVX-512 / AVX2 / AVX / 全部硬件加速，以及 `netstandard2.0` 库）。汇总报告写入 job summary 与 `perf-report` artifact。

## 特别感谢

### AbcRed AI

感谢 [AbcRed AI](https://ai.abc.red/account/register?inviteCode=dvgkwx4w) 对本项目的赞助支持。

本项目中大量深度优化（SIMD 算子、GPU 后端、Vulkan / Metal shader 等）都是借助 Fable 5.1 / Opus 5.5 等当红旗舰模型强力推进完成的，AbcRed AI 提供的稳定、充足的模型额度，让这些高强度的优化迭代得以持续进行。

👉 [点击注册 AbcRed AI](https://ai.abc.red/account/register?inviteCode=dvgkwx4w)（邀请码：`dvgkwx4w`）

## 微信群

![](https://io.starworks.cc:88/cv-public/2026/ocr-wxg-qr.png?1207)

如果微信群二维码过期了，请加入 QQ 群 [C#/.NET计算机视觉技术交流 579060605](https://qm.qq.com/q/bPw5jAK4qk)。
