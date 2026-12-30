# Sdcb.SimdPaddleOCR [![test](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml/badge.svg)](https://github.com/sdcb/SimdPaddleOCR/actions/workflows/test.yml) [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/sdcb/SimdPaddleOCR/blob/main/LICENSE) [![QQ](https://img.shields.io/badge/QQ_Group-579060605-52B6EF?style=social&logo=tencent-qq&logoColor=000&logoWidth=20)](https://qm.qq.com/q/bPw5jAK4qk)

**中文** | [English](https://github.com/sdcb/SimdPaddleOCR/blob/main/README_EN.md)

纯 C# 的 PaddleOCR 推理库，不依赖 Paddle Inference、ONNX Runtime 或 OpenCV 原生库。

- **OCR**：PP-OCRv6 tiny / small / medium，识别中文、英文、日文和几十种拉丁文字语言；另有韩文、俄文、阿拉伯文等 11 个 PP-OCRv5 语种。
- **文档理解**：整页方向校正、版面分析（PP-DocLayoutV4 / V3）、表格识别、文档展平、印章文字识别。前后处理按 PaddleX 移植，并与 PaddleX 的输出逐项比对。
- **CPU 与 GPU**：多平台手写 SIMD 内核（AVX-512 / AVX2 / NEON / WASM SIMD128），GPU 支持 Vulkan 与 Metal（仅 .NET 10），同样纯 C#、不内嵌任何原生二进制。
- **框架**：`net10.0` 与 `netstandard2.0`（可用于 .NET Framework 4.8），支持 Native AOT。

推理引擎 [SimdOnnx](https://github.com/sdcb/SimdOnnx) 以源码形式编译进本库，不额外引入引擎包。核心 API 接收交错像素内存（默认 BGR24），不负责图片解码。

## 快速开始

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

SimdCodecs 是纯托管的图片解码库，一次调用解码成 BGR24。SkiaSharp、OpenCvSharp、System.Drawing 的接入方式见 [图片输入](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/image-input.md)。下文的 `bgr`、`width`、`height` 指解码后的 BGR24 像素和尺寸。

## 常用场景

### 使用 GPU

默认 `OcrBackend.Auto`：有满足条件的 GPU 就用，没有就留在 CPU，不用改代码。要固定后端：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new() { Backend = OcrBackend.Vulkan },
    Classifier = new() { Backend = OcrBackend.Vulkan },
    Recognizer = new() { Backend = OcrBackend.Vulkan },
});
```

线程设置、本地模型、逐字坐标框见 [模型加载、配置与 GPU](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/options.md)。

### 只识别指定字符

```csharp
// 只输出数字；也可以用 new PaddleOcrCharacterFilter(allowed: "...", blocked: "...")
PaddleOcrResult r = ocr.Run(bgr, width, height, options: new() { CharacterFilter = PaddleOcrCharacterFilter.Digits });
```

白名单、黑名单和分数口径见 [字符白名单](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/options.md#字符白名单--黑名单)。

### 版面分析 + 按区域取文字

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead());
PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
// 整页只跑一次 OCR，每行归入中心点所在的最小区域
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

### 表格识别

```csharp
using Sdcb.SimdPaddleOCR.Models.TableStructure;

using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());
PaddleOcrTableStructure s = structure.Recognize(table, tw, th);                    // table：表格裁剪图
string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(table, tw, th).Lines);    // 完整 HTML 表格
```

### 整页方向校正

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentOrientation;

using var orientation = new PaddleOcrDocumentOrientationClassifier(DocumentOrientationModel.OpenRead());
int degrees = orientation.Classify(bgr, width, height).OrientationDegrees;   // 页面顺时针转了多少度
(int w, int h) = PaddleOcrDocumentRotation.RotatedSize(width, height, degrees);
byte[] upright = new byte[w * h * 3];
PaddleOcrDocumentRotation.Rotate(bgr, width, height, 0, ImagePixelFormat.Bgr24, degrees, upright);
```

### 多语种识别

```csharp
using Sdcb.SimdPaddleOCR.Models.KoreanV5;
using Sdcb.SimdPaddleOCR.Models.TextLineOrientation;

// v6 tiny 检测 + 文本行方向分类 + PP-OCRv5 韩文识别
using PaddleOcrAll ko = PaddleOcrAll.Load(
    ChineseV6TinyModel.Detection.OpenRead(), TextLineOrientationModel.Provider.OpenRead(),
    KoreanV5Model.OpenRead(), KoreanV5Model.OpenDictionary());
```

## 文档

| 文档 | 内容 |
|---|---|
| [图片输入](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/image-input.md) | 像素格式与 stride，SimdCodecs / SkiaSharp / OpenCvSharp / System.Drawing 接入 |
| [模型加载、配置与 GPU](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/options.md) | 模型包与本地模型、`PaddleOcrOptions`、GPU 后端与线程预算、字符白名单、逐字坐标框 |
| [文档理解](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/document.md) | 方向校正、版面分析与区域矫正、表格、文档展平、印章 |
| [多语种识别](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/multilingual.md) | 11 个 PP-OCRv5 语种包、从右往左文字 |
| [平台与后端](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/platforms.md) | 支持范围、各模型的后端支持、GPU 常见问题、性能复现 |
| [Docker 部署与 HTTP API](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/docker.md) | 镜像、环境变量、全部 HTTP 接口 |
| [性能](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/perf.md) | 各机型跑分、精度与复现命令 |
| [与 OpenVINO.NET、PaddleSharp 对比](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/compare.md) | 同机对比耗时、内存、准确率：.NET 10 与 .NET Framework、CPU 与 GPU |

## NuGet 包

### 核心

| 包 | 版本 | 说明 |
|---|---|---|
| `Sdcb.SimdPaddleOCR` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR) | 纯托管推理核心（`net10.0;netstandard2.0`） |
| `Sdcb.SimdPaddleOCR.ModelProvider` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.ModelProvider.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.ModelProvider) | 模型契约（`IPaddleOcrModelProvider` / `PaddleOcrModelBundle`），通常被传递引用 |

### OCR 模型（PP-OCRv6）

| 包 | 版本 | 说明 |
|---|---|---|
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny) | tiny DET+REC+字典；`ChineseV6TinyModels.Default` 含 CLS |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Small` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Small.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Small) | small；`ChineseV6SmallModels.Default` |
| `Sdcb.SimdPaddleOCR.Models.ChineseV6Medium` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ChineseV6Medium) | medium；`ChineseV6MediumModels.Default` |
| `Sdcb.SimdPaddleOCR.Models.TextLineOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TextLineOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TextLineOrientation) | 文本行方向 CLS，被上面三个包传递引用 |

### 文档理解

| 包 | 版本 | 说明 |
|---|---|---|
| `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentOrientation.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentOrientation) | 整页方向 PP-LCNet_x1_0_doc_ori |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV4` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV4.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV4) | 版面分析 PP-DocLayoutV4（推荐：四边形区域、页面形变） |
| `Sdcb.SimdPaddleOCR.Models.DocLayoutV3` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocLayoutV3.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV3) | 版面分析 PP-DocLayoutV3 |
| `Sdcb.SimdPaddleOCR.Models.TableClassification` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableClassification.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableClassification) | 表格分类 PP-LCNet_x1_0_table_cls |
| `Sdcb.SimdPaddleOCR.Models.TableStructure` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TableStructure.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TableStructure) | 表格结构 SLANet_plus |
| `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocumentUnwarping) | 文档展平 UVDoc |
| `Sdcb.SimdPaddleOCR.Models.SealDetection` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.SealDetection.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.SealDetection) | 印章文字检测 PP-OCRv4_mobile_seal_det |

### 多语种识别（PP-OCRv5）

韩文、东斯拉夫语、西里尔文字、阿拉伯文字、泰文、希腊文、天城文、泰米尔文、泰卢固文、拉丁文字、英文，每个语种一个包，如 `Sdcb.SimdPaddleOCR.Models.KoreanV5` [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.KoreanV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.KoreanV5)。完整列表见 [多语种识别](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/multilingual.md)。

文档理解和多语种模型包在 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) 仓库，只提供模型 `Stream`。

## 性能

`dataset/` 100 张图，`medium` 端到端：

| 设备                      | 后端                 | `medium` 中位 | 相对同机 CPU |
| ------------------------- | -------------------- | ------------: | -----------: |
| RTX 3080 Ti (5800X)       | Vulkan（协作矩阵）   |    **41.7 ms** |    **10.9×** |
| Intel Arc B580 (5950X)    | Vulkan（协作矩阵）   |    **51.8 ms** |     **8.7×** |
| AMD Radeon 880M (AI9 H365)| Vulkan（协作矩阵）   |   **113.8 ms** |     **6.0×** |
| 骁龙 8 Gen 3 / Adreno 750 | Vulkan（无协作矩阵） |   **624.5 ms** |     **3.5×** |
| Intel UHD 770 核显        | Vulkan（无协作矩阵） | 慢于 CPU，`Auto` 默认走 CPU | — |

- WebAssembly（多线程 + LLVM AOT + WASM SIMD128）下 `tiny` 中位 **97.7 ms/张**（Ryzen 7 5800X）。
- 精度（官方 `evaluate.py` 口径，1036 行）：`tiny` 753、`small` **954**、`medium` **1014** 行精确匹配。CPU 输出在 AVX2 / AVX-512 / SSE4.2 / NEON / WASM 上逐字一致。
- 文档理解模型：例如版面分析 PP-DocLayoutV4 在 RTX 3080 Ti 上约 29 ms / 页（5800X CPU 约 163 ms，同机 OpenVINO 约 222 ms）。

各机型的完整跑分、文档理解模型的延时与内存见 [`docs/perf.md`](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/perf.md)。

## 示例

四个示例共用 `examples/sample.jpg`：

- `examples/SimdPaddleOCR.Server`：ASP.NET Core 服务 + Vue 3 网页。网页有文字识别、文档解析、表格、印章、展平五个工作台，以及批量处理、本机历史记录、系统状态和 API 代码示例，中英双语、亮暗两套主题；HTTP 接口为 `/api/v1`（文档在 `/scalar`）。构建时会自动执行 `npm ci` 和 `npm run build`，需要 Node.js 22 或更新版本。
- `examples/SkiaSharp.Avalonia`：Avalonia 桌面示例，SkiaSharp 解码。
- `examples/OpenCvSharp5.Wpf`：WPF 示例，OpenCvSharp5 解码。
- `examples/SystemDrawing.WinForms`：.NET 10 Windows / .NET Framework 4.8 双目标 WinForms 示例，使用 `Bitmap`/`LockBits`；运行 `net48` 前请安装 .NET Framework 4.8 Developer Pack，项目平台选择 x64。

```powershell
dotnet run --project examples/SimdPaddleOCR.Server
dotnet run --project examples/OpenCvSharp5.Wpf -- path/to/image.jpg
dotnet run --project examples/SkiaSharp.Avalonia -- path/to/image.jpg
dotnet run --project examples/SystemDrawing.WinForms --framework net10.0-windows
```

Web 示例也有 `linux/amd64` 与 `linux/arm64` 多架构 Docker 镜像，环境变量和接口说明见 [Docker 部署与 HTTP API](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/docker.md)：

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

![SimdPaddleOCR 网页界面：文档解析](https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/docs/images/web-zh-light.png)

`Sdcb.SimdPaddleOCR` 还带 11 个 LINQPad 脚本：`simdcodecs` / `document-orientation` / `skiasharp` / `opencvsharp5` / `bitmap` 演示基本 OCR 与整页方向校正，`layout-v3` / `layout-v4` / `table` / `unwarp` / `seal` / `multilingual` 演示文档理解与多语种模型。`bitmap` 同时能在 LINQPad 5 / .NET Framework 4.8 和 .NET 10 上跑。包打了 `linqpad-samples` 标签，免费版也能用。

## 常见问题

### 为什么调试时 OCR 识别特别慢？

调试器可能会在模块加载时取消 JIT 优化，使 OCR 的计算密集型代码无法获得应有的运行时优化，从而导致识别明显变慢。请关闭该选项，然后重新启动调试会话：

- Visual Studio：`工具 > 选项 > 调试 > 常规`，取消勾选`在模块加载时取消 JIT 优化`。
- Rider：`构建、执行、部署 > 调试器 > JIT`，取消勾选`在加载模块时禁用 JIT 优化`。
- VS Code：打开`设置 (JSON)`，添加 `"csharp.debug.suppressJITOptimizations": false`。

### Native AOT 发布后为什么比 JIT 慢很多？

x64 发布 Native AOT 时，可执行项目里**必须**设置：

```xml
<IlcInstructionSet>avx2</IlcInstructionSet>
```

不设的话，ILC 按 SSE2 / 128-bit `Vector<T>` 基线编译，`Avx2.IsSupported` 会被折成 `false`，AVX2 内核整段裁掉，推理会慢一截。没有 AVX2 的 CPU 不要设这项。ARM64 的 AOT 基线已带 NEON / `AdvSimd`，一般不用写 `IlcInstructionSet`。

GPU 相关的问题见 [平台与后端](https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/cn/platforms.md#gpu-常见问题)。

## 许可证与第三方组件

本仓库中由本项目编写的源代码和文档采用 [Apache License 2.0](https://github.com/sdcb/SimdPaddleOCR/blob/main/LICENSE) 发布。Apache-2.0 提供明确的专利授权条款，更适合公开发布的库和 NuGet 包。

模型资源和第三方代码不因本项目许可证而被重新授权：

- PP-OCRv6 DET/REC、TextLineOrientation CLS 及字典来自 PaddleOCR 生态，来源资料标记为 Apache-2.0；发布模型包时请保留来源和许可证说明。
- 文档理解与多语种模型包（PP-LCNet_x1_0_doc_ori、PP-DocLayoutV3、PP-DocLayoutV4、PP-LCNet_x1_0_table_cls、SLANet_plus、UVDoc、PP-OCRv4_mobile_seal_det、PP-OCRv5 各语种识别模型及字典）同样来自 PaddlePaddle，标记为 Apache-2.0；前后处理按 PaddleX（Apache-2.0）移植。
- 示例依赖遵循各自上游许可证。

完整的第三方归属和分发说明见 [`THIRD-PARTY-NOTICES.md`](https://github.com/sdcb/SimdPaddleOCR/blob/main/THIRD-PARTY-NOTICES.md)。PaddleOCR、PP-OCR 及相关名称归其各自权利人所有，本项目不代表官方，也不构成官方背书。

## 特别感谢

### AbcRed AI

感谢 [AbcRed AI](https://ai.abc.red/account/register?inviteCode=dvgkwx4w) 对本项目的赞助支持。

本项目中大量深度优化，包括 SIMD 算子、GPU 后端、Vulkan / Metal Shader 等，都离不开 AI 编程助手的深度参与。AbcRed AI 提供的充足模型额度，让这些高强度的优化迭代得以持续进行。

AbcRed AI 提供 GPT、DeepSeek 等主流大模型的 API 服务，兼容 OpenAI 接口，方便接入各类 AI 编程工具。

👉 [点击注册 AbcRed AI](https://ai.abc.red/account/register?inviteCode=dvgkwx4w)（邀请码：`dvgkwx4w`）

## 微信群

![](https://io.starworks.cc:88/cv-public/2026/ocr-wxg-qr.png?1210)

如果微信群二维码过期了，请加入 QQ 群 [C#/.NET计算机视觉技术交流 579060605](https://qm.qq.com/q/bPw5jAK4qk)。
