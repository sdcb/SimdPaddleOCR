# 多语种识别（PP-OCRv5）

**中文** | [English](../en/multilingual.md)

PP-OCRv6 支持中文、英文、日文（tiny 不含日文）和几十种拉丁文字语言，但不支持韩文、俄文、阿拉伯文等。PP-OCRv5 语种包只带识别模型和字典，可以直接用于单行识别，也可以搭配 v6 的检测模型组成完整流水线：

```csharp
using Sdcb.SimdPaddleOCR.Models.ArabicV5;
using Sdcb.SimdPaddleOCR.Models.KoreanV5;
using Sdcb.SimdPaddleOCR.Models.TextLineOrientation;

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

每个包还提供 `OpenInferenceConfig()`（官方 `inference.yml` 原文）和 `ReadDictionary()`。上游模型均为 `*_PP-OCRv5_mobile_rec`，模型包在 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models)。

| 语种 | 包 | 版本 | 入口类 | 输出类数（含 blank 与空格） |
|---|---|---|---|---:|
| 韩文、英文 | `Sdcb.SimdPaddleOCR.Models.KoreanV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.KoreanV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.KoreanV5) | `KoreanV5Model` | 11947 |
| 俄、白俄、乌克兰、英 | `Sdcb.SimdPaddleOCR.Models.EastSlavicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EastSlavicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EastSlavicV5) | `EastSlavicV5Model` | 519 |
| 西里尔文字大集合（含哈萨克、塞尔维亚、保加利亚、蒙古等） | `Sdcb.SimdPaddleOCR.Models.CyrillicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.CyrillicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.CyrillicV5) | `CyrillicV5Model` | 852 |
| 阿拉伯、波斯、维吾尔、乌尔都、普什图等（从右往左） | `Sdcb.SimdPaddleOCR.Models.ArabicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ArabicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ArabicV5) | `ArabicV5Model` | 749 |
| 泰文、英文 | `Sdcb.SimdPaddleOCR.Models.ThaiV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ThaiV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ThaiV5) | `ThaiV5Model` | 526 |
| 希腊文、英文 | `Sdcb.SimdPaddleOCR.Models.GreekV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.GreekV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.GreekV5) | `GreekV5Model` | 356 |
| 印地、马拉地、尼泊尔等（天城文） | `Sdcb.SimdPaddleOCR.Models.DevanagariV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DevanagariV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DevanagariV5) | `DevanagariV5Model` | 570 |
| 泰米尔文 | `Sdcb.SimdPaddleOCR.Models.TamilV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TamilV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TamilV5) | `TamilV5Model` | 515 |
| 泰卢固文 | `Sdcb.SimdPaddleOCR.Models.TeluguV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TeluguV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TeluguV5) | `TeluguV5Model` | 542 |
| 约 46 种拉丁文字语言 | `Sdcb.SimdPaddleOCR.Models.LatinV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.LatinV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.LatinV5) | `LatinV5Model` | 838 |
| 英文 | `Sdcb.SimdPaddleOCR.Models.EnglishV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EnglishV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EnglishV5) | `EnglishV5Model` | 438 |
