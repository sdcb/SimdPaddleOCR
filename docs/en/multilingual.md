# Multilingual recognition (PP-OCRv5)

[中文](../cn/multilingual.md) | **English**

PP-OCRv6 reads Chinese, English, Japanese (not in tiny) and dozens of Latin-script languages, but not Korean, Russian, Arabic and others. The PP-OCRv5 language packages ship the recognition model and dictionary only; use them for single lines, or pair them with a v6 detector for whole pages:

```csharp
using Sdcb.SimdPaddleOCR.Models.ArabicV5;
using Sdcb.SimdPaddleOCR.Models.KoreanV5;
using Sdcb.SimdPaddleOCR.Models.TextLineOrientation;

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

Each package also has `OpenInferenceConfig()` (the official `inference.yml`, verbatim) and `ReadDictionary()`. The upstream models are the `*_PP-OCRv5_mobile_rec` family; the packages live in [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models).

| Languages | Package | Version | Class | Output classes (incl. blank and space) |
|---|---|---|---|---:|
| Korean, English | `Sdcb.SimdPaddleOCR.Models.KoreanV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.KoreanV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.KoreanV5) | `KoreanV5Model` | 11947 |
| Russian, Belarusian, Ukrainian, English | `Sdcb.SimdPaddleOCR.Models.EastSlavicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EastSlavicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EastSlavicV5) | `EastSlavicV5Model` | 519 |
| Cyrillic scripts (Kazakh, Serbian, Bulgarian, Mongolian, ...) | `Sdcb.SimdPaddleOCR.Models.CyrillicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.CyrillicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.CyrillicV5) | `CyrillicV5Model` | 852 |
| Arabic, Persian, Uyghur, Urdu, Pashto, ... (right to left) | `Sdcb.SimdPaddleOCR.Models.ArabicV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ArabicV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ArabicV5) | `ArabicV5Model` | 749 |
| Thai, English | `Sdcb.SimdPaddleOCR.Models.ThaiV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.ThaiV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.ThaiV5) | `ThaiV5Model` | 526 |
| Greek, English | `Sdcb.SimdPaddleOCR.Models.GreekV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.GreekV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.GreekV5) | `GreekV5Model` | 356 |
| Hindi, Marathi, Nepali, ... (Devanagari) | `Sdcb.SimdPaddleOCR.Models.DevanagariV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.DevanagariV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DevanagariV5) | `DevanagariV5Model` | 570 |
| Tamil | `Sdcb.SimdPaddleOCR.Models.TamilV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TamilV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TamilV5) | `TamilV5Model` | 515 |
| Telugu | `Sdcb.SimdPaddleOCR.Models.TeluguV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.TeluguV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.TeluguV5) | `TeluguV5Model` | 542 |
| About 46 Latin-script languages | `Sdcb.SimdPaddleOCR.Models.LatinV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.LatinV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.LatinV5) | `LatinV5Model` | 838 |
| English | `Sdcb.SimdPaddleOCR.Models.EnglishV5` | [![NuGet](https://img.shields.io/nuget/v/Sdcb.SimdPaddleOCR.Models.EnglishV5.svg)](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.EnglishV5) | `EnglishV5Model` | 438 |
