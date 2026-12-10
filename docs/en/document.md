# Document understanding

[中文](../cn/document.md) | **English**

The document models load PaddlePaddle's official ONNX exports **as they are** (no onnxsim, no pinned input shapes); the model packages live in [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models). They are standalone entry points, not part of `PaddleOcrAll`. Every entry point takes interleaved pixels (default `Bgr24`, `stride = 0` for tightly packed rows), is thread-safe, and takes a `Backend` in its options. CPU inference uses every logical processor (up to 16) per call by default; set `IntraOpThreads` to change it.

| Capability | Entry point | Model package | Upstream model |
|---|---|---|---|
| Page orientation (0°/90°/180°/270°) | `PaddleOcrDocumentOrientationClassifier` + `PaddleOcrDocumentRotation` | `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` | `PP-LCNet_x1_0_doc_ori` |
| Layout analysis (25 region classes + reading order) | `PaddleOcrLayoutDetector` + `PaddleOcrLayoutRectifier` | `Sdcb.SimdPaddleOCR.Models.DocLayoutV4` (130.5 MB) or `DocLayoutV3` (124.5 MB) | `PP-DocLayoutV4` / `PP-DocLayoutV3` |
| Table classification (wired / wireless) | `PaddleOcrTableClassifier` | `Sdcb.SimdPaddleOCR.Models.TableClassification` (6.5 MB) | `PP-LCNet_x1_0_table_cls` |
| Table structure (HTML + cell boxes) | `PaddleOcrTableStructureRecognizer` + `PaddleOcrTableRecognition.Merge` | `Sdcb.SimdPaddleOCR.Models.TableStructure` (7.4 MB) | `SLANet_plus` |
| Document unwarping | `PaddleOcrDocumentUnwarper` | `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping` (30.2 MB) | `UVDoc` |
| Seal (stamp) text detection and recognition | `PaddleOcrSealDetector` + `PaddleOcrSealRecognizer` | `Sdcb.SimdPaddleOCR.Models.SealDetection` (4.5 MB) | `PP-OCRv4_mobile_seal_det` (exported with paddle2onnx) |

Pre- and post-processing are ported from PaddleX 3.7 (3.8 for PP-DocLayoutV4) and checked against PaddleX's own output (`test/assets/v3/goldens/`). Backend support is in [Platforms and backends](platforms.md#document-and-multilingual-models); latency and memory are in [the 3.0 summary of `perf.md`](../perf.md#30-新模型) (Chinese).

For phone photos of documents: orientation → unwarping → OCR (or layout analysis).

## Page orientation

When a scan or photo is turned by 90°/180°/270°, detect the orientation and turn the page upright before OCR:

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

A 500×500 image takes about 3 ms on the CPU. Thanks to [@hnlyf168](https://github.com/hnlyf168) for the implementation in [#32](https://github.com/sdcb/SimdPaddleOCR/pull/32).

## Layout analysis

`PaddleOcrLayoutDetector` runs both PP-DocLayoutV4 and V3; the model kind is recognized from its outputs, and both use the same 25 classes (`text`, `paragraph_title`, `doc_title`, `table`, `image`, `display_formula`, `seal`, `header`, `footer`, ...). V4 is recommended:

- it predicts a quadrilateral per region (`r.Polygon` holds 4 corners, clockwise from top-left, not clamped to the image) and decodes the reading order from pairwise relations;
- `Analyze` also returns a page deformation estimate (roll, shear, keystone), used to straighten skewed regions;
- it is faster than V3 on the same machine: about 163 ms per page on a 5800X CPU (V3: about 246 ms) and 29 ms on an RTX 3080 Ti with Vulkan (V3: about 35 ms).

Both keep about 1 GB resident.

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead());
PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
// page.Regions: the regions; page.Deformation: RollDegrees, QuadrantConfidence, ShearDegrees, KeystoneX / KeystoneY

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

`r.Order` is the 1-based reading order; titles, tables, images, headers, footers and other regions outside the reading flow have null (as in PaddleX).

Take the text of a region from the whole-page OCR by position, as PP-StructureV3 does. Do not run the full `ocr.Run` again on each region crop: a one-line region becomes a thin strip that text detection shrinks to about 32 pixels high, and on phone photos it drops or misreads characters. The whole-page OCR already straightens each line along its own quad before recognizing it, so tilted photos read fine. Assigning by region box as above is the simple version; the Docker server assigns by region quad and coverage and orders the lines within a region, see [DocumentLines.cs](../../examples/SimdPaddleOCR.Server/Inference/DocumentLines.cs). When the page is off by quarter turns (`page.Deformation.RollDegrees` near ±90 or 180), turn it upright first with the page orientation classifier or `PaddleOcrDocumentRotation`.

### Region crops

`PaddleOcrLayoutRectifier` cuts regions out as images for models that need one, such as table structure, seals or a vision-language model. It does what PaddleOCR-VL does before recognition (PaddleX 3.8 `page_rectify` + `CropByBoxes`) and plans once per page (`rectifier.Kind`):

- deformation unsure (quadrant confidence below 0.9) or negligible (residual roll, shear and keystone all below 2°): plain crops;
- page only a quarter turn off: each crop is rotated losslessly;
- otherwise: every region is resampled through one page homography, framed by its own outline, keeping its pixel count.

Resampling and masking are ported from OpenCV 4.10's fixed-point code: given the same pixels, the crops match PaddleX byte for byte.

With V3, `Detect` alone is enough; `r.Polygon` is the outline from the region mask. The page is resized to 800×800 without keeping the aspect ratio. V3 has no deformation output, so `page.Deformation` is null and `PaddleOcrLayoutRectifier` falls back to plain crops along the outline:

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV3;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead());
foreach (PaddleOcrLayoutRegion r in layout.Detect(bgr, width, height))
    Console.WriteLine($"{r.Order?.ToString() ?? "-"} {r.Label} {r.Score:F2} [{r.X1},{r.Y1},{r.X2},{r.Y2}]");
```

## Tables (classify → structure → merge with OCR)

```csharp
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.Models.TableStructure;

using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default);
using var tableCls = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead());
using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());

// table: a table crop (find the table regions with layout analysis first)
PaddleOcrTableClassification kind = tableCls.Classify(table, tw, th);              // Wired / Wireless
PaddleOcrTableStructure s = structure.Recognize(table, tw, th);                    // HTML structure tokens + cell boxes
string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(table, tw, th).Lines);    // complete HTML table
```

`Merge` follows PaddleX: each OCR line goes to the cell with the highest IoU. When OCR ran on the whole page and the structure on a crop, pass `tableX` / `tableY` (the crop's top-left corner in the page) and the cell boxes are moved to page coordinates and clipped to the table. SLANet's autoregressive decoder (an ONNX `Loop`) runs natively inside the engine on CPU, Vulkan and Metal.

## Document unwarping

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentUnwarping;

using var unwarper = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead());
byte[] flat = unwarper.Unwarp(photo, width, height);   // same size and pixel format (Bgr24 by default)
PaddleOcrResult result = ocr.Run(flat, width, height);
```

Runs at full resolution, up to 16M pixels by default (`PaddleOcrDocumentUnwarperOptions.MaxImagePixels`).

## Seal text

```csharp
using Sdcb.SimdPaddleOCR.Models.SealDetection;

using PaddleOcrModelSet models = PaddleOcrModelSet.Load(ChineseV6MediumModels.Default);
using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span);
using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
var seal = new PaddleOcrSealRecognizer(detector, recognizer);       // borrows both, does not dispose them
foreach (PaddleOcrSealLine line in seal.Run(bgr, width, height))
    Console.WriteLine($"{line.Text} ({line.Score:F2})");
```

Detection returns polygons; curved text is unrolled segment by segment into a horizontal strip (as PaddleX's `AutoRectifier` does) and then recognized. The medium recognition model is recommended for seals. `detector.Detect` and `PaddleOcrSealDetector.Rectify` are available separately.
