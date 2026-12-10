# 文档理解

**中文** | [English](../en/document.md)

文档理解的模型都是 PaddlePaddle 官方 ONNX 导出**原样**加载（不经 onnxsim 化简、不固定输入尺寸），模型包在 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models)。它们是独立入口，不在 `PaddleOcrAll` 里；每个入口都接受交错像素（默认 `Bgr24`，`stride = 0` 表示紧密排列），线程安全，构造时可通过 Options 选择 `Backend`。CPU 推理默认每次调用使用全部逻辑处理器（最多 16 个），可用 `IntraOpThreads` 指定。

| 能力 | 入口 | 模型包 | 上游模型 |
|---|---|---|---|
| 整页方向（0°/90°/180°/270°） | `PaddleOcrDocumentOrientationClassifier` + `PaddleOcrDocumentRotation` | `Sdcb.SimdPaddleOCR.Models.DocumentOrientation` | `PP-LCNet_x1_0_doc_ori` |
| 版面分析（25 类区域 + 阅读顺序） | `PaddleOcrLayoutDetector` + `PaddleOcrLayoutRectifier` | `Sdcb.SimdPaddleOCR.Models.DocLayoutV4`（130.5 MB）或 `DocLayoutV3`（124.5 MB） | `PP-DocLayoutV4` / `PP-DocLayoutV3` |
| 表格分类（有线 / 无线） | `PaddleOcrTableClassifier` | `Sdcb.SimdPaddleOCR.Models.TableClassification`（6.5 MB） | `PP-LCNet_x1_0_table_cls` |
| 表格结构（HTML + 单元格框） | `PaddleOcrTableStructureRecognizer` + `PaddleOcrTableRecognition.Merge` | `Sdcb.SimdPaddleOCR.Models.TableStructure`（7.4 MB） | `SLANet_plus` |
| 文档展平 | `PaddleOcrDocumentUnwarper` | `Sdcb.SimdPaddleOCR.Models.DocumentUnwarping`（30.2 MB） | `UVDoc` |
| 印章文字检测与识别 | `PaddleOcrSealDetector` + `PaddleOcrSealRecognizer` | `Sdcb.SimdPaddleOCR.Models.SealDetection`（4.5 MB） | `PP-OCRv4_mobile_seal_det`（paddle2onnx 自行导出） |

前后处理按 PaddleX 3.7 移植（PP-DocLayoutV4 按 3.8），并用 PaddleX 的输出逐项比对（`test/assets/v3/goldens/`）。各后端的支持情况见 [平台与后端](platforms.md#文档理解与多语种模型)，延时与内存见 [`perf.md` 的 3.0 汇总](../perf.md#30-新模型)。

手机拍文档建议的顺序是：方向校正 → 展平 → OCR（或版面分析）。

## 整页方向校正

扫描件或照片整页转了 90°/180°/270° 时，可以在 OCR 之前先识别方向、把页面转正：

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

500×500 的图在 CPU 上约 3 ms。感谢 [@hnlyf168](https://github.com/hnlyf168) 在 [#32](https://github.com/sdcb/SimdPaddleOCR/pull/32) 中的实现。

## 版面分析

`PaddleOcrLayoutDetector` 同时支持 PP-DocLayoutV4 和 V3，模型种类按输出自动识别，类别都是同样的 25 类（`text`、`paragraph_title`、`doc_title`、`table`、`image`、`display_formula`、`seal`、`header`、`footer` 等）。推荐 V4：

- 每个区域直接预测四边形（`r.Polygon` 是 4 个角点，左上起顺时针，不裁剪到图像内），阅读顺序由成对关系解码；
- `Analyze` 还返回页面形变估计（旋转、剪切、透视），可用来把歪斜的区域拉正；
- 同机比 V3 快：5800X CPU 约 163 ms / 页（V3 约 246 ms），RTX 3080 Ti Vulkan 约 29 ms（V3 约 35 ms）。

两者都常驻约 1 GB 内存。

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead());
PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
// page.Regions：区域列表；page.Deformation：RollDegrees、QuadrantConfidence、ShearDegrees、KeystoneX / KeystoneY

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

`r.Order` 是从 1 开始的阅读顺序，标题、表格、图片、页眉页脚等不参与排序的区域为 null（与 PaddleX 一致）。

区域里的文字要从整页 OCR 的结果里按位置取，PP-StructureV3 也是这样做的。不要对每个区域的裁剪图再跑一遍完整的 `ocr.Run`：只有一行字的区域裁出来是一条细长的图，文字检测会把它缩到 32 像素左右高，手机照片上很容易漏字、错字。整页 OCR 本身就会把每一行按自己的四边形单独拉正后再识别，倾斜的照片也能读。上面按区域框分配的写法比较简单；Docker 服务端按区域四边形和覆盖比例分配，并在区域内按行排序，见 [DocumentLines.cs](../../examples/SimdPaddleOCR.Server/Inference/DocumentLines.cs)。页面转了 90° 的倍数时（`page.Deformation` 的 `RollDegrees` 接近 ±90 / 180），先用整页方向分类或 `PaddleOcrDocumentRotation` 转正再识别。

### 区域裁剪

`PaddleOcrLayoutRectifier` 把区域裁成图片，交给需要区域图的模型，比如表格结构识别、印章，或者视觉语言模型。它的做法与 PaddleOCR-VL 识别前相同（PaddleX 3.8 的 `page_rectify` + `CropByBoxes`），每页只规划一次（`rectifier.Kind`）：

- 形变不确定（象限置信度 < 0.9）或可以忽略（残余旋转、剪切、透视都 < 2°）：直接裁剪；
- 页面只是转了 90° 的倍数：裁剪后无损旋转；
- 其它情况：每个区域都经同一个页面单应矩阵重采样，按区域自身轮廓取景，像素数保持不变。

重采样和掩码按 OpenCV 4.10 的定点算法移植，喂同样的像素时与 PaddleX 的裁剪结果逐字节一致。

V3 只用 `Detect` 也可以，`r.Polygon` 是由掩码求得的区域轮廓。输入在内部不保持比例缩放到 800×800。V3 没有形变输出，`page.Deformation` 为 null，`PaddleOcrLayoutRectifier` 退化为按轮廓直接裁剪：

```csharp
using Sdcb.SimdPaddleOCR.Models.DocLayoutV3;

using var layout = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead());
foreach (PaddleOcrLayoutRegion r in layout.Detect(bgr, width, height))
    Console.WriteLine($"{r.Order?.ToString() ?? "-"} {r.Label} {r.Score:F2} [{r.X1},{r.Y1},{r.X2},{r.Y2}]");
```

## 表格识别（分类 → 结构 → 与 OCR 合并）

```csharp
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.Models.TableStructure;

using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default);
using var tableCls = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead());
using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());

// table：一张表格裁剪图（可以先用版面分析找到 table 区域再裁剪）
PaddleOcrTableClassification kind = tableCls.Classify(table, tw, th);              // Wired / Wireless
PaddleOcrTableStructure s = structure.Recognize(table, tw, th);                    // HTML 结构 token + 单元格框
string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(table, tw, th).Lines);    // 完整 HTML 表格
```

`Merge` 按 PaddleX 的规则把每行文字放进 IoU 最大的单元格。如果 OCR 是在整页上跑的、表格结构是在裁剪图上识别的，传 `tableX` / `tableY`（裁剪图左上角在整页中的位置），单元格框会映射到整页坐标并裁剪到表格范围内。SLANet 的自回归解码（ONNX `Loop`）在 CPU / Vulkan / Metal 上都在引擎内原生执行。

## 文档展平

```csharp
using Sdcb.SimdPaddleOCR.Models.DocumentUnwarping;

using var unwarper = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead());
byte[] flat = unwarper.Unwarp(photo, width, height);   // 同尺寸、同像素格式（默认 Bgr24）
PaddleOcrResult result = ocr.Run(flat, width, height);
```

原尺寸推理，默认上限 1600 万像素（`PaddleOcrDocumentUnwarperOptions.MaxImagePixels`）。

## 印章文字识别

```csharp
using Sdcb.SimdPaddleOCR.Models.SealDetection;

using PaddleOcrModelSet models = PaddleOcrModelSet.Load(ChineseV6MediumModels.Default);
using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span);
using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
var seal = new PaddleOcrSealRecognizer(detector, recognizer);       // 借用两者，不负责释放
foreach (PaddleOcrSealLine line in seal.Run(bgr, width, height))
    Console.WriteLine($"{line.Text} ({line.Score:F2})");
```

检测输出多边形；弧形文字沿多边形分段展开成水平长条（PaddleX `AutoRectifier` 的做法），再交给识别模型。印章文字建议用 medium 识别模型。也可以单独调用 `detector.Detect` 和 `PaddleOcrSealDetector.Rectify`。
