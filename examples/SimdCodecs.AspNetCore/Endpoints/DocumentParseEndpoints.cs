using System.ComponentModel;
using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

/// <summary>
/// <c>/api/document</c>: optional orientation and unwarping, PP-DocLayoutV4 layout, then each region is cropped
/// with <see cref="PaddleOcrLayoutRectifier"/> and read by the model that fits it (OCR, table, seal).
/// </summary>
internal static class DocumentParseEndpoints
{
    /// <summary>Layout classes that hold no text our models can read.</summary>
    private static readonly HashSet<string> SkippedLabels = new(StringComparer.Ordinal)
    {
        "image", "chart", "header_image", "footer_image", "display_formula", "inline_formula",
    };

    public static void MapDocumentParseEndpoints(this WebApplication app)
    {
        app.MapPost("/api/document", ParseDocumentAsync)
            .DisableAntiforgery()
            .WithName("ParseDocument")
            .WithTags("Document")
            .WithSummary("文档解析（方向 → 展平 → 版面 → 按区域 OCR / 表格 / 印章）")
            .WithDescription("可选整页方向校正和 UVDoc 展平后，用 PP-DocLayoutV4 切分区域，按页面形变矫正裁剪每个区域，" +
                "再按类别处理：table 走表格识别（输出 HTML），seal 走印章识别，image / chart / 公式不识别，其余区域做 OCR。" +
                "regions 按阅读顺序排列（不参与排序的区域排在后面）；区域内的行、单元格、印章轮廓坐标相对该区域的裁剪图。" +
                "首次调用加载版面（约 131 MB）、表格、印章模型。")
            .Produces<DocumentResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<DocumentUpload>("multipart/form-data");
    }

    private static async Task<IResult> ParseDocumentAsync(
        [FromForm] DocumentUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        if (!engine.TryNormalizeModel(upload.Model, out string model))
            return Results.BadRequest(new OcrError("模型必须是 tiny、small 或 medium。"));
        if (!TryResolveLanguage(upload.Language, options, out string? language, out IResult? languageError))
            return languageError!;

        Stopwatch total = Stopwatch.StartNew();
        (PixelBuffer? image, double decodeMs, IResult? error) = await DecodeUploadedImageAsync(upload.File, engine, options, cancellationToken);
        if (error is not null || image is null)
            return error!;

        using (image)
        {
            try
            {
                PreparedPage page = PreparedPage.Prepare(image,
                    upload.DocumentOrientation ?? options.DefaultDocumentOrientation, upload.Unwarp, engine, extensions);

                Stopwatch stage = Stopwatch.StartNew();
                PaddleOcrLayoutResult layout = extensions.Layout.Analyze(
                    page.Pixels, page.Width, page.Height, page.Stride, ImagePixelFormat.Bgr24);
                var rectifier = new PaddleOcrLayoutRectifier(layout.Deformation, page.Width, page.Height);
                double layoutMs = stage.Elapsed.TotalMilliseconds;

                stage.Restart();
                bool readTables = upload.Table ?? true;
                bool readSeals = upload.Seal ?? true;
                PaddleOcrAll ocr = await engine.GetAsync(model, language);
                // Seals are Chinese text: use the v6 recognizer even when a PP-OCRv5 language reads the rest.
                PaddleOcrRecognizer? sealRecognizer = language is null ? ocr.Recognizer : null;

                List<DocumentRegionDto> regions = [];
                foreach (PaddleOcrLayoutRegion region in OrderRegions(layout.Regions))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    DocumentRegionDto dto = new(region.Label, "skipped", region.Order, region.Score,
                        [region.X1, region.Y1, region.X2, region.Y2],
                        [.. region.Polygon.Select(p => new[] { p.X, p.Y })]);

                    string kind = region.Label switch
                    {
                        "table" => readTables ? "table" : "text",
                        "seal" => readSeals ? "seal" : "skipped",
                        _ when SkippedLabels.Contains(region.Label) => "skipped",
                        _ => "text",
                    };
                    if (kind == "skipped")
                    {
                        regions.Add(dto);
                        continue;
                    }

                    PaddleOcrImage crop = rectifier.Crop(page.Pixels, page.Stride, region);
                    if (crop.IsEmpty)
                    {
                        regions.Add(dto);
                        continue;
                    }

                    if (kind == "seal")
                    {
                        sealRecognizer ??= (await engine.GetAsync(model)).Recognizer;
                        regions.Add(ReadSeal(dto, crop, sealRecognizer, extensions));
                    }
                    else
                    {
                        regions.Add(kind == "table" ? ReadTable(dto, crop, ocr, extensions) : ReadText(dto, crop, ocr));
                    }
                }
                double regionsMs = stage.Elapsed.TotalMilliseconds;
                ProcessedImageDto? processed = page.EncodeIfTransformed(cancellationToken);
                total.Stop();

                PaddleOcrPageDeformation d = layout.Deformation ?? default;
                return Results.Ok(new DocumentResponse(
                    page.Width,
                    page.Height,
                    string.Join("\n", regions.Where(r => r.Text is { Length: > 0 }).Select(r => r.Text)),
                    [.. regions],
                    new PageDeformationDto(d.RollDegrees, d.QuadrantConfidence, d.ShearDegrees, d.KeystoneX, d.KeystoneY),
                    ToCorrectionDto(rectifier),
                    model,
                    GetBuildConfiguration(),
                    new DocumentElapsedMs(
                        Math.Round(decodeMs, 1),
                        page.OrientationMs,
                        page.UnwarpMs,
                        Math.Round(layoutMs, 1),
                        Math.Round(regionsMs, 1),
                        Math.Round(total.Elapsed.TotalMilliseconds, 1)))
                {
                    Language = language,
                    DocumentOrientation = page.Orientation,
                    ProcessedImage = processed,
                });
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    /// <summary>Reading order first (Order ascending), then the unordered regions in model output order.</summary>
    private static IEnumerable<PaddleOcrLayoutRegion> OrderRegions(IReadOnlyList<PaddleOcrLayoutRegion> regions) =>
        regions.Select((r, i) => (r, i))
            .OrderBy(x => x.r.Order is null ? 1 : 0)
            .ThenBy(x => x.r.Order ?? 0)
            .ThenBy(x => x.i)
            .Select(x => x.r);

    private static DocumentRegionDto ReadText(DocumentRegionDto dto, PaddleOcrImage crop, PaddleOcrAll ocr)
    {
        PaddleOcrResult result = ocr.Run(crop.Pixels, crop.Width, crop.Height);
        return dto with
        {
            Kind = "text",
            Text = result.Text,
            Lines = [.. result.Lines.Select(l => new DocumentLineDto(l.Text, l.RecognitionScore,
                [[l.Box.X1, l.Box.Y1], [l.Box.X2, l.Box.Y2], [l.Box.X3, l.Box.Y3], [l.Box.X4, l.Box.Y4]]))],
        };
    }

    private static DocumentRegionDto ReadTable(DocumentRegionDto dto, PaddleOcrImage crop, PaddleOcrAll ocr, ExtensionModels extensions)
    {
        PaddleOcrTableClassification type = extensions.TableClassifier.Classify(crop.Pixels, crop.Width, crop.Height);
        PaddleOcrTableStructure structure = extensions.TableStructure.Recognize(crop.Pixels, crop.Width, crop.Height);
        PaddleOcrResult text = ocr.Run(crop.Pixels, crop.Width, crop.Height);
        return dto with
        {
            Kind = "table",
            Text = text.Text,
            Table = new DocumentTableDto(
                type.Type.ToString(),
                type.Score,
                structure.Score,
                PaddleOcrTableRecognition.Merge(structure, text.Lines),
                [.. structure.Cells.Select(c => new TableCellDto([c.X1, c.Y1, c.X2, c.Y2]))]),
        };
    }

    private static DocumentRegionDto ReadSeal(DocumentRegionDto dto, PaddleOcrImage crop, PaddleOcrRecognizer recognizer, ExtensionModels extensions)
    {
        PaddleOcrSealLine[] lines = new PaddleOcrSealRecognizer(extensions.SealDetector, recognizer)
            .Run(crop.Pixels, crop.Width, crop.Height);
        return dto with
        {
            Kind = "seal",
            Text = string.Join("\n", lines.Select(l => l.Text).Where(t => t.Length > 0)),
            Seal = [.. lines.Select(l => new SealLineDto(
                l.Text, l.Score, l.Region.Score, [.. l.Region.Polygon.Select(p => new[] { p.X, p.Y })]))],
        };
    }
}

internal sealed class DocumentUpload
{
    [Description("文档图片（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }

    [Description("OCR 模型：tiny（默认）、small 或 medium，用于文字区域、表格文字和印章识别。")]
    public string? Model { get; init; }

    [Description("文字区域和表格用的识别语种（PP-OCRv5 语种代码，或 zh）；不传则使用 OCR__DefaultLanguage。印章始终用中文模型。")]
    public string? Language { get; init; }

    [Description("为 true 时先做 0°/90°/180°/270° 整页方向校正；不传则使用服务端默认配置。")]
    public bool? DocumentOrientation { get; init; }

    [Description("为 true 时（方向校正之后）先用 UVDoc 展平。")]
    public bool Unwarp { get; init; }

    [Description("为 false 时表格区域按普通文字识别（不出 HTML）；默认 true。")]
    public bool? Table { get; init; }

    [Description("为 false 时跳过印章区域；默认 true。")]
    public bool? Seal { get; init; }
}
