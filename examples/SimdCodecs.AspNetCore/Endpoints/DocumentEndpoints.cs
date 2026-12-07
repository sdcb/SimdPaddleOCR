using System.Buffers;
using System.ComponentModel;
using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

internal static class DocumentEndpoints
{
    public static void MapDocumentEndpoints(this WebApplication app)
    {
        app.MapPost("/api/ocr/layout", AnalyzeLayoutAsync)
            .DisableAntiforgery()
            .WithName("AnalyzeLayout")
            .WithTags("Document")
            .WithSummary("版面分析（PP-DocLayoutV4）")
            .WithDescription("把整页文档切成标题、正文、表格、图片、公式、印章等 25 类区域，返回类别、矩形、四边形角点和阅读顺序，以及页面形变（旋转、剪切、透视）和据此规划的区域矫正方式。首次调用加载约 131 MB 模型。")
            .Produces<LayoutResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<ImageUpload>("multipart/form-data");

        app.MapPost("/api/ocr/table", RecognizeTableAsync)
            .DisableAntiforgery()
            .WithName("RecognizeTable")
            .WithTags("Document")
            .WithSummary("表格识别（有线 / 无线分类 + SLANet_plus 结构 + OCR 合并）")
            .WithDescription("输入一张表格裁剪图：先分类有线表 / 无线表，再识别表格结构，最后用 model 指定的中文 OCR 读出文字并填入单元格，返回完整 HTML。")
            .Produces<TableResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<DetectUpload>("multipart/form-data");

        app.MapPost("/api/ocr/unwarp", UnwarpDocumentAsync)
            .DisableAntiforgery()
            .WithName("UnwarpDocument")
            .WithTags("Document")
            .WithSummary("文档展平（UVDoc）")
            .WithDescription("把拍照时弯曲、褶皱、透视变形的文档展平，返回同尺寸图片（format=png 默认，或 jpeg），各阶段耗时写在响应头 X-Elapsed-Ms；" +
                "format=json 时返回 JSON（JPEG base64 + 耗时）。")
            .Produces(StatusCodes.Status200OK, contentType: "image/png")
            .Produces<UnwarpResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<UnwarpUpload>("multipart/form-data");

        app.MapPost("/api/ocr/seal", RecognizeSealAsync)
            .DisableAntiforgery()
            .WithName("RecognizeSeal")
            .WithTags("Document")
            .WithSummary("印章文字识别（PP-OCRv4_mobile_seal_det + 拉直 + 中文识别）")
            .WithDescription("检测圆形 / 椭圆形印章上的弧形文字，沿轮廓展开成水平长条后用 model 指定的中文识别模型识别。")
            .Produces<SealResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<DetectUpload>("multipart/form-data");
    }

    public static async Task<IResult> AnalyzeLayoutAsync(
        [FromForm] ImageUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        Stopwatch total = Stopwatch.StartNew();
        (PixelBuffer? image, double decodeMs, IResult? error) = await DecodeUploadedImageAsync(upload.File, engine, options, cancellationToken);
        if (error is not null || image is null)
            return error!;

        using (image)
        {
            try
            {
                Stopwatch stage = Stopwatch.StartNew();
                PaddleOcrLayoutResult page = extensions.Layout.Analyze(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                var rectifier = new PaddleOcrLayoutRectifier(page.Deformation, image.Width, image.Height);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();
                PaddleOcrPageDeformation d = page.Deformation ?? default;

                return Results.Ok(new LayoutResponse(
                    image.Width,
                    image.Height,
                    [.. page.Regions.Select(r => new LayoutRegionDto(
                        r.Label, r.ClassId, r.Score, [r.X1, r.Y1, r.X2, r.Y2],
                        [.. r.Polygon.Select(p => new[] { p.X, p.Y })], r.Order))],
                    new PageDeformationDto(d.RollDegrees, d.QuadrantConfidence, d.ShearDegrees, d.KeystoneX, d.KeystoneY),
                    new PageCorrectionDto(
                        rectifier.Kind switch
                        {
                            PaddleOcrPageCorrectionKind.QuarterTurn => "quarter_turn",
                            PaddleOcrPageCorrectionKind.Homography => "homography",
                            _ => "none",
                        },
                        rectifier.QuarterTurns, rectifier.Homography),
                    GetBuildConfiguration(),
                    Elapsed(decodeMs, inferenceMs, total)));
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    public static async Task<IResult> RecognizeTableAsync(
        [FromForm] DetectUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        if (!engine.TryNormalizeModel(upload.Model, out string model))
            return Results.BadRequest(new OcrError("模型必须是 tiny、small 或 medium。"));

        Stopwatch total = Stopwatch.StartNew();
        (PixelBuffer? image, double decodeMs, IResult? error) = await DecodeUploadedImageAsync(upload.File, engine, options, cancellationToken);
        if (error is not null || image is null)
            return error!;

        using (image)
        {
            try
            {
                Stopwatch stage = Stopwatch.StartNew();
                PaddleOcrTableClassification type = extensions.TableClassifier.Classify(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                PaddleOcrTableStructure structure = extensions.TableStructure.Recognize(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                PaddleOcrAll ocr = await engine.GetAsync(model);
                PaddleOcrResult text = ocr.Run(image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                string html = PaddleOcrTableRecognition.Merge(structure, text.Lines);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();

                return Results.Ok(new TableResponse(
                    type.Type.ToString(),
                    type.Score,
                    structure.Score,
                    html,
                    structure.Html,
                    [.. structure.Cells.Select(c => new TableCellDto([c.X1, c.Y1, c.X2, c.Y2]))],
                    text.Lines.Length,
                    model,
                    GetBuildConfiguration(),
                    Elapsed(decodeMs, inferenceMs, total)));
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    public static async Task<IResult> UnwarpDocumentAsync(
        [FromForm] UnwarpUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        HttpResponse response,
        CancellationToken cancellationToken)
    {
        string format = string.IsNullOrWhiteSpace(upload.Format) ? "png" : upload.Format.Trim().ToLowerInvariant();
        if (format is "jpg") format = "jpeg";
        if (format is not ("png" or "jpeg" or "json"))
            return Results.BadRequest(new OcrError("format 必须是 png、jpeg 或 json。"));

        Stopwatch total = Stopwatch.StartNew();
        (PixelBuffer? image, double decodeMs, IResult? error) = await DecodeUploadedImageAsync(upload.File, engine, options, cancellationToken);
        if (error is not null || image is null)
            return error!;

        using (image)
        {
            try
            {
                Stopwatch stage = Stopwatch.StartNew();
                byte[] flat = extensions.Unwarper.Unwarp(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;

                if (format == "json")
                {
                    ProcessedImageDto encoded = ProcessedImageDto.Jpeg(flat, image.Width, image.Height, cancellationToken);
                    total.Stop();
                    return Results.Ok(new UnwarpResponse(encoded, GetBuildConfiguration(), Elapsed(decodeMs, inferenceMs, total)));
                }

                MemoryStream output = new();
                ImageCodecs.Encode(flat, image.Width, image.Height, PixelFormat.Bgr24,
                    format == "png" ? ImageFormat.Png : ImageFormat.Jpeg, output, cancellationToken: cancellationToken);
                output.Position = 0;
                total.Stop();

                response.Headers["X-Elapsed-Ms"] =
                    $"decode={decodeMs:F1};inference={inferenceMs:F1};total={total.Elapsed.TotalMilliseconds:F1}";
                return Results.File(output, format == "png" ? "image/png" : "image/jpeg");
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    public static async Task<IResult> RecognizeSealAsync(
        [FromForm] DetectUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        if (!engine.TryNormalizeModel(upload.Model, out string model))
            return Results.BadRequest(new OcrError("模型必须是 tiny、small 或 medium。"));

        Stopwatch total = Stopwatch.StartNew();
        (PixelBuffer? image, double decodeMs, IResult? error) = await DecodeUploadedImageAsync(upload.File, engine, options, cancellationToken);
        if (error is not null || image is null)
            return error!;

        using (image)
        {
            try
            {
                Stopwatch stage = Stopwatch.StartNew();
                PaddleOcrAll ocr = await engine.GetAsync(model);
                PaddleOcrSealRecognizer seal = new(extensions.SealDetector, ocr.Recognizer);
                PaddleOcrSealLine[] lines = seal.Run(image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();

                return Results.Ok(new SealResponse(
                    [.. lines.Select(l => new SealLineDto(
                        l.Text, l.Score, l.Region.Score, [.. l.Region.Polygon.Select(p => new[] { p.X, p.Y })]))],
                    model,
                    GetBuildConfiguration(),
                    Elapsed(decodeMs, inferenceMs, total)));
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }
}
