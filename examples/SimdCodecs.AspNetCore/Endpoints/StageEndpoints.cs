using System.Buffers;
using System.ComponentModel;
using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

internal static class StageEndpoints
{
    public static void MapStageEndpoints(this WebApplication app)
    {
        app.MapPost("/api/ocr/orientation", ClassifyDocumentOrientationAsync)
            .DisableAntiforgery()
            .WithName("ClassifyDocumentOrientation")
            .WithTags("OCR Stages")
            .WithSummary("整页文档方向分类（0° / 90° / 180° / 270°）")
            .WithDescription("使用内置 PP-LCNet_x1_0_doc_ori 模型判断整页文档的旋转方向，返回顺时针偏转角度（同时也是扶正所需的逆时针旋转角度）和置信度。")
            .Produces<DocumentOrientationResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<ImageUpload>("multipart/form-data");

        app.MapPost("/api/ocr/detect", DetectTextAsync)
            .DisableAntiforgery()
            .WithName("DetectText")
            .WithTags("OCR Stages")
            .WithSummary("仅执行文本检测（DET）")
            .WithDescription("复用共享 PaddleOcrAll 实例中的检测模型，仅返回文本框坐标和检测置信度，不执行分类与识别。")
            .Produces<OcrDetectResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<DetectUpload>("multipart/form-data");

        app.MapPost("/api/ocr/classify", ClassifyTextLineAsync)
            .DisableAntiforgery()
            .WithName("ClassifyTextLine")
            .WithTags("OCR Stages")
            .WithSummary("仅执行文本行方向分类（CLS，0° / 180°）")
            .WithDescription("复用共享 PaddleOcrAll 实例中的文本行方向分类模型，对单行裁剪图片判断 0° 或 180° 方向。")
            .Produces<OcrClassifyResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<ImageUpload>("multipart/form-data");

        app.MapPost("/api/ocr/recognize", RecognizeTextLineAsync)
            .DisableAntiforgery()
            .WithName("RecognizeTextLine")
            .WithTags("OCR Stages")
            .WithSummary("仅执行单行文本识别（REC）")
            .WithDescription("复用共享 PaddleOcrAll 实例中的识别模型，对单行裁剪图片直接运行 CTC 识别；characters=true 时额外返回逐字框。" +
                "表单字段 language（korean / eslav / cyrillic / arabic / th / el / devanagari / ta / te / latin / en）改用对应的 PP-OCRv5 语种模型，" +
                "未传时使用 OCR__DefaultLanguage（空则用中文 model）。阿拉伯文等从右往左的文字按逻辑顺序返回。")
            .Produces<OcrRecognizeResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<RecognizeUpload>("multipart/form-data");
    }

    public static async Task<IResult> ClassifyDocumentOrientationAsync(
        [FromForm] ImageUpload upload,
        OcrEngine engine,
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
                PaddleOcrDocumentOrientationClassifier classifier = engine.GetDocumentOrientationClassifier();
                PaddleOcrDocumentOrientationResult result = classifier.Classify(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();

                return Results.Ok(new DocumentOrientationResponse(
                    result.Label,
                    result.OrientationDegrees,
                    result.Score,
                    image.Width,
                    image.Height,
                    GetBuildConfiguration(),
                    new StageElapsedMs(
                        Math.Round(decodeMs, 1),
                        Math.Round(inferenceMs, 1),
                        Math.Round(total.Elapsed.TotalMilliseconds, 1))));
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    public static async Task<IResult> DetectTextAsync(
        [FromForm] DetectUpload upload,
        OcrEngine engine,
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
                PaddleOcrDetectionResult result = ocr.Detector.Detect(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();

                return Results.Ok(new OcrDetectResponse(
                    result.Boxes.Length,
                    result.ResizedWidth,
                    result.ResizedHeight,
                    model,
                    GetBuildConfiguration(),
                    new StageElapsedMs(
                        Math.Round(decodeMs, 1),
                        Math.Round(inferenceMs, 1),
                        Math.Round(total.Elapsed.TotalMilliseconds, 1)),
                    [.. result.Boxes.Select(ToDetectionBoxDto)]));
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    public static async Task<IResult> ClassifyTextLineAsync(
        [FromForm] ImageUpload upload,
        OcrEngine engine,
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
                PaddleOcrClassifier classifier = await engine.GetClassifierAsync();
                PaddleOcrClassificationResult result = classifier.Classify(
                    image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();

                return Results.Ok(new OcrClassifyResponse(
                    result.Label,
                    result.OrientationDegrees,
                    result.Score,
                    result.ResizedWidth,
                    GetBuildConfiguration(),
                    new StageElapsedMs(
                        Math.Round(decodeMs, 1),
                        Math.Round(inferenceMs, 1),
                        Math.Round(total.Elapsed.TotalMilliseconds, 1))));
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }

    public static async Task<IResult> RecognizeTextLineAsync(
        [FromForm] RecognizeUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        string? language;
        if (!string.IsNullOrWhiteSpace(upload.Language))
        {
            if (!ExtensionModels.TryNormalizeLanguage(upload.Language, out string name))
                return Results.BadRequest(new OcrError($"language 必须是 {string.Join("、", ExtensionModels.Languages)} 之一。"));
            language = name;
        }
        else
        {
            language = options.GetNormalizedDefaultLanguage();
        }

        string model = "";
        if (language is null && !engine.TryNormalizeModel(upload.Model, out model))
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
                PaddleOcrRecognizer recognizer = language is null
                    ? (await engine.GetAsync(model)).Recognizer
                    : extensions.GetRecognizer(language);
                PaddleOcrRecognitionResult result = upload.Characters
                    ? recognizer.Recognize(image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24, new PaddleOcrRunOptions { ReturnCtcAlignment = true })
                    : recognizer.Recognize(image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                double inferenceMs = stage.Elapsed.TotalMilliseconds;
                total.Stop();

                OcrCharacterDto[]? characters = null;
                if (upload.Characters)
                {
                    PaddleOcrDetectionBox fullCrop = new(0, 0, image.Width, 0, image.Width, image.Height, 0, image.Height, 1f);
                    characters = [.. PaddleOcrCharacterBoxes.Estimate(fullCrop, result).Select(ToCharacterDto)];
                }

                return Results.Ok(new OcrRecognizeResponse(
                    result.Text,
                    result.Score,
                    result.EmittedCount,
                    result.ResizedWidth,
                    result.TimeSteps,
                    language is null ? model : $"v5-{language}",
                    GetBuildConfiguration(),
                    new StageElapsedMs(
                        Math.Round(decodeMs, 1),
                        Math.Round(inferenceMs, 1),
                        Math.Round(total.Elapsed.TotalMilliseconds, 1)))
                {
                    Characters = characters
                });
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }
}
