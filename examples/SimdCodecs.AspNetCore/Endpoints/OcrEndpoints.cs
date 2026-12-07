using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

internal static class OcrEndpoints
{
    public static void MapOcrEndpoints(this WebApplication app)
    {
        app.MapGet("/api/ocr/models", (OcrEngine engine) =>
            Results.Ok(new OcrModelList(OcrEngine.Models, engine.DefaultModel)
            {
                Languages = ExtensionModels.Languages,
                CharacterPresets = CharacterFilters.Presets,
            }))
            .WithName("ListOcrModels")
            .WithTags("OCR")
            .WithSummary("列出可用 OCR 模型")
            .Produces<OcrModelList>()
            .Produces<OcrError>(StatusCodes.Status401Unauthorized);

        app.MapPost("/api/ocr", RunFullOcrAsync)
            .DisableAntiforgery()
            .WithName("RecognizeImage")
            .WithTags("OCR")
            .WithSummary("识别图片中的文字（完整流水线）")
            .WithDescription("上传图片并选择 tiny、small 或 medium 模型，返回识别文本、检测框和耗时。" +
                "documentOrientation=true 时先做 0°/90°/180°/270° 整页方向检测并扶正，检测框映射回原图坐标；" +
                "unwarp=true 时（方向之后）再用 UVDoc 展平，此时坐标相对响应里的 processedImage；" +
                "characters=true 时每一行额外返回单字框；" +
                "language 选 PP-OCRv5 语种（用 model 的 v6 检测 + 该语种识别）；" +
                "characterPreset（digits / ascii）、allowedCharacters、blockedCharacters 限制可输出的字符。")
            .Produces<OcrResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<OcrUpload>("multipart/form-data");
    }

    public static async Task<IResult> RunFullOcrAsync(
        [FromForm] OcrUpload upload,
        OcrEngine engine,
        ExtensionModels extensions,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        if (!engine.TryNormalizeModel(upload.Model, out string model))
            return Results.BadRequest(new OcrError("模型必须是 tiny、small 或 medium。"));
        if (!TryResolveLanguage(upload.Language, options, out string? language, out IResult? languageError))
            return languageError!;
        if (!CharacterFilters.TryResolve(upload.CharacterPreset, upload.AllowedCharacters, upload.BlockedCharacters,
                out PaddleOcrCharacterFilter? filter, out string? filterError))
            return Results.BadRequest(new OcrError(filterError!));

        Stopwatch total = Stopwatch.StartNew();
        (PixelBuffer? image, double decodeMs, IResult? error) = await DecodeUploadedImageAsync(upload.File, engine, options, cancellationToken);
        if (error is not null || image is null)
            return error!;

        using (image)
        {
            try
            {
                PreparedPage page = PreparedPage.Prepare(image,
                    upload.DocumentOrientation ?? options.DefaultDocumentOrientation, upload.Unwarp,
                    engine, extensions);

                Stopwatch ocrWatch = Stopwatch.StartNew();
                PaddleOcrAll ocr = await engine.GetAsync(model, language);
                PaddleOcrResult result = ocr.Run(page.Pixels, page.Width, page.Height, page.Stride, ImagePixelFormat.Bgr24,
                    CharacterFilters.ToRunOptions(filter, upload.Characters));
                double ocrMs = ocrWatch.Elapsed.TotalMilliseconds;
                ProcessedImageDto? processed = page.Unwarped ? page.EncodeIfTransformed(cancellationToken) : null;
                total.Stop();

                return Results.Ok(new OcrResponse(
                    result.Text,
                    result.DetectedCount,
                    model,
                    GetBuildConfiguration(),
                    new OcrElapsedMs(
                        Math.Round(decodeMs, 1),
                        Math.Round(ocrMs, 1),
                        Math.Round(total.Elapsed.TotalMilliseconds, 1))
                    {
                        Orientation = page.OrientationMs,
                        Unwarp = page.UnwarpMs,
                    },
                    [.. result.Lines.Select(line => ToLineDto(page.ToSource(line), upload.Characters))])
                {
                    DocumentOrientation = page.Orientation,
                    Language = language,
                    ProcessedImage = processed,
                });
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }
}
