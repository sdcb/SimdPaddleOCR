using System.Buffers;
using System.ComponentModel;
using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

internal static class OcrEndpoints
{
    public static void MapOcrEndpoints(this WebApplication app)
    {
        app.MapGet("/api/ocr/models", (OcrEngine engine) =>
            Results.Ok(new OcrModelList(OcrEngine.Models, engine.DefaultModel) { Languages = ExtensionModels.Languages }))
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
                "表单字段 documentOrientation=true 时，先执行 0°/90°/180°/270° 整页方向检测并自动旋转扶正后再识别，检测框自动映射回原图坐标；" +
                "表单字段 characters=true 时，每一行额外返回单字框。")
            .Produces<OcrResponse>()
            .Produces<OcrError>(StatusCodes.Status400BadRequest)
            .Produces<OcrError>(StatusCodes.Status401Unauthorized)
            .Produces<OcrError>(StatusCodes.Status500InternalServerError)
            .Accepts<OcrUpload>("multipart/form-data");
    }

    public static async Task<IResult> RunFullOcrAsync(
        [FromForm] OcrUpload upload,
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
                bool useDocOrientation = upload.DocumentOrientation ?? options.DefaultDocumentOrientation;
                OcrDocumentOrientationDto? docOrientationDto = null;
                double? orientationMs = null;
                int appliedDocDegrees = 0;

                byte[]? rotatedRent = null;
                int ocrWidth = image.Width;
                int ocrHeight = image.Height;
                int ocrStride = image.Stride;

                try
                {
                    if (useDocOrientation)
                    {
                        Stopwatch oriWatch = Stopwatch.StartNew();
                        PaddleOcrDocumentOrientationClassifier docOri = engine.GetDocumentOrientationClassifier();
                        PaddleOcrDocumentOrientationResult ori = docOri.Classify(
                            image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
                        appliedDocDegrees = ori.OrientationDegrees;
                        docOrientationDto = new OcrDocumentOrientationDto(ori.Label, ori.OrientationDegrees, ori.Score);

                        if (appliedDocDegrees != 0)
                        {
                            (ocrWidth, ocrHeight) = PaddleOcrDocumentRotation.RotatedSize(image.Width, image.Height, appliedDocDegrees);
                            ocrStride = checked(ocrWidth * 3);
                            int byteCount = checked(ocrStride * ocrHeight);
                            rotatedRent = ArrayPool<byte>.Shared.Rent(byteCount);
                            PaddleOcrDocumentRotation.Rotate(
                                image.Pixels, image.Width, image.Height, image.Stride,
                                ImagePixelFormat.Bgr24, appliedDocDegrees, rotatedRent.AsSpan(0, byteCount));
                        }

                        orientationMs = Math.Round(oriWatch.Elapsed.TotalMilliseconds, 1);
                    }

                    Stopwatch ocrWatch = Stopwatch.StartNew();
                    PaddleOcrAll ocr = await engine.GetAsync(model);
                    ReadOnlySpan<byte> ocrPixels = rotatedRent is not null
                        ? rotatedRent.AsSpan(0, checked(ocrStride * ocrHeight))
                        : image.Pixels;
                    PaddleOcrResult result = upload.Characters
                        ? ocr.Run(ocrPixels, ocrWidth, ocrHeight, ocrStride, ImagePixelFormat.Bgr24, new PaddleOcrRunOptions { ReturnCtcAlignment = true })
                        : ocr.Run(ocrPixels, ocrWidth, ocrHeight, ocrStride, ImagePixelFormat.Bgr24);
                    double ocrMs = ocrWatch.Elapsed.TotalMilliseconds;
                    total.Stop();

                    OcrLineDto[] lines =
                    [
                        .. result.Lines.Select(line =>
                        {
                            PaddleOcrLine mapped = appliedDocDegrees == 0
                                ? line
                                : PaddleOcrDocumentRotation.ToSource(line, image.Width, image.Height, appliedDocDegrees);
                            return ToLineDto(mapped, upload.Characters);
                        })
                    ];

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
                            Orientation = orientationMs
                        },
                        lines)
                    {
                        DocumentOrientation = docOrientationDto
                    });
                }
                finally
                {
                    if (rotatedRent is not null)
                        ArrayPool<byte>.Shared.Return(rotatedRent);
                }
            }
            catch (Exception ex)
            {
                return Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError);
            }
        }
    }
}
