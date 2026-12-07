using System.Buffers;
using System.ComponentModel;
using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

internal static class Api
{
    public static PageCorrectionDto ToCorrectionDto(PaddleOcrLayoutRectifier rectifier) => new(
        rectifier.Kind switch
        {
            PaddleOcrPageCorrectionKind.QuarterTurn => "quarter_turn",
            PaddleOcrPageCorrectionKind.Homography => "homography",
            _ => "none",
        },
        rectifier.QuarterTurns, rectifier.Homography);

    /// <summary>Form <c>language</c>, else <c>OCR:DefaultLanguage</c>; null means the Chinese PP-OCRv6 model.</summary>
    public static bool TryResolveLanguage(string? requested, OcrServerOptions options, out string? language, out IResult? error)
    {
        error = null;
        if (string.IsNullOrWhiteSpace(requested))
        {
            language = options.GetNormalizedDefaultLanguage();
            return true;
        }
        if (requested.Trim().Equals("zh", StringComparison.OrdinalIgnoreCase) || requested.Trim().Equals("ch", StringComparison.OrdinalIgnoreCase))
        {
            language = null;
            return true;
        }
        if (ExtensionModels.TryNormalizeLanguage(requested, out string name))
        {
            language = name;
            return true;
        }
        language = null;
        error = Results.BadRequest(new OcrError($"language 必须是 zh、{string.Join("、", ExtensionModels.Languages)} 之一。"));
        return false;
    }

    public static StageElapsedMs Elapsed(double decodeMs, double inferenceMs, Stopwatch total) => new(
        Math.Round(decodeMs, 1),
        Math.Round(inferenceMs, 1),
        Math.Round(total.Elapsed.TotalMilliseconds, 1));

    public static async Task<(PixelBuffer? Image, double DecodeMs, IResult? Error)> DecodeUploadedImageAsync(
        IFormFile? file,
        OcrEngine engine,
        OcrServerOptions options,
        CancellationToken cancellationToken)
    {
        if (file is null || file.Length == 0)
            return (null, 0, Results.BadRequest(new OcrError("请上传图片文件（表单字段 file）。")));
        if (file.Length > options.MaxUploadBytes)
            return (null, 0, Results.BadRequest(new OcrError($"图片超过 {options.MaxUploadBytes / (1024 * 1024)} MB 上限。")));

        Stopwatch stage = Stopwatch.StartNew();
        try
        {
            byte[] data = new byte[file.Length];
            await using (Stream stream = file.OpenReadStream())
                await stream.ReadExactlyAsync(data, cancellationToken);

            if (ImageCodecs.TryReadInfo(data, out ImageInfo info) && (long)info.Width * info.Height > engine.MaxImagePixels)
                return (null, 0, Results.BadRequest(new OcrError($"图片像素超过上限（{engine.MaxImagePixels:N0}）。")));

            PixelBuffer image = ImageCodecs.Decode(data, PixelFormat.Bgr24,
                new DecodeOptions { ApplyOrientation = true }, cancellationToken);
            return (image, stage.Elapsed.TotalMilliseconds, null);
        }
        catch (Exception ex) when (ex is NotSupportedException or InvalidDataException)
        {
            return (null, 0, Results.BadRequest(new OcrError(ex.Message)));
        }
        catch (Exception ex)
        {
            return (null, 0, Results.Json(new OcrError(ex.Message), statusCode: StatusCodes.Status500InternalServerError));
        }
    }

    public static OcrDetectionBoxDto ToDetectionBoxDto(PaddleOcrDetectionBox box) => new(
        [
            [box.X1, box.Y1],
            [box.X2, box.Y2],
            [box.X3, box.Y3],
            [box.X4, box.Y4]
        ],
        box.Score);

    public static OcrLineDto ToLineDto(PaddleOcrLine line, bool characters)
    {
        OcrLineDto dto = new(
            line.Text,
            line.RecognitionScore,
            [
                [line.Box.X1, line.Box.Y1],
                [line.Box.X2, line.Box.Y2],
                [line.Box.X3, line.Box.Y3],
                [line.Box.X4, line.Box.Y4]
            ],
            line.Box.Score,
            line.ClassificationScore,
            line.AppliedRotationDegrees);
        if (!characters) return dto;
        return dto with
        {
            Characters = [.. line.EstimateCharacterBoxes().Select(ToCharacterDto)]
        };
    }

    public static OcrCharacterDto ToCharacterDto(PaddleOcrCharacterBox box) => new(
        box.Text,
        box.Score,
        [
            [box.X1, box.Y1],
            [box.X2, box.Y2],
            [box.X3, box.Y3],
            [box.X4, box.Y4]
        ]);

    public static string GetBuildConfiguration()
    {
    #if DEBUG
        return "Debug";
    #else
        return "Release";
    #endif
    }
}
