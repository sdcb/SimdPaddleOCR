using System.Diagnostics;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;

namespace SimdCodecs.AspNetCore;

/// <summary>
/// A decoded upload after the optional whole-page steps: orientation (0/90/180/270) and UVDoc unwarping.
/// <see cref="Pixels"/> is the original buffer when neither step changed the image.
/// </summary>
internal sealed class PreparedPage
{
    private readonly PixelBuffer _source;
    private readonly byte[]? _buffer;

    private PreparedPage(PixelBuffer source, byte[]? buffer, int width, int height, int stride)
    {
        _source = source;
        _buffer = buffer;
        Width = width;
        Height = height;
        Stride = stride;
    }

    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public int SourceWidth => _source.Width;
    public int SourceHeight => _source.Height;
    public ReadOnlySpan<byte> Pixels => _buffer is not null ? _buffer : _source.Pixels;

    /// <summary>Clockwise page rotation that was undone (0 when orientation was off or the page was upright).</summary>
    public int OrientationDegrees { get; private init; }
    public OcrDocumentOrientationDto? Orientation { get; private init; }
    public double? OrientationMs { get; private init; }
    public bool Unwarped { get; private init; }
    public double? UnwarpMs { get; private init; }

    /// <summary>True when <see cref="Pixels"/> differs from the uploaded image.</summary>
    public bool Transformed => _buffer is not null;

    /// <summary>Unwarping moves pixels non-linearly, so only rotated results can be mapped back to the upload.</summary>
    public bool MapsToSource => !Unwarped;

    public PaddleOcrLine ToSource(PaddleOcrLine line) => !MapsToSource || OrientationDegrees == 0
        ? line
        : PaddleOcrDocumentRotation.ToSource(line, SourceWidth, SourceHeight, OrientationDegrees);

    /// <summary>The processed page as JPEG, for clients that need to draw results on it; null when unchanged.</summary>
    public ProcessedImageDto? EncodeIfTransformed(CancellationToken cancellationToken) =>
        _buffer is null ? null : ProcessedImageDto.Jpeg(_buffer, Width, Height, cancellationToken);

    public static PreparedPage Prepare(PixelBuffer image, bool orientation, bool unwarp,
        OcrEngine engine, ExtensionModels extensions)
    {
        byte[]? buffer = null;
        int width = image.Width, height = image.Height, stride = image.Stride;
        int degrees = 0;
        OcrDocumentOrientationDto? orientationDto = null;
        double? orientationMs = null, unwarpMs = null;

        if (orientation)
        {
            Stopwatch watch = Stopwatch.StartNew();
            PaddleOcrDocumentOrientationResult o = engine.GetDocumentOrientationClassifier().Classify(
                image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
            degrees = o.OrientationDegrees;
            orientationDto = new OcrDocumentOrientationDto(o.Label, o.OrientationDegrees, o.Score);
            if (degrees != 0)
            {
                (width, height) = PaddleOcrDocumentRotation.RotatedSize(image.Width, image.Height, degrees);
                stride = checked(width * 3);
                buffer = new byte[checked(stride * height)];
                PaddleOcrDocumentRotation.Rotate(image.Pixels, image.Width, image.Height, image.Stride,
                    ImagePixelFormat.Bgr24, degrees, buffer);
            }
            orientationMs = Math.Round(watch.Elapsed.TotalMilliseconds, 1);
        }

        if (unwarp)
        {
            Stopwatch watch = Stopwatch.StartNew();
            ReadOnlySpan<byte> pixels = buffer is not null ? buffer : image.Pixels;
            buffer = extensions.Unwarper.Unwarp(pixels, width, height, stride, ImagePixelFormat.Bgr24);
            stride = checked(width * 3);
            unwarpMs = Math.Round(watch.Elapsed.TotalMilliseconds, 1);
        }

        return new PreparedPage(image, buffer, width, height, stride)
        {
            OrientationDegrees = degrees,
            Orientation = orientationDto,
            OrientationMs = orientationMs,
            Unwarped = unwarp,
            UnwarpMs = unwarpMs,
        };
    }
}

public sealed record ProcessedImageDto(
    [property: System.ComponentModel.Description("图片宽度。")] int Width,
    [property: System.ComponentModel.Description("图片高度。")] int Height,
    [property: System.ComponentModel.Description("MIME 类型（image/jpeg）。")] string ContentType,
    [property: System.ComponentModel.Description("Base64 编码的图片数据。")] string Base64)
{
    internal static ProcessedImageDto Jpeg(byte[] bgr, int width, int height, CancellationToken cancellationToken)
    {
        using MemoryStream output = new();
        ImageCodecs.Encode(bgr, width, height, PixelFormat.Bgr24, ImageFormat.Jpeg, output,
            cancellationToken: cancellationToken);
        return new ProcessedImageDto(width, height, "image/jpeg", Convert.ToBase64String(output.GetBuffer(), 0, (int)output.Length));
    }
}
