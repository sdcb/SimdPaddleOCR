using System.Numerics;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Contracts;
using SimdPaddleOCR.Server.Hosting;

namespace SimdPaddleOCR.Server.Inference;

/// <summary>
/// A decoded upload after the optional whole-page steps: orientation (0/90/180/270) and UVDoc unwarping.
/// <see cref="Pixels"/> is the uploaded buffer when neither step changed the image. Results found on the
/// page map back to the upload with <see cref="ToSource(float, float)"/> unless the page was unwarped.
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
    public ReadOnlySpan<byte> Pixels => _buffer is not null ? _buffer : _source.Pixels;

    /// <summary>Clockwise rotation of the upload that was undone; 0 when orientation was off or the page upright.</summary>
    public int OrientationDegrees { get; private init; }
    public OrientationInfo? Orientation { get; private init; }
    public bool Unwarped { get; private init; }

    /// <summary>True when results must be mapped back to the upload: rotated, not unwarped.</summary>
    public bool NeedsMapping => !Unwarped && OrientationDegrees != 0;

    public (float X, float Y) ToSource(float x, float y)
    {
        if (!NeedsMapping) return (x, y);
        int w = _source.Width, h = _source.Height;
        // Same convention as PaddleOcrDocumentRotation.ToSource.
        return OrientationDegrees switch
        {
            90 => (w - 1 - y, x),
            180 => (w - 1 - x, h - 1 - y),
            270 => (y, h - 1 - x),
            _ => (x, y),
        };
    }

    public float[][] ToSource(IEnumerable<Vector2> points) => [.. points.Select(p =>
    {
        (float x, float y) = ToSource(p.X, p.Y);
        return Geo.Point(x, y);
    })];

    public PaddleOcrLine ToSource(PaddleOcrLine line) => NeedsMapping
        ? PaddleOcrDocumentRotation.ToSource(line, _source.Width, _source.Height, OrientationDegrees)
        : line;

    public PaddleOcrDetectionBox ToSource(PaddleOcrDetectionBox box) => NeedsMapping
        ? PaddleOcrDocumentRotation.ToSource(box, _source.Width, _source.Height, OrientationDegrees)
        : box;

    /// <summary>The coordinate space of the results: the upload, or the unwarped page (optionally as JPEG).</summary>
    public PageInfo Describe(bool returnImage, CancellationToken cancellationToken) => Unwarped
        ? new PageInfo(Width, Height, CoordinateSpace.Unwarped, Orientation, true,
            returnImage ? Jpeg.Encode(_buffer!, Width, Height, cancellationToken) : null)
        : new PageInfo(_source.Width, _source.Height, CoordinateSpace.Source, Orientation, false, null);

    public static async Task<PreparedPage> PrepareAsync(PixelBuffer image, bool orientation, bool unwarp,
        ModelRegistry models, StageTimer timer)
    {
        byte[]? buffer = null;
        int width = image.Width, height = image.Height, stride = image.Stride;
        int degrees = 0;
        OrientationInfo? info = null;

        if (orientation)
        {
            timer.Restart();
            PaddleOcrDocumentOrientationClassifier classifier = await models.GetOrientationAsync();
            PaddleOcrDocumentOrientationResult o = classifier.Classify(
                image.Pixels, image.Width, image.Height, image.Stride, ImagePixelFormat.Bgr24);
            degrees = o.OrientationDegrees;
            info = new OrientationInfo(degrees, Geo.Score(o.Score));
            if (degrees != 0)
            {
                (width, height) = PaddleOcrDocumentRotation.RotatedSize(image.Width, image.Height, degrees);
                stride = checked(width * 3);
                buffer = new byte[checked(stride * height)];
                PaddleOcrDocumentRotation.Rotate(image.Pixels, image.Width, image.Height, image.Stride,
                    ImagePixelFormat.Bgr24, degrees, buffer);
            }
            timer.OrientationMs = timer.Lap();
        }

        if (unwarp)
        {
            timer.Restart();
            PaddleOcrDocumentUnwarper unwarper = await models.GetUnwarpAsync();
            ReadOnlySpan<byte> pixels = buffer is not null ? buffer : image.Pixels;
            buffer = unwarper.Unwarp(pixels, width, height, stride, ImagePixelFormat.Bgr24);
            stride = checked(width * 3);
            timer.UnwarpMs = timer.Lap();
        }

        return new PreparedPage(image, buffer, width, height, stride)
        {
            OrientationDegrees = degrees,
            Orientation = info,
            Unwarped = unwarp,
        };
    }
}

internal static class Jpeg
{
    public static EncodedImage Encode(ReadOnlySpan<byte> bgr, int width, int height, CancellationToken cancellationToken)
    {
        using MemoryStream output = new();
        ImageCodecs.Encode(bgr, width, height, PixelFormat.Bgr24, ImageFormat.Jpeg, output, cancellationToken: cancellationToken);
        return new EncodedImage("image/jpeg", width, height, Convert.ToBase64String(output.GetBuffer(), 0, (int)output.Length));
    }
}

/// <summary>Geometry and score formatting shared by all responses: coordinates to 0.1 px, scores to 4 digits.</summary>
internal static class Geo
{
    public static float Round(float v) => MathF.Round(v, 1);
    public static float Score(float v) => MathF.Round(v, 4);
    public static float[] Point(float x, float y) => [Round(x), Round(y)];

    public static float[][] Quad(PaddleOcrDetectionBox b) =>
        [Point(b.X1, b.Y1), Point(b.X2, b.Y2), Point(b.X3, b.Y3), Point(b.X4, b.Y4)];

    public static float[][] Quad(PaddleOcrCharacterBox b) =>
        [Point(b.X1, b.Y1), Point(b.X2, b.Y2), Point(b.X3, b.Y3), Point(b.X4, b.Y4)];

    public static float[][] Points(IEnumerable<Vector2> points) => [.. points.Select(p => Point(p.X, p.Y))];

    public static float[][] Rect(float x1, float y1, float x2, float y2) =>
        [Point(x1, y1), Point(x2, y1), Point(x2, y2), Point(x1, y2)];

    public static float[] Bbox(float[][] polygon)
    {
        if (polygon.Length == 0) return [0, 0, 0, 0];
        float x1 = float.MaxValue, y1 = float.MaxValue, x2 = float.MinValue, y2 = float.MinValue;
        foreach (float[] p in polygon)
        {
            x1 = MathF.Min(x1, p[0]); y1 = MathF.Min(y1, p[1]);
            x2 = MathF.Max(x2, p[0]); y2 = MathF.Max(y2, p[1]);
        }
        return [x1, y1, x2, y2];
    }
}
