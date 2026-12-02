using System.Numerics;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Options for <see cref="PaddleOcrLayoutDetector"/>. Defaults follow PaddleX's PP-DocLayoutV3 config.</summary>
public sealed class PaddleOcrLayoutDetectorOptions : PaddleOcrModelOptions
{
    /// <summary>Boxes scoring at or below this (0 to 1) are dropped, as PaddleX's <c>layout_threshold</c> (0.5).</summary>
    public float ScoreThreshold { get; init; } = 0.5f;
    /// <summary>
    /// Class names in class-id order; null uses PP-DocLayoutV3's 25 PaddleX labels. Reading order, the
    /// large-image filter and overlap handling match PaddleX's label names (<c>text</c>, <c>image</c>,
    /// <c>header</c>, ...), so renaming those classes changes the post-processing.
    /// </summary>
    public IReadOnlyList<string>? Labels { get; init; }
}

/// <summary>
/// One region found by layout analysis (PP-DocLayoutV3): class, score, axis-aligned box, outline
/// polygon and reading order, in source-image pixels.
/// </summary>
public sealed class PaddleOcrLayoutRegion
{
    /// <summary>Class name from the model's label list (<c>text</c>, <c>table</c>, <c>seal</c>, ...).</summary>
    public required string Label { get; init; }
    /// <summary>Index of <see cref="Label"/> in the model's label list.</summary>
    public required int ClassId { get; init; }
    /// <summary>Detection score (0 to 1).</summary>
    public required float Score { get; init; }
    /// <summary>Left edge of the box, clamped to the image.</summary>
    public required int X1 { get; init; }
    /// <summary>Top edge of the box, clamped to the image.</summary>
    public required int Y1 { get; init; }
    /// <summary>Right edge of the box, clamped to the image.</summary>
    public required int X2 { get; init; }
    /// <summary>Bottom edge of the box, clamped to the image.</summary>
    public required int Y2 { get; init; }
    /// <summary>
    /// Outline of the region: the box itself (4 points), its tilted quad, or a polygon taken from the
    /// model's mask when the region is not rectangular.
    /// </summary>
    public required Vector2[] Polygon { get; init; }
    /// <summary>
    /// 1-based reading order, or null for regions outside the reading flow (headers, footers, figure
    /// and table titles, images, tables, ...), as PaddleX numbers them.
    /// </summary>
    public int? Order { get; init; }

    /// <summary>Box width in pixels.</summary>
    public int Width => X2 - X1;
    /// <summary>Box height in pixels.</summary>
    public int Height => Y2 - Y1;

    /// <summary>
    /// Byte offset of the box's top-left pixel in a source buffer, for running another stage on the
    /// region without copying it: slice the source there and pass the source's own stride with
    /// <see cref="Width"/> / <see cref="Height"/>:
    /// <code>
    /// int offset = region.SourceOffset(stride);
    /// var cells = structure.Recognize(bgr.AsSpan(offset), region.Width, region.Height, stride);
    /// </code>
    /// <paramref name="stride"/> is the source's row stride in bytes (not 0).
    /// </summary>
    public int SourceOffset(int stride, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride), "Pass the source's real row stride.");
        return checked(Y1 * stride + X1 * ImagePixels.BytesPerPixel(format));
    }
}
