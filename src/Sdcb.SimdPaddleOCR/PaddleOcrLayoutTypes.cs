using System.Numerics;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Options for <see cref="PaddleOcrLayoutDetector"/>. Defaults follow PaddleX's PP-DocLayoutV3 config.</summary>
public sealed class PaddleOcrLayoutDetectorOptions : PaddleOcrModelOptions
{
    /// <summary>Boxes scoring at or below this (0 to 1) are dropped, as PaddleX's <c>layout_threshold</c> (0.5).</summary>
    public float ScoreThreshold { get; init; } = 0.5f;
    /// <summary>
    /// Class names in class-id order; null uses the 25 PaddleX labels PP-DocLayoutV3 and V4 share. Reading order, the
    /// large-image filter and overlap handling match PaddleX's label names (<c>text</c>, <c>image</c>,
    /// <c>header</c>, ...), so renaming those classes changes the post-processing.
    /// </summary>
    public IReadOnlyList<string>? Labels { get; init; }
}

/// <summary>
/// Regions of one page (<see cref="PaddleOcrLayoutDetector.Analyze"/>) and, for PP-DocLayoutV4, the
/// estimated page deformation.
/// </summary>
public sealed class PaddleOcrLayoutResult
{
    /// <summary>Creates a result.</summary>
    public PaddleOcrLayoutResult(PaddleOcrLayoutRegion[] regions, PaddleOcrPageDeformation? deformation)
    {
        Regions = regions ?? throw new ArgumentNullException(nameof(regions));
        Deformation = deformation;
    }

    /// <summary>The regions in reading order, as <see cref="PaddleOcrLayoutDetector.Detect"/> returns them.</summary>
    public PaddleOcrLayoutRegion[] Regions { get; }

    /// <summary>The page deformation PP-DocLayoutV4 predicts; null for PP-DocLayoutV3.</summary>
    public PaddleOcrPageDeformation? Deformation { get; }
}

/// <summary>
/// PP-DocLayoutV4's page deformation estimate (PaddleX <c>warp_params</c>), as rectifying values:
/// the rotation, shear and keystone that would straighten the page. They are defined on the network
/// input, i.e. the page squashed to 800 x 800. PaddleOCR-VL rectifies a page only when
/// <see cref="QuadrantConfidence"/> is at least 0.9 and a residual angle reaches 2°; layout analysis
/// itself only reports them.
/// </summary>
/// <param name="RollDegrees">In-plane rotation in degrees: a quarter-turn quadrant plus a residual within ±45°.</param>
/// <param name="QuadrantConfidence">Probability of the predicted quarter-turn quadrant (0 to 1).</param>
/// <param name="ShearDegrees">Shear angle in degrees.</param>
/// <param name="KeystoneX">Horizontal perspective (keystone) coefficient.</param>
/// <param name="KeystoneY">Vertical perspective (keystone) coefficient.</param>
public readonly record struct PaddleOcrPageDeformation(
    float RollDegrees, float QuadrantConfidence, float ShearDegrees, float KeystoneX, float KeystoneY);

/// <summary>
/// One region found by layout analysis (PP-DocLayoutV3 / V4): class, score, axis-aligned box, outline
/// and reading order, in source-image pixels.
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
    /// Outline of the region. PP-DocLayoutV3: the box itself (4 points), its tilted quad, or a polygon
    /// taken from the model's mask when the region is not rectangular. PP-DocLayoutV4: always the
    /// 4 predicted corners (clockwise from the top left), not clamped to the image, so on a skewed
    /// page they can reach slightly outside it.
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
