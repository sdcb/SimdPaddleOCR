using System.Numerics;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Options for <see cref="PaddleOcrSealDetector"/>. Defaults follow PaddleX's PP-OCRv4_mobile_seal_det config.</summary>
public sealed class PaddleOcrSealDetectorOptions : PaddleOcrModelOptions
{
    /// <summary>The short side is raised to this length before both sides are rounded to a multiple of 32 (PaddleX <c>limit_side_len</c>, type <c>min</c>).</summary>
    public int LimitSideLength { get; init; } = 736;
    /// <summary>Longest side after resizing (PaddleX <c>max_side_limit</c>).</summary>
    public int MaxSideLimit { get; init; } = 4000;
    /// <summary>Probability-map binarization threshold (<c>thresh</c>), between 0 and 1 exclusive.</summary>
    public float Threshold { get; init; } = 0.2f;
    /// <summary>Minimum mean probability inside a region (<c>box_thresh</c>), 0 to 1.</summary>
    public float BoxThreshold { get; init; } = 0.6f;
    /// <summary>Outline expansion (<c>unclip_ratio</c>); must be positive.</summary>
    public float UnclipRatio { get; init; } = 0.5f;
}

/// <summary>Seal (stamp) text region from PP-OCRv4_mobile_seal_det, in source-image pixels.</summary>
public sealed class PaddleOcrSealRegion
{
    /// <summary>Outline of the (usually curved) text, clockwise.</summary>
    public required Vector2[] Polygon { get; init; }
    /// <summary>Mean probability inside the outline (0 to 1).</summary>
    public required float Score { get; init; }
}

/// <summary>A tightly packed BGR24 image, e.g. a straightened seal text line from <see cref="PaddleOcrSealDetector.Rectify"/>.</summary>
public sealed class PaddleOcrImage
{
    internal static readonly PaddleOcrImage Empty = new([], 0, 0);

    internal PaddleOcrImage(byte[] pixels, int width, int height)
    {
        Pixels = pixels;
        Width = width;
        Height = height;
    }

    /// <summary>BGR24 pixels, <c>Width * 3</c> bytes per row. Empty when <see cref="IsEmpty"/>.</summary>
    public byte[] Pixels { get; }
    /// <summary>Width in pixels.</summary>
    public int Width { get; }
    /// <summary>Height in pixels.</summary>
    public int Height { get; }
    /// <summary>True when nothing could be cut out (a degenerate outline).</summary>
    public bool IsEmpty => Width == 0 || Height == 0;
}

/// <summary>One read seal text line: the detected region, the straightened line image size and the text.</summary>
public sealed class PaddleOcrSealLine
{
    /// <summary>The detected outline.</summary>
    public required PaddleOcrSealRegion Region { get; init; }
    /// <summary>Width of the straightened line image that was recognized.</summary>
    public required int LineWidth { get; init; }
    /// <summary>Height of the straightened line image that was recognized.</summary>
    public required int LineHeight { get; init; }
    /// <summary>Recognized text (empty when the outline was degenerate).</summary>
    public required string Text { get; init; }
    /// <summary>Recognition score (mean CTC probability of the emitted characters).</summary>
    public required float Score { get; init; }
}
