using System.Numerics;

namespace Sdcb.SimdPaddleOCR;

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
    public required float Score { get; init; }
    public required int X1 { get; init; }
    public required int Y1 { get; init; }
    public required int X2 { get; init; }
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

    public int Width => X2 - X1;
    public int Height => Y2 - Y1;
}

/// <summary>Table type from PP-LCNet_x1_0_table_cls.</summary>
public enum PaddleOcrTableType
{
    /// <summary>Ruled table (cell borders drawn).</summary>
    Wired = 0,
    /// <summary>Borderless table.</summary>
    Wireless = 1,
}

public readonly record struct PaddleOcrTableClassification(PaddleOcrTableType Type, float Score);

/// <summary>One table cell predicted by the table structure model (SLANet_plus), in source-image pixels.</summary>
/// <param name="Points">The 4 corner points (x1, y1, ..., x4, y4) as the model predicts them.</param>
public readonly record struct PaddleOcrTableCell(int X1, int Y1, int X2, int Y2, int[] Points);

/// <summary>Structure of a table: HTML tokens (no text) and one box per <c>&lt;td&gt;</c>.</summary>
public sealed class PaddleOcrTableStructure
{
    /// <summary>
    /// Structure tokens including the <c>&lt;html&gt;&lt;body&gt;&lt;table&gt;</c> wrapper, e.g.
    /// <c>&lt;tr&gt;</c>, <c>&lt;td&gt;&lt;/td&gt;</c>, <c>&lt;td</c>, <c> colspan="2"</c>, <c>&gt;</c>, <c>&lt;/td&gt;</c>.
    /// </summary>
    public required string[] Tokens { get; init; }
    /// <summary>Cells in token order (one per <c>&lt;td&gt;&lt;/td&gt;</c> / <c>&lt;td</c> token).</summary>
    public required PaddleOcrTableCell[] Cells { get; init; }
    /// <summary>Mean probability of the emitted tokens.</summary>
    public required float Score { get; init; }
    /// <summary>The tokens joined: an HTML table with empty cells.</summary>
    public string Html => string.Concat(Tokens);
}

/// <summary>A text line given to <see cref="PaddleOcrTableRecognition.Merge(PaddleOcrTableStructure, IReadOnlyList{PaddleOcrTableText}, int, int, int, int)"/>.</summary>
public readonly record struct PaddleOcrTableText(float X1, float Y1, float X2, float Y2, string Text);

/// <summary>Seal (stamp) text region from PP-OCRv4_mobile_seal_det, in source-image pixels.</summary>
public sealed class PaddleOcrSealRegion
{
    /// <summary>Outline of the (usually curved) text, clockwise.</summary>
    public required Vector2[] Polygon { get; init; }
    public required float Score { get; init; }
}

/// <summary>One read seal text line: the detected region, the straightened line image size and the text.</summary>
public sealed class PaddleOcrSealLine
{
    public required PaddleOcrSealRegion Region { get; init; }
    /// <summary>Width of the straightened line image that was recognized.</summary>
    public required int LineWidth { get; init; }
    /// <summary>Height of the straightened line image that was recognized.</summary>
    public required int LineHeight { get; init; }
    public required string Text { get; init; }
    /// <summary>Recognition score (mean CTC probability of the emitted characters).</summary>
    public required float Score { get; init; }
}
