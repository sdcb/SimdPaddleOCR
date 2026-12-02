using System.Numerics;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Options for <see cref="PaddleOcrTableClassifier"/>.</summary>
public sealed class PaddleOcrTableClassifierOptions : PaddleOcrModelOptions
{
}

/// <summary>Options for <see cref="PaddleOcrTableStructureRecognizer"/>. Defaults follow PaddleX's SLANet_plus config.</summary>
public sealed class PaddleOcrTableStructureRecognizerOptions : PaddleOcrModelOptions
{
    /// <summary>
    /// PaddleX <c>merge_no_span_structure</c> (true for SLANet_plus): the decoder emits <c>&lt;td&gt;&lt;/td&gt;</c>
    /// for a cell without spans, so the vocabulary gets that token and loses <c>&lt;td&gt;</c>.
    /// </summary>
    public bool MergeNoSpanStructure { get; init; } = true;
}

/// <summary>Table type from PP-LCNet_x1_0_table_cls.</summary>
public enum PaddleOcrTableType
{
    /// <summary>Ruled table (cell borders drawn).</summary>
    Wired = 0,
    /// <summary>Borderless table.</summary>
    Wireless = 1,
}

/// <summary>Result of <see cref="PaddleOcrTableClassifier.Classify"/>.</summary>
/// <param name="Type">The higher-scoring table type.</param>
/// <param name="Score">The model's score for <paramref name="Type"/> (a softmax probability).</param>
public readonly record struct PaddleOcrTableClassification(PaddleOcrTableType Type, float Score);

/// <summary>One table cell predicted by the table structure model (SLANet_plus), in table-image pixels.</summary>
public sealed class PaddleOcrTableCell
{
    /// <summary>Left edge of the cell's bounding box.</summary>
    public required int X1 { get; init; }
    /// <summary>Top edge of the cell's bounding box.</summary>
    public required int Y1 { get; init; }
    /// <summary>Right edge of the cell's bounding box.</summary>
    public required int X2 { get; init; }
    /// <summary>Bottom edge of the cell's bounding box.</summary>
    public required int Y2 { get; init; }
    /// <summary>
    /// The 4 corners as the model predicts them (left-top, right-top, right-bottom, left-bottom). The
    /// model may place them slightly outside the image; neither they nor the box are clipped.
    /// </summary>
    public required Vector2[] Corners { get; init; }
}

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
    /// <summary>Width of the table image the structure was read from.</summary>
    public required int ImageWidth { get; init; }
    /// <summary>Height of the table image the structure was read from.</summary>
    public required int ImageHeight { get; init; }
    /// <summary>The tokens joined: an HTML table with empty cells.</summary>
    public string Html => string.Concat(Tokens);
}

/// <summary>
/// A text line given to <see cref="PaddleOcrTableRecognition.Merge(PaddleOcrTableStructure, IReadOnlyList{PaddleOcrTableText}, int, int, int, int)"/>:
/// its axis-aligned box and text. <see cref="From(PaddleOcrLine)"/> converts an OCR line.
/// </summary>
public readonly record struct PaddleOcrTableText(float X1, float Y1, float X2, float Y2, string Text)
{
    /// <summary>The bounding box of an OCR line's quad, with its text.</summary>
    public static PaddleOcrTableText From(PaddleOcrLine line)
    {
        if (line is null) throw new ArgumentNullException(nameof(line));
        PaddleOcrDetectionBox b = line.Box;
        return new(Math.Min(Math.Min(b.X1, b.X2), Math.Min(b.X3, b.X4)),
            Math.Min(Math.Min(b.Y1, b.Y2), Math.Min(b.Y3, b.Y4)),
            Math.Max(Math.Max(b.X1, b.X2), Math.Max(b.X3, b.X4)),
            Math.Max(Math.Max(b.Y1, b.Y2), Math.Max(b.Y3, b.Y4)),
            line.Text);
    }
}
