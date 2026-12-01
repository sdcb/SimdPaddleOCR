namespace Sdcb.SimdPaddleOCR;

/// <summary>Options for <see cref="PaddleOcrTableClassifier"/>.</summary>
public sealed class PaddleOcrTableClassifierOptions
{
    /// <summary>Compute backend. Default <see cref="OcrBackend.Auto"/>.</summary>
    public OcrBackend Backend { get; init; } = OcrBackend.Auto;
    /// <summary>CPU operator threads; 0 (default) uses up to 4 logical processors, otherwise 1 to 16.</summary>
    public int IntraOpThreads { get; init; }
    public long MaxImagePixels { get; init; } = 40_000_000;
    /// <summary>Upper bound on pooled reusable sessions (default <see cref="Environment.ProcessorCount"/>; 0 disposes every session after use).</summary>
    public int MaxPooledSessions { get; init; } = Environment.ProcessorCount;
}

/// <summary>Options for <see cref="PaddleOcrTableStructureRecognizer"/>. Defaults follow PaddleX's SLANet_plus config.</summary>
public sealed class PaddleOcrTableStructureRecognizerOptions
{
    /// <summary>Compute backend. Default <see cref="OcrBackend.Auto"/>.</summary>
    public OcrBackend Backend { get; init; } = OcrBackend.Auto;
    /// <summary>CPU operator threads; 0 (default) uses up to 4 logical processors, otherwise 1 to 16.</summary>
    public int IntraOpThreads { get; init; }
    public long MaxImagePixels { get; init; } = 40_000_000;
    /// <summary>Upper bound on pooled reusable sessions (default <see cref="Environment.ProcessorCount"/>).</summary>
    public int MaxPooledSessions { get; init; } = Environment.ProcessorCount;
    /// <summary>
    /// PaddleX <c>merge_no_span_structure</c> (true for SLANet_plus): the decoder emits <c>&lt;td&gt;&lt;/td&gt;</c>
    /// for a cell without spans, so the vocabulary gets that token and loses <c>&lt;td&gt;</c>.
    /// </summary>
    public bool MergeNoSpanStructure { get; init; } = true;
}

/// <summary>Options for <see cref="PaddleOcrSealDetector"/>. Defaults follow PaddleX's PP-OCRv4_mobile_seal_det config.</summary>
public sealed class PaddleOcrSealDetectorOptions
{
    /// <summary>Compute backend. Default <see cref="OcrBackend.Auto"/>.</summary>
    public OcrBackend Backend { get; init; } = OcrBackend.Auto;
    /// <summary>CPU operator threads; 0 (default) uses up to 4 logical processors, otherwise 1 to 16.</summary>
    public int IntraOpThreads { get; init; }
    public long MaxImagePixels { get; init; } = 40_000_000;
    /// <summary>Upper bound on pooled reusable sessions (default <see cref="Environment.ProcessorCount"/>).</summary>
    public int MaxPooledSessions { get; init; } = Environment.ProcessorCount;
    /// <summary>The short side is raised to this length before both sides are rounded to a multiple of 32 (PaddleX <c>limit_side_len</c>, type <c>min</c>).</summary>
    public int LimitSideLength { get; init; } = 736;
    /// <summary>Longest side after resizing (PaddleX <c>max_side_limit</c>).</summary>
    public int MaxSideLimit { get; init; } = 4000;
    /// <summary>Probability-map binarization threshold (<c>thresh</c>).</summary>
    public float Threshold { get; init; } = 0.2f;
    /// <summary>Minimum mean probability inside a region (<c>box_thresh</c>).</summary>
    public float BoxThreshold { get; init; } = 0.6f;
    /// <summary>Outline expansion (<c>unclip_ratio</c>).</summary>
    public float UnclipRatio { get; init; } = 0.5f;
}

/// <summary>
/// How <see cref="PaddleOcrRecognizer"/> orders right-to-left text. CTC models read a line left to
/// right, so their raw output is in visual order.
/// </summary>
public enum PaddleOcrBidiMode
{
    /// <summary>
    /// <see cref="VisualToLogical"/> when the dictionary contains right-to-left letters (Arabic,
    /// Persian, Urdu, Hebrew, ...), otherwise <see cref="None"/>.
    /// </summary>
    Auto = 0,
    /// <summary>Text is returned in the order the model emits it (visual, left to right).</summary>
    None = 1,
    /// <summary>
    /// Text is reordered from visual to logical (reading / storage) order with
    /// <see cref="PaddleOcrBidi.VisualToLogical"/>, as PaddleX does for the Arabic model.
    /// <see cref="PaddleOcrRecognitionResult.CtcSpans"/> stay in visual order.
    /// </summary>
    VisualToLogical = 2,
}

/// <summary>Options for <see cref="PaddleOcrLayoutDetector"/>. Defaults follow PaddleX's PP-DocLayoutV3 config.</summary>
public sealed class PaddleOcrLayoutDetectorOptions
{
    /// <summary>Compute backend. Default <see cref="OcrBackend.Auto"/>.</summary>
    public OcrBackend Backend { get; init; } = OcrBackend.Auto;
    /// <summary>CPU operator threads; 0 (default) uses up to 4 logical processors, otherwise 1 to 16.</summary>
    public int IntraOpThreads { get; init; }
    public long MaxImagePixels { get; init; } = 40_000_000;
    /// <summary>Upper bound on pooled reusable sessions (default <see cref="Environment.ProcessorCount"/>).</summary>
    public int MaxPooledSessions { get; init; } = Environment.ProcessorCount;
    /// <summary>Boxes scoring at or below this are dropped, as PaddleX's <c>layout_threshold</c> (0.5).</summary>
    public float ScoreThreshold { get; init; } = 0.5f;
    /// <summary>Class names in class-id order; null uses the model's own 25 PaddleX labels.</summary>
    public IReadOnlyList<string>? Labels { get; init; }
}

/// <summary>Options for <see cref="PaddleOcrDocumentUnwarper"/>.</summary>
public sealed class PaddleOcrDocumentUnwarperOptions
{
    /// <summary>Compute backend. Default <see cref="OcrBackend.Auto"/>.</summary>
    public OcrBackend Backend { get; init; } = OcrBackend.Auto;
    /// <summary>CPU operator threads; 0 (default) uses up to 4 logical processors, otherwise 1 to 16.</summary>
    public int IntraOpThreads { get; init; }
    /// <summary>
    /// Largest accepted image. UVDoc runs on the full-resolution image (its output has the input's size),
    /// so memory grows with the pixel count; the default is 16 megapixels.
    /// </summary>
    public long MaxImagePixels { get; init; } = 16_000_000;
    /// <summary>Upper bound on pooled reusable sessions (default <see cref="Environment.ProcessorCount"/>).</summary>
    public int MaxPooledSessions { get; init; } = Environment.ProcessorCount;
}
