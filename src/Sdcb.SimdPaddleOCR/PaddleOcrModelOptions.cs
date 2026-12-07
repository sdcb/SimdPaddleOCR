namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Options every standalone model stage takes (layout, table, seal and unwarping): backend, CPU threads,
/// image size limit and session pool size.
/// </summary>
public abstract class PaddleOcrModelOptions
{
    private protected PaddleOcrModelOptions()
    {
    }

    /// <summary>Compute backend. Default <see cref="OcrBackend.Auto"/>.</summary>
    public OcrBackend Backend { get; init; } = OcrBackend.Auto;
    /// <summary>CPU operator threads per call; 0 (default) uses every logical processor up to 16, otherwise 1 to 16.</summary>
    public int IntraOpThreads { get; init; }
    /// <summary>Largest accepted source image in pixels (width × height); larger images throw. Default 40 megapixels.</summary>
    public long MaxImagePixels { get; init; } = 40_000_000;
    /// <summary>
    /// Upper bound on pooled reusable sessions (default <see cref="Environment.ProcessorCount"/>); sessions
    /// returned while the pool is full are disposed, and 0 disposes every session after use.
    /// </summary>
    public int MaxPooledSessions { get; init; } = Environment.ProcessorCount;
}
