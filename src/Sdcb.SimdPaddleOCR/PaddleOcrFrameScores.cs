namespace Sdcb.SimdPaddleOCR;

/// <summary>What the values of a <see cref="PaddleOcrFrameScores"/> are.</summary>
public enum PaddleOcrFrameScoreKind
{
    /// <summary>Pre-softmax logits: the input of the graph's final softmax.</summary>
    Logits,

    /// <summary>The graph's own output, unclassified: it may be logits, probabilities or anything else.
    /// Check the model's contract before treating the values as normalized.</summary>
    ModelOutput,
}

/// <summary>Raw per-time-step class scores of one text line, for callers that run their own CTC decoding
/// (see <see cref="PaddleOcrRecognizer.RecognizeFrameScores(ReadOnlySpan{byte}, int, int, int, ImagePixelFormat)"/>).</summary>
/// <remarks>Owns a copy of <c>TimeSteps * ClassCount * sizeof(float)</c> bytes, which may be pooled; large copies
/// are allocated per call. Dispose it when done, and do not use its spans afterwards. The overload that takes a buffer
/// returns a view of the caller's array instead.</remarks>
public sealed class PaddleOcrFrameScores : IDisposable
{
    private float[]? _values;
    private readonly bool _ownsValues;

    internal PaddleOcrFrameScores(float[] values, int timeSteps, int classCount,
        int resizedWidth, int tensorWidth, PaddleOcrFrameScoreKind kind, bool ownsValues)
    {
        _values = values;
        _ownsValues = ownsValues;
        TimeSteps = timeSteps;
        ClassCount = classCount;
        ResizedWidth = resizedWidth;
        TensorWidth = tensorWidth;
        Kind = kind;
    }

    /// <summary>CTC time steps (rows).</summary>
    public int TimeSteps { get; }

    /// <summary>Classes per time step (columns), ordered as <see cref="PaddleOcrRecognizer.ClassCount"/>:
    /// 0 is the CTC blank, 1..N the dictionary labels, N + 1 the space.</summary>
    public int ClassCount { get; }

    /// <summary>Recognizer content width. See <see cref="PaddleOcrRecognitionResult.ResizedWidth"/>.</summary>
    public int ResizedWidth { get; }

    /// <summary>
    /// Recognizer tensor width, right padding included. The time steps span this width, so step
    /// <c>t</c> covers tensor columns <c>t * TensorWidth / TimeSteps</c> onward.
    /// </summary>
    public int TensorWidth { get; }

    /// <summary>Whether <see cref="Values"/> holds known logits or the unclassified model output.</summary>
    public PaddleOcrFrameScoreKind Kind { get; }

    /// <summary>All scores, <see cref="TimeSteps"/> x <see cref="ClassCount"/>, row-major. Invalid after <see cref="Dispose"/>.</summary>
    public ReadOnlySpan<float> Values => (_values ?? throw new ObjectDisposedException(nameof(PaddleOcrFrameScores)))
        .AsSpan(0, TimeSteps * ClassCount);

    /// <summary>The <see cref="ClassCount"/> scores of one time step. Invalid after <see cref="Dispose"/>.</summary>
    public ReadOnlySpan<float> GetRow(int timeStep)
    {
        if ((uint)timeStep >= (uint)TimeSteps) throw new ArgumentOutOfRangeException(nameof(timeStep));
        return Values.Slice(timeStep * ClassCount, ClassCount);
    }

    /// <summary>Releases the scores; a pooled buffer goes back to its pool and may be reused at once.</summary>
    public void Dispose()
    {
        float[]? values = _values;
        _values = null;
        if (_ownsValues) PooledArrays.Return(values);
    }
}
