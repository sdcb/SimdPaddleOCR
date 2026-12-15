namespace Sdcb.SimdPaddleOCR;

/// <summary>What the values of a <see cref="PaddleOcrFrameScores"/> are.</summary>
public enum PaddleOcrFrameScoreKind
{
    /// <summary>Pre-softmax logits: the model's last projection, before its final softmax.</summary>
    Logits,

    /// <summary>Softmax probabilities: the model's own output, for a model whose graph exposes no logits.</summary>
    Probabilities,
}

/// <summary>
/// The recognizer's raw per-time-step class scores for one text line, from
/// <see cref="PaddleOcrRecognizer.RecognizeFrameScores"/>: <see cref="TimeSteps"/> rows of
/// <see cref="ClassCount"/> values, row-major, in the class order of
/// <see cref="PaddleOcrRecognizer.ClassCount"/> (0 is the CTC blank, 1..N the dictionary
/// labels, N + 1 the space). For callers that run their own CTC decoding (beam search,
/// lexicon or language-model rescoring). The values live in a pooled buffer: dispose the
/// instance when done, and do not keep spans from it afterwards.
/// </summary>
public sealed class PaddleOcrFrameScores : IDisposable
{
    private float[]? _values;

    internal PaddleOcrFrameScores(float[] values, int timeSteps, int classCount,
        int resizedWidth, int tensorWidth, PaddleOcrFrameScoreKind kind)
    {
        _values = values;
        TimeSteps = timeSteps;
        ClassCount = classCount;
        ResizedWidth = resizedWidth;
        TensorWidth = tensorWidth;
        Kind = kind;
    }

    /// <summary>CTC time steps (rows).</summary>
    public int TimeSteps { get; }

    /// <summary>Classes per time step (columns), blank and space included.</summary>
    public int ClassCount { get; }

    /// <summary>Recognizer content width. See <see cref="PaddleOcrRecognitionResult.ResizedWidth"/>.</summary>
    public int ResizedWidth { get; }

    /// <summary>
    /// Recognizer tensor width, right padding included. The time steps span this width, so step
    /// <c>t</c> covers tensor columns <c>t * TensorWidth / TimeSteps</c> onward.
    /// </summary>
    public int TensorWidth { get; }

    /// <summary>Whether <see cref="Values"/> holds logits or probabilities.</summary>
    public PaddleOcrFrameScoreKind Kind { get; }

    /// <summary>All scores, <see cref="TimeSteps"/> x <see cref="ClassCount"/>, row-major.</summary>
    public ReadOnlySpan<float> Values => (_values ?? throw new ObjectDisposedException(nameof(PaddleOcrFrameScores)))
        .AsSpan(0, TimeSteps * ClassCount);

    /// <summary>The <see cref="ClassCount"/> scores of one time step.</summary>
    public ReadOnlySpan<float> GetRow(int timeStep)
    {
        if ((uint)timeStep >= (uint)TimeSteps) throw new ArgumentOutOfRangeException(nameof(timeStep));
        return Values.Slice(timeStep * ClassCount, ClassCount);
    }

    /// <summary>Returns the pooled buffer.</summary>
    public void Dispose()
    {
        float[]? values = _values;
        _values = null;
        PooledArrays.Return(values);
    }
}
