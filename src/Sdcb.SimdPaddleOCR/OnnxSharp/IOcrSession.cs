namespace Sdcb.SimdPaddleOCR.OnnxSharp;

/// <summary>
/// The narrow session surface the OCR stages (DET/CLS/REC) consume. CPU and
/// GPU-backed sessions implement it, so the stages stay backend-agnostic.
/// </summary>
internal interface IOcrSession : IDisposable
{
    TensorShape InputShape { get; }
    TensorShape OutputShape { get; }
    /// <summary>Caller-visible input buffer; preprocess writes into it.</summary>
    Span<float> InputData { get; }
    bool InputIsNhwc { get; }
    int IntraOpThreads { get; set; }
    /// <summary>Largest input volume this session has ever been reshaped to.</summary>
    int HighWaterInputVolume { get; }
    /// <summary>Hint: only nodes before the CTC projection need to run.</summary>
    bool PlanForCtcProjection { get; set; }
    /// <summary>False once a GPU session has permanently fallen back to CPU;
    /// callers should stop choosing GPU-shaped (fewer, wider) batches.</summary>
    bool GpuAlive { get; }
    bool IsProfilingEnabled { get; }

    void Reshape(ReadOnlySpan<int> inputShape);
    ReadOnlySpan<float> RunInternal(ReadOnlySpan<float> input);
    /// <summary>Number of graph inputs (PaddleX layout models also take <c>im_shape</c> / <c>scale_factor</c>).</summary>
    int InputCount { get; }
    /// <summary>The writable window of graph input <paramref name="index"/> for the current input shape;
    /// write it before <see cref="RunInternal(ReadOnlySpan{float}, int)"/>. On a GPU session this is device
    /// staging, not <see cref="InputData"/>; passing the window of the run input back as the run input is
    /// allowed (it is not copied onto itself).</summary>
    Span<float> GetInput(int index);
    /// <summary>Name of graph input <paramref name="index"/>.</summary>
    string GetInputName(int index);
    /// <summary>
    /// Like <see cref="RunInternal(ReadOnlySpan{float})"/>, but <paramref name="input"/> is graph input
    /// <paramref name="inputIndex"/> rather than the first one (a layout model's image is input 1).
    /// </summary>
    ReadOnlySpan<float> RunInternal(ReadOnlySpan<float> input, int inputIndex);
    /// <summary>Number of graph outputs (layout / table models have several; OCR models one).</summary>
    int OutputCount { get; }
    /// <summary>Graph output <paramref name="index"/> of the last run (0 is what <see cref="RunInternal(ReadOnlySpan{float})"/> or
    /// <see cref="RunInternal(ReadOnlySpan{float}, int)"/> returned);
    /// valid until the next run or reshape.</summary>
    ReadOnlySpan<float> GetOutput(int index);
    /// <summary>Logical shape of graph output <paramref name="index"/> for the current input shape.</summary>
    TensorShape GetOutputShape(int index);
    /// <summary>
    /// Runs the graph up to the CTC vocab projection and exposes the operands
    /// for a fused MatMul+ArgMax. Returns false when the graph does not end in
    /// the expected Softmax/MatMul(+Add) shape.
    /// </summary>
    bool TryRunUntilCtcProjection(ReadOnlySpan<float> input, out CtcProjectionOperands operands);
    ReadOnlySpan<float> RunInternalSkipFinalSoftmax(ReadOnlySpan<float> input, out bool outputIsLogits);
    void NoteProfile(string operation, long started);
}
