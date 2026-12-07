using Sdcb.SimdOnnx.Decoding;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdPaddleOCR.OnnxSharp;

/// <summary>
/// A <see cref="Model"/> prepared for one OCR stage: per-shape CPU plans (compiled on demand, shared
/// packed weights) plus, when the graph ends in a constant projection + last-axis Softmax, a
/// head-truncated variant whose output is the projection's input (the recognizer and classifier
/// run the head themselves: fused MatMul+ArgMax / a tiny softmax). Thread-safe; share freely.
/// </summary>
internal sealed class CompiledModel : IDisposable
{
    internal static readonly CompileOptions DefaultOptions = CompileOptions.DefaultNhwc
        ? new CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true)
        : new CompileOptions(Nhwc: false);

    private readonly object _gate = new();
    private bool _headResolved;
    private OcrHead? _head;
    private CpuModel? _ctc, _logits;

    /// <param name="model">the loaded graph to plan.</param>
    /// <param name="intraOpThreads">CPU worker threads per run.</param>
    /// <param name="releaseInput">the caller writes a fresh input before every run and reads only the
    /// output (the detector): the CPU arena may reuse the input buffer after its last read.</param>
    /// <param name="exactStorage">GPU plans keep fp32 activations (models whose activations lose too much in
    /// fp16, e.g. seal detection); CPU plans are unaffected.</param>
    /// <param name="inputShapes">shapes of the graph inputs after the first (PaddleX layout models take
    /// <c>im_shape</c> / <c>scale_factor</c> beside the image); each entry may be null for the model's
    /// static dims.</param>
    internal CompiledModel(Model model, int intraOpThreads, bool releaseInput = false, bool exactStorage = false,
        IReadOnlyList<int[]?>? inputShapes = null)
    {
        Model = model ?? throw new ArgumentNullException(nameof(model));
        IntraOpThreads = MathCompat.Clamp(intraOpThreads, 1, 16);
        ExactStorage = exactStorage;
        Options = inputShapes is null ? DefaultOptions : DefaultOptions with { InputShapes = inputShapes };
        Full = new CpuModel(model.Onnx, releaseInput ? Options with { ReleaseInputs = true } : Options);
        InputNames = GraphInputNames(model.Onnx);
    }

    /// <summary>One compile-options record per model: the engine's graph caches compare them by reference.</summary>
    internal CompileOptions Options { get; }

    /// <summary>Graph inputs in plan order, initializers listed as inputs excluded (the engine skips those).</summary>
    internal IReadOnlyList<string> InputNames { get; }

    private static string[] GraphInputNames(OnnxModel onnx)
    {
        List<string> names = [];
        foreach (OnnxValueInfoData input in onnx.Graph.Inputs)
            if (!onnx.Initializers.ContainsKey(input.Name)) names.Add(input.Name);
        return [.. names];
    }

    /// <summary>Compiles <paramref name="inputShape"/> up front (sessions start bound to it).</summary>
    internal CompiledModel(Model model, ReadOnlySpan<int> inputShape, int intraOpThreads, bool exactStorage = false)
        : this(model, intraOpThreads, exactStorage: exactStorage)
    {
        DefaultInputShape = inputShape.ToArray();
        ResolveHead(inputShape);
    }

    internal Model Model { get; }
    /// <summary>GPU sessions compile with fp32 activation storage (<see cref="CompileOptions.ExactStorage"/>).</summary>
    internal bool ExactStorage { get; }
    internal int IntraOpThreads { get; }
    internal int[]? DefaultInputShape { get; }
    internal CpuModel Full { get; }
    /// <summary>Graph input is written channels-last ([n,h,w,c]) by the preprocessors.</summary>
    internal bool InputIsNhwc => Options.Nhwc && Options.PhysicalIo;

    /// <summary>Plans ending at the projection input (null when the graph has no such head).</summary>
    internal CpuModel? Ctc { get { lock (_gate) return _ctc; } }
    /// <summary>Plans ending at the final Softmax's input (null when the graph does not end in one).</summary>
    internal CpuModel? Logits { get { lock (_gate) return _logits; } }
    /// <summary>Name of the final Softmax's input (null when the graph does not end in one).</summary>
    internal string? LogitsName { get { lock (_gate) return _logits?.Options.OutputName; } }

    /// <summary>The projection head; resolved once from a plan of <paramref name="probeShape"/>.</summary>
    internal OcrHead? ResolveHead(ReadOnlySpan<int> probeShape)
    {
        lock (_gate)
        {
            if (_headResolved) return _head;
            if (ModelHeads.FindSoftmaxHead(Model.Onnx, probeShape, Options) is { } tail)
            {
                if (tail.LogitsName.Length != 0) _logits = Full.WithOutput(tail.LogitsName);
                if (tail.Projection is { } p)
                {
                    _head = new OcrHead(p);
                    _ctc = Full.WithOutput(p.ActivationName);
                }
            }
            _headResolved = true;
            return _head;
        }
    }

    public void Dispose() { }
}

/// <summary>Constant projection + bias in front of the final Softmax: logits = A·W + b, W [inner, columns].</summary>
internal sealed class OcrHead
{
    internal OcrHead(LinearProjection p)
    {
        ActivationName = p.ActivationName;
        Projection = new CtcProjection(p.Weights, p.Bias, p.Inner, p.Columns);
    }

    internal string ActivationName { get; }
    /// <summary>The projection fused with the per-row argmax (packed once, shared by every session).</summary>
    internal CtcProjection Projection { get; }
    internal float[] Weights => Projection.Weights;
    internal float[]? Bias => Projection.Bias;
    internal int Inner => Projection.Inner;
    internal int Columns => Projection.Columns;
}