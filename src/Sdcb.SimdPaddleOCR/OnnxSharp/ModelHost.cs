namespace Sdcb.SimdPaddleOCR.OnnxSharp;

/// <summary>
/// The shared plumbing of a standalone model stage: one <see cref="CompiledModel"/>, a bounded
/// <see cref="OcrSessionPool"/>, the optional model ownership and the source-image checks. Thread-safe.
/// </summary>
internal sealed class ModelHost : IDisposable
{
    private readonly string _owner;
    private readonly bool _ownsModel;
    private readonly long _maxImagePixels;
    private volatile bool _disposed;

    /// <summary>
    /// Validates the common options, compiles the model (<paramref name="compile"/> gets the resolved CPU
    /// thread count) and runs <paramref name="inspect"/> on a CPU probe session of it (constructor-time checks
    /// of the graph's inputs / outputs). A CPU pool keeps the probe, so the first call finds its plan and
    /// arena ready. On any failure everything built so far is disposed, including <paramref name="model"/>
    /// when <paramref name="ownsModel"/>.
    /// </summary>
    internal ModelHost(string owner, Model model, bool ownsModel, PaddleOcrModelOptions options,
        Func<int, CompiledModel> compile, Action<IOcrSession>? inspect = null)
        : this(owner, model, ownsModel, options.Backend, options.IntraOpThreads, options.MaxPooledSessions,
            options.MaxImagePixels, compile, inspect)
    {
    }

    internal ModelHost(string owner, Model model, bool ownsModel, OcrBackend backend, int intraOpThreads,
        int maxPooledSessions, long maxImagePixels, Func<int, CompiledModel> compile, Action<IOcrSession>? inspect = null)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        _owner = owner;
        _ownsModel = ownsModel;
        CompiledModel? compiled = null;
        OcrSessionPool? pool = null;
        IOcrSession? probe = null;
        try
        {
            if (intraOpThreads is < 0 or > 16)
                throw new ArgumentOutOfRangeException("options", "IntraOpThreads must be 0 (auto) or 1 to 16.");
            if (maxPooledSessions < 0)
                throw new ArgumentOutOfRangeException("options", "MaxPooledSessions must not be negative.");
            if (maxImagePixels < 1)
                throw new ArgumentOutOfRangeException("options", "MaxImagePixels must be positive.");
            Threads = Parallelism.ResolveStageThreads(intraOpThreads);
            _maxImagePixels = maxImagePixels;
            compiled = compile(Threads);
            pool = new OcrSessionPool(compiled, backend, maxPooledSessions);
            if (inspect is not null)
            {
                probe = OcrSessionFactory.Create(compiled, OcrBackend.Cpu);
                inspect(probe);
                // a GPU pool would rent a different kind of session; Return disposes it past MaxPooledSessions
                if (OcrSessionFactory.IsGpuBackend(backend)) probe.Dispose();
                else pool.Return(probe);
                probe = null;
            }
            Pool = pool;
            Compiled = compiled;
        }
        catch
        {
            probe?.Dispose();
            pool?.Dispose();
            compiled?.Dispose();
            if (ownsModel) model.Dispose();
            throw;
        }
    }

    internal CompiledModel Compiled { get; }
    internal OcrSessionPool Pool { get; }
    /// <summary>Resolved CPU thread count (pre / post-processing use it too).</summary>
    internal int Threads { get; }

    internal void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(_owner);
    }

    /// <summary>Checks a call's source image (also against MaxImagePixels) and returns the resolved stride.</summary>
    internal int ValidateSource(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format)
    {
        ThrowIfDisposed();
        stride = ImagePixels.ValidateSource(source, width, height, stride, format);
        if ((long)width * height > _maxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        return stride;
    }

    internal IOcrSession Rent()
    {
        ThrowIfDisposed();
        return Pool.Rent();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Pool.Dispose();
        Compiled.Dispose();
        if (_ownsModel) Compiled.Model.Dispose();
    }
}
