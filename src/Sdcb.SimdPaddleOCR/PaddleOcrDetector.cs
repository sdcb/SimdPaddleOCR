using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

    /// <summary>Pure managed DB detector. The caller supplies interleaved pixels; default is BGR24.</summary>
public sealed class PaddleOcrDetector : IDisposable
{
    private static bool s_profileEnabled;
    private static readonly long[] s_profileTicks = new long[3];
    private readonly Model _model;
    private readonly PaddleOcrDetectorOptions _options;
    private readonly OcrSessionFactory.StageBackend _backend;

    /// <summary>Backend of the last returned session, or the selected backend before first use.</summary>
    public OcrBackend EffectiveBackend => _backend.Effective;
    internal PaddleOcrDetectorOptions ResolvedOptions => _options;
    private readonly int _intraOpThreads;
    private readonly CompiledModel _compiled;
    private readonly ConcurrentBag<IOcrSession> _sessions = [];
    private readonly ConcurrentBag<DbPostprocess.Workspace> _postprocess = [];
    private readonly int _postprocessPixels;
    private readonly bool _ownsModel;
    private int _pooledCount;
    /// <summary>Tests: idle sessions in the pool.</summary>
    internal int PooledSessions => Volatile.Read(ref _pooledCount);
    private bool _disposed;

    public PaddleOcrDetector(Model model, PaddleOcrDetectorOptions? options = null, int intraOpThreads = 1)
        : this(model, options, intraOpThreads, ownsModel: false)
    {
    }

    /// <summary>Loads a detector model from a stream without retaining the serialized payload.</summary>
    public PaddleOcrDetector(Stream model, PaddleOcrDetectorOptions? options = null, int intraOpThreads = 1)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), options, intraOpThreads, ownsModel: true)
    {
    }

    private PaddleOcrDetector(Model model, PaddleOcrDetectorOptions? options, int intraOpThreads, bool ownsModel)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _ownsModel = ownsModel;
        try
        {
            _options = ResolveOptions(model, options);
            _backend = new(_options.Backend);
            if (_options.MaxSessionCacheEntries < 0) throw new ArgumentOutOfRangeException(nameof(options));
            if (_options.MaxPooledSessions < 0) throw new ArgumentOutOfRangeException(nameof(options));
            _intraOpThreads = MathCompat.Clamp(intraOpThreads, 1, 16);
            // One shape-agnostic compiled model; pooled sessions are reshaped per image.
            _compiled = new CompiledModel(_model, _intraOpThreads, releaseInput: true);
            if (_options.LimitSideLength is < 32 or > 4096) throw new ArgumentOutOfRangeException(nameof(options));
            if (_options.MinSideLength is < 0 or > 4096) throw new ArgumentOutOfRangeException(nameof(options));
            _postprocessPixels = checked(_options.LimitSideLength * _options.LimitSideLength);
            if (_options.MaxCandidates is <= 0 or > 10_000) throw new ArgumentOutOfRangeException(nameof(options));
            if (_options.BitmapThreshold is < 0 or > 1 || _options.BoxThreshold is < 0 or > 1 ||
                !MathCompat.IsFinite(_options.BitmapThreshold) || !MathCompat.IsFinite(_options.BoxThreshold) ||
                _options.UnclipRatio <= 0 || _options.UnclipRatio > 10 || !MathCompat.IsFinite(_options.UnclipRatio))
                throw new ArgumentOutOfRangeException(nameof(options));
        }
        catch
        {
            if (ownsModel) _model.Dispose();
            throw;
        }
    }

    private static PaddleOcrDetectorOptions ResolveOptions(Model model, PaddleOcrDetectorOptions? supplied)
    {
        PaddleOcrDetectorOptions source = supplied ?? new PaddleOcrDetectorOptions();
        // PaddleOCR's PP-OCRv6 configs use 0.4 for tiny and 0.45 for
        // small/medium.  Model.Load intentionally does not retain a source
        // filename, so use the first convolution's output width as a stable
        // architecture hint (tiny=16, small=24, medium=64).  An explicitly
        // supplied BoxThreshold always wins, including for non-v6 models.
        // UnclipRatio follows the same rule: tiny keeps the upstream 1.4,
        // every other detector defaults to 1.6 (see the property's remarks).
        bool tiny = !(source.HasExplicitBoxThreshold && source.HasExplicitUnclipRatio) && IsTinyDetector(model);
        float boxThreshold = source.HasExplicitBoxThreshold
            ? source.BoxThreshold
            : tiny ? 0.4f : source.BoxThreshold;
        float unclipRatio = source.HasExplicitUnclipRatio
            ? source.UnclipRatio
            : tiny ? 1.4f : source.UnclipRatio;
        if (source.HasExplicitBoxThreshold && source.HasExplicitUnclipRatio && ReferenceEquals(source, supplied))
            return source;
        return new PaddleOcrDetectorOptions
        {
            MaxSessionCacheEntries = source.MaxSessionCacheEntries,
            MaxPooledSessions = source.MaxPooledSessions,
            LimitSideLength = source.LimitSideLength,
            MaxCandidates = source.MaxCandidates,
            UseDilation = source.UseDilation,
            MinSideLength = source.MinSideLength,
            BitmapThreshold = source.BitmapThreshold,
            BoxThreshold = boxThreshold,
            UnclipRatio = unclipRatio,
            MaxImagePixels = source.MaxImagePixels,
            Backend = source.Backend
        };
    }

    private static bool IsTinyDetector(Model model)
    {
        foreach (var node in model.Onnx.Nodes)
        {
            if (node.OpType != "Conv" || node.Inputs.Count < 2) continue;
            return model.Onnx.TryGetInitializerShape(node.Inputs[1], out int[]? w)
                && w.Length >= 1 && w[0] <= 16;
        }
        return false;
    }

    public PaddleOcrDetectionResult Detect(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        int sourceStride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrDetector));
        sourceStride = ImagePixels.ResolveStride(sourceWidth, sourceStride, format);
        int originalWidth = sourceWidth, originalHeight = sourceHeight;
        if ((long)sourceWidth * sourceHeight > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        bool pipelineProfile = PipelineProfiler.Enabled;
        byte[]? paddedSource = null;
        if (sourceWidth + (long)sourceHeight < 64)
        {
            int bpp = ImagePixels.BytesPerPixel(format);
            int paddedWidth = Math.Max(32, sourceWidth);
            int paddedHeight = Math.Max(32, sourceHeight);
            int paddedStride = checked(paddedWidth * bpp);
            int rowBytes = checked(sourceWidth * bpp);
            paddedSource = PooledArrays.Rent<byte>(checked(paddedStride * paddedHeight));
            Span<byte> padded = paddedSource.AsSpan(0, checked(paddedStride * paddedHeight));
            padded.Clear();
            for (int y = 0; y < sourceHeight; y++)
            {
                source.Slice(y * sourceStride, rowBytes)
                    .CopyTo(padded.Slice(y * paddedStride, rowBytes));
            }
            source = padded;
            sourceWidth = paddedWidth;
            sourceHeight = paddedHeight;
            sourceStride = paddedStride;
        }

        try
        {
            (int Width, int Height, float WidthRatio, float HeightRatio) size = PPOCRPreprocess.ComputeDetSize(sourceWidth, sourceHeight, _options.LimitSideLength, _options.MinSideLength);
            IOcrSession session = RentSession();
            DbPostprocess.Workspace? postprocess = null;
            try
            {
                postprocess = RentPostprocess();
                // inside the try: a session owns native memory, so it must go back even when this throws
                session.Reshape([1, 3, size.Height, size.Width]);
                Span<float> inputSpan = session.InputData;
                long started = s_profileEnabled ? Stopwatch.GetTimestamp() : 0;
                long pipelineStarted = pipelineProfile ? PipelineProfiler.Now() : 0;
                PPOCRPreprocess.Det(source, sourceWidth, sourceHeight, sourceStride,
                    size.Width, size.Height, inputSpan, _intraOpThreads,
                    session.InputIsNhwc, format);
                if (s_profileEnabled) AddProfile(0, started);
                if (pipelineProfile) PipelineProfiler.Add(PipelineProfiler.DetPreprocess, pipelineStarted);
                started = s_profileEnabled ? Stopwatch.GetTimestamp() : 0;
                pipelineStarted = pipelineProfile ? PipelineProfiler.Now() : 0;
                ReadOnlySpan<float> probabilities = session.RunInternal(inputSpan);
                if (s_profileEnabled) AddProfile(1, started);
                if (pipelineProfile) PipelineProfiler.Add(PipelineProfiler.DetGraph, pipelineStarted);
                started = s_profileEnabled ? Stopwatch.GetTimestamp() : 0;
                pipelineStarted = pipelineProfile ? PipelineProfiler.Now() : 0;
                PaddleOcrDetectionBox[] boxes = DbPostprocess.Run(probabilities, size.Width, size.Height, _options,
                    originalWidth, originalHeight, size.WidthRatio, size.HeightRatio, postprocess);
                if (s_profileEnabled) AddProfile(2, started);
                if (pipelineProfile) PipelineProfiler.Add(PipelineProfiler.DetPostprocess, pipelineStarted);
                return new PaddleOcrDetectionResult
                {
                    Boxes = boxes,
                    ResizedWidth = size.Width,
                    ResizedHeight = size.Height,
                    WidthRatio = size.WidthRatio,
                    HeightRatio = size.HeightRatio
                };
            }
            finally
            {
                ReturnSession(session);
                if (postprocess is not null) ReturnPostprocess(postprocess);
            }
        }
        finally
        {
            if (paddedSource is not null) PooledArrays.Return(paddedSource);
        }
    }

    private IOcrSession RentSession()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrDetector));
        if (_sessions.TryTake(out IOcrSession? session))
        {
            Interlocked.Decrement(ref _pooledCount);
            return session;
        }
        return _backend.Create(_compiled);
    }

    private void ReturnSession(IOcrSession session)
    {
        if (!_backend.CanPool(session) || _disposed)
        {
            session.Dispose();
            return;
        }
        // Claim a pool slot without an O(n) ConcurrentBag.Count on the hot path;
        // when the pool is at the cap, back off and dispose instead of growing.
        int count = Interlocked.Increment(ref _pooledCount);
        if (count > _options.MaxPooledSessions)
        {
            Interlocked.Decrement(ref _pooledCount);
            session.Dispose();
            return;
        }
        _sessions.Add(session);
    }

    private DbPostprocess.Workspace RentPostprocess()
    {
        if (!_postprocess.TryTake(out DbPostprocess.Workspace? scratch))
            scratch = new DbPostprocess.Workspace();
        scratch.Ensure(_postprocessPixels);
        return scratch;
    }

    private void ReturnPostprocess(DbPostprocess.Workspace scratch)
    {
        if (_disposed) return;
        _postprocess.Add(scratch);
    }

    internal static void EnableProfiling(bool enabled)
    {
        s_profileEnabled = enabled;
        if (enabled) Array.Clear(s_profileTicks, 0, s_profileTicks.Length);
    }

    internal static double[] ProfileSnapshot()
    {
        double scale = 1000.0 / Stopwatch.Frequency;
        double[] result = new double[s_profileTicks.Length];
        for (int i = 0; i < result.Length; i++)
            result[i] = Interlocked.Read(ref s_profileTicks[i]) * scale;
        return result;
    }

    private static void AddProfile(int stage, long started)
    {
        if ((uint)stage < (uint)s_profileTicks.Length)
            Interlocked.Add(ref s_profileTicks[stage], Stopwatch.GetTimestamp() - started);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        while (_sessions.TryTake(out IOcrSession? session))
            session.Dispose();
        _compiled.Dispose();
        if (_ownsModel) _model.Dispose();
    }
}
