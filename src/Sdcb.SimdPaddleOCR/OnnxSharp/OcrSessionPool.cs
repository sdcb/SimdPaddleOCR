using System.Collections.Concurrent;

namespace Sdcb.SimdPaddleOCR.OnnxSharp;

/// <summary>
/// Bounded pool of per-call sessions over one shared <see cref="CompiledModel"/>, used by the standalone
/// 3.0 stages (table classification, seal detection, ...). Thread-safe.
/// </summary>
internal sealed class OcrSessionPool : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly OcrSessionFactory.StageBackend _backend;
    internal OcrBackend EffectiveBackend => _backend.Effective;
    private readonly int _maxPooled;
    private readonly ConcurrentBag<IOcrSession> _sessions = [];
    private int _pooledCount;
    private volatile bool _disposed;

    internal OcrSessionPool(CompiledModel compiled, OcrBackend backend, int maxPooled)
    {
        if (maxPooled < 0) throw new ArgumentOutOfRangeException(nameof(maxPooled));
        _compiled = compiled;
        _backend = new(backend);
        _maxPooled = maxPooled;
    }

    internal IOcrSession Rent()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(OcrSessionPool));
        if (_sessions.TryTake(out IOcrSession? session))
        {
            Interlocked.Decrement(ref _pooledCount);
            return session;
        }
        return _backend.Create(_compiled);
    }

    internal void Return(IOcrSession session)
    {
        if (!_backend.CanPool(session) || _disposed)
        {
            session.Dispose();
            return;
        }
        if (Interlocked.Increment(ref _pooledCount) > _maxPooled)
        {
            Interlocked.Decrement(ref _pooledCount);
            session.Dispose();
            return;
        }
        _sessions.Add(session);
        // a Dispose that ran between the check above and Add has already drained the bag
        if (_disposed)
            while (_sessions.TryTake(out IOcrSession? late))
                late.Dispose();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        while (_sessions.TryTake(out IOcrSession? session))
            session.Dispose();
    }
}
