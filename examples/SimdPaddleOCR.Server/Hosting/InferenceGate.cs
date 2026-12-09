using System.Threading.RateLimiting;
using Microsoft.Extensions.Options;
using SimdPaddleOCR.Server.Contracts;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>
/// Bounds how many inference requests run at once (OCR:MaxConcurrency) and how many wait (OCR:MaxQueue).
/// A slot is taken only after the upload is read and validated, so slow uploads never hold one.
/// </summary>
public sealed class InferenceGate : IDisposable
{
    private const int Window = 100;
    private readonly ConcurrencyLimiter _limiter;
    private readonly double[] _recent = new double[Window];
    private readonly Lock _lock = new();
    private int _recentCount, _recentNext;
    private long _completed, _canceled, _faulted;

    public InferenceGate(IOptions<ServerOptions> options)
    {
        MaxConcurrency = options.Value.MaxConcurrency;
        MaxQueue = options.Value.MaxQueue;
        _limiter = new ConcurrencyLimiter(new ConcurrencyLimiterOptions
        {
            PermitLimit = MaxConcurrency,
            QueueLimit = MaxQueue,
            QueueProcessingOrder = QueueProcessingOrder.OldestFirst,
        });
    }

    public int MaxConcurrency { get; }
    public int MaxQueue { get; }

    /// <summary>A lease; when <see cref="RateLimitLease.IsAcquired"/> is false the queue is full.</summary>
    public ValueTask<RateLimitLease> AcquireAsync(CancellationToken cancellationToken) => _limiter.AcquireAsync(1, cancellationToken);

    public void Completed(double ms)
    {
        Interlocked.Increment(ref _completed);
        lock (_lock)
        {
            _recent[_recentNext] = ms;
            _recentNext = (_recentNext + 1) % Window;
            _recentCount = Math.Min(_recentCount + 1, Window);
        }
    }

    public void Canceled() => Interlocked.Increment(ref _canceled);
    public void Faulted() => Interlocked.Increment(ref _faulted);

    public double AverageMs
    {
        get
        {
            lock (_lock) return _recentCount == 0 ? 0 : _recent.Take(_recentCount).Average();
        }
    }

    /// <summary>Seconds until a slot is likely free: average duration x waiting requests / slots, 1 to 120.</summary>
    public int RetryAfterSeconds()
    {
        RateLimiterStatistics stats = _limiter.GetStatistics()!;
        double seconds = Math.Max(AverageMs, 1000) / 1000 * (stats.CurrentQueuedCount + 1) / MaxConcurrency;
        return (int)Math.Clamp(Math.Ceiling(seconds), 1, 120);
    }

    public GateStats Statistics()
    {
        RateLimiterStatistics stats = _limiter.GetStatistics()!;
        return new GateStats(
            MaxConcurrency - (int)stats.CurrentAvailablePermits,
            (int)stats.CurrentQueuedCount,
            Interlocked.Read(ref _completed),
            stats.TotalFailedLeases,
            Interlocked.Read(ref _canceled),
            Interlocked.Read(ref _faulted),
            Math.Round(AverageMs, 1));
    }

    public void Dispose() => _limiter.Dispose();
}
