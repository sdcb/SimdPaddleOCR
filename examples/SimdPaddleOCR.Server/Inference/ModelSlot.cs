using System.Diagnostics;
using SimdPaddleOCR.Server.Contracts;

namespace SimdPaddleOCR.Server.Inference;

/// <summary>Non-generic view of a <see cref="ModelSlot{T}"/> for the model list.</summary>
internal interface IModelSlot : IDisposable
{
    string Id { get; }
    ModelKind Kind { get; }
    string Name { get; }
    ModelStatus Status { get; }
    double? LoadMs { get; }
    string? Error { get; }
    long? SizeBytes { get; }
    Task LoadAsync();
}

/// <summary>
/// One model loaded on first use, on the thread pool. Concurrent callers share one load; a failed load is
/// reported as <see cref="ModelStatus.Failed"/> and retried by the next caller.
/// </summary>
internal sealed class ModelSlot<T>(string id, ModelKind kind, string name, Func<T> factory, Func<long?> size, ILogger logger)
    : IModelSlot where T : class, IDisposable
{
    private readonly Lock _lock = new();
    private readonly Lazy<long?> _size = new(() =>
    {
        try { return size(); }
        catch { return null; }
    });
    private Task<T>? _task;
    private double? _loadMs;
    private string? _error;

    public string Id { get; } = id;
    public ModelKind Kind { get; } = kind;
    public string Name { get; } = name;
    public double? LoadMs => _loadMs;
    public string? Error => _error;
    public long? SizeBytes => _size.Value;

    public ModelStatus Status
    {
        get
        {
            Task<T>? task = _task;
            if (task is null) return _error is null ? ModelStatus.Unloaded : ModelStatus.Failed;
            if (!task.IsCompleted) return ModelStatus.Loading;
            return task.IsCompletedSuccessfully ? ModelStatus.Loaded : ModelStatus.Failed;
        }
    }

    public bool IsLoaded => _task is { IsCompletedSuccessfully: true };

    public Task<T> GetAsync()
    {
        Task<T>? task = _task;
        if (task is not null && !task.IsFaulted) return task;
        lock (_lock)
        {
            if (_task is null || _task.IsFaulted) _task = Task.Run(Load);
            return _task;
        }
    }

    Task IModelSlot.LoadAsync() => GetAsync();

    private T Load()
    {
        logger.LogInformation("Loading model {Id} ({Name})", Id, Name);
        Stopwatch watch = Stopwatch.StartNew();
        try
        {
            T value = factory();
            _loadMs = Math.Round(watch.Elapsed.TotalMilliseconds, 1);
            _error = null;
            logger.LogInformation("Loaded model {Id} in {Ms} ms", Id, _loadMs);
            return value;
        }
        catch (Exception ex)
        {
            _error = ex.Message;
            logger.LogError(ex, "Loading model {Id} failed", Id);
            throw;
        }
    }

    public void Dispose()
    {
        if (_task is { IsCompletedSuccessfully: true } done)
        {
            try { done.Result.Dispose(); }
            catch { /* shutting down */ }
        }
    }
}
