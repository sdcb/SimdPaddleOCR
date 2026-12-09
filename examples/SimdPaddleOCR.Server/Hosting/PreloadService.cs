using Microsoft.Extensions.Options;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>
/// Loads the OCR:Preload models in the background after startup, so <c>/health/live</c> answers at once and
/// <c>/health/ready</c> turns 200 when they are in memory. A failed model is logged and does not block readiness.
/// </summary>
internal sealed class PreloadService(ModelRegistry models, IOptions<ServerOptions> options, Readiness readiness,
    ILogger<PreloadService> logger) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        ModelCatalog.TryParsePreload(options.Value.Preload, out string[] ids, out _);
        foreach (string id in ids)
        {
            if (stoppingToken.IsCancellationRequested) return;
            try
            {
                await models.LoadAsync(id).WaitAsync(stoppingToken);
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
            {
                return;
            }
            catch (Exception ex)
            {
                logger.LogError(ex, "Preloading model {Id} failed", id);
            }
        }
        readiness.MarkReady();
        if (ids.Length > 0) logger.LogInformation("Preloaded {Count} model(s): {Ids}", ids.Length, string.Join(", ", ids));
    }
}
