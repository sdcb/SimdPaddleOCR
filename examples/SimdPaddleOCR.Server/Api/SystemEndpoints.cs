using Microsoft.Extensions.Options;
using SimdPaddleOCR.Server.Contracts;
using SimdPaddleOCR.Server.Hosting;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Api;

internal static class SystemEndpoints
{
    public static void MapSystemEndpoints(this RouteGroupBuilder api)
    {
        api.MapGet("/system", (SystemInfo info) => TypedResults.Ok(info.Snapshot()))
            .WithName("System")
            .WithSummary("Server status")
            .WithDescription("Version, runtime, CPU, memory, limits and the live state of the inference queue.")
            .WithTags("System")
            .ProducesApiProblems(401);

        api.MapGet("/models", (ModelRegistry models, IOptions<ServerOptions> options) => TypedResults.Ok(new ModelsResponse(
                models.Describe(),
                ModelCatalog.Languages,
                [.. CharacterFilters.Presets.Where(p => p != "none")],
                new ModelDefaults(models.DefaultModel, models.DefaultLanguage, options.Value.DefaultOrientation))))
            .WithName("Models")
            .WithSummary("List models")
            .WithDescription("Every model with its load state, the recognition languages and the defaults. Models load on first use, or at startup with OCR:Preload.")
            .WithTags("System")
            .ProducesApiProblems(401);

        api.MapPost("/models/{id}/load", async (string id, ModelRegistry models) =>
            {
                id = id.Trim().ToLowerInvariant();
                if (!ModelCatalog.IsModelId(id))
                    return Problems.Create(404, ErrorCodes.NotFound, $"Unknown model '{id}'. Models: {string.Join(", ", ModelCatalog.ModelIds)}.");
                await models.LoadAsync(id);
                return TypedResults.Ok(models.Describe(id));
            })
            .WithName("LoadModel")
            .WithSummary("Load a model now")
            .WithDescription("Loads a model so the first request that needs it does not wait. Returns when it is loaded; loading a loaded model returns at once. For an OCR model this also prepares its Chinese pipeline.")
            .WithTags("System")
            .Produces<ModelInfo>()
            .ProducesApiProblems(401, 404, 500);
    }

    public static void MapHealthEndpoints(this WebApplication app)
    {
        RouteGroupBuilder health = app.MapGroup("/health").WithTags("Health");
        health.MapGet("/live", () => TypedResults.Ok(new HealthResponse("ok")))
            .WithName("Live")
            .WithSummary("Liveness")
            .WithDescription("200 while the process serves requests. Never needs an API key.");
        health.MapGet("/ready", (Readiness readiness) => readiness.IsReady
                ? Results.Ok(new HealthResponse("ready"))
                : Results.Json(new HealthResponse("starting"), statusCode: StatusCodes.Status503ServiceUnavailable))
            .WithName("Ready")
            .WithSummary("Readiness")
            .WithDescription("200 once the OCR:Preload models are loaded, 503 before. Never needs an API key.")
            .Produces<HealthResponse>()
            .Produces<HealthResponse>(StatusCodes.Status503ServiceUnavailable);
    }
}
