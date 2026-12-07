using System.Buffers;
using System.ComponentModel;
using System.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR;
using static SimdCodecs.AspNetCore.Api;

namespace SimdCodecs.AspNetCore;

internal static class SystemEndpoints
{
    public static void MapSystemEndpoints(this WebApplication app)
    {
        app.MapGet("/health", (OcrEngine engine, ExtensionModels extensions, OcrServerOptions options) =>
            Results.Ok(new HealthResponse(
                "ok",
                engine.DefaultModel,
                engine.GetLoadedModels(),
                engine.IsDocumentOrientationLoaded,
                GetBuildConfiguration())
            {
                LoadedExtensions = extensions.GetLoaded(),
                LoadedLanguagePipelines = engine.GetLoadedLanguagePipelines(),
                Backend = options.Backend.ToString(),
            }))
            .WithName("HealthCheck")
            .WithTags("System")
            .WithSummary("健康检查")
            .WithDescription("返回服务状态、默认模型与当前已加载到内存的模型列表。")
            .Produces<HealthResponse>();

        app.MapGet("/sample.jpg", (IWebHostEnvironment env) =>
        {
            string? path = ResolveSampleImage(env);
            return path is null ? Results.NotFound() : Results.File(path, "image/jpeg");
        }).ExcludeFromDescription();

        // Published builds serve wwwroot/samples as static files; this covers `dotnet run` from the project folder.
        app.MapGet("/samples/{name}", (string name, IWebHostEnvironment env) =>
        {
            if (!Samples.Contains(name, StringComparer.Ordinal))
                return Results.NotFound();
            string? path = new[]
            {
                Path.Combine(env.WebRootPath ?? Path.Combine(env.ContentRootPath, "wwwroot"), "samples", name),
                Path.GetFullPath(Path.Combine(env.ContentRootPath, "..", "..", "test", "assets", "v3", name)),
            }.FirstOrDefault(File.Exists);
            return path is null ? Results.NotFound() : Results.File(path, name.EndsWith(".png", StringComparison.Ordinal) ? "image/png" : "image/jpeg");
        }).ExcludeFromDescription();
    }

    private static readonly string[] Samples =
        ["layout.jpg", "layout-rot90.jpg", "table-wired.jpg", "table-wireless.png", "seal.png", "unwarp.jpg"];

    public static string? ResolveSampleImage(IWebHostEnvironment env)
    {
        string[] candidates =
        [
            Path.Combine(env.WebRootPath ?? Path.Combine(env.ContentRootPath, "wwwroot"), "sample.jpg"),
            Path.GetFullPath(Path.Combine(env.ContentRootPath, "..", "sample.jpg"))
        ];
        return candidates.FirstOrDefault(File.Exists);
    }
}
