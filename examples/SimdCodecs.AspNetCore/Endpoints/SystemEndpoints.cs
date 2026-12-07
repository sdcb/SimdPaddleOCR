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
    }

    public static string? ResolveSampleImage(IWebHostEnvironment env)
    {
        string[] candidates =
        [
            Path.Combine(env.WebRootPath, "sample.jpg"),
            Path.GetFullPath(Path.Combine(env.ContentRootPath, "..", "sample.jpg"))
        ];
        return candidates.FirstOrDefault(File.Exists);
    }
}
