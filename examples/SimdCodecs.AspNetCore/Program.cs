using SimdCodecs.AspNetCore;
using System.Security.Cryptography;
using System.Text;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.OpenApi;
using Scalar.AspNetCore;
using Sdcb.SimdPaddleOCR;

WebApplicationBuilder builder = WebApplication.CreateBuilder(args);

OcrServerOptions serverOptions = builder.Configuration
    .GetSection(OcrServerOptions.SectionName)
    .Get<OcrServerOptions>() ?? new OcrServerOptions();

if (serverOptions.MaxUploadBytes <= 0)
    throw new InvalidOperationException("OCR:MaxUploadBytes must be greater than 0.");
if (serverOptions.MaxImagePixels <= 0)
    throw new InvalidOperationException("OCR:MaxImagePixels must be greater than 0.");
_ = serverOptions.GetNormalizedDefaultModel();
_ = serverOptions.ResolvePreloadModels();
_ = serverOptions.ResolvePreloadExtensions();
_ = serverOptions.GetNormalizedDefaultLanguage();

builder.WebHost.ConfigureKestrel(options => options.Limits.MaxRequestBodySize = serverOptions.MaxUploadBytes);
builder.Services.Configure<FormOptions>(options => options.MultipartBodyLengthLimit = serverOptions.MaxUploadBytes);
builder.Services.AddSingleton(serverOptions);
builder.Services.AddSingleton<OcrEngine>();
builder.Services.AddSingleton<ExtensionModels>();
builder.Services.AddHostedService<OcrPreloadHostedService>();
builder.Services.AddOpenApi(options =>
{
    options.AddDocumentTransformer((document, _, _) =>
    {
        document.Info = new OpenApiInfo
        {
            Title = "Sdcb.SimdPaddleOCR API",
            Version = typeof(PaddleOcrAll).Assembly.GetName().Version?.ToString(3) ?? "2.1.0",
            Description = "纯 C# PP-OCRv6 HTTP 识别服务（基于 Sdcb.SimdPaddleOCR + Sdcb.SimdCodecs）。" +
                "内置 tiny / small / medium 三个中文模型与整页四向文档方向分类模型（PP-LCNet_x1_0_doc_ori），" +
                "提供完整 OCR、整页方向分类，以及共享模型权重的独立检测 / 文本行分类 / 单行识别接口；" +
                "3.0 扩展模型（按需加载）：版面分析（PP-DocLayoutV4）、表格识别（PP-LCNet table_cls + SLANet_plus）、" +
                "文档展平（UVDoc）、印章文字识别（PP-OCRv4_mobile_seal_det）与 11 个 PP-OCRv5 语种识别。" +
                (string.IsNullOrWhiteSpace(serverOptions.ApiKey)
                    ? string.Empty
                    : " 当前服务已启用 API Key 鉴权，请在请求头传入 X-API-Key 或 Authorization: Bearer <key>。")
        };
        return Task.CompletedTask;
    });
});
builder.Services.AddCors(options =>
    options.AddDefaultPolicy(policy => policy.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod()));

WebApplication app = builder.Build();
app.UseCors();
app.UseDefaultFiles();
app.UseStaticFiles();

if (!string.IsNullOrWhiteSpace(serverOptions.ApiKey))
{
    byte[] expectedKeyBytes = Encoding.UTF8.GetBytes(serverOptions.ApiKey);
    app.Use(async (context, next) =>
    {
        if (context.Request.Path.StartsWithSegments("/api", StringComparison.OrdinalIgnoreCase))
        {
            string? provided = ExtractApiKey(context.Request);
            if (provided is null || !FixedTimeEquals(provided, expectedKeyBytes))
            {
                context.Response.StatusCode = StatusCodes.Status401Unauthorized;
                await context.Response.WriteAsJsonAsync(new OcrError("无效或缺少 API Key（请传入 X-API-Key 或 Authorization: Bearer <key>）。"));
                return;
            }
        }
        await next();
    });
}

app.MapOpenApi();
app.MapScalarApiReference(options =>
{
    options.Title = "Sdcb.SimdPaddleOCR API";
});
app.MapSystemEndpoints();
app.MapOcrEndpoints();
app.MapStageEndpoints();
app.MapDocumentEndpoints();
app.MapDocumentParseEndpoints();

app.Run();

static string? ExtractApiKey(HttpRequest request)
{
    if (request.Headers.TryGetValue("X-API-Key", out var apiKeyHeader) && !string.IsNullOrWhiteSpace(apiKeyHeader))
        return apiKeyHeader.ToString().Trim();

    if (request.Headers.TryGetValue("Authorization", out var authHeader))
    {
        string value = authHeader.ToString().Trim();
        if (value.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
            return value["Bearer ".Length..].Trim();
    }

    return null;
}

static bool FixedTimeEquals(string provided, byte[] expectedBytes)
{
    byte[] providedBytes = Encoding.UTF8.GetBytes(provided);
    return providedBytes.Length == expectedBytes.Length &&
        CryptographicOperations.FixedTimeEquals(providedBytes, expectedBytes);
}
