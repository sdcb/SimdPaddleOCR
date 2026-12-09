using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Options;
using Microsoft.OpenApi;
using Scalar.AspNetCore;
using SimdPaddleOCR.Server.Api;
using SimdPaddleOCR.Server.Hosting;
using SimdPaddleOCR.Server.Inference;

WebApplicationBuilder builder = WebApplication.CreateBuilder(args);

builder.Services.AddOptions<ServerOptions>()
    .BindConfiguration(ServerOptions.SectionName)
    .ValidateDataAnnotations()
    .ValidateOnStart();
builder.Services.AddSingleton<IValidateOptions<ServerOptions>, ServerOptionsValidator>();
KestrelLimits.Configure(builder.Services);

builder.Services.AddSingleton<ModelRegistry>();
builder.Services.AddSingleton<InferenceGate>();
builder.Services.AddSingleton<Readiness>();
builder.Services.AddSingleton<SystemInfo>();
builder.Services.AddHostedService<PreloadService>();

builder.Services.ConfigureHttpJsonOptions(o =>
{
    o.SerializerOptions.DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull;
    o.SerializerOptions.NumberHandling = JsonNumberHandling.Strict;
    o.SerializerOptions.Converters.Add(new JsonStringEnumConverter(JsonNamingPolicy.SnakeCaseLower));
});
builder.Services.AddProblemDetails(o => o.CustomizeProblemDetails = Problems.Customize);
builder.Services.AddExceptionHandler<ApiExceptionHandler>();
builder.Services.AddCors(o => o.AddDefaultPolicy(p => p.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod()
    .WithExposedHeaders("Server-Timing", "X-Request-Id", "Retry-After", "Content-Disposition")));
builder.Services.AddOpenApi(o => o.AddDocumentTransformer((document, context, _) =>
{
    ServerOptions server = context.ApplicationServices.GetRequiredService<IOptions<ServerOptions>>().Value;
    document.Info = new OpenApiInfo
    {
        Title = "SimdPaddleOCR Server",
        Version = SystemInfo.Version,
        Description = """
            Pure C# PaddleOCR over HTTP: text recognition (PP-OCRv6, 11 PP-OCRv5 languages), document parsing
            (PP-DocLayoutV4 + tables + seals), unwarping and orientation.

            **Requests.** Every POST endpoint takes the image either as `multipart/form-data` (field `file`, options as
            fields) or as the raw body (`Content-Type: image/*` or `application/octet-stream`, options in the query string).

            **Coordinates.** Pixels of the uploaded image after its EXIF orientation, or of the unwarped page with
            `unwarp=true`; `page` in each response says which. `polygon` is `[[x, y], ...]`, `bbox` is `[x1, y1, x2, y2]`.

            **Errors.** `application/problem+json` with a stable `code`; see the error table in the docs.

            **Limits.** At most OCR:MaxConcurrency requests run at once and OCR:MaxQueue wait; more get 503 with Retry-After.
            """.ReplaceLineEndings("\n") // the raw literal has the checkout's line endings (CRLF on Windows)
            + (server.RequiresApiKey ? "\n\n**Authentication.** Send `X-API-Key: <key>` or `Authorization: Bearer <key>`." : ""),
        License = new OpenApiLicense { Name = "Apache-2.0", Url = new Uri("https://www.apache.org/licenses/LICENSE-2.0") },
    };
    return Task.CompletedTask;
}));

WebApplication app = builder.Build();

app.UseExceptionHandler();
app.UseStatusCodePages();
app.UseRequestId();
app.UseCors();
app.UseApiKey();

RouteGroupBuilder api = app.MapGroup("/api/v1");
api.MapInferenceEndpoints();
api.MapSystemEndpoints();
app.MapHealthEndpoints();
app.MapOpenApi();
app.MapScalarApiReference(o => o.WithTitle("SimdPaddleOCR Server API"));

// The web app: hashed assets from the build manifest, every other non-API path gets index.html (history routing).
app.MapStaticAssets();
ApiFallback apiFallback = new(app.Services.GetRequiredService<EndpointDataSource>());
foreach (string prefix in ApiFallback.Prefixes)
    app.MapFallback(prefix + "/{**rest}", apiFallback.Handle);
app.MapFallbackToFile("index.html", new StaticFileOptions
{
    OnPrepareResponse = c => c.Context.Response.Headers.CacheControl = "no-cache",
});

app.Run();
