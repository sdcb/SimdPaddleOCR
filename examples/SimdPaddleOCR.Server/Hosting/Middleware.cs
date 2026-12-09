using System.Security.Cryptography;
using System.Text;
using Microsoft.Extensions.Options;

namespace SimdPaddleOCR.Server.Hosting;

internal static class Middleware
{
    /// <summary>
    /// Uses a well-formed incoming <c>X-Request-Id</c> as the trace identifier (else the generated one) and
    /// echoes it, so a client error report can be matched with the server log.
    /// </summary>
    public static IApplicationBuilder UseRequestId(this IApplicationBuilder app) => app.Use((http, next) =>
    {
        string? incoming = http.Request.Headers["X-Request-Id"];
        if (incoming is { Length: > 0 and <= 128 } && incoming.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.' or ':'))
            http.TraceIdentifier = incoming;
        // set when the response starts: the exception handler clears headers set earlier
        http.Response.OnStarting(() =>
        {
            http.Response.Headers["X-Request-Id"] = http.TraceIdentifier;
            return Task.CompletedTask;
        });
        return next(http);
    });

    /// <summary>With OCR:ApiKey set, <c>/api/*</c> needs <c>X-API-Key</c> or <c>Authorization: Bearer</c> (constant-time compare).</summary>
    public static IApplicationBuilder UseApiKey(this IApplicationBuilder app)
    {
        ServerOptions options = app.ApplicationServices.GetRequiredService<IOptions<ServerOptions>>().Value;
        if (!options.RequiresApiKey) return app;
        byte[] expected = Encoding.UTF8.GetBytes(options.ApiKey!.Trim());
        return app.Use(async (http, next) =>
        {
            if (http.Request.Path.StartsWithSegments("/api", StringComparison.OrdinalIgnoreCase))
            {
                string? provided = ReadKey(http.Request);
                if (provided is null || !CryptographicOperations.FixedTimeEquals(Encoding.UTF8.GetBytes(provided), expected))
                {
                    http.Response.Headers.WWWAuthenticate = "Bearer";
                    await Problems.Create(401, ErrorCodes.Unauthorized, provided is null
                        ? "This server requires an API key: send X-API-Key: <key> or Authorization: Bearer <key>."
                        : "The API key is not valid.").ExecuteAsync(http);
                    return;
                }
            }
            await next(http);
        });
    }

    private static string? ReadKey(HttpRequest request)
    {
        string? key = request.Headers["X-API-Key"];
        if (!string.IsNullOrWhiteSpace(key)) return key.Trim();
        string? auth = request.Headers.Authorization;
        if (auth is not null && auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
            return auth["Bearer ".Length..].Trim() is { Length: > 0 } bearer ? bearer : null;
        return null;
    }
}
