using Microsoft.AspNetCore.Routing.Template;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>
/// Unmatched paths under the API prefixes: 405 with <c>Allow</c> when the path exists for another method,
/// else 404, both as problems (never the web app's index.html).
/// </summary>
internal sealed class ApiFallback(EndpointDataSource endpoints)
{
    private readonly Lazy<(TemplateMatcher Matcher, IReadOnlyList<string> Methods)[]> _routes = new(() =>
    [
        .. endpoints.Endpoints.OfType<RouteEndpoint>()
            .Select(e => (e, methods: e.Metadata.GetMetadata<IHttpMethodMetadata>()?.HttpMethods))
            // catch-alls (the web app's index.html fallback, static assets) would match every path
            .Where(x => x.methods is { Count: > 0 } && !x.e.RoutePattern.Parameters.Any(p => p.IsCatchAll))
            .Select(x => (new TemplateMatcher(new RouteTemplate(x.e.RoutePattern), []), x.methods!)),
    ]);

    public static readonly string[] Prefixes = ["/api", "/openapi", "/scalar", "/health"];

    public IResult Handle(HttpContext http)
    {
        string[] allowed = [.. _routes.Value
            .Where(r => r.Matcher.TryMatch(http.Request.Path, []))
            .SelectMany(r => r.Methods)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Order(StringComparer.Ordinal)];
        if (allowed.Length > 0)
        {
            http.Response.Headers.Allow = string.Join(", ", allowed);
            return Problems.Create(405, ErrorCodes.MethodNotAllowed,
                $"{http.Request.Method} is not supported here. Use {string.Join(" or ", allowed)}.");
        }
        return Problems.Create(404, ErrorCodes.NotFound, "No such endpoint. The API reference is at /scalar.");
    }
}
