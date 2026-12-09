using Microsoft.AspNetCore.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.WebUtilities;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>Stable error codes of the API (the <c>code</c> member of every problem response).</summary>
public static class ErrorCodes
{
    public const string InvalidArgument = "invalid_argument";
    public const string Unauthorized = "unauthorized";
    public const string NotFound = "not_found";
    public const string MethodNotAllowed = "method_not_allowed";
    public const string PayloadTooLarge = "payload_too_large";
    public const string UnsupportedMediaType = "unsupported_media_type";
    public const string ImageDecodeFailed = "image_decode_failed";
    public const string ImageTooLarge = "image_too_large";
    public const string ServerBusy = "server_busy";
    public const string InternalError = "internal_error";

    public static string ForStatus(int status) => status switch
    {
        400 => InvalidArgument,
        401 => Unauthorized,
        404 => NotFound,
        405 => MethodNotAllowed,
        413 => PayloadTooLarge,
        415 => UnsupportedMediaType,
        422 => ImageDecodeFailed,
        503 => ServerBusy,
        _ => InternalError,
    };
}

/// <summary>RFC 9457 problem responses with <c>code</c> and <c>traceId</c>.</summary>
public static class Problems
{
    public const string DocsUrl = "https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/en/docker.md#errors";

    public static IResult Create(int status, string code, string detail, IDictionary<string, string[]>? errors = null)
    {
        ProblemDetails problem = new()
        {
            Type = DocsUrl,
            Title = ReasonPhrases.GetReasonPhrase(status),
            Status = status,
            Detail = detail,
        };
        problem.Extensions["code"] = code;
        if (errors is not null) problem.Extensions["errors"] = errors;
        return TypedResults.Problem(problem);
    }

    public static IResult Invalid(IDictionary<string, string[]> errors) => Create(400, ErrorCodes.InvalidArgument,
        "One or more fields are invalid; see errors.", errors);

    public static IResult Invalid(string field, string message) => Invalid(new Dictionary<string, string[]> { [field] = [message] });

    public static IResult TooLarge(long maxBytes) => Create(413, ErrorCodes.PayloadTooLarge,
        $"The upload is larger than the {FormatBytes(maxBytes)} limit (OCR:MaxUploadBytes).");

    public static string FormatBytes(long bytes) => bytes >= 1024 * 1024 && bytes % (1024 * 1024) == 0
        ? $"{bytes / (1024 * 1024)} MiB"
        : $"{bytes:N0} bytes";

    /// <summary>Fills code / traceId / type into every problem the framework writes (404 fallbacks, 405, exceptions).</summary>
    public static void Customize(ProblemDetailsContext context)
    {
        ProblemDetails problem = context.ProblemDetails;
        int status = problem.Status ?? context.HttpContext.Response.StatusCode;
        problem.Type = problem.Type is null or "" || problem.Type.StartsWith("https://tools.ietf.org", StringComparison.Ordinal)
            ? DocsUrl : problem.Type;
        problem.Extensions.TryAdd("code", ErrorCodes.ForStatus(status));
        problem.Extensions.Remove("requestId");
        problem.Extensions["traceId"] = context.HttpContext.TraceIdentifier;
    }
}

/// <summary>Maps unhandled exceptions to problems without leaking their messages; the log has the details.</summary>
internal sealed class ApiExceptionHandler(IProblemDetailsService problems, ILogger<ApiExceptionHandler> logger) : IExceptionHandler
{
    public async ValueTask<bool> TryHandleAsync(HttpContext http, Exception exception, CancellationToken cancellationToken)
    {
        if (exception is OperationCanceledException && http.RequestAborted.IsCancellationRequested)
        {
            http.Response.StatusCode = 499; // client closed the request; nobody reads the body
            return true;
        }

        (int status, string code, string detail) = exception switch
        {
            BadHttpRequestException { StatusCode: 413 } => (413, ErrorCodes.PayloadTooLarge, "The request body is too large (OCR:MaxUploadBytes)."),
            BadHttpRequestException bad => (bad.StatusCode, ErrorCodes.ForStatus(bad.StatusCode), bad.Message),
            _ => (500, ErrorCodes.InternalError, "The server failed to process the request. The server log has the details for this traceId."),
        };
        if (status >= 500) logger.LogError(exception, "Request {TraceId} failed", http.TraceIdentifier);

        http.Response.StatusCode = status;
        ProblemDetails problem = new() { Status = status, Title = ReasonPhrases.GetReasonPhrase(status), Detail = detail };
        problem.Extensions["code"] = code;
        return await problems.TryWriteAsync(new ProblemDetailsContext { HttpContext = http, ProblemDetails = problem, Exception = exception });
    }
}
