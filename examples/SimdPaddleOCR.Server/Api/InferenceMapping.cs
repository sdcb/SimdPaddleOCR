using System.Text.Json.Nodes;
using System.Threading.RateLimiting;
using Microsoft.AspNetCore.OpenApi;
using Microsoft.OpenApi;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using SimdPaddleOCR.Server.Contracts;
using SimdPaddleOCR.Server.Hosting;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Api;

/// <summary>What an inference handler gets: parsed options, the decoded image (BGR24), timing and the models.</summary>
internal sealed record InferenceCall<T>(T Options, PixelBuffer Image, StageTimer Timer, ModelRegistry Models, HttpContext Http)
{
    public CancellationToken Aborted => Http.RequestAborted;
}

internal static class InferenceMapping
{
    /// <summary>
    /// Maps a POST inference endpoint: binds the image and options (<see cref="InferenceRequest{T}"/>), waits for a
    /// slot of the <see cref="InferenceGate"/>, decodes the image, runs <paramref name="handler"/> and adds the
    /// Server-Timing header. Also describes both request formats and every error in the OpenAPI document.
    /// </summary>
    public static RouteHandlerBuilder MapInference<TOptions, TResponse>(this RouteGroupBuilder group, string path,
        string name, string summary, string description, Func<InferenceCall<TOptions>, Task<IResult>> handler)
        where TOptions : IRequestOptions<TOptions>
    {
        return group.MapPost(path, async (InferenceRequest<TOptions> request, HttpContext http, InferenceGate gate,
                ModelRegistry models, ILoggerFactory logs) =>
            {
                if (request.Problem is not null) return request.Problem;

                StageTimer timer = new();
                using RateLimitLease lease = await gate.AcquireAsync(http.RequestAborted);
                if (!lease.IsAcquired)
                {
                    int retry = gate.RetryAfterSeconds();
                    http.Response.Headers.RetryAfter = retry.ToString(System.Globalization.CultureInfo.InvariantCulture);
                    return Problems.Create(503, ErrorCodes.ServerBusy,
                        $"All {gate.MaxConcurrency} inference slots are busy and {gate.MaxQueue} requests are already waiting. Retry in about {retry} s.");
                }
                timer.Queue();

                PixelBuffer image;
                try
                {
                    image = ImageCodecs.Decode(request.Image, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true }, http.RequestAborted);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    logs.CreateLogger("SimdPaddleOCR.Server.Decode").LogInformation(ex, "Decoding the upload of {TraceId} failed", http.TraceIdentifier);
                    return Problems.Create(422, ErrorCodes.ImageDecodeFailed,
                        "The file could not be decoded as an image. Supported: JPEG, PNG, WebP, BMP, GIF, TIFF.");
                }
                using (image)
                {
                    if ((long)image.Width * image.Height > http.RequestServices.GetRequiredService<Microsoft.Extensions.Options.IOptions<ServerOptions>>().Value.MaxImagePixels)
                        return Problems.Create(422, ErrorCodes.ImageTooLarge, "The image has more pixels than OCR:MaxImagePixels allows.");
                    timer.Decode();

                    try
                    {
                        IResult result = await handler(new InferenceCall<TOptions>(request.Options, image, timer, models, http));
                        gate.Completed(timer.TotalMs - timer.QueueMs);
                        http.Response.Headers["Server-Timing"] = timer.ToHeader();
                        return result;
                    }
                    catch (OperationCanceledException) when (http.RequestAborted.IsCancellationRequested)
                    {
                        gate.Canceled();
                        throw;
                    }
                    catch
                    {
                        gate.Faulted();
                        throw;
                    }
                }
            })
            .WithName(name)
            .WithSummary(summary)
            .WithDescription(description)
            .Produces<TResponse>(StatusCodes.Status200OK)
            .ProducesApiProblems(400, 401, 413, 415, 422, 503, 500)
            .AddOpenApiOperationTransformer((operation, _, _) =>
            {
                DescribeRequest(operation, TOptions.Fields);
                return Task.CompletedTask;
            });
    }

    public static RouteHandlerBuilder ProducesApiProblems(this RouteHandlerBuilder builder, params int[] statuses)
    {
        foreach (int status in statuses) builder.Produces<ApiProblem>(status, "application/problem+json");
        return builder;
    }

    private static void DescribeRequest(OpenApiOperation operation, OptionField[] fields)
    {
        OpenApiSchema form = new()
        {
            Type = JsonSchemaType.Object,
            Required = new HashSet<string> { "file" },
            Properties = new Dictionary<string, IOpenApiSchema>
            {
                ["file"] = new OpenApiSchema
                {
                    Type = JsonSchemaType.String,
                    Format = "binary",
                    Description = "The image: JPEG, PNG, WebP, BMP, GIF or TIFF. EXIF orientation is applied.",
                },
            },
        };
        foreach (OptionField f in fields) form.Properties[f.Name] = Schema(f);

        OpenApiSchema binary = new() { Type = JsonSchemaType.String, Format = "binary" };
        operation.RequestBody = new OpenApiRequestBody
        {
            Required = true,
            Description = "Either multipart/form-data with the image as 'file' and the options as fields, or the image itself as the body (image/* or application/octet-stream) with the options in the query string.",
            Content = new Dictionary<string, OpenApiMediaType>
            {
                ["multipart/form-data"] = new()
                {
                    Schema = form,
                    Encoding = new Dictionary<string, OpenApiEncoding> { ["file"] = new() { ContentType = "image/*" } },
                },
                ["image/*"] = new() { Schema = binary },
                ["application/octet-stream"] = new() { Schema = binary },
            },
        };

        operation.Parameters ??= [];
        foreach (OptionField f in fields)
        {
            operation.Parameters.Add(new OpenApiParameter
            {
                Name = f.Name,
                In = ParameterLocation.Query,
                Required = false,
                Description = f.Description + " May also be sent as a form field.",
                Schema = Schema(f),
            });
        }
    }

    private static OpenApiSchema Schema(OptionField f)
    {
        OpenApiSchema s = new() { Description = f.Description };
        switch (f.Kind)
        {
            case OptionKind.Boolean:
                s.Type = JsonSchemaType.Boolean;
                if (f.Default is not null) s.Default = JsonValue.Create(bool.Parse(f.Default));
                break;
            case OptionKind.Choice:
                s.Type = JsonSchemaType.String;
                s.Enum = [.. f.Values!.Select(v => (JsonNode)JsonValue.Create(v)!)];
                if (f.Default is not null) s.Default = JsonValue.Create(f.Default);
                break;
            default:
                s.Type = JsonSchemaType.String;
                s.MaxLength = f.MaxLength;
                break;
        }
        return s;
    }
}
