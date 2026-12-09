using System.Reflection;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.Options;
using Microsoft.Extensions.Primitives;
using Microsoft.Net.Http.Headers;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>
/// The image and options of an inference request, from either a <c>multipart/form-data</c> body
/// (<c>file</c> plus option fields) or a raw image body (<c>image/*</c>, <c>application/octet-stream</c>)
/// with the options in the query string. Query options are accepted with multipart too; a field given in
/// both places is an error. Never null: a request that cannot be bound carries <see cref="Problem"/>.
/// </summary>
public sealed class InferenceRequest<T> : IBindableFromHttpContext<InferenceRequest<T>> where T : IRequestOptions<T>
{
    private InferenceRequest(byte[] image, T options)
    {
        Image = image;
        Options = options;
    }

    private InferenceRequest(IResult problem)
    {
        Image = [];
        Options = default!;
        Problem = problem;
    }

    public byte[] Image { get; }
    public T Options { get; }
    public IResult? Problem { get; }

    public static async ValueTask<InferenceRequest<T>?> BindAsync(HttpContext http, ParameterInfo parameter)
    {
        ServerOptions server = http.RequestServices.GetRequiredService<IOptions<ServerOptions>>().Value;
        try
        {
            return await BindCoreAsync(http, server);
        }
        catch (BadHttpRequestException ex) when (ex.StatusCode == StatusCodes.Status413PayloadTooLarge)
        {
            return new(Problems.TooLarge(server.MaxUploadBytes));
        }
        catch (InvalidDataException ex) when (ex.Message.Contains("length limit", StringComparison.OrdinalIgnoreCase))
        {
            // FormOptions.MultipartBodyLengthLimit
            return new(Problems.TooLarge(server.MaxUploadBytes));
        }
        catch (InvalidDataException ex)
        {
            return new(Problems.Create(400, ErrorCodes.InvalidArgument, $"The multipart body is malformed: {ex.Message}"));
        }
    }

    private static async Task<InferenceRequest<T>> BindCoreAsync(HttpContext http, ServerOptions server)
    {
        HttpRequest request = http.Request;
        CancellationToken aborted = http.RequestAborted;
        List<KeyValuePair<string, StringValues>> values = [.. request.Query];
        Dictionary<string, string[]> fileErrors = [];
        byte[]? image = null;

        if (MediaTypeHeaderValue.TryParse(request.ContentType, out MediaTypeHeaderValue? type)
            && type.MediaType.Equals("multipart/form-data", StringComparison.OrdinalIgnoreCase))
        {
            IFormCollection form = await request.ReadFormAsync(aborted);
            values.AddRange(form);
            IReadOnlyList<IFormFile> files = form.Files.GetFiles("file");
            foreach (IFormFile other in form.Files.Where(f => !f.Name.Equals("file", StringComparison.OrdinalIgnoreCase)))
                fileErrors[other.Name] = ["Unknown file field; send the image as 'file'."];
            if (files.Count == 0)
                fileErrors["file"] = ["Required: the image to process."];
            else if (files.Count > 1)
                fileErrors["file"] = ["Send one image per request; use the web app's batch mode or several requests for more."];
            else if (files[0].Length == 0)
                fileErrors["file"] = ["The file is empty."];
            else if (files[0].Length > server.MaxUploadBytes)
                return new(Problems.TooLarge(server.MaxUploadBytes));
            else
            {
                image = new byte[files[0].Length];
                await using Stream s = files[0].OpenReadStream();
                await s.ReadExactlyAsync(image, aborted);
            }
        }
        else if (type is not null && (type.MediaType.StartsWith("image/", StringComparison.OrdinalIgnoreCase)
            || type.MediaType.Equals("application/octet-stream", StringComparison.OrdinalIgnoreCase)))
        {
            if (request.ContentLength > server.MaxUploadBytes) return new(Problems.TooLarge(server.MaxUploadBytes));
            image = await ReadLimitedAsync(request.Body, server.MaxUploadBytes, aborted);
            if (image is null) return new(Problems.TooLarge(server.MaxUploadBytes));
            if (image.Length == 0) fileErrors["file"] = ["The request body is empty."];
        }
        else
        {
            return new(Problems.Create(415, ErrorCodes.UnsupportedMediaType, request.ContentType is null
                ? "Missing Content-Type. Send multipart/form-data with a 'file' field, or the image itself as image/* or application/octet-stream."
                : $"Content-Type '{type?.MediaType.ToString() ?? request.ContentType}' is not supported. Send multipart/form-data with a 'file' field, or the image itself as image/* or application/octet-stream."));
        }

        OptionReader reader = new(values, T.Fields, server);
        T options = T.Parse(reader);
        Dictionary<string, string[]> errors = reader.Errors;
        foreach (var (key, messages) in fileErrors) errors[key] = messages;
        if (errors.Count > 0) return new(Problems.Invalid(errors));

        if (ImageCodecs.TryReadInfo(image!, out ImageInfo info) && (long)info.Width * info.Height > server.MaxImagePixels)
            return new(Problems.Create(422, ErrorCodes.ImageTooLarge,
                $"The image is {info.Width}x{info.Height} = {(long)info.Width * info.Height:N0} pixels, more than the {server.MaxImagePixels:N0} limit (OCR:MaxImagePixels)."));

        return new(image!, options);
    }

    /// <summary>The whole body, or null when it is longer than <paramref name="max"/>.</summary>
    private static async Task<byte[]?> ReadLimitedAsync(Stream body, long max, CancellationToken cancellationToken)
    {
        using MemoryStream buffer = new();
        byte[] chunk = new byte[81920];
        int read;
        while ((read = await body.ReadAsync(chunk, cancellationToken)) > 0)
        {
            if (buffer.Length + read > max) return null;
            buffer.Write(chunk, 0, read);
        }
        return buffer.ToArray();
    }
}

internal static class KestrelLimits
{
    /// <summary>Room for the multipart framing and the option fields on top of OCR:MaxUploadBytes.</summary>
    public const long FormOverheadBytes = 1024 * 1024;

    public static void Configure(IServiceCollection services)
    {
        services.AddOptions<Microsoft.AspNetCore.Server.Kestrel.Core.KestrelServerOptions>()
            .Configure<IOptions<ServerOptions>>((kestrel, server) =>
                kestrel.Limits.MaxRequestBodySize = server.Value.MaxUploadBytes + FormOverheadBytes);
        services.AddOptions<FormOptions>()
            .Configure<IOptions<ServerOptions>>((form, server) =>
                form.MultipartBodyLengthLimit = server.Value.MaxUploadBytes + FormOverheadBytes);
    }
}
