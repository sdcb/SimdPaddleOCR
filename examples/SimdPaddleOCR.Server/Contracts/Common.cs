using System.ComponentModel;

namespace SimdPaddleOCR.Server.Contracts;

/// <summary>Coordinate system of the geometry in a response.</summary>
public enum CoordinateSpace
{
    /// <summary>The uploaded image, after its EXIF orientation is applied.</summary>
    Source,
    /// <summary>The page after UVDoc unwarping (<c>unwarp=true</c>); see <c>page.image</c>.</summary>
    Unwarped,
}

[Description("The image the response describes, and the coordinate system of every polygon and bbox in it (except region-local geometry, which says so).")]
public sealed record PageInfo(
    [property: Description("Width of the coordinate space in pixels.")] int Width,
    [property: Description("Height of the coordinate space in pixels.")] int Height,
    [property: Description("source: the uploaded image after EXIF orientation. unwarped: the page after unwarping (orientation correction, if any, applied first).")] CoordinateSpace CoordinateSpace,
    [property: Description("Whole-page orientation result; present when orientation correction ran.")] OrientationInfo? Orientation,
    [property: Description("Whether the page was unwarped before analysis.")] bool Unwarped,
    [property: Description("The unwarped page as JPEG, the image the coordinates refer to; present with unwarp=true and returnImage=true.")] EncodedImage? Image);

public sealed record OrientationInfo(
    [property: Description("Clockwise rotation of the uploaded page: 0, 90, 180 or 270. Rotating it counter-clockwise by this makes it upright.")] int Degrees,
    [property: Description("Classifier confidence, 0 to 1.")] float Score);

public sealed record EncodedImage(
    [property: Description("MIME type, e.g. image/jpeg.")] string ContentType,
    [property: Description("Width in pixels.")] int Width,
    [property: Description("Height in pixels.")] int Height,
    [property: Description("Base64-encoded image bytes.")] string Data);

[Description("Server-side time per stage in milliseconds. The same values are sent in the Server-Timing header.")]
public sealed record Timings(
    [property: Description("Time spent waiting for an inference slot (OCR:MaxConcurrency).")] double QueueMs,
    [property: Description("Image decoding.")] double DecodeMs,
    [property: Description("Whole-page orientation classification and rotation; present when it ran.")] double? OrientationMs,
    [property: Description("UVDoc unwarping; present when it ran.")] double? UnwarpMs,
    [property: Description("Layout analysis; /document only.")] double? LayoutMs,
    [property: Description("The main stage: OCR, recognition of the regions (/document), or the model of the endpoint. Includes loading a model on its first use.")] double InferenceMs,
    [property: Description("Whole request from the start of processing to the response, including the queue.")] double TotalMs);

/// <summary>Body of every error response (application/problem+json, RFC 9457).</summary>
[Description("RFC 9457 problem details. Branch on code, which is stable; title and detail are English text for humans.")]
public sealed record ApiProblem(
    [property: Description("URI of the error documentation.")] string Type,
    [property: Description("Short summary of the status.")] string Title,
    [property: Description("HTTP status code.")] int Status,
    [property: Description("What went wrong, in English.")] string? Detail,
    [property: Description("Stable error code: invalid_argument, unauthorized, not_found, payload_too_large, unsupported_media_type, image_decode_failed, image_too_large, server_busy, internal_error.")] string Code,
    [property: Description("Per-field messages for invalid_argument, keyed by field name.")] IDictionary<string, string[]>? Errors,
    [property: Description("Request id; matches the X-Request-Id header and the server log.")] string? TraceId);
