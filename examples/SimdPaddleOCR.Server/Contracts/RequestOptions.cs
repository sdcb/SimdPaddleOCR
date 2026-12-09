using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Hosting;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Contracts;

internal static class Field
{
    public static readonly OptionField Model = new("model", OptionKind.Choice,
        "OCR model: tiny (fastest), small or medium (most accurate). Defaults to OCR:DefaultModel.", ModelCatalog.OcrModels);
    public static readonly OptionField Language = new("language", OptionKind.Choice,
        "Recognition language: zh (PP-OCRv6: Chinese, English, Japanese) or a PP-OCRv5 code. Defaults to OCR:DefaultLanguage.", ModelCatalog.LanguageCodes);
    public static readonly OptionField Orientation = new("orientation", OptionKind.Boolean,
        "Detect a page rotated by 90, 180 or 270 degrees and straighten it first. Coordinates still refer to the uploaded image. Defaults to OCR:DefaultOrientation.");
    public static readonly OptionField Unwarp = new("unwarp", OptionKind.Boolean,
        "Flatten a curved or folded page with UVDoc first (after orientation). Coordinates then refer to the unwarped page.", Default: "false");
    public static readonly OptionField Characters = new("characters", OptionKind.Boolean,
        "Also return a box per character.", Default: "false");
    public static readonly OptionField ReturnImage = new("returnImage", OptionKind.Boolean,
        "With unwarp=true, also return the unwarped page (the image the coordinates refer to) as JPEG in page.image.", Default: "false");
}

public sealed record NoOptions : IRequestOptions<NoOptions>
{
    public static OptionField[] Fields { get; } = [];
    public static NoOptions Parse(OptionReader reader) => new();
}

public sealed record OcrOptions(string Model, string Language, bool Orientation, bool Unwarp, bool Characters,
    PaddleOcrCharacterFilter? Filter, bool ReturnImage) : IRequestOptions<OcrOptions>
{
    public static OptionField[] Fields { get; } =
        [Field.Model, Field.Language, Field.Orientation, Field.Unwarp, Field.Characters, .. CharacterFilters.Fields, Field.ReturnImage];

    public static OcrOptions Parse(OptionReader r) => new(
        r.Model(), r.Language(), r.Bool("orientation", r.Defaults.DefaultOrientation), r.Bool("unwarp", false),
        r.Bool("characters", false), CharacterFilters.Read(r), r.Bool("returnImage", false));
}

public sealed record DocumentOptions(string Model, string Language, bool Orientation, bool Unwarp, bool Tables, bool Seals,
    bool ReturnImage) : IRequestOptions<DocumentOptions>
{
    public static OptionField[] Fields { get; } =
    [
        Field.Model, Field.Language, Field.Orientation, Field.Unwarp,
        new("tables", OptionKind.Boolean, "Read table regions as tables (HTML). When false they are read as text.", Default: "true"),
        new("seals", OptionKind.Boolean, "Read seal regions. When false they are skipped.", Default: "true"),
        Field.ReturnImage,
    ];

    public static DocumentOptions Parse(OptionReader r) => new(
        r.Model(), r.Language(), r.Bool("orientation", r.Defaults.DefaultOrientation), r.Bool("unwarp", false),
        r.Bool("tables", true), r.Bool("seals", true), r.Bool("returnImage", false));
}

/// <summary>Options of the endpoints that only pick the OCR model (table, seal, detect).</summary>
public sealed record ModelOptions(string Model) : IRequestOptions<ModelOptions>
{
    public static OptionField[] Fields { get; } = [Field.Model];
    public static ModelOptions Parse(OptionReader r) => new(r.Model());
}

public sealed record UnwarpOptions(string Format) : IRequestOptions<UnwarpOptions>
{
    public static readonly string[] Formats = ["png", "jpeg", "json"];

    public static OptionField[] Fields { get; } =
    [
        new("format", OptionKind.Choice, "png or jpeg: the response is the image itself (timings in the Server-Timing header). json: a JSON body with the JPEG in base64.", Formats, "png"),
    ];

    public static UnwarpOptions Parse(OptionReader r)
    {
        string? raw = r.Raw("format")?.Trim().ToLowerInvariant();
        return new(raw is "jpg" ? "jpeg" : r.Choice("format", Formats, "png"));
    }
}

public sealed record RecognizeOptions(string Model, string Language, bool Characters, PaddleOcrCharacterFilter? Filter)
    : IRequestOptions<RecognizeOptions>
{
    public static OptionField[] Fields { get; } =
    [
        Field.Model with { Description = "Chinese recognition model when language is zh: tiny, small or medium. Ignored for PP-OCRv5 languages." },
        Field.Language, Field.Characters, .. CharacterFilters.Fields,
    ];

    public static RecognizeOptions Parse(OptionReader r) => new(
        r.Model(), r.Language(), r.Bool("characters", false), CharacterFilters.Read(r));
}
