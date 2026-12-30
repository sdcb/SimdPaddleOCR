using System.ComponentModel.DataAnnotations;
using Microsoft.Extensions.Options;
using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>The <c>OCR</c> configuration section (environment variables <c>OCR__*</c>).</summary>
public sealed class ServerOptions
{
    public const string SectionName = "OCR";

    /// <summary>OCR model used when a request does not pass <c>model</c>: tiny, small or medium.</summary>
    public string DefaultModel { get; set; } = "tiny";

    /// <summary>Recognition language used when a request does not pass <c>language</c>: zh or a PP-OCRv5 code.</summary>
    public string DefaultLanguage { get; set; } = "zh";

    /// <summary>Whether <c>/ocr</c> and <c>/document</c> correct 90/180/270 degree pages when <c>orientation</c> is not passed.</summary>
    public bool DefaultOrientation { get; set; }

    /// <summary>Model ids to load at startup, comma separated, or <c>all</c>. See <c>GET /api/v1/models</c>.</summary>
    public string? Preload { get; set; }

    /// <summary>Largest accepted upload in bytes.</summary>
    [Range(1, long.MaxValue)]
    public long MaxUploadBytes { get; set; } = 20 * 1024 * 1024;

    /// <summary>Largest accepted image in pixels (width x height).</summary>
    [Range(1, long.MaxValue)]
    public long MaxImagePixels { get; set; } = 40_000_000;

    /// <summary>Inference requests that run at the same time.</summary>
    [Range(1, 256)]
    public int MaxConcurrency { get; set; } = 4;

    /// <summary>Requests that may wait for a slot; more get 503 server_busy.</summary>
    [Range(0, 100_000)]
    public int MaxQueue { get; set; } = 64;

    /// <summary>When set, <c>/api/*</c> requires <c>X-API-Key</c> or <c>Authorization: Bearer</c>.</summary>
    public string? ApiKey { get; set; }

    internal OcrBackend BackendOptions { get; private set; } = OcrBackend.Auto;

    public string Backend
    {
        get => BackendOptions.ToString();
        set => BackendOptions = value?.Trim().ToLowerInvariant() switch
        {
            "auto" => OcrBackend.Auto,
            "cpu" => OcrBackend.Cpu,
            "vulkan" => OcrBackend.Vulkan,
            "metal" => OcrBackend.Metal,
            _ => throw new ArgumentException($"OCR:Backend '{value}' must be Auto, Cpu, Vulkan or Metal."),
        };
    }

    /// <summary>Text-line CLS/REC workers per OCR request; 0 = automatic.</summary>
    [Range(0, 64)]
    public int LineWorkerCount { get; set; }

    /// <summary>Intra-op threads of the detection model; 0 = automatic.</summary>
    [Range(0, 256)]
    public int DetIntraOpThreads { get; set; }

    /// <summary>180 degree text-line classification inside OCR.</summary>
    public bool UseDirectionClassification { get; set; } = true;

    public bool RequiresApiKey => !string.IsNullOrWhiteSpace(ApiKey);

    public PaddleOcrOptions ToPaddleOcrOptions() => new()
    {
        UseDirectionClassification = UseDirectionClassification,
        LineWorkerCount = LineWorkerCount,
        DetIntraOpThreads = DetIntraOpThreads,
        Detector = new PaddleOcrDetectorOptions { Backend = BackendOptions, MaxImagePixels = MaxImagePixels },
        Classifier = new PaddleOcrClassifierOptions { Backend = BackendOptions, MaxImagePixels = MaxImagePixels },
        Recognizer = new PaddleOcrRecognizerOptions { Backend = BackendOptions, MaxImagePixels = MaxImagePixels },
    };
}

/// <summary>Startup validation of the values that the data annotations cannot express.</summary>
internal sealed class ServerOptionsValidator : IValidateOptions<ServerOptions>
{
    public ValidateOptionsResult Validate(string? name, ServerOptions o)
    {
        List<string> errors = [];
        if (!ModelCatalog.OcrModels.Contains(o.DefaultModel.Trim().ToLowerInvariant()))
            errors.Add($"OCR:DefaultModel '{o.DefaultModel}' must be one of {string.Join(", ", ModelCatalog.OcrModels)}.");
        if (!ModelCatalog.TryNormalizeLanguage(o.DefaultLanguage, out _))
            errors.Add($"OCR:DefaultLanguage '{o.DefaultLanguage}' must be one of {string.Join(", ", ModelCatalog.LanguageCodes)}.");
        if (!ModelCatalog.TryParsePreload(o.Preload, out _, out string? preloadError))
            errors.Add(preloadError!);
        return errors.Count == 0 ? ValidateOptionsResult.Success : ValidateOptionsResult.Fail(errors);
    }
}
