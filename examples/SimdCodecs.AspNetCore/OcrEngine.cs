using System.Collections.Concurrent;
using System.Threading.Tasks;
using Sdcb.SimdPaddleOCR;
using Sdcb.SimdPaddleOCR.ModelProvider;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Medium;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Small;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;
using Sdcb.SimdPaddleOCR.Models.DocumentOrientation;
using Sdcb.SimdPaddleOCR.Models.TextLineOrientation;

namespace SimdCodecs.AspNetCore;

public sealed class OcrEngine : IDisposable
{
    public const string DefaultModelName = "tiny";
    public static readonly string[] Models = ["tiny", "small", "medium"];

    private readonly OcrServerOptions _serverOptions;
    private readonly PaddleOcrOptions _ocrOptions;
    private readonly PaddleOcrDocumentOrientationOptions _documentOrientationOptions;
    private readonly PaddleOcrClassifierOptions _classifierOptions;
    private readonly ConcurrentDictionary<string, Lazy<Task<PaddleOcrAll>>> _engines = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, Lazy<Task<PaddleOcrAll>>> _languagePipelines = new(StringComparer.Ordinal);
    private readonly Lazy<PaddleOcrDocumentOrientationClassifier> _documentOrientation;
    private readonly Lazy<PaddleOcrClassifier> _standaloneClassifier;

    public OcrEngine(OcrServerOptions serverOptions)
    {
        _serverOptions = serverOptions;
        DefaultModel = serverOptions.GetNormalizedDefaultModel();
        _ocrOptions = serverOptions.ToPaddleOcrOptions();
        _documentOrientationOptions = serverOptions.ToDocumentOrientationOptions();
        _classifierOptions = serverOptions.ToClassifierOptions();
        _documentOrientation = new Lazy<PaddleOcrDocumentOrientationClassifier>(
            LoadDocumentOrientationClassifier,
            LazyThreadSafetyMode.ExecutionAndPublication);
        _standaloneClassifier = new Lazy<PaddleOcrClassifier>(
            LoadStandaloneClassifier,
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public string DefaultModel { get; }
    public long MaxImagePixels => _serverOptions.MaxImagePixels;
    public bool IsDocumentOrientationLoaded => _documentOrientation.IsValueCreated;

    public string[] GetLoadedModels() =>
    [
        .. _engines
            .Where(kv => kv.Value.IsValueCreated && kv.Value.Value.Status == TaskStatus.RanToCompletion)
            .Select(kv => kv.Key)
            .OrderBy(k => Array.IndexOf(Models, k))
    ];

    /// <summary>Loaded full-page pipelines of v6 detection + a PP-OCRv5 language, as <c>model:language</c>.</summary>
    public string[] GetLoadedLanguagePipelines() =>
    [
        .. _languagePipelines
            .Where(kv => kv.Value.IsValueCreated && kv.Value.Value.Status == TaskStatus.RanToCompletion)
            .Select(kv => kv.Key)
            .Order(StringComparer.Ordinal)
    ];

    public bool TryNormalizeModel(string? model, out string name) =>
        TryNormalizeModel(model, DefaultModel, out name);

    public static bool TryNormalizeModel(string? model, string defaultModel, out string name)
    {
        name = string.IsNullOrWhiteSpace(model) ? defaultModel : model.Trim().ToLowerInvariant();
        return name is "tiny" or "small" or "medium";
    }

    public Task<PaddleOcrAll> GetAsync(string? model)
    {
        if (!TryNormalizeModel(model, out string name))
            throw new ArgumentOutOfRangeException(nameof(model), "模型必须是 tiny、small 或 medium。");

        return _engines.GetOrAdd(name, key => new Lazy<Task<PaddleOcrAll>>(
            () => LoadModelAsync(key, _ocrOptions),
            LazyThreadSafetyMode.ExecutionAndPublication)).Value;
    }

    /// <summary>
    /// Full-page OCR for <paramref name="language"/>: null is the Chinese v6 model set; a PP-OCRv5 code pairs the
    /// v6 detection model of <paramref name="model"/> with the text-line orientation model and that language's
    /// recognizer (each pair is loaded once and keeps its own copy of the detection model).
    /// </summary>
    public Task<PaddleOcrAll> GetAsync(string model, string? language)
    {
        if (language is null) return GetAsync(model);
        if (!TryNormalizeModel(model, out string name))
            throw new ArgumentOutOfRangeException(nameof(model), "模型必须是 tiny、small 或 medium。");
        var source = ExtensionModels.GetLanguageSource(language);
        return _languagePipelines.GetOrAdd($"{name}:{language}", _ => new Lazy<Task<PaddleOcrAll>>(
            () => LoadLanguagePipelineAsync(name, source),
            LazyThreadSafetyMode.ExecutionAndPublication)).Value;
    }

    public PaddleOcrDocumentOrientationClassifier GetDocumentOrientationClassifier() => _documentOrientation.Value;

    public async Task<PaddleOcrClassifier> GetClassifierAsync()
    {
        if (_ocrOptions.UseDirectionClassification)
        {
            foreach (Lazy<Task<PaddleOcrAll>> lazy in _engines.Values)
            {
                if (lazy.IsValueCreated && lazy.Value.Status == TaskStatus.RanToCompletion && lazy.Value.Result.Classifier is { } loaded)
                    return loaded;
            }

            PaddleOcrAll defaultPipeline = await GetAsync(DefaultModel);
            if (defaultPipeline.Classifier is { } shared)
                return shared;
        }

        return _standaloneClassifier.Value;
    }

    public void Dispose()
    {
        foreach (Lazy<Task<PaddleOcrAll>> lazy in _engines.Values.Concat(_languagePipelines.Values))
        {
            if (!lazy.IsValueCreated)
                continue;

            try
            {
                if (lazy.Value.Status == TaskStatus.RanToCompletion)
                    lazy.Value.Result.Dispose();
            }
            catch
            {
            }
        }

        _engines.Clear();
        _languagePipelines.Clear();

        if (_documentOrientation.IsValueCreated)
        {
            try { _documentOrientation.Value.Dispose(); }
            catch { }
        }

        if (_standaloneClassifier.IsValueCreated)
        {
            try { _standaloneClassifier.Value.Dispose(); }
            catch { }
        }
    }

    private PaddleOcrDocumentOrientationClassifier LoadDocumentOrientationClassifier()
    {
        using Stream stream = DocumentOrientationModel.OpenRead();
        return new PaddleOcrDocumentOrientationClassifier(stream, _documentOrientationOptions);
    }

    private PaddleOcrClassifier LoadStandaloneClassifier()
    {
        using Stream stream = TextLineOrientationModel.Provider.OpenRead();
        return new PaddleOcrClassifier(stream, _classifierOptions);
    }

    private async Task<PaddleOcrAll> LoadLanguagePipelineAsync(string model, (Func<Stream> Model, Func<Stream> Dictionary) source)
    {
        IPaddleOcrModelProvider detection = model switch
        {
            "tiny" => ChineseV6TinyModel.Detection,
            "small" => ChineseV6SmallModel.Detection,
            "medium" => ChineseV6MediumModel.Detection,
            _ => throw new ArgumentOutOfRangeException(nameof(model))
        };
        await using Stream det = detection.OpenRead();
        await using Stream? cls = _ocrOptions.UseDirectionClassification ? TextLineOrientationModel.Provider.OpenRead() : null;
        await using Stream rec = source.Model();
        await using Stream dictionary = source.Dictionary();
        return await PaddleOcrAll.LoadAsync(det, cls, rec, dictionary, _ocrOptions);
    }

    private static Task<PaddleOcrAll> LoadModelAsync(string name, PaddleOcrOptions options) => name switch
    {
        "tiny" => PaddleOcrAll.LoadAsync(Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny.ChineseV6TinyModels.Default, options),
        "small" => PaddleOcrAll.LoadAsync(Sdcb.SimdPaddleOCR.Models.ChineseV6Small.ChineseV6SmallModels.Default, options),
        "medium" => PaddleOcrAll.LoadAsync(Sdcb.SimdPaddleOCR.Models.ChineseV6Medium.ChineseV6MediumModels.Default, options),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };
}

internal sealed class OcrPreloadHostedService(
    OcrEngine engine,
    ExtensionModels extensions,
    OcrServerOptions options,
    ILogger<OcrPreloadHostedService> logger) : IHostedService
{
    public async Task StartAsync(CancellationToken cancellationToken)
    {
        string[] models = options.ResolvePreloadModels();
        foreach (string model in models)
        {
            cancellationToken.ThrowIfCancellationRequested();
            logger.LogInformation("Preloading OCR model '{Model}'...", model);
            await engine.GetAsync(model).WaitAsync(cancellationToken);
            logger.LogInformation("OCR model '{Model}' loaded.", model);
        }

        if (options.PreloadDocumentOrientation)
        {
            cancellationToken.ThrowIfCancellationRequested();
            logger.LogInformation("Preloading document orientation model...");
            await Task.Run(engine.GetDocumentOrientationClassifier, cancellationToken);
            logger.LogInformation("Document orientation model loaded.");
        }

        foreach (string name in options.ResolvePreloadExtensions())
        {
            cancellationToken.ThrowIfCancellationRequested();
            logger.LogInformation("Preloading extension model '{Name}'...", name);
            await Task.Run(() => extensions.Preload(name), cancellationToken);
            logger.LogInformation("Extension model '{Name}' loaded.", name);
        }
    }

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
}
